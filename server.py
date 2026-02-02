import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import T5ForConditionalGeneration, T5Tokenizer


MODEL_NAME: str = "google/flan-t5-base"
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
MAX_INPUT_LENGTH: int = 512
MAX_OUTPUT_LENGTH: int = 128

BATCHING: bool = True
BATCH_SIZE: int = 8
BATCH_TIMEOUT_MS: int = 50

QUEUE_MAX_SIZE: int = 100
REQUEST_TIMEOUT_MS: int = 30000

tokenizer: T5Tokenizer | None = None
model: T5ForConditionalGeneration | None = None
startup_time: float = 0.0


@dataclass
class PendingRequest:
    prompt: str
    max_new_tokens: int
    future: asyncio.Future
    enqueue_time: float


class BatchProcessor:
    def __init__(self):
        self.queue: asyncio.Queue[PendingRequest] = asyncio.Queue(maxsize=QUEUE_MAX_SIZE)
        self.current_depth: int = 0
        self._lock = asyncio.Lock()
        self._processor_task: asyncio.Task | None = None

    @property
    def depth(self) -> int:
        return self.current_depth

    @property
    def capacity(self) -> int:
        return QUEUE_MAX_SIZE

    async def start(self):
        self._processor_task = asyncio.create_task(self._process_batches())

    async def stop(self):
        if self._processor_task:
            self._processor_task.cancel()
            try:
                await self._processor_task
            except asyncio.CancelledError:
                pass
            self._processor_task = None

    async def submit(self, prompt: str, max_new_tokens: int) -> dict:
        if self.current_depth >= QUEUE_MAX_SIZE:
            raise HTTPException(status_code=503, detail="Server overloaded, queue full")

        loop = asyncio.get_event_loop()
        future = loop.create_future()
        request = PendingRequest(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            future=future,
            enqueue_time=time.time(),
        )

        async with self._lock:
            self.current_depth += 1

        try:
            self.queue.put_nowait(request)
        except asyncio.QueueFull:
            async with self._lock:
                self.current_depth -= 1
            raise HTTPException(status_code=503, detail="Server overloaded, queue full")

        timeout_s = REQUEST_TIMEOUT_MS / 1000.0
        try:
            result = await asyncio.wait_for(future, timeout=timeout_s)
            return result
        except asyncio.TimeoutError:
            async with self._lock:
                self.current_depth -= 1
            raise HTTPException(status_code=504, detail="Request timed out waiting in queue")

    async def _process_batches(self):
        while True:
            try:
                batch = await self._collect_batch()
                if batch:
                    await self._run_batch(batch)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                print(f"Batch processing error: {e}")
                await asyncio.sleep(0.01)

    async def _collect_batch(self) -> list[PendingRequest]:
        batch: list[PendingRequest] = []
        deadline = time.time() + (BATCH_TIMEOUT_MS / 1000.0)

        try:
            first = await self.queue.get()
            batch.append(first)
        except asyncio.CancelledError:
            raise

        while len(batch) < BATCH_SIZE:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            try:
                req = await asyncio.wait_for(self.queue.get(), timeout=remaining)
                batch.append(req)
            except asyncio.TimeoutError:
                break
            except asyncio.CancelledError:
                raise

        return batch

    async def _run_batch(self, batch: list[PendingRequest]):
        now = time.time()
        valid_requests: list[PendingRequest] = []
        timeout_s = REQUEST_TIMEOUT_MS / 1000.0

        for req in batch:
            if now - req.enqueue_time > timeout_s:
                if not req.future.done():
                    req.future.set_exception(
                        HTTPException(status_code=504, detail="Request timed out waiting in queue")
                    )
                async with self._lock:
                    self.current_depth -= 1
            else:
                valid_requests.append(req)

        if not valid_requests:
            return

        print(f"Processing batch of {len(valid_requests)} requests")

        try:
            prompts = [r.prompt for r in valid_requests]
            max_tokens = max(r.max_new_tokens for r in valid_requests)

            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                max_length=MAX_INPUT_LENGTH,
                truncation=True,
                padding=True,
            ).to(DEVICE)

            input_token_counts = [
                (inputs["attention_mask"][i] == 1).sum().item()
                for i in range(len(prompts))
            ]

            t0 = time.time()
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                )
            elapsed_ms = round((time.time() - t0) * 1000, 2)

            for i, req in enumerate(valid_requests):
                output_text = tokenizer.decode(output_ids[i], skip_special_tokens=True)
                output_token_count = (output_ids[i] != tokenizer.pad_token_id).sum().item()

                result = {
                    "output": output_text,
                    "input_tokens": input_token_counts[i],
                    "output_tokens": output_token_count,
                    "inference_time_ms": elapsed_ms,
                }

                if not req.future.done():
                    req.future.set_result(result)

                async with self._lock:
                    self.current_depth -= 1

            print(f"Batch inference done in {elapsed_ms}ms for {len(valid_requests)} requests")

        except Exception as e:
            print(f"Batch inference failed: {e}")
            for req in valid_requests:
                if not req.future.done():
                    req.future.set_exception(
                        HTTPException(status_code=500, detail=f"Inference failed: {e}")
                    )
                async with self._lock:
                    self.current_depth -= 1


batch_processor: BatchProcessor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, model, startup_time, batch_processor

    t0 = time.time()
    tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
    model = model.to(DEVICE)
    model.eval()
    startup_time = time.time() - t0

    if BATCHING:
        batch_processor = BatchProcessor()
        await batch_processor.start()

    print(f"Model loaded in {startup_time:.2f}s on {DEVICE} (batching={'on' if BATCHING else 'off'})")

    yield

    if batch_processor:
        await batch_processor.stop()
    del model, tokenizer
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


app = FastAPI(title="ML Server", version="0.1.0", lifespan=lifespan)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


@app.get("/health", response_model=HealthResponse)
async def health():
    return {"status": "ok", "model_loaded": model is not None}


class PredictRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_new_tokens: int = Field(default=MAX_OUTPUT_LENGTH, ge=1, le=512)


class PredictResponse(BaseModel):
    output: str
    input_tokens: int
    output_tokens: int
    inference_time_ms: float


def run_single_inference(prompt: str, max_new_tokens: int) -> dict:
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
    ).to(DEVICE)

    input_token_count = inputs["input_ids"].shape[1]

    t0 = time.time()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    elapsed_ms = round((time.time() - t0) * 1000, 2)

    output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    output_token_count = output_ids.shape[1]

    return {
        "output": output_text,
        "input_tokens": input_token_count,
        "output_tokens": output_token_count,
        "inference_time_ms": elapsed_ms,
        "queue_depth": 0,
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    if BATCHING:
        if batch_processor is None:
            raise HTTPException(status_code=503, detail="Batch processor not ready.")
        result = await batch_processor.submit(req.prompt, req.max_new_tokens)
    else:
        result = run_single_inference(req.prompt, req.max_new_tokens)

    return PredictResponse(**result)
