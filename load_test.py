import asyncio
import statistics
import time

import httpx


BASE_URL = "http://localhost:8000"
TIMEOUT = 60.0


LOAD_TEST_MODE = "fixed"  # fixed, adaptive

REQUESTS_PER_SECOND = 80  # 10, 20, 12(adaptive), 100(adaptive, batched), 80(fixed, batched)
DURATION_SECONDS = 30
LATENCY_SLO_MS = 1000


async def main():
    print("Waiting for server to be ready...", end="", flush=True)
    while True:
        try:
            r = httpx.get(f"{BASE_URL}/health", timeout=TIMEOUT)
            if r.json().get("model_loaded"):
                print("ready")
                break
        except httpx.ConnectError:
            pass
        time.sleep(1)

    async def do_request(http_client):
        t0 = time.time()
        try:
            response = await http_client.post(
                f"{BASE_URL}/predict",
                json={"prompt": "Translate to French: Hello", "max_new_tokens": 32},
                timeout=TIMEOUT,
            )
            latency_ms = (time.time() - t0) * 1000
            return response.status_code, latency_ms
        except Exception:
            latency_ms = (time.time() - t0) * 1000
            return 0, latency_ms

    results = []
    all_tasks = []

    if LOAD_TEST_MODE == "adaptive":
        print(f"Running adaptive load test for {DURATION_SECONDS}s (SLO: {LATENCY_SLO_MS}ms)")
        print(f"  Rate adjusts based on achieved throughput")
    else:
        print(f"Running load test: {REQUESTS_PER_SECOND} req/s for {DURATION_SECONDS}s (SLO: {LATENCY_SLO_MS}ms)")

    current_rate = REQUESTS_PER_SECOND
    interval = 1.0 / current_rate

    async with httpx.AsyncClient() as client:
        start_time = time.time()
        end_time = start_time + DURATION_SECONDS
        last_update = start_time
        request_count = 0
        next_request_time = start_time
        last_success_count = 0
        increment = 1

        while time.time() < end_time:
            task = asyncio.create_task(do_request(client))
            all_tasks.append(task)
            request_count += 1

            now = time.time()

            if now - last_update >= 1.0:
                done_tasks = [t for t in all_tasks if t.done()]
                done_results = [t.result() for t in done_tasks]
                success_count = sum(1 for r in done_results if r[0] == 200 and r[1] <= LATENCY_SLO_MS)
                elapsed = now - start_time

                if LOAD_TEST_MODE == "adaptive" and elapsed > 0:
                    # update rate with increasing increment on success
                    achieved_rate = success_count / elapsed
                    if achieved_rate > 0:
                        if success_count > last_success_count:
                            increment += 1
                        else:
                            increment = 1  # reset on no progress
                        last_success_count = success_count
                        current_rate = achieved_rate + increment
                        interval = 1.0 / current_rate

                print(f"  {elapsed:2.0f}s: {request_count} sent, {success_count} within SLO, rate: {current_rate:.1f} req/s")
                last_update = now

            next_request_time += interval
            sleep_time = next_request_time - time.time()
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)

        print(f"  Waiting for {len(all_tasks)} requests to complete...")
        results = await asyncio.gather(*all_tasks)
        total_duration = time.time() - start_time
        effective_rate = current_rate

    total = len(results)
    success = [r for r in results if r[0] == 200]
    failed_503 = [r for r in results if r[0] == 503]
    failed_504 = [r for r in results if r[0] == 504]
    failed_other = [r for r in results if r[0] not in (200, 503, 504)]

    within_slo = [r for r in success if r[1] <= LATENCY_SLO_MS]
    exceeded_slo = [r for r in success if r[1] > LATENCY_SLO_MS]

    attempted_rate = total / DURATION_SECONDS
    achieved_rate = len(within_slo) / total_duration

    print("\n" + "=" * 60)
    print("Load Test Results")
    mode_str = f"adaptive (discovered {effective_rate:.1f} req/s)" if LOAD_TEST_MODE == "adaptive" else f"fixed {effective_rate:.1f} req/s"
    print(f"Config: {mode_str} for {DURATION_SECONDS}s (SLO: {LATENCY_SLO_MS}ms)")
    print("=" * 60)

    print("\nStatus Breakdown:")
    print(f"  Total Sent     : {total:>6}")
    print(f"  Within SLO     : {len(within_slo):>6} ({len(within_slo) / total * 100:.1f}%)")
    print(f"  Exceeded SLO   : {len(exceeded_slo):>6} ({len(exceeded_slo) / total * 100:.1f}%)")
    print(f"  Rejected (503) : {len(failed_503):>6} ({len(failed_503) / total * 100:.1f}%)")
    print(f"  Timeout (504)  : {len(failed_504):>6} ({len(failed_504) / total * 100:.1f}%)")
    if failed_other:
        print(f"  Other Errors   : {len(failed_other):>6} ({len(failed_other) / total * 100:.1f}%)")

    if success:
        latencies = sorted([r[1] for r in success])
        n = len(latencies)
        print("\nLatency (all successful requests):")
        print(f"  Min    : {latencies[0]:>10.2f} ms")
        print(f"  Median : {statistics.median(latencies):>10.2f} ms")
        print(f"  P95    : {latencies[int(n * 0.95)]:>10.2f} ms")
        print(f"  P99    : {latencies[int(n * 0.99)]:>10.2f} ms")
        print(f"  Max    : {latencies[-1]:>10.2f} ms")

    print("\nThroughput:")
    print(f"  Attempted      : {attempted_rate:>10.2f} req/s")
    print(f"  Within SLO     : {achieved_rate:>10.2f} req/s")
    print(f"  Duration       : {total_duration:>10.2f} s")

    print("\nMax Capacity Estimate (within SLO):")
    slo_failure_rate = (len(exceeded_slo) + len(failed_503) + len(failed_504)) / total * 100
    if slo_failure_rate < 1:
        print(f"  Server handled full load. Max capacity >= {achieved_rate:.1f} req/s")
        print(f"  Try increasing REQUESTS_PER_SECOND to find the limit.")
    else:
        print(f"  Server max capacity: ~{achieved_rate:.1f} req/s")
        print(f"  (SLO violations + rejections: {slo_failure_rate:.1f}%)")
    print()


if __name__ == "__main__":
    asyncio.run(main())
