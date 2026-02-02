import time
import httpx


BASE_URL = "http://localhost:8000"
TIMEOUT = 60.0


def check_health() -> bool:
    try:
        r = httpx.get(f"{BASE_URL}/health", timeout=TIMEOUT)
        data = r.json()
        return data.get("model_loaded", False)
    except httpx.ConnectError:
        return False


def predict(prompt: str, max_new_tokens: int = 128) -> dict:
    r = httpx.post(
        f"{BASE_URL}/predict",
        json={"prompt": prompt, "max_new_tokens": max_new_tokens},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()


def main():
    print("\nWaiting for server to be ready...", end="", flush=True)
    while True:
        if check_health():
            print("ready")
            break
        time.sleep(1)

    try:
        while True:
            user_input = input("> ").strip()
            if not user_input:
                continue

            try:
                res = predict(user_input)
                print()
                print(res['output'])
                print(f"({res['inference_time_ms']} ms | {res['input_tokens']}->{res['output_tokens']} tokens)\n")
            except httpx.HTTPStatusError as e:
                print(f"HTTP error: {e.response.status_code} - {e.response.text}")
    except (EOFError, KeyboardInterrupt):
        pass

if __name__ == "__main__":
    main()
