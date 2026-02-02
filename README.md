### server (docker)

```bash
docker compose up --build
```

### server (local)

```bash
uv run uvicorn server:app --host 0.0.0.0 --port 8000
```

### demo client

```bash
uv run python client.py
```

### load tests

```bash
uv run python load_test.py
```
