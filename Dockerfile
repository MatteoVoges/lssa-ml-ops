FROM nvidia/cuda:13.0.0-cudnn-runtime-ubuntu24.04

WORKDIR /app

RUN apt-get update &&  \
    apt-get install -y --no-install-recommends python3 python3-pip &&  \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --break-system-packages uv
COPY pyproject.toml .
RUN uv sync

ENV LD_PRELOAD=/usr/local/cuda-13.0/targets/x86_64-linux/lib/libcublas.so.13

COPY server.py .
EXPOSE 8000
CMD ["uv", "run", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
