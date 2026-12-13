FROM python:3.12.12-slim-bookworm

ENV CONTRACT_DEVICE=cpu \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    GRADIO_TEMP_DIR=/tmp/gradio \
    GRADIO_ANALYTICS_ENABLED=False

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 libglib2.0-0 espeak-ng fonts-dejavu-core tesseract-ocr-fas \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 user

WORKDIR /app
COPY requirements-cpu.txt .
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake \
    && CMAKE_BUILD_PARALLEL_LEVEL=2 CMAKE_ARGS=-DGGML_NATIVE=OFF \
        pip install --no-cache-dir --no-binary=llama-cpp-python -r requirements-cpu.txt \
    && apt-get purge -y --auto-remove build-essential cmake \
    && rm -rf /var/lib/apt/lists/*
COPY --chown=user:user app app
COPY --chown=user:user benchmarks benchmarks
USER user
RUN python -m benchmarks.dataset
EXPOSE 8080
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
