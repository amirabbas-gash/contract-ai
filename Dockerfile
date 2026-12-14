
FROM docker.iranserver.com/library/python:3.12.12-slim-bookworm

RUN sed -i \
    -e 's|http://deb.debian.org/debian-security|https://mirror.iranserver.com/debian-security|g' \
    -e 's|http://deb.debian.org/debian|https://mirror.iranserver.com/debian|g' \
    /etc/apt/sources.list.d/debian.sources

ENV CONTRACT_DEVICE=cpu \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    HF_HUB_CACHE=/home/user/.cache/huggingface/hub \
    XDG_CACHE_HOME=/home/user/.cache \
    GRADIO_TEMP_DIR=/home/user/gradio \
    GRADIO_ANALYTICS_ENABLED=False

RUN apt-get update --error-on=any && \
    apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    espeak-ng \
    fonts-dejavu-core \
    tesseract-ocr \
    tesseract-ocr-fas \
    tesseract-ocr-eng \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 user \
    && mkdir -p /home/user/.cache/huggingface/hub \
    && mkdir -p /home/user/gradio/vibe_edit_history \
    && chown -R 1000:0 /home/user/.cache /home/user/gradio \
    && chmod -R g=u /home/user/.cache /home/user/gradio

WORKDIR /app

COPY requirements-cpu.txt .

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake \
    && CMAKE_BUILD_PARALLEL_LEVEL=2 \
        CMAKE_ARGS=-DGGML_NATIVE=OFF \
        pip install --no-cache-dir --no-binary=llama-cpp-python -r requirements-cpu.txt \
    && apt-get purge -y --auto-remove build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

COPY --chown=1000:1000 app app
COPY --chown=1000:1000 benchmarks benchmarks

# ParsPack assigns a runtime UID and runs it in group 0.
USER 65532:0
RUN tesseract --version \
    && tesseract --list-langs | grep -x fas \
    && test -w "$HF_HUB_CACHE" \
    && test -w "$GRADIO_TEMP_DIR" \
    && test -w "$GRADIO_TEMP_DIR/vibe_edit_history"

USER 1000:1000
RUN python -m benchmarks.dataset

EXPOSE 8080

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
