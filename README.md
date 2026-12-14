# Persian Contract Information Extraction

A CPU-based application that turns Persian employee transportation contracts and voice recordings into a reviewable, structured form. It accepts PDFs, images, uploaded audio, and microphone recordings through a Persian interface and a FastAPI service.

## How it works

```mermaid
flowchart LR
    A[PDF or image] --> B[Text extraction or Persian OCR]
    C[Audio or microphone] --> D[Persian speech transcription]
    B --> E[Contract field extraction]
    D --> E
    E --> F[Validated structured fields]
    F --> G[Review and edit in the form]
```

- **Documents:** embedded PDF text is read directly; scanned pages and images use Persian Tesseract OCR.
- **Voice:** Whisper Large-v3 transcribes the recording. The extraction model maps the transcript's meaning, including conversational phrasing, to contract fields.
- **Structured output:** Qwen2.5 3B produces schema-constrained JSON; fields are validated before display. Missing or conflicting values remain available for review. Monetary values require explicit currency evidence.
- **Review:** the interface shows the source text and editable fields. Existing manual values are preserved on subsequent submissions.

Models load in the background. Submission buttons remain disabled until all models are ready; `/ready` reports startup or failure status.

## Run with Docker

Requirements: Docker with Compose, network access for the first model download, and enough disk space and RAM for the models. The first startup downloads approximately **5 GB** of model weights. CPU inference can be slow, especially on machines with limited memory or processing power.

```bash
docker compose up --build -d
```

Open [http://localhost:8080](http://localhost:8080). Follow startup with:

```bash
docker compose logs -f app
```

The model cache is stored in a Docker volume, so downloaded weights can be reused on later starts. If desired, set `HF_TOKEN` in the environment or a local `.env` file to improve Hugging Face download limits. See [.env.example](.env.example). Stop the application with `docker compose down`.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Service liveness |
| `GET /ready` | Model readiness, startup timings and failures |
| `POST /extract/document` | Upload a PDF or image |
| `POST /extract/audio` | Upload an audio file |
| `GET /docs` | Interactive API documentation |

Example:

```bash
curl -F 'file=@recording.wav' http://localhost:8080/extract/audio
```

The response contains the transcript or source text, structured `fields`, missing fields, warnings and timing information. API requests receive a 503 response while models are starting or unavailable. Files are limited to 20 MiB, PDFs to 12 pages, images to 32 megapixels and audio to 180 seconds.

## Performance and future work

The CPU implementation prioritizes accessible deployment. Model downloads and loading affect first-start time; inference can also take longer on CPU, particularly for audio. A persistent cache avoids downloading weights again, but models still need to load when the application restarts.

A previous local CPU smoke test measured **26.6 seconds** to start with cached weights and **25.5 seconds** median for audio processing, using two requests per case. That test used earlier, smaller models and synthetic audio; it is **not a benchmark of the current models**. Actual times depend on the machine, audio length and recording quality. The historical data is in [benchmarks/cpu-smoke.json](benchmarks/cpu-smoke.json).

GPU acceleration is a future enhancement and is not included in this CPU-only repository. It could reduce model inference time, but the improvement depends on hardware, model configuration, loading and queueing. There is no reliable GPU timing estimate for this version until it is benchmarked on the target hardware. For stakeholder planning, measure cold start, cached start, median and 95th-percentile latency, and field accuracy on representative Persian recordings before setting a performance commitment.

The application assists review; it does not verify identities, bank details or contract terms. Speech recognition and extraction can make mistakes, especially with names, numbers and currency. Review results against the original input.

## Development and evaluation

The CPU image installs [requirements-cpu.txt](requirements-cpu.txt). With the same dependencies and Tesseract Persian language data installed, run:

```bash
python -m pytest -q
python -m benchmarks.dataset
python -m benchmarks.run --url http://localhost:8080 --output benchmarks/result.json
```

The generated benchmark corpus is synthetic and small; use representative recordings and manually checked field values to evaluate real-world accuracy. The pinned Qwen 3B weights use the [Qwen research license](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/blob/main/LICENSE); review its terms for the intended use.
