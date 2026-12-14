---
title: Persian Transportation Contract Extraction
sdk: docker
app_port: 7860
startup_duration_timeout: 30m
---

# Persian transportation contract extraction

Extract fields for a single contract type, employee transportation (سرویس ایاب و ذهاب). The Persian RTL Gradio form accepts PDF, images, audio files, and microphone recordings. Users can review the source text and edit the form. Extraction fills blank fields and flags differences from existing values. The demo supplies synthetic PDF and Persian WAV samples.

## Pipeline

- **PDF and images.** PyMuPDF reads embedded text per page and rasterizes pages without usable native text. The Qwen vision model transcribes scan and image content. A one-call image-to-JSON path can return both the verbatim transcript and fields for single images or scans. Multi-page PDFs use the page-by-page pipeline.
- **Speech.** PyAV checks the media container and decodes a bounded mono waveform. Faster-Whisper transcribes with `language="fa"` and voice activity detection.
- **Fields.** Recognizable transportation forms with at least three explicitly labeled rows go through direct Pydantic validation. Other text uses deterministic Qwen generation with a JSON grammar derived from the schema. Strict decoding and validation allow one retry. Conflicts stay blank and produce a warning. Money keeps its stated currency and exact decimal value. Identifiers remain strings and dates retain their original calendar. Missing information stays null.
- **Service.** One Uvicorn worker serves both FastAPI and Gradio. Startup downloads pinned weights, loads them once, and warms the inference paths in the background. One shared GPU lock handles requests from both entry points. Liveness stays available during load, and readiness returns 503 until all models are warm. An OCR or speech failure can preserve earlier text and fields. A failed structured extraction retains the source text and returns an error.

The reference images were unavailable in this workspace. The schema follows the written field list and includes rental duration, bank name and obligations under the four requested sections. Exact reference labels, layout and unreadable reference-only fields remain unverified.

## Models and GPU

| Role | Candidate used in the default configuration | Rationale and licensing |
| --- | --- | --- |
| OCR and text extraction | Qwen2.5-VL-3B-Instruct | Reuses one model for both paths. Qwen Research License restricts use to noncommercial research or evaluation. [Model and license](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE) |
| Persian transcription | Faster-Whisper Large-v3-Turbo | CTranslate2 conversion with FP16 and INT8+FP16 modes. [MIT model card](https://huggingface.co/dropbox-dash/faster-whisper-large-v3-turbo) |
| Text-only comparison | Qwen2.5-1.5B-Instruct | Smaller separate model under Apache 2.0. The proposed Qwen2.5-3B-Instruct has a research license. [1.5B card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [3B card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) |

The current default is provisional. The model cards do not establish Persian OCR or contract field accuracy. At runtime the app detects VRAM and compute capability, chooses BF16 when natively supported and FP16 otherwise, and selects 4-bit transformer weights under the free-memory threshold. The threshold is 12 GiB for the shared model and 16 GiB for the separate model. Speech auto-selection prefers INT8+FP16 below 6 GiB free after loading the transformers. These thresholds are initial settings. Benchmark them on the GPU used for deployment. CTranslate2 expects CUDA 12 cuBLAS and cuDNN 9, supplied by the pinned CUDA PyTorch wheels in Docker and Colab. [Faster-Whisper requirements](https://github.com/SYSTRAN/faster-whisper#gpu), [PyTorch wheels](https://pytorch.org/get-started/previous-versions/)

## Run and test

**Colab.** Open [colab_demo.ipynb](colab_demo.ipynb), select a GPU runtime and run all cells. The notebook clones the public GitHub repository by default. Clear `REPO_URL` to upload a source ZIP instead. It installs pinned dependencies, generates the synthetic corpus, downloads pinned weights, runs real GPU smoke tests, benchmarks five configurations, and starts the mounted app. The notebook ranks configurations by field F1, extraction success and P95, and uses the paired image metrics to choose a vision path. Its optional Gradio share URL expires with the runtime.

**Docker on a CUDA host.** Use Docker with the NVIDIA Container Toolkit and a driver compatible with CUDA 12.6.

```bash
docker build -t contract-ai .
docker run --gpus all --rm -p 7860:7860 --env-file .env.example \
  -v contract-hf-cache:/home/user/.cache/huggingface contract-ai
```

Open `http://localhost:7860/` and check `/ready`. Run a single Uvicorn worker so models and inference limits remain shared. For a local Python 3.12 environment, install `torch==2.8.0` and `torchvision==0.23.0` from the `cu126` index before running `python -m pip install -r requirements.txt`. Add the wheel directories `nvidia/cublas/lib` and `nvidia/cudnn/lib` in site-packages to `LD_LIBRARY_PATH` before launching Uvicorn. See the notebook for the exact setup.

**Tests.** Run `python -m pytest -q`. Unit tests use fake inference and real PDF/audio parsing, schema validation, FastAPI routes and the Gradio mount. The notebook contains separate GPU smoke tests.

| Environment variable | Values |
| --- | --- |
| `CONTRACT_QUANTIZATION` | `auto` (default), `none`, `4bit` |
| `CONTRACT_TEXT_BACKEND` | `vl` (default), `separate` |
| `CONTRACT_SPEECH_COMPUTE` | `auto` (default), `float16`, `int8_float16` |
| `CONTRACT_BEAM` | `1` (default) through `5` |
| `CONTRACT_VISION_PIPELINE` | `ocr` (default), `direct` |
| `CONTRACT_MEASURE_VRAM` | `1` (default, samples device memory when NVML is available), `0` |
| `HF_HOME` | Hugging Face model cache path. Use a persistent volume when available. |
| `CONTRACT_SOURCE_URL` | Public GitHub source link shown in Gradio when set. |

## API

```bash
curl -sS http://localhost:7860/health
curl -sS http://localhost:7860/ready
curl -sS -F 'file=@benchmarks/generated/native-full.pdf' http://localhost:7860/extract/document
curl -sS -F 'file=@benchmarks/generated/audio-project.wav' http://localhost:7860/extract/audio
```

Responses include `status`, `raw_text`, `fields`, `missing_fields`, `warnings`, `latency_ms`, and stage `metrics`. HTTP 200 covers usable success and partial results, with `error_code` or warnings describing omissions. Errors use the same schema with 413 for limits, 415 for unsupported formats, 422 for invalid or empty content, 429 for GPU busy, 502 for invalid model JSON and 503 for startup, unavailable inference or GPU memory exhaustion. FastAPI also exposes `/docs`.

## Benchmarks

Install `espeak-ng` and `fonts-dejavu-core` to reproduce the fixtures in Colab or Linux. The corpus contains a native Persian form, ambiguous/missing fields, a mixed PDF, a scan, clean and degraded images, two synthesized Persian speech recordings and invalid uploads. You can inspect the fixtures and ground truth in `benchmarks/dataset.py`.

```bash
python -m benchmarks.dataset
python -m benchmarks.run --config shared-fp16 --repeats 3 --output colab-shared-fp16.json
python -m benchmarks.run --config shared-beam3 --repeats 3 --output colab-shared-beam3.json
python -m benchmarks.run --config shared-int8 --repeats 3 --output colab-shared-int8.json
python -m benchmarks.run --config separate-text --repeats 3 --output colab-separate-text.json
python -m benchmarks.run --config shared-4bit --repeats 3 --output colab-shared-4bit.json
```

Run each candidate in a fresh process with the same warmed disk cache. The JSON reports startup/model load/warm-up and first-request latency separately, plus repeated end-to-end and per-stage P50/P95 with sample counts. It includes model generation throughput, speech real-time factor, exact per-field precision/recall/F1, extraction and JSON validation rates, and peak CUDA memory. NVML samples device-wide memory every 20 ms, including CTranslate2; very short peaks can be missed. PyTorch also reports its own allocator peak. The direct and OCR paths are compared on the same scan and two images. The corpus is too small to generalize accuracy or tail latency to real-world traffic.

| Environment | Measured results |
| --- | --- |
| Local CPU | 33 tests passed. The updated native PDF completed locally in 5.9 ms with both ambiguous amounts blank and no model call. This host has no visible NVIDIA GPU. |
| Colab GPU | Unmeasured. Use the notebook to produce the `colab-*.json` reports and select the configuration. |
| Docker GPU deployment | Unmeasured. Run the FastAPI benchmark after deployment on a dedicated GPU. |

## Independent deployment and verification

- [Public GitHub source](https://github.com/amirabbas-gash/contract-ai)
- [Colab T4 evaluation notebook](https://colab.research.google.com/drive/1SPPKfka4oBTh1TjK6zXYQrBs2X3-8csM)

### Free CPU container

The root `Dockerfile` runs the same FastAPI application and Persian Gradio form with Tesseract Persian OCR, INT8 Whisper Large-v3-Turbo, and Qwen2.5 1.5B Q4_K_M constrained to the contract schema by llama.cpp. It downloads roughly 2 GB of pinned weights at first startup. The container defaults to `CONTRACT_DEVICE=cpu` and listens on port `8080`. Use a persistent Hugging Face model cache to reuse downloads between launches. Scan-derived amounts require review.

```bash
docker build -t contract-ai:cpu .
docker run --name contract-ai --restart unless-stopped -p 7860:8080 \
  -v contract-ai-cpu-models:/home/user/.cache/huggingface contract-ai:cpu
```

In a free Lightning AI CPU Studio, expose port `7860` using the Port Viewer with public visibility and Auto-start. Use the Studio's `~/.lightning_studio/on_start.sh` to start the container after wake-up. Check `/ready` before testing the public link from a signed-out client. Free Studios have a four-hour restart limit. [Lightning AI public ports](https://lightning.ai/docs/platform/build/ai-studio/deploy-on-public-ports) · [On-start actions](https://lightning.ai/docs/platform/build/ai-studio/on-start-actions) · [Free Studio limits](https://platform.lightning.ai/pricing)

In a local CPU smoke run with two requests per case, median end-to-end processing was 10 ms for a native PDF, 264 ms for a scan, and 25.5 s for Persian audio. The scan matched all three reference fields. The native PDF had a vehicle-name spacing difference, and the audio fields were incomplete or inaccurate across the two runs. Both corrupt PDF requests were rejected. Exact field F1 was 0.73 across these three synthetic input types. Startup took 26.6 s with cached weights, and peak process RSS was 3.04 GiB. Free-host latency is pending. [CPU smoke data](benchmarks/cpu-smoke.json)

### Dedicated GPU container

The source is published on GitHub and the free Gradio Space is public. Colab assigned a T4 for development. Docker and dedicated GPU hosting were disabled on the connected Hugging Face account. The Docker image built successfully on Modal, but Modal rejected GPU deployment because the workspace has no payment method on file.

1. Authenticate the official Modal CLI against a workspace with GPU access using `modal setup`. Set the measured `CONTRACT_*` environment variables before deploying. The default target is a single T4 with a cached model volume and scale-to-zero after 60 idle seconds. `CONTRACT_MODAL_GPU` overrides the GPU type. [Modal GPU configuration](https://modal.com/docs/guide/gpu)

   ```bash
   python -m pip install modal==1.7.0
   modal deploy modal_deploy.py
   ```

2. Open the HTTPS URL printed by Modal. Check native and scanned documents, Persian WAV and microphone transcription, automatic field fill, manual edits on repeat extraction, and invalid-file messages using sample data.
3. Run the endpoint benchmark and verify valid documents and audio produced fields, invalid cases returned the expected status, load counts stayed stable during repeated requests, and peak GPU memory stayed below the reported VRAM.

   ```bash
   python -m benchmarks.run --url "$PUBLIC_APP_URL" --repeats 3 --output deployment.json
   ```

The same Dockerfile also supports a public Hugging Face Docker Space with dedicated GPU hardware if available. Its startup port is 7860. Configure `CONTRACT_SOURCE_URL` and the measured `CONTRACT_*` settings, then push the GitHub revision to the Space. [Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker)

### Free Hugging Face Space

[Public ZeroGPU Space](https://huggingface.co/spaces/khodeamirabbas/contract-ai)

The four-request deployment smoke run reported HTTP 200 for the public UI, populated all three forms, and rejected the corrupt PDF. Processing took 12.0 s for the native PDF, 14.5 s for the scan, and 3.0 s for speech and field extraction. End-to-end P50 was 99.6 s and P95 was 107.8 s across the four requests, including upload and queue time. Exact field F1 was 0.21, with errors in names, role assignment and ambiguous prices. This small run measures deployment behavior and exposes accuracy issues. [Measured JSON](benchmarks/zerogpu-verification.json)

The current revision validates clearly labeled form rows directly. The anonymous live scan recheck timed out after the signed-in account hit its free GPU quota. The current validator recovered three fields and flagged both monetary amounts when run locally on the transcript from the previous live scan. The latest build still needs a complete live regression run. [Scan recheck](benchmarks/zerogpu-scan-recheck.json)

The free Space runs the same Persian form and extraction logic. Gradio queues GPU requests, and the Space uses PyTorch Whisper Large-v3-Turbo for Persian speech. The Docker configuration provides the dedicated GPU runtime, Faster-Whisper, custom FastAPI routes and readiness checks. The free deployment exposes Gradio's extraction endpoints and follows [ZeroGPU quota and availability limits](https://huggingface.co/docs/hub/spaces-zerogpu).

To reproduce the Space, create a public Gradio Space on free ZeroGPU. Place the files in `zerogpu/` at the Space repository root, along with `app/*.py` and `benchmarks/dataset.py` in their corresponding directories. The Space builder supplies its managed `spaces` package.

Run the public smoke benchmark after generating the synthetic fixtures. It records timings, validation rates and field scores for the native PDF, scanned PDF, Persian audio and corrupted PDF. Use `--authenticated` with a signed-in Hugging Face CLI to use your account's free quota.

```bash
python -m benchmarks.space_smoke --url https://khodeamirabbas-contract-ai.hf.space --repeats 3 --output deployment-zerogpu.json
```

The live audio check uses a local Piper reading of the same `audio-project.wav` reference text. To reproduce it, install `piper-tts==1.4.2`, download the ONNX voice and its JSON configuration from revision `ad9dd85`, then pass the WAV as `--audio-project-fixture audio-project.wav` to the smoke script. [Mana Persian Piper voice, MIT license](https://huggingface.co/MahtaFetrat/Mana-Persian-Piper/tree/ad9dd85)

```bash
hf download MahtaFetrat/Mana-Persian-Piper fa_IR-mana-medium.onnx fa_IR-mana-medium.onnx.json --revision ad9dd85 --local-dir persian-tts
python -m piper -m persian-tts/fa_IR-mana-medium.onnx -f audio-project.wav -- 'این قرارداد سرویس ایاب و ذهاب کارکنان است. نام پروژه ناوگان بهار است. نام خودرو ون است.'
```

The public demo is for synthetic, noncommercial evaluation. Model weights stay in the model cache. Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved. PyMuPDF is distributed under AGPL or commercial terms. Make corresponding source available for public hosting under the applicable license. [PyMuPDF licensing](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright)

## Limits

20 MiB per file, 12 PDF pages, 32 megapixels per input image, and 180 seconds of audio. The app expects one transportation contract per submission. Dense forms, handwritten scans, unusually ordered PDF text, speech recognition errors, and competing source values may require manual correction. Currency detection verifies that the stated unit occurs in the source, while the model associates the unit with individual fields. This is a reviewable extraction workflow without external identity, bank, or insurance verification.
