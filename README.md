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
- **Fields.** A deterministic Qwen generation call reads the normalized source as untrusted data. Strict JSON decoding and Pydantic validation allow one retry. Conflicts stay blank and produce a warning. Money keeps its stated currency and exact decimal value. Identifiers remain strings and dates retain their original calendar. Missing information stays null.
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

**Colab.** Open [colab_demo.ipynb](colab_demo.ipynb), select a GPU runtime and run all cells. Set `REPO_URL` for a GitHub clone or upload a ZIP of the source. It installs pinned dependencies, generates the synthetic corpus, downloads pinned weights, runs real GPU smoke tests, benchmarks five configurations, and starts the mounted app. The notebook ranks configurations by field F1, extraction success and P95, and uses the paired image metrics to choose a vision path. Its optional Gradio share URL expires with the runtime.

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

Install `espeak-ng` to generate the audio fixtures. The corpus contains a native Persian form, ambiguous/missing fields, a mixed PDF, a scan, clean and degraded images, two synthesized Persian speech recordings and invalid uploads. You can inspect the fixtures and ground truth in `benchmarks/dataset.py`.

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
| Local CPU | 24 tests passed using mocked inference. Generated and decoded the synthetic fixtures. This host has no visible NVIDIA GPU. |
| Colab GPU | Unmeasured. Use the notebook to produce the `colab-*.json` reports and select the configuration. |
| Independent deployment | Unmeasured. Run the HTTP benchmark below after Space deployment. |

## Independent deployment and verification

- [Public GitHub source](https://github.com/amirabbas-gash/contract-ai)
- [Colab T4 evaluation notebook](https://colab.research.google.com/drive/1SPPKfka4oBTh1TjK6zXYQrBs2X3-8csM)

**Status:** The source is being published to the public GitHub repository. Colab assigned a T4 for development. The public Docker Space requires paid hardware access on the connected Hugging Face account. The local Docker build could not complete the base-image pull.

1. Publish the project to a public GitHub repository under the intended account. From a Git-enabled checkout run `git init -b main`, `git add .`, `git commit -m "Implement Persian contract extraction"` and `gh repo create OWNER/REPO --public --source=. --remote=origin --push` after authenticating GitHub CLI. Review the files for secrets before publishing. The repository can also be created in GitHub and pushed using Git.
2. In [Hugging Face New Space](https://huggingface.co/new-space), create a **public Docker Space**. Assign an NVIDIA GPU in **Settings → Hardware**. The first target for validation is a T4 or equivalent, with a larger GPU if measured memory or latency calls for it. Configure the measured `CONTRACT_*` settings and `CONTRACT_SOURCE_URL`. If persistent storage is attached, set `HF_HOME=/data/huggingface`. Push the same commit using a Hugging Face write credential from a secure credential store. [Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker), [Space GPU hardware](https://huggingface.co/docs/hub/spaces-gpus)

   ```bash
   git remote add space https://huggingface.co/spaces/OWNER/SPACE
   git push space main
   ```

3. Open the public application URL displayed by the Space. Check the Persian UI, native and scanned document extraction, Persian WAV and microphone transcription, automatic field fill, manual edits on repeat extraction, and invalid-file messages using sample data. Run the HTTP benchmark from a client with access to the site. Check that load counts are stable, valid document/audio calls produce fields, invalid cases return their expected status, and peak GPU memory stays below the reported VRAM.

   ```bash
   python -m benchmarks.run --url "$SPACE_URL" --repeats 3 --output deployment.json
   ```

4. Publish the verified GitHub and Space URLs in this README and summarize the resulting Colab and deployment reports separately. If the Space is blocked by hardware access, use the same container on a funded RunPod or Modal GPU with a durable HTTPS endpoint.

The public demo is for synthetic, noncommercial evaluation. Model weights stay in the model cache. Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved. PyMuPDF is distributed under AGPL or commercial terms. Make corresponding source available for public hosting under the applicable license. [PyMuPDF licensing](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright)

## Limits

20 MiB per file, 12 PDF pages, 32 megapixels per input image, and 180 seconds of audio. The app expects one transportation contract per submission. Dense forms, handwritten scans, unusually ordered PDF text, speech recognition errors, and competing source values may require manual correction. Currency detection verifies that the stated unit occurs in the source, while the model associates the unit with individual fields. This is a reviewable extraction workflow without external identity, bank, or insurance verification.
