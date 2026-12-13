---
title: Persian Contract Extraction
emoji: 🚐
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.15.0
python_version: "3.12.12"
app_file: space_app.py
---

# Persian employee transportation contracts

Upload a native PDF, scan, image, or Persian audio clip. Review the extracted text and correct the populated fields. Use synthetic data in this public demo.

The free Space allocates a shared GPU for each request and uses PyTorch Whisper Large-v3-Turbo for speech. GPU quota and availability can affect requests. The repository also provides the dedicated-GPU Docker deployment with FastAPI, Faster-Whisper, and the Colab benchmark notebook.

[Source code and execution instructions](https://github.com/amirabbas-gash/contract-ai)

Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved. This demo is for noncommercial evaluation.
