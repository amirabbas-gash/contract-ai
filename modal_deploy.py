"""Deploy the same Docker image and ASGI app to a single, scale-to-zero Modal GPU."""

import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
PORTABLE_SETTINGS = (
    "CONTRACT_QUANTIZATION",
    "CONTRACT_TEXT_BACKEND",
    "CONTRACT_SPEECH_COMPUTE",
    "CONTRACT_BEAM",
    "CONTRACT_VISION_PIPELINE",
)

image = modal.Image.from_dockerfile(ROOT / "Dockerfile", context_dir=ROOT).env(
    {
        "PYTHONPATH": "/app",
        "HF_HOME": "/model-cache",
        "CONTRACT_SOURCE_URL": "https://github.com/amirabbas-gash/contract-ai",
        **{name: os.environ[name] for name in PORTABLE_SETTINGS if name in os.environ},
    }
)
cache = modal.Volume.from_name("contract-ai-weights", create_if_missing=True)
app = modal.App("contract-ai")


@app.function(
    image=image,
    gpu=os.getenv("CONTRACT_MODAL_GPU", "T4"),
    cpu=2,
    memory=8192,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=600,
    volumes={"/model-cache": cache},
)
@modal.concurrent(max_inputs=12)
@modal.asgi_app(label="contract-ai")
def web():
    from app.main import app as fastapi_app

    return fastapi_app
