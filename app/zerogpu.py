"""Gradio SDK entry point for an on-demand Hugging Face GPU."""

import logging
import os
from types import SimpleNamespace
from time import perf_counter

# This must run before importing Torch or the Transformers stack on ZeroGPU.
import spaces

from app.config import MAX_UPLOAD, Settings
from app.main import process
from app.runtime import Runtime
from app.ui import CSS, build_ui
from benchmarks.dataset import generate

WHISPER_MODEL = "openai/whisper-large-v3-turbo"
WHISPER_REVISION = "41f01f3"
logger = logging.getLogger(__name__)


class ZeroRuntime(Runtime):
    def _initialize(self):
        import torch

        self.torch = torch
        self.hardware.update(provider="Hugging Face ZeroGPU", allocation="per request", dtype="float16")
        for name, loader in (
            ("vision", lambda: self._load_transformer("vision", torch.float16, False)),
            ("speech", self._load_speech),
        ):
            started = perf_counter()
            try:
                self.models[name] = loader()
            except Exception:
                logger.exception("Could not initialize %s", name)
                self.failures[name] = "بارگیری مدل ناموفق بود."
            else:
                self.load_counts[name] = 1
                self.loading_ms[name] = (perf_counter() - started) * 1000

    def _load_speech(self):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            WHISPER_MODEL,
            revision=WHISPER_REVISION,
            dtype=self.torch.float16,
            attn_implementation="sdpa",
            use_safetensors=True,
        ).eval()
        processor = AutoProcessor.from_pretrained(WHISPER_MODEL, revision=WHISPER_REVISION)
        return pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            device=0,
            dtype=self.torch.float16,
            chunk_length_s=25,
        )

    def transcribe(self, audio):
        transcriber = self._get("speech")
        prompt = transcriber.tokenizer.get_prompt_ids(
            "قرارداد سرویس ایاب و ذهاب کارکنان، نام پروژه، نام خودرو، نام راننده، اجاره، تومان، ریال.",
            return_tensors="pt",
        ).to(transcriber.device)
        with self.torch.inference_mode():
            result = transcriber(
                audio, generate_kwargs={"language": "fa", "task": "transcribe", "prompt_ids": prompt}
            )
        return [SimpleNamespace(text=result["text"])]


def launch():
    os.environ.setdefault("CONTRACT_SOURCE_URL", "https://github.com/amirabbas-gash/contract-ai")
    generate()
    runtime = ZeroRuntime(Settings(quantization="none"))
    # ZeroGPU emulates CUDA placement at startup and transfers weights for each request.
    runtime.initialize()
    demo, samples = build_ui(runtime, process, gpu_callback=spaces.GPU(duration=60))
    demo.queue(max_size=8).launch(
        server_name="0.0.0.0",
        css=CSS,
        max_file_size=MAX_UPLOAD,
        allowed_paths=samples,
        show_error=True,
        footer_links=["api"],
        ssr_mode=False,
    )
