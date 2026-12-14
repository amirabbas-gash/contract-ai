"""Shared CPU model lifecycle and transcription."""

import logging
from threading import Lock
from time import perf_counter

import numpy as np

from app.schemas import InputError

logger = logging.getLogger(__name__)


def create_runtime(settings):
    from app.cpu import CpuRuntime

    return CpuRuntime(settings)


class Runtime:
    def __init__(self, settings):
        self.settings = settings
        self.lock = Lock()
        self.init_lock = Lock()
        self.phase = "starting"
        self.failures = {}
        self.hardware = {}
        self.loading_ms = {}
        self.warmup_ms = {}
        self.load_counts = {}
        self.models = {}
        self.startup_ms = None

    @property
    def ready(self):
        return self.phase == "ready"

    def initialize(self):
        with self.init_lock, self.lock:
            if self.phase != "starting":
                return
            started = perf_counter()
            try:
                self._initialize()
            except Exception:
                logger.exception("Runtime initialization failed")
                self.failures["runtime"] = "راه‌اندازی مدل‌ها ناموفق بود."
            self.startup_ms = (perf_counter() - started) * 1000
            self.phase = "ready" if not self.failures else "unavailable"

    def _boot(self, name, loader):
        try:
            start = perf_counter()
            self.models[name] = loader()
            self.load_counts[name] = self.load_counts.get(name, 0) + 1
            self.loading_ms[name] = (perf_counter() - start) * 1000
            start = perf_counter()
            if name == "speech":
                list(self.transcribe(np.zeros(16000, dtype=np.float32), warmup=True))
            elif name == "vision":
                from PIL import Image

                self.generate("Read text.", "Read the image.", image=Image.new("RGB", (224, 224)), max_tokens=8)
            else:
                self.generate("Return JSON.", "Return an empty object.", max_tokens=8, structured=True)
            self.warmup_ms[name] = (perf_counter() - start) * 1000
        except Exception:
            logger.exception("Model initialization or warm-up failed for %s", name)
            self.models.pop(name, None)
            self.failures[name] = "بارگیری یا آماده‌سازی مدل ناموفق بود."

    def _get(self, name):
        if self.phase == "starting" and name not in self.models:
            raise InputError("models_starting", "مدل‌ها در حال آماده‌سازی هستند. دوباره تلاش کنید.", 503)
        if name not in self.models:
            raise InputError(
                "model_unavailable", "مدل لازم در دسترس نیست. وضعیت سرور را بررسی کنید.", 503
            )
        return self.models[name]

    def transcribe(self, audio, *, warmup=False):
        model = self._get("speech")
        segments, _ = model.transcribe(
            audio,
            language="fa",
            task="transcribe",
            beam_size=self.settings.beam,
            vad_filter=not warmup,
            condition_on_previous_text=False,
            temperature=0.0,
        )
        return segments
