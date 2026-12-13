import logging
import os
from functools import partial
from threading import Event, Lock, Thread
from time import perf_counter

import numpy as np

from app.config import (
    MAX_INPUT_TOKENS,
    SPEECH_MODEL,
    SPEECH_REVISION,
    TEXT_MODEL,
    TEXT_REVISION,
    VL_MODEL,
    VL_REVISION,
)
from app.schemas import InputError, generation_schema

logger = logging.getLogger(__name__)
GIB = 1024**3


def create_runtime(settings):
    if settings.device == "cpu":
        from app.cpu import CpuRuntime

        return CpuRuntime(settings)
    return Runtime(settings)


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
        self.torch = None
        self.startup_ms = None
        self.memory_sampler = None
        self.format_tokenizers = {}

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
                logger.exception("GPU initialization failed")
                self.failures["gpu"] = "راه‌اندازی GPU ناموفق بود."
            self.startup_ms = (perf_counter() - started) * 1000
            self.phase = "ready" if not self.failures else "unavailable"

    def _initialize(self):
        import torch

        if not torch.cuda.is_available():
            self.failures["gpu"] = "GPU سازگار با CUDA در دسترس نیست."
            return
        self.torch = torch
        props = torch.cuda.get_device_properties(0)
        free, _ = torch.cuda.mem_get_info()
        if os.getenv("CONTRACT_MEASURE_VRAM", "1") == "1":
            try:
                import pynvml

                pynvml.nvmlInit()
                device = pynvml.nvmlDeviceGetHandleByUUID(str(props.uuid))
                self.memory_sampler = partial(pynvml.nvmlDeviceGetMemoryInfo, device)
            except Exception:
                logger.warning("NVML metrics unavailable; PyTorch peak counters remain available")
        dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        )
        separate = self.settings.text_backend == "separate"
        quantized = self.settings.quantization == "4bit" or (
            self.settings.quantization == "auto" and free < (16 if separate else 12) * GIB
        )
        self.hardware.update(
            name=props.name,
            capability=[props.major, props.minor],
            total_vram_bytes=props.total_memory,
            available_at_start_bytes=free,
            dtype=str(dtype),
            quantization="4bit" if quantized else "none",
            cuda=torch.version.cuda,
        )
        for name in ["vision", "text", "speech"] if separate else ["vision", "speech"]:
            if name == "speech":
                loader = self._load_speech
            else:
                loader = partial(self._load_transformer, name, dtype, quantized)
            self._boot(name, loader)

    def sync(self):
        if self.torch is not None:
            self.torch.cuda.synchronize()

    def _boot(self, name, loader):
        try:
            self.sync()
            start = perf_counter()
            self.models[name] = loader()
            self.load_counts[name] = self.load_counts.get(name, 0) + 1
            self.sync()
            self.loading_ms[name] = (perf_counter() - start) * 1000
            start = perf_counter()
            if name == "speech":
                list(self.transcribe(np.zeros(16000, dtype=np.float32), warmup=True))
            elif name == "vision":
                from PIL import Image

                self.generate(
                    "Read text.", "Read the image.", image=Image.new("RGB", (224, 224)), max_tokens=8
                )
                if self.settings.text_backend == "vl":
                    self.generate(
                        "Return JSON.", "Return an empty object.", max_tokens=8, structured=True
                    )
            else:
                self.generate("Return JSON.", "Return an empty object.", max_tokens=8, structured=True)
            self.sync()
            self.warmup_ms[name] = (perf_counter() - start) * 1000
        except Exception:
            logger.exception("Model initialization or warm-up failed for %s", name)
            self.models.pop(name, None)
            self.failures[name] = "بارگیری یا آماده‌سازی مدل ناموفق بود."
            if self.torch is not None:
                self.torch.cuda.empty_cache()

    def _load_transformer(self, name, dtype, quantized):
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig
        from transformers import Qwen2_5_VLForConditionalGeneration

        opts = {
            "dtype": dtype,
            "device_map": {"": 0},
            "attn_implementation": "sdpa",
            "use_safetensors": True,
        }
        if quantized:
            opts["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        if name == "text":
            tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION)
            model = AutoModelForCausalLM.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION, **opts)
            self.prepare_format_tokenizer(name, tokenizer)
            return model.eval(), tokenizer, None
        processor = AutoProcessor.from_pretrained(
            VL_MODEL,
            revision=VL_REVISION,
            min_pixels=28 * 28 * 4,
            max_pixels=28 * 28 * 2048,
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            VL_MODEL, revision=VL_REVISION, **opts
        )
        self.prepare_format_tokenizer(name, processor.tokenizer)
        return model.eval(), processor.tokenizer, processor

    def prepare_format_tokenizer(self, name, tokenizer):
        from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data

        self.format_tokenizers[name] = build_token_enforcer_tokenizer_data(tokenizer)

    def json_constraint(self, name, include_transcript):
        from lmformatenforcer import CharacterLevelParserConfig, JsonSchemaParser
        from lmformatenforcer.tokenenforcer import TokenEnforcer

        tokenizer_data = self.format_tokenizers[name]
        # LMFE caches the free-text alphabet at construction time.
        parser = JsonSchemaParser(
            generation_schema(include_transcript=include_transcript),
            config=CharacterLevelParserConfig(alphabet=tokenizer_data.tokenizer_alphabet),
        )
        return TokenEnforcer(tokenizer_data, parser)

    def _load_speech(self):
        import ctranslate2
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download

        supported = ctranslate2.get_supported_compute_types("cuda")
        compute = self.settings.speech_compute
        if compute == "auto":
            preferred = "int8_float16" if self.torch.cuda.mem_get_info()[0] < 6 * GIB else "float16"
            compute = next(
                (
                    mode
                    for mode in (preferred, "int8_float16", "float16", "float32")
                    if mode in supported
                ),
                None,
            )
        if compute not in supported:
            raise RuntimeError(f"No supported Faster-Whisper compute type for {compute}")
        path = snapshot_download(
            SPEECH_MODEL,
            revision=SPEECH_REVISION,
            allow_patterns=[
                "config.json",
                "model.bin",
                "preprocessor_config.json",
                "tokenizer.json",
                "vocabulary.*",
            ],
        )
        self.hardware["speech_compute"] = compute
        return WhisperModel(path, device="cuda", device_index=0, compute_type=compute, num_workers=1)

    def _get(self, name):
        if self.phase == "starting" and name not in self.models:
            raise InputError("models_starting", "مدل‌ها در حال آماده‌سازی هستند. دوباره تلاش کنید.", 503)
        if name not in self.models:
            raise InputError(
                "model_unavailable", "مدل لازم در دسترس نیست. وضعیت سرور را بررسی کنید.", 503
            )
        return self.models[name]

    def generate(self, system, source, *, image=None, max_tokens, structured=False):
        name = (
            "text"
            if structured and image is None and self.settings.text_backend == "separate"
            else "vision"
        )
        model, tokenizer, processor = self._get(name)
        # Prevent source content from being tokenized as chat control markers.
        source = source.replace("<|", "‹|")
        messages = [{"role": "system", "content": system}]
        if processor is None:
            messages.append({"role": "user", "content": source})
            template = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(template, return_tensors="pt", add_special_tokens=False)
        else:
            content = [{"type": "text", "text": source}]
            if image is not None:
                content.insert(0, {"type": "image"})
            messages.append({"role": "user", "content": content})
            template = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            if image is None:
                inputs = tokenizer(template, return_tensors="pt", add_special_tokens=False)
            else:
                inputs = processor(text=[template], images=[image], return_tensors="pt")
        length = inputs.input_ids.shape[1]
        if length > MAX_INPUT_TOKENS:
            raise InputError("text_too_long", "تعداد توکن‌های ورودی از حد مجاز بیشتر است.")
        inputs = inputs.to(model.device)
        generation_options = {}
        if structured:
            constraint = self.json_constraint(name, image is not None)

            def allow_completion_tokens(_batch, sequence):
                return constraint.get_allowed_tokens(sequence[length:].tolist()).allowed_tokens

            generation_options["prefix_allowed_tokens_fn"] = allow_completion_tokens
        with self.torch.inference_mode():
            output = model.generate(
                **inputs,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                max_new_tokens=max_tokens,
                use_cache=True,
                **generation_options,
            )
        tokens = output[0, length:]
        # Move the completion once. This also waits for the CUDA generation kernels.
        return tokenizer.decode(tokens.cpu().tolist(), skip_special_tokens=True).strip(), len(tokens)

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


class PeakMemory:
    """NVML measures device-wide memory including CUDA libraries outside PyTorch."""

    def __init__(self, sample):
        self.sample = sample
        self.stop_event = Event()
        self.thread = None
        self.peak = None

    def _sample(self):
        try:
            used = self.sample().used
        except Exception:
            return
        self.peak = max(used, self.peak or 0)

    def start(self):
        if self.sample:
            self._sample()
            self.thread = Thread(target=self._run, daemon=True)
            self.thread.start()

    def _run(self):
        while not self.stop_event.wait(0.02):
            self._sample()

    def finish(self):
        if self.thread is not None:
            self.stop_event.set()
            self.thread.join()
            self._sample()
        return self.peak
