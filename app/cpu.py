"""Local-model runtime for the CPU presentation container."""

import io
import json
import os
import shutil
import subprocess
from copy import deepcopy

from app.runtime import Runtime
from app.schemas import LABELS, InputError, generation_schema, normalize

CPU_TEXT_MODEL = "Qwen/Qwen2.5-3B-Instruct-GGUF"
CPU_TEXT_REVISION = "7dabda4d13d513e3e842b20f0d435c732f172cbe"
CPU_TEXT_FILE = "qwen2.5-3b-instruct-q4_k_m.gguf"
CPU_SPEECH_MODEL = "Systran/faster-whisper-large-v3"
CPU_SPEECH_REVISION = "edaa852ec7e145841d8ffdb056a99866b5f0a478"
CONTEXT = 4096


class CpuRuntime(Runtime):
    def __init__(self, settings):
        super().__init__(settings)
        self.threads = min(4, os.cpu_count() or 1)
        self.response_schema = generation_schema(include_transcript=False)
        # llama.cpp expands long bounded string repetitions into nested grammar rules.
        for field in self.response_schema["$defs"]["Contract"]["properties"].values():
            for variant in field.get("anyOf", (field,)):
                variant.pop("maxLength", None)

    def _initialize(self):
        self.hardware.update(name="CPU", threads=self.threads, speech_compute="int8")
        self._boot("vision", self._load_ocr)
        self._boot("text", self._load_text)
        self._boot("speech", self._load_speech)

    def _load_ocr(self):
        executable = shutil.which("tesseract")
        if not executable:
            raise RuntimeError("Tesseract is required for CPU OCR")
        languages = subprocess.run(
            [executable, "--list-langs"], capture_output=True, check=True, text=True, timeout=10
        ).stdout.splitlines()
        if "fas" not in languages:
            raise RuntimeError("Install Tesseract's Persian language data")
        return executable

    def _load_text(self):
        from huggingface_hub import hf_hub_download
        from llama_cpp import Llama

        model_path = hf_hub_download(CPU_TEXT_MODEL, CPU_TEXT_FILE, revision=CPU_TEXT_REVISION)
        return Llama(
            model_path=model_path,
            n_ctx=CONTEXT,
            n_threads=self.threads,
            n_gpu_layers=0,
            chat_format="chatml",
            verbose=False,
        )

    def _load_speech(self):
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download

        model_path = snapshot_download(
            CPU_SPEECH_MODEL,
            revision=CPU_SPEECH_REVISION,
            allow_patterns=[
                "config.json",
                "model.bin",
                "preprocessor_config.json",
                "tokenizer.json",
                "vocabulary.*",
            ],
        )
        return WhisperModel(
            model_path, device="cpu", compute_type="int8", cpu_threads=self.threads, num_workers=1
        )

    def schema_for_source(self, text):
        source = " ".join(normalize(text).split())
        keys = [key for key, label in LABELS.items() if normalize(label) in source]
        if not keys:
            return None
        schema = deepcopy(self.response_schema)
        contract = schema["$defs"]["Contract"]
        contract["properties"] = {key: contract["properties"][key] for key in keys}
        schema["properties"]["conflicts"]["items"]["enum"] = keys
        return schema

    def generate(self, system, source, *, image=None, max_tokens, structured=False):
        if image is not None:
            executable = self._get("vision")
            with io.BytesIO() as data:
                image.save(data, format="PNG")
                try:
                    output = subprocess.run(
                        [executable, "stdin", "stdout", "-l", "fas", "--psm", "6"],
                        input=data.getvalue(),
                        capture_output=True,
                        check=True,
                        timeout=15,
                        env={**os.environ, "OMP_THREAD_LIMIT": str(self.threads)},
                    )
                except subprocess.TimeoutExpired as error:
                    raise InputError("ocr_timeout", "خواندن تصویر بیش از حد طول کشید.", 503) from error
                except (OSError, subprocess.CalledProcessError) as error:
                    raise InputError("ocr_failed", "خواندن متن تصویر ناموفق بود.", 502) from error
            return output.stdout.decode("utf-8").strip(), 0

        schema = self.response_schema
        if source.startswith('{"source_text":'):
            payload = json.loads(source)
            if payload.get("source_type") != "audio":
                schema = self.schema_for_source(payload["source_text"])
                if schema is None:
                    return '{"fields":{},"conflicts":[]}', 0
        model = self._get("text")
        source = source.replace("<|", "‹|")
        max_tokens = min(max_tokens, 640)
        if len(model.tokenize((system + source).encode(), add_bos=False)) + max_tokens + 64 > CONTEXT:
            raise InputError("text_too_long", "متن برای مدل CPU بیش از حد طولانی است.")
        response = model.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": source}],
            temperature=0,
            max_tokens=max_tokens,
            response_format={"type": "json_object", "schema": schema},
        )
        return response["choices"][0]["message"]["content"] or "", response["usage"]["completion_tokens"]
