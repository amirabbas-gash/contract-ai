import os
from dataclasses import dataclass

VL_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
VL_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
TEXT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TEXT_REVISION = "989aa79"
SPEECH_MODEL = "dropbox-dash/faster-whisper-large-v3-turbo"
SPEECH_REVISION = "0c94664"

MAX_UPLOAD = 20 * 1024 * 1024
MAX_PAGES = 12
MAX_AUDIO_SECONDS = 180
MAX_IMAGE_PIXELS = 32_000_000
IMAGE_EDGE = 1568
MAX_TEXT_CHARS = 32_000
MAX_INPUT_TOKENS = 16_384


@dataclass(frozen=True)
class Settings:
    quantization: str = "auto"
    text_backend: str = "vl"
    speech_compute: str = "auto"
    beam: int = 1
    vision_pipeline: str = "ocr"
    device: str = "cuda"

    def __post_init__(self):
        if self.device not in {"cuda", "cpu"}:
            raise ValueError("CONTRACT_DEVICE must be cuda or cpu")
        if self.quantization not in {"auto", "none", "4bit"}:
            raise ValueError("CONTRACT_QUANTIZATION must be auto, none or 4bit")
        if self.text_backend not in {"vl", "separate"}:
            raise ValueError("CONTRACT_TEXT_BACKEND must be vl or separate")
        if self.speech_compute not in {"auto", "float16", "int8_float16"}:
            raise ValueError("CONTRACT_SPEECH_COMPUTE must be auto, float16 or int8_float16")
        if self.vision_pipeline not in {"ocr", "direct"}:
            raise ValueError("CONTRACT_VISION_PIPELINE must be ocr or direct")
        if not 1 <= self.beam <= 5:
            raise ValueError("CONTRACT_BEAM must be between 1 and 5")

    @classmethod
    def from_env(cls):
        return cls(
            quantization=os.getenv("CONTRACT_QUANTIZATION", "auto"),
            text_backend=os.getenv("CONTRACT_TEXT_BACKEND", "vl"),
            speech_compute=os.getenv("CONTRACT_SPEECH_COMPUTE", "auto"),
            beam=int(os.getenv("CONTRACT_BEAM", "1")),
            vision_pipeline=os.getenv("CONTRACT_VISION_PIPELINE", "ocr"),
            device=os.getenv("CONTRACT_DEVICE", "cuda"),
        )
