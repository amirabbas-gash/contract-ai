import os
from dataclasses import dataclass

MAX_UPLOAD = 20 * 1024 * 1024
MAX_PAGES = 12
MAX_AUDIO_SECONDS = 180
MAX_IMAGE_PIXELS = 32_000_000
IMAGE_EDGE = 1568
MAX_TEXT_CHARS = 32_000
MAX_INPUT_TOKENS = 16_384


@dataclass(frozen=True)
class Settings:
    beam: int = 1
    device: str = "cpu"
    vision_pipeline: str = "ocr"

    def __post_init__(self):
        if self.device != "cpu" or self.vision_pipeline != "ocr":
            raise ValueError("Only CPU processing with OCR is supported")
        if not 1 <= self.beam <= 5:
            raise ValueError("CONTRACT_BEAM must be between 1 and 5")

    @classmethod
    def from_env(cls):
        return cls(beam=int(os.getenv("CONTRACT_BEAM", "1")))
