import subprocess
from types import SimpleNamespace

import pytest
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.schemas import InputError


def test_cpu_is_opt_in(monkeypatch):
    from app.cpu import CpuRuntime

    monkeypatch.setenv("CONTRACT_DEVICE", "cpu")
    runtime = create_app(with_ui=False).state.runtime
    assert isinstance(runtime, CpuRuntime)
    assert runtime.settings.vision_pipeline == "ocr"


def test_cpu_ocr_reads_image_without_calling_the_text_model(monkeypatch):
    from app.cpu import CpuRuntime

    runtime = CpuRuntime(Settings(device="cpu"))
    runtime.models["vision"] = "/usr/bin/tesseract"

    def run(command, *, input, **options):
        assert command[0] == "/usr/bin/tesseract"
        assert "fas" in command
        assert input.startswith(b"\x89PNG")
        assert options["timeout"] > 0
        return SimpleNamespace(stdout="نام پروژه: بهار\n".encode())

    monkeypatch.setattr(subprocess, "run", run)
    result = runtime.generate("", "", image=Image.new("RGB", (16, 16)), max_tokens=8)
    assert result == ("نام پروژه: بهار", 0)


def test_cpu_ocr_timeout_is_a_processing_error(monkeypatch):
    from app.cpu import CpuRuntime

    runtime = CpuRuntime(Settings(device="cpu"))
    runtime.models["vision"] = "/usr/bin/tesseract"

    def run(*args, **kwargs):
        raise subprocess.TimeoutExpired("tesseract", 15)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(InputError) as error:
        runtime.generate("", "", image=Image.new("RGB", (16, 16)), max_tokens=8)
    assert error.value.code == "ocr_timeout"
