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


def test_cpu_grammar_leaves_large_string_bounds_to_validation():
    from app.cpu import CpuRuntime
    from app.extraction import decode

    schema = CpuRuntime(Settings(device="cpu")).response_schema
    fields = schema["$defs"]["Contract"]["properties"]
    assert fields["project_name"]["anyOf"][0] == {"minLength": 1, "type": "string"}
    assert fields["lessor_national_id"]["anyOf"][0]["pattern"] == r"^[0-9]{10}$"
    with pytest.raises(ValueError):
        decode('{"fields":{"project_name":"' + "ب" * 1501 + '"}}')


def test_cpu_grammar_only_allows_fields_with_source_labels():
    from app.cpu import CpuRuntime

    cpu = CpuRuntime(Settings(device="cpu"))
    schema = cpu.schema_for_source("نام پروژه بهار است و اجاره ماهانه هشت میلیون تومان است.")
    assert set(schema["$defs"]["Contract"]["properties"]) == {"project_name", "monthly_rental_amount"}
    assert set(schema["properties"]["conflicts"]["items"]["enum"]) == {
        "project_name",
        "monthly_rental_amount",
    }
    assert cpu.schema_for_source("متن نامرتبط") is None


def test_audio_extraction_allows_fields_without_exact_labels():
    import json

    from app.cpu import CpuRuntime
    from app.extraction import extract

    class Model:
        def tokenize(self, *args, **kwargs):
            return []

        def create_chat_completion(self, **kwargs):
            schema = kwargs["response_format"]["schema"]
            assert "driver_name" in schema["$defs"]["Contract"]["properties"]
            assert "driver_name" in schema["properties"]["conflicts"]["items"]["enum"]
            assert "conversational wording" in kwargs["messages"][0]["content"]
            return {"choices": [{"message": {"content": json.dumps(
                {"fields": {"driver_name": "علی"}, "conflicts": []}, ensure_ascii=False
            )}}], "usage": {"completion_tokens": 10}}

    runtime = CpuRuntime(Settings(device="cpu"))
    runtime.models["text"] = Model()
    result = extract(runtime, "راننده این سرویس علی است", {}, source_type="audio")
    assert result.fields.driver_name == "علی"
