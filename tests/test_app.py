import io
import wave
from types import SimpleNamespace

import pymupdf
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.runtime import Runtime
from app.schemas import Contract
from app.ui import merge_fields


class FakeRuntime(Runtime):
    def __init__(self):
        super().__init__(Settings())
        self.phase = "ready"
        self.calls = []
        self.failure = None

    def generate(self, system, source, *, image=None, max_tokens, structured=False):
        self.calls.append("extraction" if structured else "ocr")
        if self.failure == "all" or (self.failure == "ocr" and not structured):
            raise RuntimeError("out of memory")
        if self.failure == "json" and structured:
            return "bad JSON", 2
        if self.failure == "empty" and structured:
            return '{"fields":{}}', 4
        if structured:
            return '{"fields":{"project_name":"بهار"}}', 10
        return "نام پروژه: بهار", 8

    def transcribe(self, audio):
        yield SimpleNamespace(text="نام پروژه بهار")
        if self.failure == "audio":
            raise RuntimeError("out of memory")


def pdf(*, native=True, scan=False):
    with pymupdf.open() as document:
        page = document.new_page()
        if native:
            page.insert_text((30, 50), "Project: Bahar")
        if scan:
            image = io.BytesIO()
            Image.new("RGB", (240, 240), "white").save(image, format="PNG")
            document.new_page().insert_image(pymupdf.Rect(0, 0, 580, 800), stream=image.getvalue())
        return document.tobytes()


def wav():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(b"\x00\x00" * 16000)
    return buf.getvalue()


@pytest.fixture
def service():
    runtime = FakeRuntime()
    with TestClient(create_app(runtime=runtime)) as client:
        yield client, runtime


def upload(client, kind, filename, data):
    return client.post(f"/extract/{kind}", files={"file": (filename, data)})


def test_native_pdf_runs_no_ocr_and_mounted_ui_loads(service):
    client, runtime = service
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/ready").status_code == 200
    assert client.get("/").status_code == 200
    assert "پردازش سند" in client.get("/config").text
    response = upload(client, "document", "native.pdf", pdf())
    assert response.status_code == 200
    result = response.json()
    assert result["fields"]["project_name"] == "بهار"
    assert result["status"] == "success"
    assert "Project: Bahar" in result["raw_text"]
    assert "driver_name" in result["missing_fields"]
    assert runtime.calls == ["extraction"]


@pytest.mark.parametrize(
    ("name", "data", "http_status", "code"),
    [
        ("bad.exe", b"!", 415, "unsupported_document"),
        ("bad.pdf", b"%PDF-1.7\ntruncated", 422, "corrupt_pdf"),
        ("empty.pdf", pdf(native=False), 422, "empty_document"),
        ("empty.png", b"", 422, "empty_upload"),
        ("bad.png", b"!", 422, "unreadable_image"),
    ],
)
def test_bad_documents(service, name, data, http_status, code):
    response = upload(service[0], "document", name, data)
    assert response.status_code == http_status
    assert response.json()["error_code"] == code
    assert response.json()["status"] == "error"


def test_failed_ocr_preserves_other_pages_and_fields(service):
    client, runtime = service
    runtime.failure = "ocr"
    result = upload(client, "document", "mixed.pdf", pdf(scan=True)).json()
    assert result["status"] == "partial"
    assert result["error_code"] == "cpu_oom"
    assert result["fields"]["project_name"] == "بهار"
    assert "Bahar" in result["raw_text"]


def test_invalid_model_output_preserves_text_with_error(service):
    client, runtime = service
    runtime.failure = "json"
    response = upload(client, "document", "native.pdf", pdf())
    assert response.status_code == 502
    assert response.json()["status"] == "error"
    assert "Bahar" in response.json()["raw_text"]


def test_no_fields_is_explicit(service):
    client, runtime = service
    runtime.failure = "empty"
    result = upload(client, "document", "native.pdf", pdf()).json()
    assert result["status"] == "partial"
    assert result["error_code"] == "no_contract_fields"


def test_audio_validation_and_partial_transcript(service):
    client, runtime = service
    assert upload(client, "audio", "sound.txt", wav()).status_code == 415
    assert upload(client, "audio", "sound.wav", b"").status_code == 422
    assert upload(client, "audio", "sound.wav", wav()).json()["status"] == "success"
    runtime.failure = "audio"
    result = upload(client, "audio", "sound.wav", wav()).json()
    assert result["status"] == "partial"
    assert result["raw_text"] == "نام پروژه بهار"


def test_busy_and_readiness_with_consistent_errors(service):
    client, runtime = service
    runtime.phase = "starting"
    assert client.get("/ready").status_code == 503
    response = upload(client, "document", "native.pdf", pdf())
    assert response.status_code == 503
    assert response.json()["error_code"] == "models_starting"
    runtime.phase = "unavailable"
    response = upload(client, "document", "native.pdf", pdf())
    assert response.status_code == 503
    assert response.json()["error_code"] == "models_unavailable"
    assert runtime.calls == []
    runtime.phase = "ready"
    with runtime.lock:
        response = upload(client, "document", "native.pdf", pdf())
    assert response.status_code == 429
    assert response.json()["error_code"] == "busy"


def test_ui_enables_submission_only_when_models_ready():
    from app.main import process
    from app.ui import build_ui

    runtime = FakeRuntime()
    runtime.phase = "starting"
    demo, _ = build_ui(runtime, process)
    buttons = [component for component in demo.config["components"]
               if component["type"] == "button" and component["props"].get("value") in
               {"پردازش سند", "پردازش صوت"}]
    assert len(buttons) == 2
    assert all(button["props"]["interactive"] is False for button in buttons)
    check = next(event.fn for event in demo.fns.values() if event.fn.__name__ == "check_readiness")
    assert "منتظر" in check()[0]
    runtime.phase = "ready"
    _, document_button, audio_button, timer = check()
    assert document_button["interactive"] and audio_button["interactive"]
    assert timer["active"] is False
    runtime.phase = "unavailable"
    _, document_button, audio_button, timer = check()
    assert not document_button["interactive"] and not audio_button["interactive"]
    assert timer["active"] is False


def test_manual_values_are_preserved():
    values, conflicts = merge_fields(
        Contract(project_name="استخراج‌شده", vehicle_name="ون"),
        {"project_name": "دستی"},
    )
    assert values["project_name"] == "دستی"
    assert values["vehicle_name"] == "ون"
    assert len(conflicts) == 1


def test_scanned_pdf_uses_ocr_and_extraction(service):
    client, runtime = service
    response = upload(client, "document", "scan.pdf", pdf(native=False, scan=True))
    assert response.status_code == 200
    assert "نام پروژه" in response.json()["raw_text"]
    assert runtime.calls == ["ocr", "extraction"]


def test_rejects_oversized_streaming_multipart(service, monkeypatch):
    from app import main

    monkeypatch.setattr(main, "MAX_UPLOAD", 16)
    response = service[0].post(
        "/extract/document",
        content=iter([b"a" * 40000, b"b" * 40000]),
        headers={"Content-Type": "multipart/form-data; boundary=test"},
    )
    assert response.status_code == 413
    assert response.json()["error_code"] == "file_too_large"


def test_direct_image_returns_fields_and_raw_transcript():
    from app.main import process

    class DirectRuntime(FakeRuntime):
        def generate(self, system, source, *, image=None, max_tokens, structured=False):
            assert image is not None and structured
            assert "raw_text" in system
            return '{"fields":{"project_name":"بهار"},"raw_text":"نام پروژه: بهار"}', 12

    buffer = io.BytesIO()
    Image.new("RGB", (20, 20)).save(buffer, format="PNG")
    result, code = process(DirectRuntime(), "document", "image.png", buffer.getvalue(), direct=True)
    assert code == 200
    assert result.raw_text == "نام پروژه: بهار"
    assert result.fields.project_name == "بهار"
    assert "ocr_ms" not in result.metrics
