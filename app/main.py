import asyncio
import logging
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, File, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException

from app import document, speech
from app.config import MAX_UPLOAD, Settings
from app.extraction import extract, ocr
from app.runtime import PeakMemory, create_runtime
from app.schemas import LABELS, MONEY_FIELDS, InputError, Result

logger = logging.getLogger(__name__)


def runtime_error(exc, device="cuda"):
    if isinstance(exc, InputError):
        return exc
    if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
        if device == "cpu":
            return InputError("cpu_oom", "حافظهٔ سرور کافی نبود. فایل کوچک‌تری ارسال کنید.", 503)
        return InputError(
            "gpu_oom", "حافظهٔ GPU کافی نبود. سند کوتاه‌تر یا تصویر کوچک‌تری ارسال کنید.", 503
        )
    logger.exception("Unexpected processing failure")
    return InputError("processing_failed", "پردازش با خطای داخلی روبرو شد.", 500)


def process(runtime, kind, filename, data, *, direct=False):
    started = perf_counter()
    result = Result()
    pieces = []
    issues = []
    acquired = False
    monitor = None
    status_code = 200
    try:
        if runtime.phase == "starting":
            raise InputError("models_starting", "مدل‌ها در حال آماده‌سازی هستند.", 503)
        if not runtime.lock.acquire(blocking=False):
            raise InputError("busy", "سامانه در حال پردازش است. دوباره تلاش کنید.", 429)
        acquired = True
        monitor = PeakMemory(runtime.memory_sampler)
        monitor.start()
        if runtime.torch is not None:
            runtime.torch.cuda.reset_peak_memory_stats()
        direct_output = None
        if kind == "document":
            for page_no, native, image, issue, single_page in document.pages(
                filename, data, result.metrics
            ):
                if issue:
                    issues.append(InputError("page_unreadable", issue))
                text = ""
                if image is not None:
                    try:
                        use_direct = direct or (
                            runtime.settings.vision_pipeline == "direct" and single_page and not native
                        )
                        if use_direct:
                            try:
                                direct_output = extract(runtime, "", result.metrics, image=image)
                            except InputError as error:
                                if direct or error.code != "invalid_model_output":
                                    raise
                                result.warnings.append(
                                    "استخراج مستقیم معتبر نبود؛ از رونویسی تصویر استفاده شد."
                                )
                        text = (
                            direct_output.raw_text
                            if use_direct and direct_output
                            else ocr(runtime, image, result.metrics)
                        )
                        if not text:
                            issues.append(
                                InputError("unreadable_page", f"متن خواندنی در صفحه {page_no} پیدا نشد.")
                            )
                    except Exception as exc:
                        error = runtime_error(exc, runtime.settings.device)
                        issues.append(InputError(error.code, f"صفحه {page_no} — {error}", error.status))
                if native and (not text or native not in text):
                    pieces.append(native)
                if text:
                    pieces.append(text)
        else:
            try:
                speech.transcribe(runtime, filename, data, result.metrics, pieces)
            except Exception as exc:
                issues.append(runtime_error(exc, runtime.settings.device))
        result.raw_text = "\n\n".join(pieces)
        result.warnings.extend(str(issue) for issue in issues)
        if not result.raw_text:
            if issues:
                raise issues[0]
            code = "empty_document" if kind == "document" else "empty_audio"
            raise InputError(code, "متن خواندنی یا گفتار قابل تشخیص پیدا نشد.")
        output = direct_output or extract(runtime, result.raw_text, result.metrics)
        result.fields = output.fields
        result.warnings.extend(f"مقدار مبهم یا متناقض — {LABELS[key]}" for key in output.conflicts)
        review_ocr = (
            runtime.settings.device == "cpu"
            and "ocr_ms" in result.metrics
            and any(getattr(result.fields, key) is not None for key in MONEY_FIELDS)
        )
        if review_ocr:
            result.warnings.append("پیش از استفاده، مبالغ خوانده‌شده را با تصویر سند مقایسه کنید.")
        result.missing_fields = [
            key for key, value in result.fields.model_dump().items() if value is None
        ]
        if issues:
            result.error_code, result.message = issues[0].code, str(issues[0])
        elif len(result.missing_fields) == len(LABELS):
            result.error_code = "no_contract_fields"
            result.message = "اطلاعات قابل استخراجی برای فرم قرارداد سرویس پیدا نشد."
        result.status = (
            "partial" if issues or output.conflicts or result.error_code or review_ocr else "success"
        )
    except Exception as exc:
        error = runtime_error(exc, runtime.settings.device)
        result.raw_text = "\n\n".join(pieces)
        result.error_code, result.message = error.code, str(error)
        status_code = error.status
    finally:
        if acquired:
            try:
                if monitor is not None:
                    peak = monitor.finish()
                    if peak is not None:
                        result.metrics["peak_device_vram_bytes"] = peak
                if runtime.torch is not None:
                    result.metrics["peak_torch_allocated_bytes"] = (
                        runtime.torch.cuda.max_memory_allocated()
                    )
            finally:
                runtime.lock.release()
        result.latency_ms = (perf_counter() - started) * 1000
    return result, status_code


class LimitExtractionBody:
    """Bound multipart bodies, including chunked requests, before the multipart parser runs."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"]
            not in {
                "/extract/document",
                "/extract/audio",
            }
        ):
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > MAX_UPLOAD + 65536:
                response = Result(
                    error_code="file_too_large", message="حجم فایل باید حداکثر ۲۰ مگابایت باشد."
                )
                return await JSONResponse(response.model_dump(), status_code=413)(scope, receive, send)
            body.extend(chunk)
            if not message.get("more_body", False):
                break

        async def replay():
            if body:
                message = {"type": "http.request", "body": bytes(body), "more_body": False}
                body.clear()
                return message
            return {"type": "http.request", "body": b"", "more_body": False}

        return await self.app(scope, replay, send)


def create_app(runtime=None, *, with_ui=True):
    runtime = runtime if runtime is not None else create_runtime(Settings.from_env())

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(run_in_threadpool(runtime.initialize))
        try:
            yield
        finally:
            await task

    app = FastAPI(title="Employee Transportation Contract Extraction", lifespan=lifespan)
    app.state.runtime = runtime
    app.add_middleware(LimitExtractionBody)

    @app.get("/health")
    def health():
        return {"status": "ok", "models": runtime.phase}

    @app.get("/ready")
    def readiness():
        return JSONResponse(
            {
                "status": runtime.phase,
                "hardware": runtime.hardware,
                "startup_ms": runtime.startup_ms,
                "model_load_ms": runtime.loading_ms,
                "model_warmup_ms": runtime.warmup_ms,
                "load_counts": runtime.load_counts,
                "messages": runtime.failures,
            },
            status_code=200 if runtime.ready else 503,
        )

    @app.exception_handler(RequestValidationError)
    @app.exception_handler(HTTPException)
    async def invalid_request(request, exc):
        result = Result(error_code="invalid_request", message="درخواست یا فایل بارگذاری‌شده معتبر نیست.")
        return JSONResponse(result.model_dump(), status_code=getattr(exc, "status_code", 422))

    async def respond(kind, file):
        try:
            data = await file.read(MAX_UPLOAD + 1)
        finally:
            await file.close()
        result, status_code = await run_in_threadpool(process, runtime, kind, file.filename or "", data)
        return JSONResponse(result.model_dump(), status_code=status_code)

    @app.post("/extract/document", response_model=Result)
    async def extract_document(file: UploadFile = File(...)):
        return await respond("document", file)

    @app.post("/extract/audio", response_model=Result)
    async def extract_audio(file: UploadFile = File(...)):
        return await respond("audio", file)

    if with_ui:
        from app.ui import mount_ui

        app = mount_ui(app, runtime, process)
    return app


app = create_app()
