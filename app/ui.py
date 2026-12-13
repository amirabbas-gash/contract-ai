import os
from pathlib import Path

import gradio as gr

from app.config import MAX_UPLOAD
from app.schemas import LABELS, SECTIONS, Result

CSS = """
#contract-app { direction: rtl; max-width: 1080px; margin-inline: auto; }
#contract-app textarea, #contract-app input { text-align: start; unicode-bidi: plaintext; }
#contract-app h1 { font-size: 1.65rem; }
#contract-app .section-title { margin-block: 0.6rem 0.2rem; }
"""
STATUS = {"success": "استخراج انجام شد", "partial": "نیازمند بازبینی", "error": "خطا در استخراج"}
CURRENCIES = {"rial": "ریال", "toman": "تومان"}


def merge_fields(fields, current):
    values = {}
    warnings = []
    for key, extracted in fields.model_dump().items():
        existing = current.get(key) or ""
        if isinstance(extracted, dict):
            extracted = f"{extracted['amount']} {CURRENCIES[extracted['currency']]}"
        proposed = "" if extracted is None else str(extracted)
        values[key] = existing if existing.strip() else proposed
        if existing.strip() and proposed and existing != proposed:
            warnings.append(f"مقدار قبلیِ {LABELS[key]} حفظ شد. پیشنهاد استخراج: {proposed}")
    return values, warnings


def build_ui(runtime, process, *, gpu_callback=None):
    title = "استخراج اطلاعات قرارداد سرویس ایاب و ذهاب"
    sample_root = Path(__file__).resolve().parents[1] / "benchmarks" / "generated"
    samples = {
        "دریافت قرارداد نمونه (PDF)": sample_root / "native-full.pdf",
        "دریافت صوت نمونه (WAV)": sample_root / "audio-project.wav",
    }
    samples = {label: path for label, path in samples.items() if path.is_file()}
    with gr.Blocks(title=title, analytics_enabled=False, delete_cache=(300, 600)) as demo:
        with gr.Column(elem_id="contract-app"):
            gr.Markdown(f"# {title}")
            gr.Markdown("برای نسخهٔ عمومی، فقط از سندها و فایل‌های صوتی نمونه استفاده کنید.")
            source_url = os.getenv("CONTRACT_SOURCE_URL")
            if source_url and source_url.startswith("https://github.com/"):
                gr.Markdown(f"[کد منبع برنامه]({source_url})")
            if samples:
                with gr.Row():
                    for label, path in samples.items():
                        gr.DownloadButton(label=label, value=path, size="sm")
            with gr.Tabs():
                with gr.Tab("سند"):
                    doc = gr.File(
                        label="PDF یا تصویر",
                        type="filepath",
                        file_types=[".pdf", ".png", ".jpg", ".jpeg", ".webp"],
                    )
                    doc_button = gr.Button("پردازش سند", variant="primary")
                with gr.Tab("صوت"):
                    recording = gr.Audio(
                        label="ضبط با میکروفون",
                        sources=["microphone"],
                        type="filepath",
                    )
                    audio_file = gr.File(
                        label="یا بارگذاری فایل صوتی",
                        type="filepath",
                        file_types=[".wav", ".mp3", ".flac", ".m4a", ".webm", ".mp4", ".ogg", ".opus"],
                    )
                    audio_button = gr.Button("پردازش صوت", variant="primary")
            with gr.Row():
                status = gr.Textbox(label="وضعیت پردازش", interactive=False)
                latency = gr.Textbox(label="زمان پردازش (میلی‌ثانیه)", interactive=False)
            warnings = gr.Textbox(label="هشدارها", interactive=False, lines=2)
            raw = gr.Textbox(label="متن استخراج‌شده یا رونوشت صوت", interactive=False, lines=5)
            metadata = gr.JSON(label="نتیجهٔ معتبر", visible=False) if gpu_callback else None
            fields = {}
            gr.Markdown("برای جایگزینی یک مقدار، ابتدا آن را پاک کنید یا یک فرم تازه باز کنید.")
            reset = gr.Button("فرم تازه")
            for section, labels in SECTIONS.items():
                gr.Markdown(f"### {section}", elem_classes=["section-title"])
                entries = list(labels.items())
                for start in range(0, len(entries), 3):
                    with gr.Row():
                        for key, label in entries[start : start + 3]:
                            fields[key] = gr.Textbox(
                                label=label,
                                lines=2 if key in {"obligations", "special_agreements"} else 1,
                            )

        display_outputs = [status, latency, warnings, raw]
        if metadata is not None:
            display_outputs.append(metadata)
        outputs = [*display_outputs, *fields.values(), doc_button, audio_button, reset]
        interactive = [*fields.values(), doc_button, audio_button, reset]

        def mark_processing():
            return ["در حال پردازش…", *[gr.update(interactive=False) for _ in interactive]]

        def run(kind, path, values):
            if path:
                try:
                    with Path(path).open("rb") as stream:
                        result, _ = process(runtime, kind, Path(path).name, stream.read(MAX_UPLOAD + 1))
                except OSError:
                    result = Result(message="فایل بارگذاری‌شده در دسترس نیست.")
            else:
                result = Result(message="ابتدا فایل را انتخاب کنید یا صدا را ضبط کنید.")
            combined, notes = merge_fields(result.fields, dict(zip(fields, values, strict=True)))
            messages = list(
                dict.fromkeys(
                    [message for message in [result.message, *result.warnings, *notes] if message]
                )
            )
            missing = sum(not value.strip() for value in combined.values())
            if missing and result.status != "error":
                messages.append(f"{missing} فیلد در فرم خالی است.")
            return [
                STATUS[result.status],
                f"{result.latency_ms:.0f}",
                "\n".join(messages),
                result.raw_text,
                *([result.model_dump()] if metadata is not None else []),
                *[gr.update(value=value, interactive=True) for value in combined.values()],
                *[gr.update(interactive=True) for _ in range(3)],
            ]

        def run_doc(path, *values):
            return run("document", path, values)

        def run_audio(path, mic, *values):
            if path and mic:
                return [
                    STATUS["error"],
                    "0",
                    "فقط یکی از فایل صوتی یا صدای ضبط‌شده را انتخاب کنید.",
                    "",
                    *([None] if metadata is not None else []),
                    *[gr.update(interactive=True) for _ in interactive],
                ]
            return run("audio", path or mic, values)

        def clear():
            return ["", "", "", "", *([None] if metadata is not None else []), *["" for _ in fields]]

        def restore_after_error():
            return [
                "خطای اجرای پردازش",
                *[gr.update(interactive=True) for _ in interactive],
            ]

        for button, callback, sources, name in (
            (doc_button, run_doc, [doc], "extract_document"),
            (audio_button, run_audio, [audio_file, recording], "extract_audio"),
        ):
            event = button.click(
                mark_processing,
                outputs=[status, *interactive],
                queue=False,
                api_visibility="private",
            ).then(
                gpu_callback(callback) if gpu_callback else callback,
                inputs=[*sources, *fields.values()],
                outputs=outputs,
                queue=gpu_callback is not None,
                concurrency_id="contract-gpu",
                concurrency_limit=1,
                api_name=name if gpu_callback else None,
                api_visibility="public" if gpu_callback else "private",
            )
            if gpu_callback is not None:
                event.failure(
                    restore_after_error,
                    outputs=[status, *interactive],
                    queue=False,
                    api_visibility="private",
                )
        reset.click(clear, outputs=outputs[:-3], queue=False, api_visibility="private")
    return demo, [str(path) for path in samples.values()]


def mount_ui(app, runtime, process):
    demo, sample_paths = build_ui(runtime, process)
    return gr.mount_gradio_app(
        app,
        demo,
        path="/",
        css=CSS,
        max_file_size=MAX_UPLOAD,
        show_error=False,
        footer_links=[],
        enable_monitoring=False,
        ssr_mode=False,
        allowed_paths=sample_paths,
    )
