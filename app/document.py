import io
from pathlib import Path
from time import perf_counter

import pymupdf
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import IMAGE_EDGE, MAX_IMAGE_PIXELS, MAX_PAGES, MAX_UPLOAD
from app.schemas import InputError

IMAGE_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}


def validate_size(data):
    if not data:
        raise InputError("empty_upload", "فایل بارگذاری‌شده خالی است.")
    if len(data) > MAX_UPLOAD:
        raise InputError("file_too_large", "حجم فایل باید حداکثر ۲۰ مگابایت باشد.", 413)


def resize(image):
    image.thumbnail((IMAGE_EDGE, IMAGE_EDGE), Image.Resampling.LANCZOS)
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def image_from_bytes(data, suffix):
    try:
        with Image.open(io.BytesIO(data), formats=list(set(IMAGE_FORMATS.values()))) as image:
            if image.format != IMAGE_FORMATS[suffix]:
                raise InputError("format_mismatch", "پسوند فایل با نوع واقعی تصویر همخوانی ندارد.", 415)
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise InputError("image_too_large", "تعداد پیکسل‌های تصویر بیش از حد مجاز است.", 413)
            return resize(ImageOps.exif_transpose(image))
    except Image.DecompressionBombError as exc:
        raise InputError("image_too_large", "تعداد پیکسل‌های تصویر بیش از حد مجاز است.", 413) from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise InputError("unreadable_image", "تصویر خوانده نشد.") from exc


def has_native_text(page, text):
    letters = sum(character.isalnum() for character in text)
    if not letters or text.count("�") > max(1, letters // 10):
        return False
    if letters >= 120:
        return True
    # Short native forms are valid. A large image with a short header often contains a scan.
    return not any(
        (pymupdf.Rect(image["bbox"]) & page.rect).get_area() > page.rect.get_area() * 0.30
        for image in page.get_image_info()
    )


def pages(filename, data, metrics):
    """Yield (page number, native text, OCR image, page issue, single page)."""
    validate_size(data)
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_FORMATS:
        started = perf_counter()
        image = image_from_bytes(data, suffix)
        metrics["image_decode_ms"] = (perf_counter() - started) * 1000
        yield 1, "", image, None, True
        return
    if suffix != ".pdf":
        raise InputError("unsupported_document", "فرمت سند باید PDF، PNG، JPEG یا WEBP باشد.", 415)
    started = perf_counter()
    if b"%PDF-" not in data[:1024]:
        raise InputError("corrupt_pdf", "ساختار فایل PDF معتبر نیست.")
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise InputError("corrupt_pdf", "فایل PDF آسیب‌دیده است.") from exc
    metrics["pdf_parse_ms"] = (perf_counter() - started) * 1000
    with document:
        if document.needs_pass:
            raise InputError("encrypted_pdf", "فایل PDF رمزدار پشتیبانی نمی‌شود.")
        if not document.page_count:
            raise InputError("empty_document", "سند هیچ صفحه‌ای ندارد.")
        if document.page_count > MAX_PAGES:
            raise InputError("too_many_pages", "سند باید حداکثر ۱۲ صفحه داشته باشد.", 413)
        for index in range(document.page_count):
            started = perf_counter()
            native, image, issue = "", None, None
            try:
                page = document.load_page(index)
                native = page.get_text(sort=False).strip()
                use_native = has_native_text(page, native)
                if not use_native and not (
                    page.get_contents() or page.get_image_info() or page.first_annot
                ):
                    continue
                if not use_native:
                    scale = min(3.0, IMAGE_EDGE / max(page.rect.width, page.rect.height))
                    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), colorspace=pymupdf.csRGB)
                    image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            except (RuntimeError, ValueError, OSError):
                issue = f"صفحه {index + 1} از PDF خوانده نشد."
            finally:
                metrics["pdf_parse_ms"] += (perf_counter() - started) * 1000
            yield index + 1, native, image, issue, document.page_count == 1
