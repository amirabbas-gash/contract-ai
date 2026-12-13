"""Generate deterministic, fictitious Persian transportation contracts and audio."""

import argparse
import html
import io
import json
import subprocess
from pathlib import Path

import pymupdf
from PIL import Image, ImageFilter

ROOT = Path(__file__).with_name("generated")
HEADER = "قرارداد سرویس ایاب و ذهاب کارکنان"
FULL = [
    "نام پروژه: ناوگان بهار",
    "تاریخ شروع: ۱۴۰۴/۰۱/۰۱",
    "تاریخ پایان: ۱۴۰۴/۰۶/۳۱",
    "مدت اجاره: شش ماه",
    "نام موجر: لیلا آذری",
    "کد ملی موجر: ۰۰۱۲۳۴۵۶۷۸",
    "شماره تلفن موجر: ۰۹۰۰۰۰۰۰۰۰۰",
    "نام بانک: بانک نمونه",
    "شماره حساب: ۰۰۰۴۵۶۷۸۹",
    "شماره شبا: IR000000000000000000000001",
    "نام خودرو: ون دنا",
    "سال ساخت: ۱۴۰۱",
    "پلاک: ۱۲ ب ۳۴۵ ایران ۶۷",
    "نام راننده: مریم تابان",
    "کد ملی راننده: ۰۰۲۳۴۵۶۷۸۹",
    "شماره بیمه‌نامه: ۰۰۷۸۶۵",
    "تاریخ انقضای بیمه: ۱۴۰۵/۰۱/۰۱",
    "اجاره ماهانه: ۱۲٬۰۰۰٬۰۰۰ تومان",
    "تعداد سرویس: ۲۰",
    "قیمت هر سرویس: ۶۰۰٬۰۰۰ تومان",
    "مبلغ کل قرارداد: ۷۲۰٬۰۰۰٬۰۰۰ ریال",
    "تعهدات: راننده باید هر روز ساعت هفت حاضر باشد.",
    "توافق‌های ویژه: توقف در ایستگاه دوم.",
]
FULL_FIELDS = {
    "project_name": "ناوگان بهار",
    "start_date": "1404/01/01",
    "end_date": "1404/06/31",
    "rental_duration": "شش ماه",
    "lessor_name": "لیلا آذری",
    "lessor_national_id": "0012345678",
    "phone": "09000000000",
    "bank_name": "بانک نمونه",
    "bank_account_number": "000456789",
    "iban": "IR000000000000000000000001",
    "vehicle_name": "ون دنا",
    "manufacturing_year": "1401",
    "license_plate": "12 ب 345 ایران 67",
    "driver_name": "مریم تابان",
    "driver_national_id": "0023456789",
    "insurance_policy_number": "007865",
    "insurance_expiration_date": "1405/01/01",
    "monthly_rental_amount": {"amount": "12000000", "currency": "toman"},
    "number_of_services": 20,
    "unit_price": {"amount": "600000", "currency": "toman"},
    "total_contract_amount": {"amount": "720000000", "currency": "rial"},
    "obligations": "راننده باید هر روز ساعت هفت حاضر باشد.",
    "special_agreements": "توقف در ایستگاه دوم.",
}
SHORT = [
    "نام پروژه: سرویس سرو",
    "نام راننده: علی امید",
    "نام خودرو: مینی‌بوس",
    "اجاره ماهانه: ۸٬۰۰۰٬۰۰۰",
    "مبلغ کل قرارداد: ۲۰٬۰۰۰٬۰۰۰ تومان",
    "مبلغ کل قرارداد: ۲۵٬۰۰۰٬۰۰۰ تومان",
]
SHORT_FIELDS = {"project_name": "سرویس سرو", "driver_name": "علی امید", "vehicle_name": "مینی‌بوس"}
AUDIO = [
    (
        "audio-project",
        "این قرارداد سرویس ایاب و ذهاب کارکنان است. نام پروژه ناوگان بهار است. نام خودرو ون است.",
        {"project_name": "ناوگان بهار", "vehicle_name": "ون"},
    ),
    (
        "audio-price",
        "قرارداد سرویس ایاب و ذهاب کارکنان. نام پروژه سرویس سرو است. اجاره ماهانه هشت میلیون تومان است.",
        {
            "project_name": "سرویس سرو",
            "monthly_rental_amount": {"amount": "8000000", "currency": "toman"},
        },
    ),
]


def native_pdf(lines):
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=595, height=842)
        body = "".join(f"<p>{html.escape(line)}</p>" for line in lines)
        dejavu = Path("/usr/share/fonts/truetype/dejavu")
        css = "h1 { font-size: 19pt } p { font-size: 13pt; margin: 3pt 0; line-height: 1.15; }"
        archive = None
        if (dejavu / "DejaVuSans.ttf").is_file():
            css += "@font-face { font-family: Fixture; src: url(DejaVuSans.ttf); } * { font-family: Fixture; }"
            archive = pymupdf.Archive(str(dejavu))
        spare, _ = page.insert_htmlbox(
            pymupdf.Rect(34, 30, 561, 812),
            f'<div dir="rtl"><h1>{HEADER}</h1>{body}</div>',
            css=css,
            archive=archive,
        )
        if spare < 0:
            raise RuntimeError("Synthetic form does not fit the page")
        pdf.subset_fonts()
        return pdf.tobytes(garbage=4, deflate=True)


def raster(pdf_bytes):
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        pix = pdf[0].get_pixmap(matrix=pymupdf.Matrix(2, 2), colorspace=pymupdf.csRGB)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def generate(root=ROOT, *, include_audio=True):
    root.mkdir(parents=True, exist_ok=True)
    cases = []

    def add(
        name, kind, expected, *, group, direct=False, status=200, warning_fields=(), transcript=None
    ):
        cases.append(
            {
                "file": name,
                "kind": kind,
                "fields": expected,
                "group": group,
                "direct_eligible": direct,
                "http_status": status,
                "warning_fields": list(warning_fields),
                "transcript": transcript,
            }
        )

    full_pdf = native_pdf(FULL)
    short_pdf = native_pdf(SHORT)
    (root / "native-full.pdf").write_bytes(full_pdf)
    (root / "native-ambiguous.pdf").write_bytes(short_pdf)
    add("native-full.pdf", "document", FULL_FIELDS, group="native")
    ambiguous = ("monthly_rental_amount", "total_contract_amount")
    add("native-ambiguous.pdf", "document", SHORT_FIELDS, group="native", warning_fields=ambiguous)

    image = raster(full_pdf)
    image.save(root / "image-clean.png")
    add("image-clean.png", "document", FULL_FIELDS, group="image", direct=True)

    low = raster(short_pdf).resize((640, 906), Image.Resampling.LANCZOS)
    low.filter(ImageFilter.GaussianBlur(0.65)).save(root / "image-low.jpg", quality=42)
    add("image-low.jpg", "document", SHORT_FIELDS, group="image", direct=True, warning_fields=ambiguous)

    with io.BytesIO() as buffer, pymupdf.open() as scan:
        raster(short_pdf).save(buffer, format="PNG")
        scan.new_page(width=595, height=842).insert_image(
            pymupdf.Rect(0, 0, 595, 842), stream=buffer.getvalue()
        )
        (root / "scan.pdf").write_bytes(scan.tobytes(deflate=True))
        with pymupdf.open(stream=full_pdf, filetype="pdf") as mixed:
            mixed.insert_pdf(scan)
            (root / "mixed.pdf").write_bytes(mixed.tobytes(deflate=True))
    add("scan.pdf", "document", SHORT_FIELDS, group="scan", direct=True, warning_fields=ambiguous)

    # These two pages disagree deliberately. Shared nonconflicting fields should survive.
    mixed_expected = {
        key: value
        for key, value in FULL_FIELDS.items()
        if key
        not in {
            "project_name",
            "driver_name",
            "vehicle_name",
            *ambiguous,
        }
    }
    add(
        "mixed.pdf",
        "document",
        mixed_expected,
        group="mixed",
        warning_fields=(
            "project_name",
            "driver_name",
            "vehicle_name",
            *ambiguous,
        ),
    )

    (root / "corrupt.pdf").write_bytes(b"%PDF-1.7\ntruncated")
    add("corrupt.pdf", "document", {}, group="invalid", status=422)
    (root / "unsupported.txt").write_text("synthetic invalid upload", encoding="utf-8")
    add("unsupported.txt", "document", {}, group="invalid", status=415)
    (root / "empty.wav").write_bytes(b"")
    add("empty.wav", "audio", {}, group="invalid", status=422)
    if include_audio:
        for index, (name, script, expected) in enumerate(AUDIO):
            filename = name + ".wav"
            subprocess.run(
                [
                    "espeak-ng",
                    "-v",
                    "fa",
                    "-s",
                    str(125 + 20 * index),
                    "-w",
                    str(root / filename),
                    "--",
                    script,
                ],
                check=True,
            )
            add(filename, "audio", expected, group="audio", transcript=script)
    (root / "manifest.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--skip-audio", action="store_true")
    args = parser.parse_args()
    print(
        f"Generated {len(generate(args.output, include_audio=not args.skip_audio))} cases in {args.output}"
    )
