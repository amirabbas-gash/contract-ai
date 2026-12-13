import re
import unicodedata
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

TRANSLATION = str.maketrans(
    "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩يكـ",
    "01234567890123456789یک ",
)
BIDI_MARKS = str.maketrans(
    "", "", "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)


def normalize(value: str) -> str:
    return unicodedata.normalize("NFKC", value).translate(TRANSLATION).translate(BIDI_MARKS).strip()


Text = Annotated[str, StringConstraints(strict=True, min_length=1, max_length=1500)]
Digits = Annotated[str, StringConstraints(strict=True, pattern=r"^[0-9]{1,34}$")]
NationalID = Annotated[str, StringConstraints(strict=True, pattern=r"^[0-9]{10}$")]
IBAN = Annotated[str, StringConstraints(strict=True, pattern=r"^IR[0-9]{24}$")]
Phone = Annotated[str, StringConstraints(strict=True, pattern=r"^\+?[0-9]{7,15}$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Money(StrictModel):
    amount: Annotated[str, StringConstraints(strict=True, max_length=32)]
    currency: Literal["rial", "toman"]

    @field_validator("amount", mode="before")
    @classmethod
    def normalize_amount(cls, value):
        if not isinstance(value, str):
            raise ValueError("amount must be a string")
        value = normalize(value).replace("٬", ",").replace("٫", ".")
        if not re.fullmatch(r"(?:[0-9]{1,24}|[0-9]{1,3}(?:[, ][0-9]{3}){1,7})(?:\.[0-9]{1,4})?", value):
            raise ValueError("invalid monetary amount or thousands grouping")
        amount = Decimal(value.replace(",", "").replace(" ", ""))
        return format(amount.normalize(), "f")

    @field_validator("currency", mode="before")
    @classmethod
    def normalize_currency(cls, value):
        if isinstance(value, str):
            value = normalize(value).lower().replace(" ", "")
            return {"ریال": "rial", "تومان": "toman"}.get(value, value)
        return value


# Schema fields and localized labels share one ordering in the prompt and form.
SECTIONS = {
    "پروژه و مدت اجاره": {
        "project_name": "نام پروژه",
        "start_date": "تاریخ شروع",
        "end_date": "تاریخ پایان",
        "rental_duration": "مدت اجاره",
    },
    "موجر و حساب بانکی": {
        "lessor_name": "نام موجر",
        "lessor_national_id": "کد ملی موجر",
        "phone": "شماره تلفن موجر",
        "bank_name": "نام بانک",
        "bank_account_number": "شماره حساب",
        "iban": "شماره شبا",
    },
    "خودرو و بیمه": {
        "vehicle_name": "نام خودرو",
        "manufacturing_year": "سال ساخت",
        "license_plate": "پلاک",
        "driver_name": "نام راننده",
        "driver_national_id": "کد ملی راننده",
        "insurance_policy_number": "شماره بیمه‌نامه",
        "insurance_expiration_date": "تاریخ انقضای بیمه",
    },
    "مبالغ و تعهدات": {
        "monthly_rental_amount": "اجاره ماهانه",
        "number_of_services": "تعداد سرویس",
        "unit_price": "قیمت هر سرویس",
        "total_contract_amount": "مبلغ کل قرارداد",
        "obligations": "تعهدات",
        "special_agreements": "توافق‌های ویژه",
    },
}
LABELS = {key: label for section in SECTIONS.values() for key, label in section.items()}
MONEY_FIELDS = {"monthly_rental_amount", "unit_price", "total_contract_amount"}


class Contract(StrictModel):
    project_name: Text | None = None
    start_date: Text | None = None
    end_date: Text | None = None
    rental_duration: Text | None = None
    lessor_name: Text | None = None
    lessor_national_id: NationalID | None = None
    phone: Phone | None = None
    bank_name: Text | None = None
    bank_account_number: Digits | None = None
    iban: IBAN | None = None
    vehicle_name: Text | None = None
    manufacturing_year: Annotated[str, StringConstraints(strict=True, pattern=r"^[0-9]{4}$")] | None = (
        None
    )
    license_plate: Text | None = None
    driver_name: Text | None = None
    driver_national_id: NationalID | None = None
    insurance_policy_number: Text | None = None
    insurance_expiration_date: Text | None = None
    monthly_rental_amount: Money | None = None
    number_of_services: Annotated[int, Field(ge=0, le=1_000_000)] | None = None
    unit_price: Money | None = None
    total_contract_amount: Money | None = None
    obligations: Text | None = None
    special_agreements: Text | None = None

    @field_validator("*", mode="before")
    @classmethod
    def normalize_fields(cls, value, info):
        if not isinstance(value, str):
            return value
        value = normalize(value)
        if info.field_name in {
            "phone",
            "iban",
            "bank_account_number",
            "lessor_national_id",
            "driver_national_id",
        }:
            value = re.sub(r"[\s-]", "", value).upper()
        if info.field_name == "number_of_services" and re.fullmatch(r"[0-9]{1,7}", value):
            return int(value)
        return value


class ModelOutput(StrictModel):
    fields: Contract
    raw_text: Annotated[str, StringConstraints(strict=True, max_length=32000)] | None = None
    conflicts: list[str] = Field(default_factory=list, max_length=len(LABELS))

    @model_validator(mode="before")
    @classmethod
    def clear_conflicts(cls, value):
        if not isinstance(value, dict):
            return value
        conflicts = value.get("conflicts", [])
        if not isinstance(conflicts, list) or any(
            not isinstance(key, str) or key not in LABELS for key in conflicts
        ):
            raise ValueError("unknown or invalid conflict keys")
        fields = value.get("fields")
        if not isinstance(fields, dict):
            return value
        return {
            **value,
            "fields": {**fields, **dict.fromkeys(conflicts)},
            "conflicts": list(dict.fromkeys(conflicts)),
        }


def generation_schema(*, include_transcript: bool) -> dict:
    schema = ModelOutput.model_json_schema()
    properties = schema["properties"]
    properties["conflicts"]["items"] = {"enum": list(LABELS)}
    schema["required"].append("conflicts")
    if include_transcript:
        properties["raw_text"] = {"type": "string", "minLength": 1, "maxLength": 32000}
        schema["required"].append("raw_text")
    else:
        del properties["raw_text"]
    return schema


class Result(StrictModel):
    status: Literal["success", "partial", "error"] = "error"
    raw_text: str = ""
    fields: Contract = Field(default_factory=Contract)
    missing_fields: list[str] = Field(default_factory=lambda: list(LABELS))
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    metrics: dict[str, float] = Field(default_factory=dict)
    error_code: str | None = None
    message: str | None = None


class InputError(Exception):
    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code, self.status = code, status
