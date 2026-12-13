import pytest
from pydantic import ValidationError

from app.schemas import Contract, Money, normalize
from app.extraction import decode


def test_persian_and_arabic_digits_and_letters():
    assert normalize("كيان ۱۲٣٤") == "کیان 1234"


def test_money_preserves_currency_and_exact_value():
    assert Money(amount="۱٬۲۵۰٫۵۰", currency="تومان").model_dump() == {
        "amount": "1250.5",
        "currency": "toman",
    }
    assert Money(amount="250", currency="﷼").currency == "rial"
    with pytest.raises(ValidationError):
        Money(amount="1,2", currency="rial")


def test_nullable_and_strict_identifiers():
    assert all(value is None for value in Contract().model_dump().values())
    assert Contract(lessor_national_id="۰۰۱۲۳۴۵۶۷۸").lessor_national_id == "0012345678"
    with pytest.raises(ValidationError):
        Contract(lessor_national_id=12345678)


def test_refuse_duplicate_json_keys_and_extra_fields():
    with pytest.raises(ValueError):
        decode('{"fields":{"project_name":"a","project_name":"b"}}')
    with pytest.raises(ValidationError):
        decode('{"fields":{"unexpected":1}}')


def test_conflicts_force_null_and_warn():
    item = decode('{"fields":{"project_name":"الف"},"conflicts":["project_name"]}')
    assert item.fields.project_name is None
    assert item.conflicts == ["project_name"]


def test_malformed_model_is_retried_once_and_raw_never_echoed():
    from app.extraction import extract
    from app.schemas import InputError

    class InvalidRuntime:
        def generate(self, *args, **kwargs):
            return "not JSON", 2

    metrics = {}
    with pytest.raises(InputError, match="دو تلاش"):
        extract(InvalidRuntime(), "متن آزمایشی", metrics)
    assert metrics["json_attempts"] == 2
    assert metrics["json_final_valid"] == 0


def test_money_without_currency_evidence_is_left_blank():
    from app.extraction import check_currency_evidence

    output = decode('{"fields":{"unit_price":{"amount":"100","currency":"toman"}}}')
    output = check_currency_evidence(output, "قیمت هر سرویس: ۱۰۰")
    assert output.fields.unit_price is None
    assert output.conflicts == ["unit_price"]


@pytest.mark.parametrize(
    "source",
    [
        "مبلغ کل قرارداد: ۲۰٬۰۰۰٬۰۰۰\n تومان\nمبلغ کل قرارداد: ۲۵٬۰۰۰٬۰۰۰ تومان",
        "مبلغ کل قرارداد: ۲۵٬۰۰۰٬۰۰۰ ریال\nقیمت هر سرویس: ۱۰۰ تومان",
        "مبلغ کل قرارداد: ۲۵٬۰۰۰٬۰۰۰\nقیمت هر سرویس: ۱۰۰ تومان",
    ],
)
def test_labeled_money_requires_consistent_local_evidence(source):
    from app.extraction import check_currency_evidence

    output = decode('{"fields":{"total_contract_amount":{"amount":"25000000","currency":"toman"}}}')
    result = check_currency_evidence(output, source)
    assert result.fields.total_contract_amount is None
    assert result.conflicts == ["total_contract_amount"]


def test_labeled_money_accepts_units_wrapped_to_the_next_line():
    from app.extraction import check_currency_evidence

    output = decode('{"fields":{"total_contract_amount":{"amount":"25000000","currency":"toman"}}}')
    result = check_currency_evidence(output, "مبلغ کل قرارداد: ۲۵٬۰۰۰٬۰۰۰\n تومان")
    assert result.fields.total_contract_amount == Money(amount="25000000", currency="toman")


def test_readable_form_rows_survive_unreadable_or_conflicting_amounts():
    from app.extraction import extract

    text = (
        "قرارداد سرویس ایاب و ذهاب کارکنان\n"
        "نام پروژه: سرویس سرو\nنام راننده: علی امید\nنام خودرو: مینی بوس\n"
        "اجاره ماهانه: ۸٬۰۰۰٬۰۰۰\n"
        "مبلغ کل قرارداد: ۲۰٬۰۰۰٬۰۰۰\n تومان\n"
        "مبلغ کل قرارداد: ۲۵٬۰۰۰٬۰۰۰ تومان"
    )
    metrics = {}
    result = extract(None, text, metrics)
    assert result.fields.project_name == "سرویس سرو"
    assert result.fields.driver_name == "علی امید"
    assert result.fields.vehicle_name == "مینی بوس"
    assert result.fields.lessor_name is None
    assert result.fields.total_contract_amount is None
    assert set(result.conflicts) == {"monthly_rental_amount", "total_contract_amount"}
    assert metrics["labeled_form"] == 1


def test_cpu_ocr_can_recognize_transport_form_with_unreadable_title():
    from app.extraction import extract_labeled_form

    text = "نام پروژه: سرویس سرو\nنام راننده: علی امید\nنام خودرو: مینی‌بوس"
    form = extract_labeled_form(text, allow_missing_title=True)
    assert form.fields.driver_name == "علی امید"
    assert extract_labeled_form(text) is None
    assert (
        extract_labeled_form(
            "نام پروژه: سرویس سرو\nنام موجر: علی امید\nنام بانک: نمونه", allow_missing_title=True
        )
        is None
    )


def test_accepts_a_single_json_markdown_fence():
    assert decode('```json\n{"fields":{"project_name":"بهار"}}\n```').fields.project_name == "بهار"
    with pytest.raises(ValueError):
        decode('Explanation\n```json\n{"fields":{}}\n```')


@pytest.mark.parametrize("with_transcript", [False, True])
def test_generation_schema_allows_persian_fields_and_requires_the_envelope(with_transcript):
    import json
    from string import printable

    from lmformatenforcer.tokenenforcer import TokenEnforcerTokenizerData

    from app.config import Settings
    from app.runtime import Runtime

    output = {
        "fields": {"project_name": "بهار", "unit_price": {"amount": "1250", "currency": "rial"}},
        "conflicts": ["total_contract_amount"],
    }
    if with_transcript:
        output["raw_text"] = "نام پروژه: بهار"
    payload = json.dumps(output, ensure_ascii=False)
    alphabet = list(dict.fromkeys(printable + payload))
    eos = len(alphabet)
    runtime = Runtime(Settings())
    runtime.format_tokenizers["vision"] = TokenEnforcerTokenizerData(
        [(index, character, False) for index, character in enumerate(alphabet)],
        lambda ids: "".join(alphabet[index] for index in ids),
        eos,
        False,
        eos + 1,
    )
    constraint = runtime.json_constraint("vision", with_transcript)
    prefix = []
    for character in payload:
        token = alphabet.index(character)
        assert token in constraint.get_allowed_tokens(prefix).allowed_tokens
        prefix.append(token)
    assert eos in constraint.get_allowed_tokens(prefix).allowed_tokens
    assert decode(payload).fields.project_name == "بهار"
