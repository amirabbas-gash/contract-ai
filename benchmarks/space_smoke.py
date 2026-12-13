"""Verify the free Gradio deployment with four synthetic cases and save measured evidence."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import httpx
from gradio_client import Client, handle_file

from app.schemas import LABELS, Result
from app.ui import merge_fields
from benchmarks.dataset import ROOT
from benchmarks.run import row_for, summarize

SAMPLES = ("native-ambiguous.pdf", "scan.pdf", "audio-project.wav", "corrupt.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Public HTTPS URL of the Gradio Space")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture-dir", type=Path, default=ROOT)
    parser.add_argument("--sample", choices=SAMPLES, action="append")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--audio-project-fixture", type=Path, help="Alternate reading of the same script"
    )
    parser.add_argument("--authenticated", action="store_true", help="Use the signed-in free GPU quota")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    if args.audio_project_fixture and not args.audio_project_fixture.is_file():
        parser.error("--audio-project-fixture must point to a readable WAV")

    cases = {item["file"]: item for item in json.loads((args.fixture_dir / "manifest.json").read_text())}
    origin = args.url.rstrip("/")
    config = httpx.get(f"{origin}/config", timeout=30, follow_redirects=True)
    config.raise_for_status()
    token = None
    if args.authenticated:
        from huggingface_hub import get_token

        token = get_token()
        if not token:
            parser.error("--authenticated requires Hugging Face CLI authentication")
    client = Client(
        origin, token=token, verbose=False, analytics_enabled=False, httpx_kwargs={"timeout": 90}
    )
    observed = {}

    def invoke(kind, filename, data, direct):
        fixture = args.audio_project_fixture if filename == "audio-project.wav" else None
        path = fixture or args.fixture_dir / filename
        inputs = [handle_file(str(path))]
        if kind == "audio":
            inputs.append(None)
        inputs.extend([""] * len(LABELS))
        started = perf_counter()
        values = client.submit(*inputs, api_name=f"/extract_{kind}").result(timeout=175)
        result = Result.model_validate(values[4])
        expected_form, _ = merge_fields(result.fields, {})
        actual_form = {
            key: value["value"] if isinstance(value, dict) else value
            for key, value in zip(LABELS, values[5 : 5 + len(LABELS)], strict=True)
        }
        observed.update(
            raw_text=result.raw_text,
            populated_fields={key: value for key, value in actual_form.items() if value},
            form_matches_result=actual_form == expected_form,
            fixture_sha256=hashlib.sha256(path.read_bytes() if fixture else data).hexdigest(),
            alternate_audio_fixture=bool(fixture),
        )
        return result, 422 if result.status == "error" else 200, (perf_counter() - started) * 1000

    rows, errors = [], []
    selected = args.sample or SAMPLES
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for _ in range(args.repeats):
        for name in selected:
            try:
                row = row_for(invoke, args.fixture_dir, cases[name])
                row.update(observed)
                rows.append(row)
                print(name, row["status"], round(row["end_to_end_ms"]), "ms", flush=True)
            except Exception as error:
                error_message = f"{type(error).__name__}: {error}".rstrip(": ")
                errors.append({"file": name, "error": error_message})
                print(name, error_message, flush=True)
            report = {
                "deployment": origin,
                "public_config_status": config.status_code,
                "provider": "Hugging Face ZeroGPU",
                "requested_repeats": args.repeats,
                "summary": summarize(rows),
                "requests": [
                    {
                        **{
                            key: value
                            for key, value in row.items()
                            if key not in {"http", "expected_http"}
                        },
                        "application_status_code": row["http"],
                        "expected_application_status_code": row["expected_http"],
                    }
                    for row in rows
                ],
                "request_errors": errors,
            }
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    if errors or any(
        not (row["extraction_success"] and row["form_matches_result"])
        if row["expected_http"] == 200
        else not row["expected_behavior"]
        for row in rows
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
