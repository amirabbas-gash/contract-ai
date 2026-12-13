"""Verify the free Gradio deployment with four synthetic cases and save measured evidence."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import httpx
from gradio_client import Client, handle_file

from app.schemas import LABELS, Result
from benchmarks.dataset import ROOT
from benchmarks.run import row_for, summarize

SAMPLES = ("native-ambiguous.pdf", "scan.pdf", "audio-project.wav", "corrupt.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Public HTTPS URL of the Gradio Space")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", choices=SAMPLES, action="append")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--authenticated", action="store_true", help="Use the signed-in free GPU quota")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")

    cases = {item["file"]: item for item in json.loads((ROOT / "manifest.json").read_text())}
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

    def invoke(kind, filename, data, direct):
        inputs = [handle_file(str(ROOT / filename))]
        if kind == "audio":
            inputs.append(None)
        inputs.extend([""] * len(LABELS))
        started = perf_counter()
        values = client.submit(*inputs, api_name=f"/extract_{kind}").result(timeout=175)
        result = Result.model_validate(values[4])
        return result, 422 if result.status == "error" else 200, (perf_counter() - started) * 1000

    rows, errors = [], []
    selected = args.sample or SAMPLES
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for _ in range(args.repeats):
        for name in selected:
            try:
                row = row_for(invoke, ROOT, cases[name])
                rows.append(row)
                print(name, row["status"], round(row["end_to_end_ms"]), "ms", flush=True)
            except Exception as error:
                errors.append({"file": name, "error": str(error)})
                print(name, str(error), flush=True)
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
        not row["extraction_success"] if row["expected_http"] == 200 else not row["expected_behavior"]
        for row in rows
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
