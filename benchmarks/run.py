"""Run GPU or deployed HTTP benchmarks on the same synthetic Persian corpus."""

import argparse
import json
from pathlib import Path
from time import perf_counter, sleep

import httpx
import numpy as np

from app.config import Settings
from app.schemas import LABELS, Result, normalize
from benchmarks.dataset import ROOT, generate

CONFIGS = {
    "shared-fp16": Settings(speech_compute="float16"),
    "shared-beam3": Settings(speech_compute="float16", beam=3),
    "shared-int8": Settings(speech_compute="int8_float16"),
    "separate-text": Settings(text_backend="separate", speech_compute="float16"),
    "shared-4bit": Settings(quantization="4bit", speech_compute="float16"),
    "current": None,
}
METRICS = (
    "end_to_end_ms",
    "processing_ms",
    "pdf_parse_ms",
    "image_decode_ms",
    "ocr_ms",
    "audio_decode_ms",
    "transcription_ms",
    "extraction_ms",
    "tokens_per_second",
    "audio_real_time_factor",
    "peak_device_vram_bytes",
    "peak_torch_allocated_bytes",
)


def stats(values):
    if not values:
        return {"n": 0, "p50": None, "p95": None}
    return {
        "n": len(values),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
    }


def score(fields, truth):
    counts = {}
    for key in LABELS:
        actual, expected = fields.get(key), truth.get(key)
        if isinstance(actual, str):
            actual = " ".join(normalize(actual).split())
        if isinstance(expected, str):
            expected = " ".join(normalize(expected).split())
        correct = actual is not None and actual == expected
        counts[key] = [
            int(correct),
            int(actual is not None and not correct),
            int(expected is not None and not correct),
        ]
    return counts


def prf(counts):
    tp, fp, fn = counts
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
    }


def summarize(rows):
    valid = [row for row in rows if row["expected_http"] == 200]
    json_rows = [row for row in valid if "json_attempts" in row]
    counts = {key: [sum(r["counts"][key][i] for r in valid) for i in range(3)] for key in LABELS}
    return {
        "n": len(rows),
        "n_valid": len(valid),
        "unique_inputs": len({r["file"] for r in rows}),
        "extraction_success_rate": sum(r["extraction_success"] for r in valid) / len(valid)
        if valid
        else None,
        "invalid_handling_rate": np.mean(
            [r["expected_behavior"] for r in rows if r["expected_http"] != 200]
        ).item()
        if any(r["expected_http"] != 200 for r in rows)
        else None,
        "json_validation": {
            "n": len(json_rows),
            "first_pass_rate": sum(r["json_first_pass_valid"] for r in json_rows) / len(json_rows)
            if json_rows
            else None,
            "final_rate": sum(r["json_final_valid"] for r in json_rows) / len(json_rows)
            if json_rows
            else None,
        },
        "field_scores": {key: prf(value) for key, value in counts.items()},
        "micro": prf([sum(values[i] for values in counts.values()) for i in range(3)]),
        "measurements": {key: stats([r[key] for r in rows if key in r]) for key in METRICS},
        "max_peak_device_vram_bytes": max(
            (row["peak_device_vram_bytes"] for row in rows if "peak_device_vram_bytes" in row),
            default=None,
        ),
    }


def row_for(invoke, data_root, case, *, direct=False, cold=False):
    file = data_root / case["file"]
    result, status, elapsed = invoke(case["kind"], file.name, file.read_bytes(), direct)
    fields = result.fields.model_dump()
    counts = score(fields, case["fields"])
    warned = " ".join(result.warnings)
    expected_behavior = status == case["http_status"]
    if case["http_status"] != 200:
        expected_behavior &= result.status == "error"
    errors = any(r[1] or r[2] for r in counts.values())
    row = {
        "file": case["file"],
        "group": case["group"],
        "path": "direct" if direct else "standard",
        "cold": cold,
        "status": result.status,
        "http": status,
        "expected_http": case["http_status"],
        "expected_behavior": expected_behavior,
        "extraction_success": status == 200
        and result.status != "error"
        and any(v is not None for v in fields.values()),
        "exact_fields_match": not errors,
        "expected_warning_fields_found": {key: LABELS[key] in warned for key in case["warning_fields"]},
        "error_code": result.error_code,
        "counts": counts,
        "end_to_end_ms": elapsed,
        "processing_ms": result.latency_ms,
        **result.metrics,
    }
    gpu_generation_ms = row.get("extraction_ms", 0) + row.get("ocr_ms", 0)
    if row.get("generation_tokens") and gpu_generation_ms:
        row["tokens_per_second"] = row["generation_tokens"] * 1000 / gpu_generation_ms
    if row.get("audio_seconds") and "transcription_ms" in row:
        row["audio_real_time_factor"] = row["transcription_ms"] / 1000 / row["audio_seconds"]
    return row


def run_cases(invoke, data_root, cases, repeats, compare_direct):
    cold = row_for(invoke, data_root, cases[0], cold=True)
    rows = []
    for _ in range(repeats):
        for case in cases:
            rows.append(row_for(invoke, data_root, case))
            if compare_direct and case["direct_eligible"]:
                rows.append(row_for(invoke, data_root, case, direct=True))
    standard = [row for row in rows if row["path"] == "standard"]
    direct_names = {case["file"] for case in cases if case["direct_eligible"]}
    return {
        "first_request_after_warmup": cold,
        "standard": summarize(standard),
        "by_input_type": {
            group: summarize([r for r in standard if r["group"] == group])
            for group in sorted({r["group"] for r in standard})
        },
        "paired_vision_comparison": {
            "ocr_then_extract": summarize([r for r in standard if r["file"] in direct_names]),
            "direct_with_transcript": summarize([r for r in rows if r["path"] == "direct"]),
        }
        if compare_direct
        else None,
        "raw_measurements": rows,
    }


def run_local(name, root, cases, repeats, compare_direct=True):
    from dataclasses import asdict

    from app.main import process
    from app.runtime import create_runtime

    settings = CONFIGS[name] or Settings.from_env()
    compare_direct = compare_direct and settings.device == "cuda"
    # Keep the standard arm fixed even when the server is configured for direct extraction.
    if compare_direct and settings.vision_pipeline == "direct":
        from dataclasses import replace

        settings = replace(settings, vision_pipeline="ocr")
    runtime = create_runtime(settings)
    runtime.initialize()
    info = {
        "configuration": name,
        "settings": asdict(runtime.settings),
        "hardware": runtime.hardware,
        "startup_ms": runtime.startup_ms,
        "model_load_ms": runtime.loading_ms,
        "model_warmup_ms": runtime.warmup_ms,
        "load_counts": runtime.load_counts,
        "failures": runtime.failures,
    }
    if not runtime.ready:
        return {**info, "measured": False}

    def invoke(kind, filename, data, direct):
        runtime.sync()
        start = perf_counter()
        result, status = process(runtime, kind, filename, data, direct=direct)
        runtime.sync()
        return result, status, (perf_counter() - start) * 1000

    report = run_cases(invoke, root, cases, repeats, compare_direct)
    report["cold_start_plus_first_request_ms"] = (
        runtime.startup_ms + report["first_request_after_warmup"]["end_to_end_ms"]
    )
    return {"measured": True, **info, **report}


def run_remote(url, root, cases, repeats):
    with httpx.Client(base_url=url.rstrip("/"), timeout=180, follow_redirects=True) as client:
        start = perf_counter()
        deadline = start + 600
        while True:
            try:
                ready = client.get("/ready", timeout=10)
                if ready.status_code == 200:
                    break
                if (
                    ready.headers.get("content-type", "").startswith("application/json")
                    and ready.json().get("status") == "unavailable"
                ):
                    raise RuntimeError(f"Deployment startup failed: {ready.json()}")
            except httpx.TransportError:
                pass
            if perf_counter() >= deadline:
                raise RuntimeError("Deployment was not ready within ten minutes")
            sleep(5)
        wait_ms = (perf_counter() - start) * 1000
        client.get("/").raise_for_status()
        before = ready.json()

        def invoke(kind, filename, data, direct):
            started = perf_counter()
            response = client.post(f"/extract/{kind}", files={"file": (filename, data)})
            elapsed = (perf_counter() - started) * 1000
            return Result.model_validate(response.json()), response.status_code, elapsed

        report = run_cases(invoke, root, cases, repeats, False)
        after = client.get("/ready")
        after.raise_for_status()
        return {
            "measured": True,
            "deployment": url,
            "readiness_wait_ms": wait_ms,
            "readiness_before": before,
            "readiness_after": after.json(),
            "load_counts_unchanged": before["load_counts"] == after.json()["load_counts"],
            **report,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=CONFIGS, default="current")
    parser.add_argument("--url", help="Run against the independent deployment URL")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-direct", action="store_true")
    parser.add_argument("--dataset", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    manifest = args.dataset / "manifest.json"
    cases = json.loads(manifest.read_text()) if manifest.exists() else generate(args.dataset)
    if args.url:
        report = run_remote(args.url, args.dataset, cases, args.repeats)
    else:
        report = run_local(args.config, args.dataset, cases, args.repeats, not args.skip_direct)
    report["repeats"] = args.repeats
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.output}. Measurements available: {report['measured']}")
    if not report["measured"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
