#!/usr/bin/env python3
"""Run the seed-zero FCSEL checks and one resumable macOS campaign."""
import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import campaign


HERE = Path(__file__).resolve().parent
WORKER = HERE / "arm64-hw"


def record_fcsel(output, worker):
    path = output / "fcsel-seed-0.json"
    identity = campaign.signature(worker)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))["identity"]
        if campaign.normalized_identity(saved) != identity:
            raise ValueError(f"{path} belongs to a different host, profile or worker; use a fresh --output directory")
        return
    results = {}
    for form in ("fcsel_eq_s", "fcsel_eq_d"):
        try:
            result = campaign.run_batch([str(worker)], form, 0, 1, 90, probe=True)
            if result["status"] == "pass":
                model = campaign.invoke([str(worker), "case", form, "0"], 90)
                model.check_returncode()
                case = json.loads(model.stdout)
                if case["status"] != "model_only":
                    raise ValueError(f"unable to record the passing input for {form}: {case}")
                result.update(input=case["input"], word=case["word"], matched_output=case["model"])
        except subprocess.TimeoutExpired:
            result = {"status": "error", "reason": "worker timeout", "tested": 0}
        results[form] = result
        print(f"{form} seed 0: {result['status']}", flush=True)
    campaign.save(path, {"identity": identity, "seed": 0, "forms": results})
    print(f"FCSEL results: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path.home() / "m5-pro-results")
    parser.add_argument("--hours", type=campaign.positive_float, default=20)
    parser.add_argument("--jobs", type=campaign.positive_int, default=os.cpu_count() or 1,
                        help="concurrent native workers (default: one per logical CPU)")
    parser.add_argument("--batch-size", type=campaign.positive_int, default=16384,
                        help="cases per worker invocation after the initial probe (default: 16384)")
    parser.add_argument("--cases-per-form", type=campaign.positive_int,
                        help="stop early at this number of cases per form")
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("this bundle requires Apple Silicon macOS")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with campaign.exclusive_run(output), campaign.amx_profile(campaign.macos_amx_generation(output)):
        print(f"Apple AMX generation M{os.environ[campaign.AMX_GENERATION]}", flush=True)
        baseline = campaign.run_batch([str(WORKER)], "add_x", 0, 1, 90, probe=True)
        if baseline["status"] != "pass":
            raise ValueError(f"add_x hardware sanity comparison failed: {baseline}")
        record_fcsel(output, WORKER)
        print(f"Starting campaign with up to {args.jobs} workers and {args.batch_size} cases per batch",
              flush=True)
        command = [sys.executable, "-EsB", str(HERE / "day.py"), "--worker", str(WORKER),
                   "--output", str(output), "--hours", str(args.hours),
                   "--jobs", str(args.jobs), "--batch-size", str(args.batch_size)]
        if args.cases_per_form:
            command.extend(["--cases-per-form", str(args.cases_per_form)])
        return subprocess.call(command)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"launcher error: {exc}")
