#!/usr/bin/env python3
"""Run independent, concurrent campaigns on each visible Linux CPU capacity class."""
import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys

import campaign

HERE = Path(__file__).resolve().parent


def cpu_classes():
    if sys.platform.startswith("linux"):
        capacities = {}
        for cpu in sorted(os.sched_getaffinity(0)):
            path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpu_capacity")
            try:
                capacity = int(path.read_text().strip())
            except (OSError, ValueError):
                break
            capacities.setdefault(capacity, cpu)
        else:
            if capacities:
                return [(f"capacity-{capacity}-cpu{cpu}", cpu)
                        for capacity, cpu in sorted(capacities.items())]
    return [("os-scheduled", None)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=HERE / "arm64-hw")
    parser.add_argument("--output", type=Path, default=Path("arm64-results"))
    args, options = parser.parse_known_args()
    if platform.machine().lower() not in ("aarch64", "arm64"):
        parser.error("launch this campaign on a physical ARM64 machine")
    if "--replay" in options:
        parser.error("replay one saved CPU report with campaign.py")
    worker = args.worker.resolve(strict=True)
    env = None
    if platform.system() == "Darwin":
        env = {**os.environ, campaign.AMX_GENERATION: campaign.macos_amx_generation(args.output)}
    children = []
    try:
        for label, cpu in cpu_classes():
            path = args.output / label
            print(f"{label} -> {path / 'report.json'}", flush=True)
            command = [sys.executable, str(HERE / "campaign.py"), "--worker", str(worker),
                       "--output", str(path), *options]
            pin = None if cpu is None else lambda c=cpu: os.sched_setaffinity(0, {c})
            children.append(subprocess.Popen(command, preexec_fn=pin, env=env))
        codes = [child.wait() for child in children]
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            child.wait()
    if any(code not in (0, 2) for code in codes):
        return 1
    return 2 if 2 in codes else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
