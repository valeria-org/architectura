"""Repeat the entire Java process and retain one row per successful run."""
import csv
import subprocess
import sys
from pathlib import Path


def main():
    directory = Path(__file__).resolve().parent
    writer = None
    for run in range(1, 6):
        result = subprocess.run(
            ["bash", "run.sh"], cwd=directory, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        if result.returncode:
            sys.stderr.write(result.stdout)
            result.check_returncode()
        row = {"run": run}
        for line in result.stdout.splitlines():
            if line.startswith("batches="):
                row.update((k, int(v)) for k, v in (pair.split("=") for pair in line.split()))
        if row.get("three_way") != 40 or row.get("batches") != 56 or "export_ns" not in row:
            raise RuntimeError("incomplete Ghidra comparison")
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
