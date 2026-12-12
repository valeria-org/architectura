"""Compare direct and shared builds in counterbalanced order. No timing gates."""

import csv
import subprocess
import sys
from pathlib import Path


def run(mode):
    cmd = ["cargo", "run", "--release", "--locked", "--quiet"]
    if mode == "direct":
        cmd.append("--no-default-features")
    output = subprocess.check_output(cmd, cwd=Path(__file__).parent, text=True)
    rows = list(csv.DictReader(output.splitlines()))
    if len(rows) != 10 or any(row["mode"] != mode for row in rows):
        raise SystemExit(f"Unexpected {mode} report")
    return rows


if __name__ == "__main__":
    writer = None
    verdicts = {}
    counts = {}
    for trial, mode in enumerate("ABBA" + "BAAB", 1):
        for row in run("direct" if mode == "A" else "shared"):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, ["trial", *row], lineterminator="\n")
                writer.writeheader()
            fixture = row["fixture"]
            if verdicts.setdefault(fixture, row["verdict"]) != row["verdict"]:
                raise SystemExit(f"Changed verdict or witness for {fixture}")
            work = tuple(row[k] for k in ("steps", "expressions", "questions", "slices",
                                         "aig_nodes", "conflicts", "propagations", "decisions"))
            if counts.setdefault((mode, fixture), work) != work:
                raise SystemExit(f"Non-deterministic work for {mode} {fixture}")
            writer.writerow(dict(trial=trial, **row))
        sys.stdout.flush()
