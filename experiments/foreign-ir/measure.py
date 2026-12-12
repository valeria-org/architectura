"""Compare direct and shared builds, or saved shared binaries. No timing gates."""

import argparse
import csv
import subprocess
import sys
from pathlib import Path


def run(mode, binary=None):
    if binary is None:
        cmd = ["cargo", "run", "--release", "--locked", "--quiet"]
        if mode == "direct":
            cmd.append("--no-default-features")
    else:
        cmd = [binary.resolve()]
    output = subprocess.check_output(cmd, cwd=Path(__file__).parent, text=True)
    rows = list(csv.DictReader(output.splitlines()))
    if len(rows) != 10 or any(row["mode"] != mode for row in rows):
        raise SystemExit(f"Unexpected {mode} report")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-binaries", nargs=2, type=Path,
                        metavar=("BASELINE", "CANDIDATE"))
    binaries = parser.parse_args().shared_binaries
    writer = None
    verdicts = {}
    counts = {}
    for trial, arm in enumerate("ABBA" + "BAAB", 1):
        if binaries:
            build, binary = ("baseline", binaries[0]) if arm == "A" else ("candidate", binaries[1])
            rows = run("shared", binary)
        else:
            rows = run("direct" if arm == "A" else "shared")
        for row in rows:
            if binaries:
                row = dict(build=build, **row)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, ["trial", *row], lineterminator="\n")
                writer.writeheader()
            fixture = row["fixture"]
            if verdicts.setdefault(fixture, row["verdict"]) != row["verdict"]:
                raise SystemExit(f"Changed verdict or witness for {fixture}")
            work = tuple(row[k] for k in ("steps", "expressions", "questions", "slices",
                                         "aig_nodes", "conflicts", "propagations", "decisions"))
            if counts.setdefault((arm, fixture), work) != work:
                raise SystemExit(f"Non-deterministic work for {arm} {fixture}")
            writer.writerow(dict(trial=trial, **row))
        sys.stdout.flush()
