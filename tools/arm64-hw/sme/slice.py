"""Verify predicated SME tile-slice loads and stores in a private buffer."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import check


def forms():
    text = Path(__file__).with_name("slice.def").read_text()
    for fields in re.findall(r"^FORM\(([^)]+)\)", text, re.M):
        id_, name, word, *config = (s.strip() for s in fields.split(","))
        yield int(id_), name, int(word, 16), tuple(map(int, config))


def expected(n, config, parts):
    tile, offset, bits, vertical, store = config
    c = bits//8
    selected = (59 + offset) % (n//c)
    za = bytearray(parts[0])
    memory = bytearray(parts[1])
    for lane in range(n//c):
        pos = lane*c
        active = (parts[3][pos//8] >> (pos%8)) & 1
        row, col = (lane, selected) if vertical else (selected, lane)
        i = (row*c+tile)*n+col*c
        if store:
            if active:
                memory[pos:pos+c] = za[i:i+c]
        else:
            za[i:i+c] = memory[pos:pos+c] if active else bytes(c)
    return bytes(za+memory)


def checked(native_call, model):
    return check.checked_state(native_call, model, forms, expected, "mem")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("native", "model", "report"):
        parser.add_argument("--"+flag, required=True, type=Path)
    args = parser.parse_args()

    def native_call(extra, data):
        return subprocess.run([str(args.native.resolve()), *extra], input=data, capture_output=True,
                              check=True, timeout=30).stdout

    report = checked(native_call, args.model)
    args.report.write_text(json.dumps(report, indent=2)+"\n")
    raise SystemExit(int(any(not row.get("pass") for rows in report["forms"].values() for row in rows)))
