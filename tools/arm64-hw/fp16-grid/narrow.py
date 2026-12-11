"""Verify conversions to binary16 immediately below, at and above rounding midpoints."""
import argparse
from array import array
import hashlib
import json
import os
from pathlib import Path
import struct
import zipfile

from arithmetic import units
from grid import AH, AHP, FZ16, Model, Native, NZCV, Q1LOW, RM, RP, RZ, X0, save
from observations import encode_column, get_columns
from campaign import signature


WORDS = {32: 0x1e23c020, 64: 0x1e63c020}
PROFILES = {"nearest": 0, "plus": RP, "minus": RM, "zero": RZ,
            "fz16": FZ16, "ah": AH, "ahp": AHP}
PER_ROW = 0x8000 * 6
SAMPLE = sorted(set(range(0, 0x8000, 257)) |
                {h for k in range(0, 0x8001, 0x400) for h in (k - 2, k - 1, k, k + 1)
                 if 0 <= h < 0x8000})


def cases(width, lower):
    # "lower" is the lower positive half bit pattern when the exponent field 31
    # is extended to finite numbers, so the grid also covers AHP and overflow.
    # The midpoint is exact in either source format. Add or subtract one source
    # ULP before applying the sign, producing six distinct floating scalars.
    midpoint = (units(lower) + units(lower + 1)) * (2.0 ** -25)
    if width == 32:
        bits, = struct.unpack("<I", struct.pack("<f", midpoint))
        poison = Q1LOW & ~0xffffffff
    else:
        bits, = struct.unpack("<Q", struct.pack("<d", midpoint))
        poison = 0
    for sign in (0, 1):
        for offset in (-1, 0, 1):
            yield poison | (sign << (width - 1)) | (bits + offset), sign, offset


def expected(lower, sign, offset, profile):
    if profile == "nearest":
        upper = offset > 0 or offset == 0 and bool(lower & 1)
    else:
        upper = profile == ("minus" if sign else "plus")
    rounded = lower + upper
    # All three source neighbors are inexact at binary16 precision. On this
    # standard-control path, underflow is tested before rounding.
    status = 0x10 | (0x08 if lower < 0x400 else 0)
    if rounded >= 0x7c00:
        overflow_to_inf = profile == "nearest" or upper
        rounded = 0x7c00 if overflow_to_inf else 0x7bff
        status |= 4
    return X0, (sign << 15) | rounded, 0, NZCV, status


def capture(args):
    runner = Native(args.native)
    manifest = {"version": 1, "identity": signature(args.native), "cases_per_row": PER_ROW, "rows": {}}
    tmp = args.observations.with_suffix(".tmp")
    saved = set()
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for width, word in WORDS.items():
            for profile, fpcr in PROFILES.items():
                runner.setup_word(word, fpcr)
                columns = [array("Q") for _ in range(5)]
                for lower in range(0x8000):
                    for source, _, _ in cases(width, lower):
                        for column, value in zip(columns, runner.observe(source)):
                            column.append(value)
                refs = []
                for column in columns:
                    packed = encode_column(column)
                    key = hashlib.sha256(packed).hexdigest()
                    if key not in saved:
                        archive.writestr(key, packed)
                        saved.add(key)
                    refs.append(key)
                manifest["rows"][f"f{width}/{profile}"] = {"word": word, "fpcr": fpcr, "columns": refs}
        archive.writestr("manifest.json", json.dumps(manifest, separators=(",", ":")))
    os.replace(tmp, args.observations)


def replay(args):
    report = {"observations_sha256": hashlib.sha256(args.observations.read_bytes()).hexdigest(),
              "mode": args.command, "rows": {}}
    runner = None
    if args.command == "model":
        report["optimized"] = args.optimized
        report["full"] = args.full
        with args.library.open("rb") as stream:
            report["library_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        runner = Model(args.library, args.optimized)
    try:
        with zipfile.ZipFile(args.observations) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            names = {f"f{width}/{p}" for width in WORDS for p in PROFILES}
            if manifest["version"] != 1 or manifest["cases_per_row"] != PER_ROW or set(manifest["rows"]) != names:
                raise ValueError("unexpected narrowing corpus")
            for width, word in WORDS.items():
                for profile, fpcr in PROFILES.items():
                    if not runner and profile not in ("nearest", "plus", "minus", "zero"):
                        continue
                    key = f"f{width}/{profile}"
                    metadata = manifest["rows"][key]
                    if (word != metadata["word"] or fpcr != metadata["fpcr"] or len(metadata["columns"]) != 5):
                        raise ValueError(f"{key}: malformed native row")
                    columns = get_columns(archive, metadata["columns"], PER_ROW)
                    row = report["rows"][key] = {"cases": 0, "mismatches": 0}
                    if runner:
                        runner.setup_word(word, fpcr)
                    for lower in (SAMPLE if runner and not args.full else range(0x8000)):
                        for i, (source, sign, offset) in enumerate(cases(width, lower)):
                            actual = tuple(col[6 * lower + i] for col in columns)
                            target = (runner.observe(source, fetch=not args.full or lower == 0x3ff)
                                      if runner else expected(lower, sign, offset, profile))
                            if actual != target:
                                row["mismatches"] += 1
                                row.setdefault("first", {"lower": hex(lower), "source": hex(source),
                                                        "hardware": actual, "expected": target})
                            row["cases"] += 1
    finally:
        if runner:
            runner.close()
    save(args.report, report)
    return int(any(row["mismatches"] for row in report["rows"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    cap = cmd.add_parser("capture")
    cap.add_argument("--native", type=Path, required=True)
    math = cmd.add_parser("arithmetic")
    model = cmd.add_parser("model")
    model.add_argument("--library", type=Path, required=True)
    model.add_argument("--optimized", action="store_true")
    model.add_argument("--full", action="store_true", help="replay all 2,752,512 states")
    for sub in (cap, math, model):
        sub.add_argument("--observations", type=Path, required=True)
    for sub in (math, model):
        sub.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    return capture(args) if args.command == "capture" else replay(args)


if __name__ == "__main__":
    raise SystemExit(main())
