"""Preserve or verify every five-limb M5 result using lossless column deltas."""
import argparse
from array import array
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

from grid import BLOCK, COUNT, Native, RECORD, inputs, pairs


MASK = (1 << 64) - 1


def little_endian(words):
    if sys.byteorder == "big":
        words.byteswap()
    return words.tobytes()


def encode_column(values):
    last = 0
    differences = array("Q")
    for v in values:
        differences.append((v - last) & MASK)
        last = v
    return little_endian(differences)


def decode_column(data, count=COUNT):
    if len(data) != count * 8:
        raise ValueError("unexpected delta column length")
    values = array("Q")
    values.frombytes(data)
    if sys.byteorder == "big":
        values.byteswap()
    last = 0
    for i, d in enumerate(values):
        last = values[i] = (last + d) & MASK
    return values


def verify_row(native_rows, row):
    """Validate all five limbs in input order against the original native capture."""
    for block, digest in enumerate(row["digests"]):
        raw = bytearray()
        for i in range(block * BLOCK, (block + 1) * BLOCK):
            output = next(native_rows)
            raw.extend(RECORD.pack(*output))
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"unmatched original block {block}")
    if next(native_rows, None) is not None:
        raise ValueError("unexpected extra observations")


def generate(args, captured, stamp):
    runner = Native(args.native)
    saved = set()
    manifest = {"version": 1, "original_sha256": stamp, "rows": {}}
    tmp = args.archive.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for op, profile in pairs():
            name = f"{op}/{profile}"
            columns = [array("Q") for _ in range(5)]
            runner.setup(op, profile)
            for h in range(COUNT):
                for column, value in zip(columns, runner.case(h)):
                    column.append(value)
            verify_row(zip(*columns), captured["rows"][name])
            refs = []
            for column in columns:
                data = encode_column(column)
                digest = hashlib.sha256(data).hexdigest()
                if digest not in saved:
                    archive.writestr(digest, data)
                    saved.add(digest)
                refs.append(digest)
            manifest["rows"][name] = refs
        archive.writestr("manifest.json", json.dumps(manifest, separators=(",", ":")))
    os.replace(tmp, args.archive)


def get_columns(archive, refs, count=COUNT):
    columns = []
    for digest in refs:
        data = archive.read(digest)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("damaged observation column")
        columns.append(decode_column(data, count))
    return columns


def verify(args, captured, stamp):
    with zipfile.ZipFile(args.archive) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["version"] != 1 or manifest["original_sha256"] != stamp:
            raise ValueError("incorrect native corpus identity")
        if set(manifest["rows"]) != set(captured["rows"]):
            raise ValueError("incomplete raw capture")
        for name, row in captured["rows"].items():
            refs = manifest["rows"][name]
            if len(refs) != 5:
                raise ValueError(f"{name}: wrong result width")
            verify_row(zip(*get_columns(archive, refs)), row)
    print(f"Verified {len(captured['rows']) * COUNT:,} complete five-limb results")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    cap = cmd.add_parser("capture")
    cap.add_argument("--native", type=Path, required=True)
    check = cmd.add_parser("verify")
    one = cmd.add_parser("case")
    one.add_argument("op_profile", choices=[f"{op}/{profile}" for op, profile in pairs()], metavar="OP/PROFILE")
    one.add_argument("input", type=lambda s: int(s, 0), choices=range(COUNT), metavar="HALF")
    for sub in (cap, check, one):
        sub.add_argument("--observations", type=Path, required=True)
        sub.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    data = args.observations.read_bytes()
    captured = json.loads(gzip.decompress(data))
    if (captured["version"] != 1 or captured["block_size"] != BLOCK
            or set(captured["rows"]) != {f"{op}/{profile}" for op, profile in pairs()}
            or any(r["cases"] != COUNT or len(r["digests"]) != COUNT // BLOCK
                   for r in captured["rows"].values())):
        raise ValueError("unexpected native capture format or coverage")
    stamp = hashlib.sha256(data).hexdigest()
    if args.command == "capture":
        generate(args, captured, stamp)
    elif args.command == "case":
        with zipfile.ZipFile(args.archive) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            if manifest["version"] != 1 or manifest["original_sha256"] != stamp:
                raise ValueError("incorrect native corpus identity")
            columns = get_columns(archive, manifest["rows"][args.op_profile])
            _, profile = args.op_profile.split("/")
            print(json.dumps({"input": list(inputs(args.input, profile)),
                              "output": [c[args.input] for c in columns]}))
    else:
        verify(args, captured, stamp)


if __name__ == "__main__":
    main()
