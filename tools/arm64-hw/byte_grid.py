"""Exhaust every pair of byte values for selected AdvSIMD integer operations."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import zipfile

from campaign import signature


HERE = Path(__file__).resolve().parent
BASE = "add sub cmeq cmgt cmhi sqadd uqadd sqsub uqsub sshl ushl cmtst mul mla mls smax smin umax umin"
EXTRA = "shadd uhadd srhadd urhadd shsub uhsub sabd uabd saba uaba srshl urshl sqshl uqshl sqrshl uqrshl pmul cmge cmhs"
SATURATING = {"sqadd", "uqadd", "sqsub", "uqsub", "sqshl", "uqshl", "sqrshl", "uqrshl"}
QC = 1 << 27
PC = 0x1000


def forms():
    catalog = {}
    for file in ("catalog.def", "vector-extra.def"):
        catalog.update(re.findall(r"^OP\((\w+), (0x[0-9a-f]+)\)", (HERE / file).read_text(), re.M))
    result = {op: int(catalog[f"{op}_16b"], 16) for op in BASE.split()}
    result.update({op: int(catalog[f"vec_{op}_v0_16b_v1_16b_v2_16b"], 16) for op in EXTRA.split()})
    return result


def signed(byte):
    return byte - 256 if byte >= 128 else byte


def lane(op, x, y, acc):
    a, b = (signed(x), signed(y)) if op.startswith("s") or op in ("cmge", "cmgt") else (x, y)
    if op.endswith("shl"):
        n = signed(y)
        if n < 0:
            rounding = 1 << (-n - 1) if "r" in op else 0
            result = (a + rounding) >> -n
        else:
            result = a << n
    elif op in ("cmeq", "cmgt", "cmhi", "cmge", "cmhs", "cmtst"):
        test = {"cmeq": a == b, "cmgt": a > b, "cmhi": a > b, "cmge": a >= b,
                "cmhs": a >= b, "cmtst": bool(a & b)}[op]
        result = 255 if test else 0
    elif op.endswith(("hadd", "hsub")):
        result = (a - b if op.endswith("sub") else a + b + int("r" in op)) // 2
    elif op.endswith("add"):
        result = a + b
    elif op.endswith("sub"):
        result = a - b
    elif op.endswith(("abd", "aba")):
        result = abs(a - b) + (acc if op.endswith("aba") else 0)
    elif op.endswith(("max", "min")):
        result = max(a, b) if op.endswith("max") else min(a, b)
    elif op == "pmul":
        result = 0
        for i in range(8):
            if y & (1 << i):
                result ^= x << i
    elif op in ("mul", "mla", "mls"):
        result = {"mul": a * b, "mla": acc + a * b, "mls": acc - a * b}[op]
    else:
        raise ValueError(f"unknown operation {op}")
    saturated = False
    if op in SATURATING:
        lo, hi = (-128, 127) if op[0] == "s" else (0, 255)
        bounded = min(hi, max(lo, result))
        saturated = bounded != result
        result = bounded
    return result & 255, saturated


def cases(broadcast):
    step = 1 if broadcast else 16
    for first in range(0, 65536, step):
        x = bytes([first >> 8]) * 16
        y = bytes([first & 255]) * 16 if broadcast else bytes(range(first & 255, (first & 255) + 16))
        acc = bytes((x[i] * 37 + y[i] * 17 + i * 11) & 255 for i in range(16))
        fpsr = (0x85 if first % 3 == 0 else 0) | (QC if not broadcast and first & 16 else 0)
        nzcv = ((first ^ (first >> 8)) & 15) << 28
        inputs = (0x13579bdf2468ace0, 0, 0, *struct.unpack("<6Q", acc + x + y), nzcv, 0, fpsr)
        yield first, inputs, x, y, acc


def compact(value, inputs, broadcast):
    x0, low, high, nzcv, fpsr = value
    if (x0, nzcv, fpsr & ~QC) != (inputs[0], inputs[9], inputs[11] & ~QC):
        raise ValueError(f"unexpected side effects {tuple(map(hex, value))}")
    vector = struct.pack("<QQ", low, high)
    if broadcast:
        if vector != vector[:1] * 16:
            raise ValueError("broadcast lanes disagree")
        vector = vector[:1]
    return vector + bytes([int(bool(fpsr & QC))])


def suites(op):
    return ("packed", "broadcast") if op in SATURATING else ("packed",)


def capture(args):
    lib = ctypes.CDLL(str(args.native.resolve()))
    ptr = ctypes.POINTER(ctypes.c_uint64)
    lib.archsem_native.argtypes = [ctypes.c_uint32, ptr, ptr]
    lib.archsem_native.restype = ctypes.c_int
    output = (ctypes.c_uint64 * 5)()
    catalog = forms()
    manifest = {"version": 1, "identity": signature(args.native), "forms": catalog, "suites": {}}
    tmp = args.observations.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        for op, word in catalog.items():
            for mode in suites(op):
                broadcast = mode == "broadcast"
                raw, first_error, bad = bytearray(), None, 0
                for first, inputs, x, y, acc in cases(broadcast):
                    if lib.archsem_native(word, (ctypes.c_uint64 * 12)(*inputs), output):
                        raise RuntimeError(f"native adapter rejected {op} at {first}")
                    actual = compact(output, inputs, broadcast)
                    lanes = [lane(op, x[i], y[i], acc[i]) for i in range(1 if broadcast else 16)]
                    expected = bytes(value for value, _ in lanes) + bytes([
                        int(bool(inputs[11] & QC) or any(sat for _, sat in lanes))])
                    raw.extend(actual)
                    if actual != expected:
                        bad += 1
                        if first_error is None:
                            first_error = {"first_pair": first, "hardware": actual.hex(), "oracle": expected.hex()}
                key = f"{op}/{mode}"
                archive.writestr(key, raw)
                manifest["suites"][key] = {"states": 65536 if broadcast else 4096,
                                           "arithmetic_mismatches": bad, "first": first_error,
                                           "sha256": hashlib.sha256(raw).hexdigest()}
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
    os.replace(tmp, args.observations)
    return int(any(s["arithmetic_mismatches"] for s in manifest["suites"].values()))


def replay(args):
    from capi_machine import Machine
    from capi_compare import file_hash, state
    catalog = forms()
    machine = Machine(args.library, optimize=args.optimized)
    report = {"optimized": args.optimized, "library_sha256": file_hash(args.library),
              "observations_sha256": file_hash(args.observations), "states": 0, "mismatches": 0, "suites": {}}
    try:
        machine.enable_fixed_simd()
        with zipfile.ZipFile(args.observations) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            if manifest["version"] != 1 or manifest["forms"] != catalog:
                raise ValueError("incompatible capture")
            for op, word in catalog.items():
                machine.load_code(PC, struct.pack("<I", word))
                for mode in suites(op):
                    key = f"{op}/{mode}"
                    broadcast = mode == "broadcast"
                    raw = archive.read(key)
                    stride = 2 if broadcast else 17
                    saved = manifest["suites"][key]
                    expected_count = 65536 if broadcast else 4096
                    if (len(raw) != stride * expected_count or saved["states"] != expected_count
                            or hashlib.sha256(raw).hexdigest() != saved["sha256"]):
                        raise ValueError(f"incorrect capture for {key}")
                    row = report["suites"][key] = {"states": 0, "mismatches": 0}
                    for i, (first, inputs, *_) in enumerate(cases(broadcast)):
                        actual = raw[i * stride:(i + 1) * stride]
                        try:
                            model = compact(state(machine, inputs), inputs, broadcast).hex()
                        except (RuntimeError, ValueError) as err:
                            model = str(err)
                        if model != actual.hex():
                            row["mismatches"] += 1
                            row.setdefault("first", {"first_pair": first, "hardware": actual.hex(), "model": model})
                        row["states"] += 1
                    report["states"] += row["states"]
                    report["mismatches"] += row["mismatches"]
    finally:
        machine.close()
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(bool(report["mismatches"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    native = commands.add_parser("capture")
    native.add_argument("--native", type=Path, required=True)
    model = commands.add_parser("replay")
    model.add_argument("--library", type=Path, required=True)
    model.add_argument("--optimized", action="store_true")
    model.add_argument("--report", type=Path, required=True)
    for command in (native, model):
        command.add_argument("--observations", type=Path, required=True)
    args = parser.parse_args()
    return capture(args) if args.command == "capture" else replay(args)


if __name__ == "__main__":
    raise SystemExit(main())
