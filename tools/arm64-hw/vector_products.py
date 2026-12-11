"""Verify captured NEON widening shifts, saturating long products and byte dot products."""
import argparse
import gzip
import json
import re
from pathlib import Path

from capi_compare import HERE, RECORD, file_hash


REGISTER = re.compile(r"v([012])\.(\d*)([bhsd])(?:\[(\d+)\])?")
WIDTH = {"b": 8, "h": 16, "s": 32, "d": 64}
DOT = {"sdot", "udot", "sudot", "usdot"}
LONG = {"sqdmull", "sqdmlal", "sqdmlsl"}
SHIFT = {"sshll", "ushll"}


def register(text):
    match = REGISTER.fullmatch(text)
    if not match:
        raise ValueError(f"unrecognized vector register {text}")
    number, count, size, index = match.groups()
    return int(number), int(count or 1), WIDTH[size], None if index is None else int(index)


def lane(q, n, bits, signed=False):
    value = (q >> (n * bits)) & ((1 << bits) - 1)
    if signed and value >= 1 << (bits - 1):
        return value - (1 << bits)
    return value


def clamp(value, bits):
    limit = 1 << (bits - 1)
    return min(limit - 1, max(-limit, value))


def expected(asm, inputs):
    mnemonic, args = asm.split(" ", 1)
    op = mnemonic.removesuffix("2")
    dst, lhs, rhs = args.split(", ")
    dst_reg, count, bits, _ = register(dst)
    lhs_reg, _, source_bits, _ = register(lhs)
    vectors = [inputs[i] | inputs[i + 1] << 64 for i in (3, 5, 7)]
    old, left = vectors[dst_reg], vectors[lhs_reg]
    high = mnemonic.endswith("2")
    status = inputs[11]
    packed = 0
    for i in range(count):
        at = i + (count if high else 0)
        if op in SHIFT:
            shift = int(rhs.removeprefix("#"))
            value = lane(left, at, source_bits, op == "sshll") << shift
        else:
            rhs_reg, _, _, index = register(rhs)
            right = vectors[rhs_reg]
            if op in DOT:
                # By-element Vm selects the same quartet of bytes for every accumulator.
                group = i if index is None else index
                value = lane(old, i, 32)
                for byte in range(4):
                    a = lane(left, i * 4 + byte, 8, op in ("sdot", "sudot"))
                    b = lane(right, group * 4 + byte, 8, op in ("sdot", "usdot"))
                    value += a * b
            elif op in LONG:
                a = lane(left, at, source_bits, True)
                b = lane(right, at if index is None else index, source_bits, True)
                doubled = 2 * a * b
                product = clamp(doubled, bits)
                if doubled != product:
                    status |= 1 << 27
                if op == "sqdmull":
                    value = product
                else:
                    acc = lane(old, i, bits, True)
                    result = acc + product if op == "sqdmlal" else acc - product
                    value = clamp(result, bits)
                    if value != result:
                        status |= 1 << 27
            else:
                raise ValueError(f"unsupported instruction {asm}")
        packed |= (value & ((1 << bits) - 1)) << (i * bits)
    return inputs[0], packed & ((1 << 64) - 1), packed >> 64, inputs[9], status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    forms = {name: (int(word, 16), asm) for name, word, asm in re.findall(
        r"^OP\((\w+), (0x[0-9a-f]+)\) /\* (.+?) \*/$", (HERE / "vector-extra.def").read_text(), re.M)}
    manifest = json.loads(args.manifest.read_bytes())
    digest = file_hash(args.observations)
    if manifest["capture_errors"] or not manifest["forms"] or digest != manifest["observations_sha256"]:
        raise ValueError("incomplete or inconsistent capture")
    report = {"capture_manifest_sha256": file_hash(args.manifest), "observations_sha256": digest,
              "forms": len(manifest["forms"]), "tested": 0, "mismatches": 0, "first_by_form": {}}
    with gzip.open(args.observations, "rb") as stream:
        for name, word in manifest["forms"].items():
            encoding, asm = forms[name]
            if word != encoding:
                raise ValueError(f"encoding differs for {name}")
            for seed in range(manifest["seed"], manifest["seed"] + manifest["count"]):
                record = RECORD.unpack(stream.read(RECORD.size))
                if record[:2] != (word, seed):
                    raise ValueError("incorrect record word or seed")
                predicted = expected(asm, record[2:14])
                actual = record[14:]
                report["tested"] += 1
                if predicted != actual:
                    report["mismatches"] += 1
                    report["first_by_form"].setdefault(name, {"seed": seed, "oracle": list(map(hex, predicted)),
                                                             "hardware": list(map(hex, actual))})
        if stream.read(1):
            raise ValueError("surplus observations")
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(bool(report["mismatches"]))


if __name__ == "__main__":
    raise SystemExit(main())
