"""Compare fixed EL0 transfers against a checked lift and independent little-endian byte operations."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import subprocess


HERE = Path(__file__).resolve().parent
RECORD = struct.Struct("<38Q")
MASK64 = (1 << 64) - 1
SIZES = {"b": 1, "h": 2, "s": 4, "d": 8, "q": 16, "w": 4, "x": 8}


@dataclass(frozen=True)
class Form:
    name: str
    word: int
    index_mode: str
    asm: str


def forms():
    result = []
    for line in (HERE / "forms.def").read_text().splitlines():
        if line.startswith("//") or not line:
            continue
        match = re.fullmatch(r'FORM\((\w+), (0x[0-9a-f]+), (\w+), "([^"]+)"\)', line)
        name, word, mode, asm = match.groups()
        result.append(Form(name, int(word, 16), mode, asm))
    return result


def inputs(form, seed):
    rng = random.Random((form.word << 64) | seed)
    row = [rng.getrandbits(64) for _ in range(38)]
    row[0] = form.word
    index = seed % 5 - 2 if form.index_mode.startswith("SXT") else seed % 4
    if form.index_mode.endswith("W"):
        row[3] = (row[3] & 0xffffffff00000000) | (index & 0xffffffff)
    else:
        row[3] = index & MASK64
    row[4] &= 0xf0000000
    row[5] &= 0x0800009f
    return row


def addressing(asm, x3):
    match = re.search(r"\[x1(?:, ([^\]]+))?\](!)?(?:, (#-?\d+|x3))?$", asm)
    offset, pre, post = match.groups()
    delta = 0
    if offset and offset.startswith("#"):
        delta = int(offset[1:])
    elif offset:
        reg, *extend = offset.split(", ")
        bits = 32 if reg == "w3" else 64
        delta = x3 & ((1 << bits) - 1)
        if extend:
            mode, *shift = extend[0].split()
            if mode.startswith("sxt") and delta >> (bits - 1):
                delta -= 1 << bits
            if shift:
                delta <<= int(shift[0][1:])
    writeback = delta if pre else 0
    if post:
        writeback = x3 if post == "x3" else int(post[1:])
    return asm[:match.start()].removesuffix(", "), 64 + delta, writeback & MASK64


def oracle(form, row):
    out = list(row)
    out[:4] = [row[1], 0, row[2], row[3]]
    vectors = [bytearray(struct.pack("<QQ", *row[6+i*2:8+i*2])) for i in range(4)]
    mem = bytearray(struct.pack("<24Q", *row[14:]))
    operands, address, out[1] = addressing(form.asm, row[3])
    op, regs = operands.split(" ", 1)
    load = op.startswith("ld")

    def transfer(buffer, offset, size):
        nonlocal address
        assert 0 <= address and address + size <= len(mem)
        if load:
            buffer[offset:offset+size] = mem[address:address+size]
        else:
            mem[address:address+size] = buffer[offset:offset+size]
        address += size

    if regs.startswith("{"):
        spec = re.findall(r"v(\d+)\.(\d*)([bhsd])", regs)
        size = SIZES[spec[0][2]]
        registers = [vectors[int(r)] for r, _, _ in spec]
        if regs.endswith("]"):
            lane = int(re.search(r"\[(\d+)\]$", regs).group(1))
            for v in registers:
                transfer(v, lane * size, size)
        else:
            lanes = int(spec[0][1])
            if load:
                for v in registers:
                    v[:] = bytes(16)
            if op.endswith("r"):
                for v in registers:
                    transfer(v, 0, size)
                    v[:lanes*size] = v[:size] * lanes
            elif op.endswith("1"):
                for v in registers:
                    transfer(v, 0, lanes * size)
            else:
                for lane in range(lanes):
                    for v in registers:
                        transfer(v, lane * size, size)
    else:
        for reg in regs.split(", "):
            number = int(reg[1:])
            size = SIZES[reg[0]]
            if reg[0] in "xw":
                if op in ("ldrh", "strh"):
                    size = 2
                elif op == "ldrsb":
                    size = 1
                elif op in ("ldrsw", "ldpsw"):
                    size = 4
                value = bytearray(out[number].to_bytes(8, "little"))
                transfer(value, 0, size)
                if load:
                    signed = op in ("ldrsb", "ldrsw", "ldpsw")
                    out[number] = int.from_bytes(value[:size], "little", signed=signed)
                    out[number] &= (1 << (SIZES[reg[0]] * 8)) - 1
            else:
                v = vectors[number]
                if load:
                    v[:] = bytes(16)
                transfer(v, 0, size)
    for i, v in enumerate(vectors):
        out[6+i*2:8+i*2] = struct.unpack("<QQ", v)
    out[14:] = struct.unpack("<24Q", mem)
    return tuple(out)


def check(catalog, start, count, native, model):
    coverage = {}
    hashes = [hashlib.sha256() for _ in range(3)]
    for form in catalog:
        rows = [inputs(form, seed) for seed in range(start, start + count)]
        raw = b"".join(RECORD.pack(*r) for r in rows)
        hw, _ = native(raw)
        sim, errors = model(raw)
        if len(hw) != count * RECORD.size or len(sim) != count * (RECORD.size + 1):
            raise RuntimeError(f"incomplete record stream for {form.name}")
        for digest, blob in zip(hashes, (raw, hw, sim)):
            digest.update(blob)
        result = {"cases": count, "hardware_vs_oracle": 0, "model_errors": 0, "model_vs_hardware": 0}
        for i, row in enumerate(rows):
            actual = RECORD.unpack_from(hw, i * RECORD.size)
            idx = i * (RECORD.size + 1)
            predicted = None if sim[idx] else RECORD.unpack_from(sim, idx + 1)
            expected = oracle(form, row)
            result["hardware_vs_oracle"] += actual != expected
            result["model_errors"] += predicted is None
            result["model_vs_hardware"] += predicted is not None and predicted != actual
            if (actual != expected or actual != predicted) and "first" not in result:
                result["first"] = {"seed": start + i, "diagnostic": errors.decode().strip(),
                    "differences": {str(n): [hex(expected[n]), hex(actual[n]),
                                              None if predicted is None else hex(predicted[n])]
                                    for n in range(38) if actual[n] != expected[n] or
                                    (predicted is not None and predicted[n] != actual[n])}}
        coverage[form.name] = result
    return {"start_seed": start, "cases_per_form": count, "forms": len(catalog),
            "catalog_sha256": hashlib.sha256((HERE/"forms.def").read_bytes()).hexdigest(),
            "inputs_sha256": hashes[0].hexdigest(), "hardware_sha256": hashes[1].hexdigest(),
            "model_sha256": hashes[2].hexdigest(), "coverage": coverage}


def local_runner(executable):
    def run(data):
        result = subprocess.run([executable], input=data, capture_output=True, check=True)
        return result.stdout, result.stderr
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--cases", type=int, default=128)
    args = parser.parse_args()
    if not 0 < args.cases <= 4096 or args.start < 0:
        parser.error("use 1–4096 cases per form and a nonnegative start seed")
    report = check(forms(), args.start, args.cases,
                   local_runner(args.native.resolve()), local_runner(args.model.resolve()))
    print(json.dumps(report, indent=2))
    if any("first" in result for result in report["coverage"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
