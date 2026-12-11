"""Check RCpc transfer data and deterministic MTE arithmetic in an ordinary ARM64 process."""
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
ROW = struct.Struct("<13Q")
MASK64 = (1 << 64) - 1
LOW56 = (1 << 56) - 1
TAG = 15 << 56


@dataclass(frozen=True)
class Form:
    kind: str
    name: str
    word: int
    asm: str


def catalog():
    expr = r'^(MEM|TAG)\((\w+), (0x[0-9a-f]+), "([^"]+)"\)$'
    return [Form(kind, name, int(word, 16), asm)
            for kind, name, word, asm in re.findall(expr, (HERE/"forms.def").read_text(), re.M)]


def initial(form, seed):
    rng = random.Random((form.word << 64) | seed)
    row = [rng.getrandbits(64) for _ in range(13)]
    row[0], row[4] = form.word, row[4] & 0xf0000000
    if form.kind == "TAG":
        edges = ((2, 1), (1, 2), (1 << 55, (1 << 55) - 1), ((1 << 55) - 1, 1 << 55),
                 (0, 0), (LOW56, 0), (0, LOW56), (LOW56 - 6, LOW56 - 3))
        a, b = edges[seed // 16] if seed < 128 else (row[2] & LOW56, row[3] & LOW56)
        row[2] = (row[2] & 0xf000000000000000) | ((seed % 16) << 56) | a
        row[3] = (row[3] & ~LOW56) | b
    return tuple(row)


def selected_tag(start, steps, allowed):
    if not allowed:
        return 0
    if steps == 0:
        while start not in allowed:
            start = (start + 1) % 16
        return start
    for _ in range(steps):
        start = (start + 1) % 16
        while start not in allowed:
            start = (start + 1) % 16
    return start


def signed56(x):
    return (x & LOW56) - ((1 << 56) if x & (1 << 55) else 0)


def expected(form, row, allowed):
    out = list(row)
    op, operands = form.asm.split(" ", 1)
    if form.kind == "MEM":
        buf = bytearray(struct.pack("<8Q", *row[5:]))
        m = re.fullmatch(r"([wx])0, \[x1(?:, #(-?\d+))?\]", operands)
        size = 8 if m[1] == "x" else 4
        if op.endswith("b"):
            size = 1
        elif op.endswith("h"):
            size = 2
        elif op.endswith("sw"):
            size = 4
        addr = 32 + int(m[2] or 0)
        assert 0 <= addr <= len(buf) - size and addr % size == 0
        if op.startswith("ld"):
            signed = op.endswith(("sb", "sh", "sw"))
            x = int.from_bytes(buf[addr:addr+size], "little", signed=signed)
            out[1] = x & (MASK64 if m[1] == "x" else 0xffffffff)
        else:
            buf[addr:addr+size] = (row[1] & ((1 << (size*8)) - 1)).to_bytes(size, "little")
        out[2] = 0  # X1 displacement relative to its original scratch address
        out[5:] = struct.unpack("<8Q", buf)
    elif op in ("addg", "subg"):
        offset, delta = map(int, re.findall(r"#(\d+)", operands))
        full = row[2] + (offset if op == "addg" else -offset)
        tag = selected_tag((row[2] >> 56) & 15, delta, allowed)
        out[1] = (full & (MASK64 ^ TAG)) | (tag << 56)
    elif op == "gmi":
        out[1] = row[3] | (1 << ((row[2] >> 56) & 15))
    elif op in ("subp", "subps"):
        a, b = signed56(row[2]), signed56(row[3])
        out[1] = (a - b) & MASK64
        if op == "subps":
            n, z = (out[1] >> 63) & 1, int(out[1] == 0)
            carry = int((a & MASK64) >= (b & MASK64))
            overflow = int(not -(1 << 63) <= a - b < (1 << 63))
            out[4] = ((n << 3) | (z << 2) | (carry << 1) | overflow) << 28
    else:
        raise ValueError(f"unhandled form {form}")
    return tuple(out)


def check(native, model, count, start):
    forms = catalog()
    batches = {}
    unknown = {}
    for f in forms:
        data = b"".join(ROW.pack(*initial(f, i)) for i in range(start, start+count))
        code, hw = native(f, data)
        if code == 84 and not hw:
            unknown[f.name] = "SIGILL"
            continue
        if code or len(hw) != len(data):
            raise RuntimeError(f"{f.name} native status {code}, {len(hw)} bytes")
        batches[f.name] = (data, hw)
    readings = {}
    for name in ("addg_0_0", "addg_0_1"):
        if name in batches:
            data, hw = batches[name]
            seen = {}
            for row, actual in zip(ROW.iter_unpack(data), ROW.iter_unpack(hw)):
                key, value = (row[2] >> 56) & 15, (actual[1] >> 56) & 15
                if key in seen and seen[key] != value:
                    raise RuntimeError(f"{name} returned inconsistent tags for source {key}")
                seen[key] = value
            assert len(seen) == 16
            readings[name] = [seen[t] for t in range(16)]
    allowed = set(readings.get("addg_0_0", []))
    all_zero = bool(readings) and all(t == 0 for seq in readings.values() for t in seq)
    enabled = bool(allowed) and not all_zero
    exclude = sum(1 << t for t in range(16) if t not in allowed) if enabled else 0
    selected = allowed if enabled else set()
    if readings:
        for i, name in enumerate(("addg_0_0", "addg_0_1")):
            if name in readings and readings[name] != [selected_tag(t, i, selected) for t in range(16)]:
                raise RuntimeError("tag readback does not match a stable mask")
    coverage = {}
    digests = {k:hashlib.sha256() for k in ("input", "hardware", "model")}
    for f in forms:
        if f.name not in batches:
            continue
        raw, hw = batches[f.name]
        if f.name.startswith(("addg", "subg")) and not readings:
            raise RuntimeError("ADDG/SUBG needs the zero-offset tag readback")
        cp = subprocess.run([model, f"{f.word:08x}", f.kind.lower(), str(int(enabled)), f"{exclude:04x}"],
                            input=raw, capture_output=True)
        if cp.returncode or len(cp.stdout) != len(raw):
            raise RuntimeError(f"{f.name} reference failed: {cp.stderr.decode()[:600]}")
        for k, b in zip(("input", "hardware", "model"), (raw, hw, cp.stdout)):
            digests[k].update(b)
        row_result = dict(cases=count, hardware_vs_oracle=0, model_vs_hardware=0)
        for i, (row, actual, simulated) in enumerate(zip(ROW.iter_unpack(raw),ROW.iter_unpack(hw),ROW.iter_unpack(cp.stdout))):
            oracle = expected(f, row, selected)
            row_result["hardware_vs_oracle"] += actual != oracle
            row_result["model_vs_hardware"] += simulated != actual
            if (actual != oracle or actual != simulated) and "first" not in row_result:
                row_result["first"] = dict(seed=start+i, input=list(row), oracle=list(oracle),
                                           hardware=list(actual), model=list(simulated))
        coverage[f.name] = row_result
    return dict(cases_per_form=count, start_seed=start, forms=len(forms), unavailable=unknown,
                tag_readback=readings, model_mte_enabled=enabled, model_tag_exclude_mask=hex(exclude),
                tag_policy_observation="all output tags zero" if all_zero else "permitted tags observed" if allowed else "unavailable",
                hashes={k: v.hexdigest() for k,v in digests.items()}, coverage=coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=128)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    if not 16 <= args.cases <= 4096 or args.start < 0:
        parser.error("requires 16–4096 cases and a nonnegative start")
    def native(form, data):
        proc = subprocess.run([args.native.resolve()], input=data, capture_output=True)
        return proc.returncode, proc.stdout
    report = check(native, args.model.resolve(), args.cases, args.start)
    print(json.dumps(report, indent=2))
    if any("first" in v for v in report["coverage"].values()) or report["unavailable"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
