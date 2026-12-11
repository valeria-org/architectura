"""Verify A64 arithmetic when encoding register 31 selects SP, WSP, XZR, or WZR.

On the Mac run "clang -O2 native.c capture.S -o sp-roles" in this directory.
Capture with "python3 verify.py inputs | ./sp-roles > native.bin".
Replay on either host using "python3 verify.py verify --observations native.bin
--library /path/to/archsem --report report.json".
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capi_machine import FLAGS, Machine

MASK = (1 << 64) - 1
PC = 0x4000
EDGES = (0, 1, MASK, 0x7f, 0x80, 0x7fff, 0x8000, 0x80000001,
         0x7fffffff, 0x80000000, 0xffffffff, 1 << 32, (1 << 63)-1,
         1 << 63, 0xaaaaaaaa55555555, 0x8055ffff7f008080)


def forms():
    catalog = Path(__file__).with_name("forms.def").read_text()
    return [(name, int(word, 16), asm) for name, word, asm in
            re.findall(r"^FORM\((\w+), 0x([0-9a-f]{8})\) // (.+)$", catalog, re.M)]


def samples(word):
    for mode in range(3):
        for i, bias in enumerate(EDGES):
            x4 = 0xdeadc0de01234567 ^ bias
            yield (word, mode, bias, x4, i << 28)


def signed(value, width):
    sign = 1 << (width-1)
    return ((value & (2*sign-1)) ^ sign) - sign


def reference(asm, sp, x4, x5, flags):
    op, fields = asm.split(" ", 1)
    args = fields.split(", ")
    if op in ("cmn", "cmp"):
        dest, lhs, rhs, *modifier = ["zr", *args]
    elif op == "mov":
        dest, lhs = args
        rhs, modifier = "#0", []
    else:
        dest, lhs, rhs, *modifier = args
    width = 32 if lhs.startswith("w") else 64
    mask = (1 << width) - 1

    def operand(name):
        if name.startswith("#"):
            return int(name[1:])
        if name in ("sp", "wsp"):
            return sp & mask
        if name in ("xzr", "wzr"):
            return 0
        if name in ("x5", "w5"):
            return x5 & (0xffffffff if name == "w5" else MASK)
        raise ValueError(f"unrecognized operand {name}")

    a, b = operand(lhs), operand(rhs)
    if modifier:
        kind, *amount = modifier[0].split()
        shift = int(amount[0][1:]) if amount else 0
        if kind == "asr":
            b = signed(b, width) >> shift
        elif kind == "lsr":
            b >>= shift
        else:
            if kind != "lsl":
                bits = {"b": 8, "h": 16, "w": 32, "x": 64}[kind[-1]]
                b = signed(b, bits) if kind.startswith("sxt") else b & ((1 << bits)-1)
            b <<= shift
    b &= mask
    subtract = op in ("sub", "subs", "cmp")
    total = a-b if subtract else a+b
    result = total & mask
    if op in ("adds", "subs", "cmn", "cmp"):
        full = signed(a, width) + (-signed(b, width) if subtract else signed(b, width))
        carry = a >= b if subtract else total > mask
        overflow = not -(1 << (width-1)) <= full < (1 << (width-1))
        flags = ((result >> (width-1)) << 31 | int(result == 0) << 30 |
                 int(carry) << 29 | int(overflow) << 28)
    return (x4 if dest == "zr" else result, x5, sp, flags)


def model(machine, sp, x4, x5, flags):
    for reg, val in ((b"sp",sp), (b"x4",x4), (b"x5",x5)):
        machine.set_limbs(reg, val)
    for index, flag in enumerate(FLAGS):
        machine.set_limbs(flag, (flags >> (31-index)) & 1)
    machine.set_pc(machine.machine, PC)
    machine.step_one()
    assert machine.pc(machine.machine) == PC + 4
    return machine.reg(b"x4"), machine.reg(b"x5"), machine.reg(b"sp"), machine.nzcv()


def verify(observations, library):
    data = observations.read_bytes()
    catalog = forms()
    expected_size = sum(48 for _, word, _ in catalog for _ in samples(word))
    if len(data) != expected_size:
        raise ValueError(f"expected {expected_size} observation bytes, received {len(data)}")
    records = iter(struct.iter_unpack("<6Q", data))
    plain, optimized = Machine(library), Machine(library, optimize=True)
    report = {"capture_sha256": hashlib.sha256(data).hexdigest(), "forms": {}}
    try:
        for name, word, asm in catalog:
            row = report["forms"][name] = {"word": f"{word:08x}", "tested": 0, "mismatches": 0}
            for machine in (plain, optimized):
                machine.load_code(PC, word.to_bytes(4, "little"))
            for _, mode, bias, x4, flags in samples(word):
                sp, before_x5, *actual = next(records)
                assert sp and not sp % 16
                x5 = (bias, sp+bias, bias-sp)[mode] & MASK
                assert x5 == before_x5
                want = reference(asm, sp, x4, x5, flags)
                hw = tuple(actual)
                regular = model(plain, sp, x4, x5, flags)
                fast = model(optimized, sp, x4, x5, flags)
                row["tested"] += 1
                if not hw == regular == fast == want:
                    row["mismatches"] += 1
                    row.setdefault("first", {"mode": mode, "bias": bias, "initial": [sp,x4,x5,flags],
                                            "native": hw, "plain": regular, "optimized": fast, "oracle": want})
    finally:
        plain.close()
        optimized.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inputs")
    cmd = commands.add_parser("verify")
    for flag in ("observations", "library", "report"):
        cmd.add_argument("--"+flag, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "inputs":
        for _, word, _ in forms():
            for row in samples(word):
                sys.stdout.buffer.write(struct.pack("<5Q", *row))
    else:
        result = verify(args.observations, args.library)
        args.report.write_text(json.dumps(result, indent=2)+"\n")
        raise SystemExit(int(any(row["mismatches"] for row in result["forms"].values())))
