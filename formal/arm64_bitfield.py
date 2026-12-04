#!/usr/bin/env python3
"""Verify compiled A64 base bitfield moves over all register values."""

import argparse
import json
import tarfile
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

import z3

from arm64_tlbi_contracts import archive_member


MNEMONICS = "UBFM", "SBFM", "BFM"
OLD, SOURCE = 0xFEDCBA9876543210, 0x8123476589ABCDEF


def verify_arm(archive):
    with tarfile.open(archive) as source:
        for mnemonic in MNEMONICS:
            page = ET.parse(archive_member(source, f"/{mnemonic.lower()}.xml"))
            text = " ".join(" ".join("".join(node.itertext()).split()) for node in page.iter("pstext"))
            assert "sf == '1' && N != '1'" in text
            assert "N != '0' || immr[5] != '0' || imms[5] != '0'" in text
            assert "DecodeBitMasks{datasize}(N, imms, immr, FALSE)" in text
            assert "ROR(src, r) AND wmask" in text
            result = {
                "UBFM": "bot AND tmask",
                "SBFM": "(top AND NOT tmask) OR (bot AND tmask)",
                "BFM": "(dst AND NOT tmask) OR (bot AND tmask)",
            }[mnemonic]
            assert f"X{{datasize}}(d) = {result}" in text
            if mnemonic == "SBFM":
                assert "Replicate{}(src[s])" in text
            if mnemonic == "BFM":
                assert "(dst AND NOT wmask) OR (ROR(src, r) AND wmask)" in text
        shared = ET.parse(archive_member(source, "/shared_pseudocode.xml"))
        helper = next(node for node in shared.iter("ps") if node.get("name", "").endswith("/DecodeBitMasks"))
        model = " ".join("".join(helper.itertext()).split())
        assert "HighestSetBitNZ(immN::NOT(imms))" in model
        assert "ROR(welem, r)" in model and "= s - r" in model
        assert "Ones{s + 1}" in model and "Ones{d + 1}" in model


def constant(expr, width, immediates):
    if expr == "DstWidth":
        return z3.BitVecVal(width, width)
    op, args = next(iter(expr.items()))
    if op == "Lit":
        return z3.BitVecVal(args, width)
    if op == "ImmOfOperand":
        return immediates[args]
    if op == "Mask":
        return (z3.BitVecVal(1, width) << constant(args, width, immediates)) - 1
    a, b = (constant(arg, width, immediates) for arg in args)
    return {"Add": lambda: a + b, "Sub": lambda: a - b, "And": lambda: a & b}[op]()


def compiled_result(program, width, old, source, r, s):
    slots, writes = {}, []
    for instruction in program:
        op, detail = next(iter(instruction.items()))
        if op == "Return":
            assert detail == "FallThrough"
            continue
        if op == "WriteOp":
            assert detail["op"] == 0
            writes.append(slots[detail["src"]])
            continue
        assert detail["w"] == "DstWidth"
        if op == "ReadOp":
            value = {0: old, 1: source}[detail["op"]]
        elif op == "Const":
            value = constant(detail["val"], width, {2: r, 3: s})
        elif op == "BinOp":
            a, b = slots[detail["a"]], slots[detail["b"]]
            value = {
                "And": lambda: a & b, "AndNot": lambda: a & ~b, "Or": lambda: a | b,
                "Ror": lambda: z3.RotateRight(a, b), "AShr": lambda: a >> b,
                "Shl": lambda: a << b,
            }[detail["op"]]()
        else:
            raise AssertionError(f"Unverified compiled operation {op}")
        slots[detail["dst"]] = value
    assert len(writes) == 1
    return writes[0]


def arm_result(mnemonic, width, old, source, r, s):
    ones = z3.BitVecVal((1 << width) - 1, width)
    wmask = z3.RotateRight(z3.LShR(ones, (width - 1) - s), r)
    delta = (s - r) & (width - 1)
    tmask = z3.LShR(ones, (width - 1) - delta)
    bot = z3.RotateRight(source, r) & wmask
    top = z3.BitVecVal(0, width)
    if mnemonic == "SBFM":
        top = -(z3.LShR(source, s) & 1)
    elif mnemonic == "BFM":
        top = old
        bot |= old & ~wmask
    return (top & ~tmask) | (bot & tmask)


def verify_compiled(coverage):
    data = json.loads(coverage.read_text(encoding="utf-8-sig"))
    entries = {entry["mnemonic"]: entry for entry in data["entries"]}
    for width, mnemonic in product((32, 64), MNEMONICS):
        entry = entries[mnemonic]
        assert entry["label"] == "faithful"
        old, source, r, s = z3.BitVecs("old source r s", width)
        actual = compiled_result(entry["resolved_program"]["ops"], width, old, source, r, s)
        expected = arm_result(mnemonic, width, old, source, r, s)
        solver = z3.Solver()
        solver.add(z3.ULT(r, width), z3.ULT(s, width), actual != expected)
        assert solver.check() == z3.unsat, (mnemonic, width, solver.model())
    return data["counts"]


def expected_emulator():
    for width, mnemonic in product((32, 64), MNEMONICS):
        word_mask = (1 << width) - 1
        for r, s in product(range(width), repeat=2):
            for old, source in ((OLD, SOURCE), (~OLD, ~SOURCE)):
                source &= word_mask
                old &= word_mask
                if r <= s:
                    size, shift, data = s - r + 1, 0, source >> r
                else:
                    size, shift, data = s + 1, width - r, source
                low_mask = (1 << size) - 1
                data &= low_mask
                if mnemonic == "SBFM":
                    data -= (data >> (size - 1)) << size
                result = data << shift
                if mnemonic == "BFM":
                    result |= old & ~(low_mask << shift)
                yield result & word_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("coverage", type=Path)
    parser.add_argument("--qemu", type=Path, nargs="*")
    args = parser.parse_args()
    verify_arm(args.archive)
    counts = verify_compiled(args.coverage)
    print("Six universal Z3 equivalence checks passed for UBFM, SBFM and BFM")
    print(f"{counts['faithful_labels']} faithful and {counts['absent_labels']} absent table rows")
    if args.qemu:
        expected = list(expected_emulator())
        for path in args.qemu:
            native = [int(line, 16) for line in path.read_text().splitlines() if line.strip()]
            assert len(native) == len(expected), (path, len(native), len(expected))
            for index, (actual, wanted) in enumerate(zip(native, expected, strict=True)):
                assert actual == wanted, (path, index, f"{actual:016x}", f"{wanted:016x}")
            print(f"{len(native):,} matching QEMU observations from {path.name}")


if __name__ == "__main__":
    main()
