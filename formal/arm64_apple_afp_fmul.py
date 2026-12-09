#!/usr/bin/env python3
"""Check Arm's FMUL.S encoding and the bounded Apple AFP composition."""

import argparse
from pathlib import Path
import subprocess
import tarfile
from xml.etree import ElementTree

from z3 import (
    And, BitVec, BitVecVal, Bool, Concat, Extract, Float32, If, Implies, Not,
    Or, RNE, Solver, ULT, ZeroExt, fpBVToFP, fpMul, fpToIEEEBV, unsat,
)


ROOT = "ISA_A64_xml_A_profile-2026-09"
MASK = 0xffe0fc00
WORD = 0x1e200800
PROBE_WORD = 0x1e200820


def verify_arm(path):
    with tarfile.open(path) as archive:
        with archive.extractfile(f"{ROOT}/fmul_float.xml") as file:
            root = ElementTree.parse(file)
    diagram = root.find(".//regdiagram")
    fixed = 0
    expected = 0
    for box in diagram.findall("box"):
        high = int(box.attrib["hibit"])
        width = int(box.get("width", "1"))
        if box.get("name") == "ftype":
            field = "00"
        else:
            field = "".join(
                (cell.text or "x").strip() * int(cell.get("colspan", "1"))
                for cell in box.findall("c")
            )
        if len(field) != width:
            continue
        for offset, digit in enumerate(field):
            if digit in ("0", "1"):
                fixed |= 1 << (high - offset)
                expected |= int(digit) << (high - offset)
    assert (fixed, expected) == (MASK, WORD)
    assert PROBE_WORD & MASK == WORD
    assert (PROBE_WORD & 31, (PROBE_WORD >> 5) & 31, (PROBE_WORD >> 16) & 31) == (0, 1, 0)
    execute = " ".join(
        "".join(root.find(".//pstext[@section='Execute']").itertext()).split()
    )
    assert "IsMerging(FPCR()) then V{128}(n) else Zeros{128}" in execute
    assert "FPMul{esize}(operand1, operand2, FPCR())" in execute
    print("Arm September 2026 ISA XML confirms FMUL.S selectors, operation and merge parent")


def subnormal(value):
    return And(value != 0, ULT(value, 0x00800000))


def flush(value, enabled):
    return If(And(enabled, subnormal(value)), 0, value)


def prove(name, relation):
    solver = Solver()
    solver.add(Not(relation))
    result = solver.check()
    if result != unsat:
        raise AssertionError(f"{name}: {result}")


def witnesses():
    cases = (
        (0x40000000, 0x00400000, 0x00800000, 1),
        (0x3f000000, 0x00800000, 0x00400000, 2),
        (0x00000001, 0x3f800000, 0x00000001, 3),
        (0x40000000, 0x40400000, 0x40c00000, 0),
    )
    for lhs, rhs, exact, flush_modes in cases:
        for mode in range(4):
            left = fpBVToFP(flush(BitVecVal(lhs, 32), bool(mode & 1)), Float32())
            right = fpBVToFP(flush(BitVecVal(rhs, 32), bool(mode & 1)), Float32())
            raw = fpToIEEEBV(fpMul(RNE(), left, right))
            output = flush(raw, bool(mode & 2))
            expected = 0 if mode & flush_modes else exact
            prove(f"FMUL {lhs:08x}, {rhs:08x}, AFPCR {mode}", output == expected)
    print("16 IEEE checks match the two m1n1 operand pairs and two distinct exact products")


def verify_dataflow():
    lhs, rhs, product, arm_gradual, arm_flush = (
        BitVec(name, 32) for name in ("lhs", "rhs", "product", "arm_gradual", "arm_flush")
    )
    daz, ftz, fz = (Bool(name) for name in ("daz", "ftz", "fz"))
    prsv_bit, prsv_cap, nep = (Bool(name) for name in ("prsv_bit", "prsv_cap", "nep"))
    capability, opt_in, enafp = (Bool(name) for name in ("capability", "opt_in", "enafp"))
    admitted, resolved, trap = (Bool(name) for name in ("admitted", "resolved", "trap"))
    old_vd, vn = BitVec("old_vd", 128), BitVec("vn", 128)
    old_z_upper = BitVec("old_z_upper", 1920)
    zero_upper = Bool("zero_upper")
    old_fpsr, raised = BitVec("old_fpsr", 32), BitVec("raised", 32)
    active = And(capability, opt_in, enafp)
    write = Or(Not(active), And(admitted, resolved, Not(trap)))
    left = flush(lhs, daz)
    right = flush(rhs, daz)
    standard = If(fz, arm_flush, arm_gradual)
    result = If(active, flush(product, ftz), standard)
    opposite_fz = If(active, flush(product, ftz), If(fz, arm_gradual, arm_flush))
    merge = Or(nep, And(prsv_cap, prsv_bit))
    new_vd = If(write, If(merge, Concat(Extract(127, 32, vn), result), ZeroExt(96, result)), old_vd)
    new_z_upper = If(And(write, zero_upper), 0, old_z_upper)
    new_fpsr = If(And(active, admitted, resolved), old_fpsr | raised, old_fpsr)
    finite = ULT(product, 0x7f800000)
    checks = [
        ("classification", subnormal(lhs) == And(Extract(31, 23, lhs) == 0, Extract(22, 0, lhs) != 0)),
        ("left input DAZ", Implies(And(daz, subnormal(lhs)), left == 0)),
        ("right input DAZ", Implies(And(daz, subnormal(rhs)), right == 0)),
        ("DAZ clear", Implies(Not(daz), And(left == lhs, right == rhs))),
        ("FTZ", Implies(And(active, finite, ftz, subnormal(product)), result == 0)),
        ("FTZ leaves zero and ordinary finite products", Implies(
            And(active, finite, Not(subnormal(product))), result == product
        )),
        ("FZ independence", Implies(active, result == opposite_fz)),
        ("disabled low result", Implies(Not(active), Extract(31, 0, new_vd) == standard)),
        ("retired low result", Implies(write, Extract(31, 0, new_vd) == result)),
        ("unhandled status", Implies(And(active, Not(resolved)), And(new_vd == old_vd, new_fpsr == old_fpsr))),
        ("unsupported numeric state", Implies(And(active, Not(admitted)), And(new_vd == old_vd, new_fpsr == old_fpsr))),
        ("trap preserves destination", Implies(And(active, trap), new_vd == old_vd)),
        ("sticky status", Implies(And(active, admitted, resolved), new_fpsr == old_fpsr | raised)),
        ("unaffected status", Implies(raised & ~0x9f == 0, new_fpsr & ~0x9f == old_fpsr & ~0x9f)),
        ("PRSV and NEP merge", Implies(And(write, merge), Extract(127, 32, new_vd) == Extract(127, 32, vn))),
        ("ordinary clear", Implies(And(write, Not(merge)), Extract(127, 32, new_vd) == 0)),
        ("fault preserves upper Z", Implies(Not(write), new_z_upper == old_z_upper)),
        ("resolved V/Z zeroing choice", Implies(And(write, zero_upper), new_z_upper == 0)),
    ]
    for name, relation in checks:
        prove(name, relation)
    print(f"{len(checks)} SMT obligations passed for control, status and V/Z composition")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_xml", type=Path)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    verify_arm(args.isa_xml)
    witnesses()
    verify_dataflow()
    if args.native:
        subprocess.run([str(args.native.resolve())], check=True)


if __name__ == "__main__":
    main()
