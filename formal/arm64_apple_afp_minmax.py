#!/usr/bin/env python3
"""Check official scalar min/max encodings and Apple AFP result selection."""

import argparse
from pathlib import Path
import subprocess
import tarfile
from xml.etree import ElementTree

from z3 import And, BitVec, BitVecVal, Bool, Concat, Extract, If, Implies, Not, Or, UGT, ULT

from arm64_apple_afp_fmul import ROOT, prove


FORMS = (("fmax_float", 0x1e204800, "FPMax"), ("fmin_float", 0x1e205800, "FPMin"))


def verify_arm(path):
    with tarfile.open(path) as archive:
        for mnemonic, expected, operation in FORMS:
            with archive.extractfile(f"{ROOT}/{mnemonic}.xml") as file:
                root = ElementTree.parse(file)
            mask = 0
            encoding = 0
            for box in root.find(".//regdiagram").findall("box"):
                high = int(box.attrib["hibit"])
                width = int(box.get("width", "1"))
                field = "".join(
                    (c.text or "x").strip() * int(c.get("colspan", "1"))
                    for c in box.findall("c")
                )
                if box.get("name") == "ftype":
                    field = "00"
                if len(field) != width:
                    continue
                for offset, digit in enumerate(field):
                    if digit in ("0", "1"):
                        mask |= 1 << (high - offset)
                        encoding |= int(digit) << (high - offset)
            assert (mask, encoding) == (0xffe0fc00, expected)
            execute = " ".join(
                "".join(root.find(".//pstext[@section='Execute']").itertext()).split()
            )
            assert "IsMerging(FPCR()) then V{128}(n) else Zeros{128}" in execute
            assert f"{operation}{{esize}}(operand1, operand2, FPCR())" in execute
    print("Arm September 2026 ISA XML confirms FMAX.S/FMIN.S and their Vn merge parent")


def qnan(value):
    return And(Extract(30, 23, value) == 255, Extract(22, 22, value) == 1)


def supported(value):
    mag = value & 0x7fffffff
    return And(
        Or(mag == 0, Not(ULT(mag, 0x00800000))),
        Or(Not(UGT(mag, 0x7f800000)), qnan(value)),
    )


def result(lhs, rhs, ordinary):
    both_zero = And(lhs & 0x7fffffff == 0, rhs & 0x7fffffff == 0)
    return If(Or(qnan(lhs), qnan(rhs), both_zero), rhs, ordinary)


def verify_model():
    lhs, rhs, ordinary = (BitVec(name, 32) for name in ("lhs", "rhs", "ordinary"))
    active, status_resolved, trap = (Bool(name) for name in ("active", "status_resolved", "trap"))
    prsv, nep, maximum = (Bool(name) for name in ("prsv", "nep", "maximum"))
    vsaved, vn = BitVec("old_vd", 128), BitVec("vn", 128)
    z_high = BitVec("z_high", 1920)
    zero_z_upper = Bool("zero_z_upper")
    admissible = And(supported(lhs), supported(rhs))
    apple_value = result(lhs, rhs, ordinary)
    selected = If(active, apple_value, ordinary)
    retires = Or(Not(active), And(admissible, status_resolved, Not(trap)))
    merge = Or(nep, And(maximum, prsv))
    upper = If(merge, Extract(127, 32, vn), BitVecVal(0, 96))
    vd = If(retires, Concat(upper, selected), vsaved)
    z = Concat(If(And(retires, zero_z_upper), 0, z_high), vd)
    checks = [
        ("reported FMAX first NaN witness", result(BitVecVal(0x7fc01234, 32), BitVecVal(0x3f800000, 32), ordinary) == 0x3f800000),
        ("left quiet NaN chooses right", Implies(And(admissible, qnan(lhs)), apple_value == rhs)),
        ("right quiet NaN preserves sign and payload", Implies(And(admissible, qnan(rhs)), apple_value == rhs)),
        ("positive and negative zero yields negative zero", result(BitVecVal(0, 32), BitVecVal(0x80000000, 32), ordinary) == 0x80000000),
        ("negative and positive zero yields positive zero", result(BitVecVal(0x80000000, 32), BitVecVal(0, 32), ordinary) == 0),
        ("ordered nonzero inputs retain Arm numeric selection", Implies(
            And(admissible, Not(qnan(lhs)), Not(qnan(rhs)), lhs & 0x7fffffff != 0),
            apple_value == ordinary,
        )),
        ("live mode disabled", Implies(Not(active), selected == ordinary)),
        ("missing status blocks destination", Implies(And(active, Not(status_resolved)), vd == vsaved)),
        ("trap blocks destination", Implies(And(active, trap), vd == vsaved)),
        ("subnormal input outside domain", Implies(And(lhs & 0x7fffffff != 0, ULT(lhs & 0x7fffffff, 0x00800000)), Not(admissible))),
        ("signaling NaN outside domain", Implies(And(Extract(30, 23, rhs) == 255, Extract(22, 22, rhs) == 0, Extract(21, 0, rhs) != 0), Not(admissible))),
        ("max uses independent PRSV", Implies(And(retires, maximum, prsv), Extract(127, 32, vd) == Extract(127, 32, vn))),
        ("min uses architectural NEP", Implies(And(retires, Not(maximum), Not(nep)), Extract(127, 32, vd) == 0)),
        ("V/Z low overlap", Extract(127, 0, z) == vd),
        ("fault preserves Z upper", Implies(Not(retires), Extract(2047, 128, z) == z_high)),
    ]
    for name, relation in checks:
        prove(name, relation)
    print(f"{len(checks)} SMT obligations passed for AFP selection, status gating and V/Z overlap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_xml", type=Path)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    verify_arm(args.isa_xml)
    verify_model()
    if args.native:
        subprocess.run([str(args.native.resolve())], check=True)


if __name__ == "__main__":
    main()
