#!/usr/bin/env python3
"""Verify unaligned structured ASIMD byte progress and checked addresses."""

import argparse
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import z3

from arm64_tlbi_contracts import archive_member


def verify_arm(archive):
    with tarfile.open(archive) as source:
        shared = ET.parse(archive_member(source, "/shared_pseudocode.xml"))
        functions = {
            entry.get("name", "").rsplit("/", 1)[-1]: " ".join(
                "".join(entry.find("pstext").itertext()).split())
            for entry in shared.iter("ps") if entry.find("pstext") is not None
        }
    mem = functions["Mem"]
    assert mem.count("accdesc.lowestaddress = FALSE;") == 2
    for arm in mem.split("setter"):
        assert "AllInSCAGranule(address, bytes)" in arm
        assert "ConstrainUnpredictable(Unpredictable_DEVPAGE2)" in arm
        assert "if c == Constraint_NONE then aligned = TRUE; end;" in arm
        assert "AddressIncrement(address, i, accdesc)" in arm
    increment = functions["AddressIncrement"]
    assert "PointerAddCheckAtEL(accdesc.el, result, base)" in increment
    assert "ConstrainUnpredictableBool(Unpredictable_CPACHECK)" in increment
    check = functions["PointerCheckAtEL"]
    assert "base[55] != base[54]" in check
    assert "rv[63:55] = base[63:55]; rv[54] = NOT(rv[55]);" in check


def prove_units():
    def checked(base, delta):
        result = base + delta
        high, low = z3.Extract(63, 55, base), z3.Extract(53, 0, result)
        poison = z3.Concat(high, ~z3.Extract(55, 55, base), low)
        return z3.If(z3.Or(z3.Extract(55, 55, base) != z3.Extract(54, 54, base),
                          z3.Extract(63, 56, base) != z3.Extract(63, 56, result)), poison, result)

    start = z3.BitVecVal(0x21ff_ffff_ffff_fffc, 64)
    old_poisoned = z3.BitVecVal(0x217f_ffff_ffff_fffc, 64)
    member = checked(start - 8, 8)
    index, other = z3.BitVecs("byte_index other_index", 64)
    bound = z3.ULT(index, 8)
    observed = checked(member, index)
    value = z3.BitVec("element", 64)
    low_to_high = [z3.Extract(8 * byte + 7, 8 * byte, value) for byte in range(8)]
    big_endian_transfer = list(reversed(low_to_high))
    cases = (
        [member != start],
        [bound, z3.ULT(index, 4), observed != start + index],
        [bound, z3.UGE(index, 4), observed != 0x2180_0000_0000_0000 + (index - 4)],
        [bound, z3.UGE(index, 4), z3.Extract(54, 54, observed) == z3.Extract(55, 55, observed)],
        [checked(old_poisoned, 4) == old_poisoned + 4],
        [bound, z3.ULT(other, 8), index != other, start + index == start + other],
        [z3.Concat(*reversed(low_to_high)) != value],
        [z3.Concat(*big_endian_transfer) != value],
    )
    for violation in cases:
        solver = z3.Solver()
        solver.add(*violation)
        assert solver.check() == z3.unsat
    return len(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("probe")
    args = parser.parse_args()
    verify_arm(args.archive)
    obligations = prove_units()
    subprocess.run([args.probe], check=True)
    print(f"Arm Mem byte fallback and AddressIncrement verified, {obligations} SMT obligations")
