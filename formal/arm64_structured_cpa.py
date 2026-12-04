#!/usr/bin/env python3
"""Check AdvSIMD AddressIncrement and AddressAdd against Arm ASL and native observations."""

import argparse
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

import z3

from arm64_tlbi_contracts import archive_member


MASK = (1 << 64) - 1
FORMS = {
    0x0CC27020: (8, "register"),
    0x0C827020: (8, "register"),
    0x0CC273E0: (8, "register"),
    0x0CDF7020: (8, 8),
    0x0C9F7020: (8, 8),
    0x0C407020: (8, None),
    0x0DDFE03F: (3, 3),
    0x0DFFC03F: (2, 2),
    0x0DC2E03F: (3, "register"),
    0x0DC20C20: (1, "register"),
    0x0D810C20: (1, "base"),
    0x0CC27420: (4, "register"),
    0x0C827420: (4, "register"),
}
HALFWORD_FORMS = {0x0CC27420, 0x0C827420}
BASES = (
    0x4000, 0x20FFFFFFFFFFFFF8, 0x20FFFFFFFFFFFFFE, 0x20FFFFFFFFFFFFFF,
    0x2100000000000000, 0x2040000000004000, 0x2080000000004000, MASK - 2,
)
INDICES = (0, 8, 1 << 56, -1 << 56, -9)


def verify_arm(isa):
    with tarfile.open(isa) as source:
        forms = [f"{op}{n}_advsimd_{shape}" for op, n, shape in
                 product(("ld", "st"), range(1, 5), ("mult", "sngl"))]
        forms.extend(f"ld{n}r_advsimd" for n in range(1, 5))
        for form in forms:
            page = ET.parse(archive_member(source, f"/{form}.xml"))
            operation = next(ps for ps in page.iter("ps") if ps.get("secttype") == "Operation")
            body = " ".join("".join(operation.find("pstext").itertext()).split())
            assert re.search(r"AddressIncrement\(address, \w+, accdesc\)", body), form
            assert body.index("AddressIncrement(") < body.index("Mem{") < body.index("AddressAdd("), form
            assert "AddressAdd(address, offs, accdesc)" in body, form
        shared = ET.parse(archive_member(source, "/shared_pseudocode.xml"))
        helpers = {ps.get("name", "").rsplit("/", 1)[-1]: "".join(ps.itertext())
                   for ps in shared.iter("ps")}
        checked = "PointerAddCheckAtEL(accdesc.el, result, base)"
        assert checked in helpers["AddressAdd"]
        increment = helpers["AddressIncrement"]
        assert increment.index("ConstrainUnpredictableBool(Unpredictable_CPACHECK)") < increment.index(checked)
        check = helpers["PointerCheckAtEL"]
        for term in ("base[55] != base[54]", "result[63:56] != base[63:56]",
                     "rv[63:55] = base[63:55]", "rv[54] = NOT(rv[55])", "EffectiveCPTA(el)"):
            assert term in check
    return len(forms)


def address_add(base, delta, enabled):
    summed = (base + delta) & MASK
    if enabled and ((base >> 55 ^ base >> 54) & 1 or base >> 56 != summed >> 56):
        summed = ((base >> 55) << 55) | (((~base >> 55) & 1) << 54) | (summed % (1 << 54))
    return summed


def expected(word, base, index, enabled, checked_increment):
    members, mode = FORMS[word]
    accesses = []
    member_bytes = 2 if word in HALFWORD_FORMS else 1
    for offset in range(0, members * member_bytes, member_bytes):
        raw = (base + offset) & MASK
        logical = address_add(base, offset, enabled and checked_increment)
        addresses = [logical]
        if enabled and checked_increment and logical % member_bytes:
            addresses.extend(address_add(logical, byte, True) for byte in range(1, member_bytes))
        fault = any((address >> 55 ^ address >> 54) & 1 for address in addresses)
        accesses.append(f"{offset}:{raw:016x}:{'fault' if fault else 'ok'}")
        if fault:
            return 0, "-", ";".join(accesses)
    delta = {"base": base, "register": index}.get(mode, mode)
    writeback = "-" if delta is None else f"{address_add(base, delta, enabled):016x}"
    return 1, writeback, ";".join(accesses)


def verify_compiled(probe, native):
    cases = {(word, base, index & MASK, flags) for word, base, index, flags in
             product(FORMS, BASES, INDICES, range(4))}
    cases.update(native)
    request = "".join(f"{word:08x} {base:016x} {index:016x} {flags}\n"
                      for word, base, index, flags in sorted(cases))
    run = subprocess.run([probe, "--cpa"], input=request, capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(run.stderr)
    compared = set()
    for row in run.stdout.splitlines():
        word, base, index, flags, status, writeback, events = row.split(",")
        case = (int(word, 16), int(base, 16), int(index, 16), int(flags))
        assert case in cases and case not in compared, row
        predicted = expected(*case[:3], case[3] & 1, case[3] & 2)
        assert (int(status), writeback, events) == predicted, (row, predicted)
        if case in native:
            assert int(writeback, 16) == native[case], row
        compared.add(case)
    assert compared == cases
    return len(compared)


def read_native(paths):
    observations = {}
    count = 0
    for path in paths:
        values = [int(value, 16) for value in re.findall(r"(?m)^([a-f0-9]{16})\r?$", path.read_text())]
        assert values and len(values) % (24 * 7) == 0, path
        for level, flag, base, delta, form, syndrome, updated in zip(*(iter(values),) * 7):
            assert level in (0, 1, 2) and flag in (0, 1) and form in range(3), path
            enabled = level == 2 and flag == 1
            assert syndrome == 0 and updated == address_add(base, delta, enabled), (path, values)
            word = (0x0CC27020, 0x0C827020, 0x0CC273E0)[form]
            observations[word, base, delta, int(enabled)] = updated
            count += 1
    return observations, count


def verify_native_bytes(paths):
    count = 0
    prefixes = set()
    base = 0x21FFFFFFFFFFFFFC
    poisoned = 0x2180000000000000
    lower = 0x2200000000000000
    for path in paths:
        values = [int(value, 16) for value in re.findall(r"(?m)^([a-f0-9]{16})\r?$", path.read_text())]
        assert values and len(values) % (14 * 10) == 0, path
        for level, flag, case, esr, far, updated, _, lane, high, low in zip(*(iter(values),) * 10):
            assert level in (0, 1, 2) and flag in (0, 1) and case in range(7), path
            enabled = level == 2 and flag == 1
            if case < 2 and not esr:
                assert far == 0 and updated == address_add(base, 8, enabled), path
                if case == 0:
                    assert lane == 0x8877665544332211 and (high, low) == (0x44332211, 0x88776655), path
                else:
                    assert (high, low) == (0xE4E3E2E1, 0xE8E7E6E5), path
            elif case == 2:
                assert esr == far == 0 and lane == 0x44332211A4A3A2A1, path
                assert updated == address_add(base - 4, 1 << 56, enabled), path
            else:
                if case < 2:
                    assert enabled, path
                store = case in (1, 4, 6)
                explicit_poison = case in (3, 4)
                assert esr >> 26 == 0x25 and bool(esr & 64) == store, path
                assert updated == (poisoned if explicit_poison else base), path
                assert far == (poisoned if case <= 4 else lower), path
                assert low == 0x88776655, path
                if case == 6:
                    prefixes.add(high)
            count += 1
    return count, prefixes


def verify_smt():
    base, delta, raw = z3.BitVecs("base delta raw", 64)
    effective, checked = z3.Bools("effective_cpta checked_increment")
    extract = z3.Extract

    def asl_add(original, increment, enabled):
        summed = original + increment
        prior = extract(55, 55, original) != extract(54, 54, original)
        carry = extract(63, 56, original) != extract(63, 56, summed)
        poisoned = z3.Concat(extract(63, 55, original), ~extract(55, 55, original), extract(53, 0, summed))
        return z3.If(z3.And(enabled, z3.Or(prior, carry)), poisoned, summed)

    # The concrete memory event carries the unchecked address and an offset.
    offset = z3.ZeroExt(56, z3.BitVec("member_offset", 8))
    logical = z3.If(checked, asl_add(raw - offset, offset, effective), raw)
    mismatch = extract(55, 55, base) != extract(54, 54, base)
    checked_update = asl_add(base, delta, effective)
    detects = z3.Or(mismatch, extract(63, 56, base + delta) != extract(63, 56, base))
    obligations = [
        z3.Implies(raw == base + offset, logical == asl_add(base, offset, z3.And(effective, checked))),
        z3.Implies(z3.Not(effective), checked_update == base + delta),
        z3.Implies(z3.And(effective, detects), extract(63, 55, checked_update) == extract(63, 55, base)),
        z3.Implies(z3.And(effective, detects), extract(55, 55, checked_update) != extract(54, 54, checked_update)),
        extract(53, 0, checked_update) == extract(53, 0, base + delta),
    ]
    for obligation in obligations:
        solver = z3.Solver()
        solver.add(z3.Not(obligation))
        assert solver.check() == z3.unsat
    return len(obligations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("native", nargs="*", type=Path)
    parser.add_argument("--native-byte", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    native, count = read_native(args.native)
    print(f"Arm XML pages: {verify_arm(args.isa)}")
    print(f"SMT obligations: {verify_smt()}")
    print(f"Compiled checked-lift cases: {verify_compiled(args.probe, native)}")
    print(f"Native post-index comparisons: {count}")
    byte_cases, prefixes = verify_native_bytes(args.native_byte)
    print(f"Native translated byte cases: {byte_cases}; faulting upper-page values: "
          + ", ".join(f"{word:08x}" for word in sorted(prefixes)))


if __name__ == "__main__":
    main()
