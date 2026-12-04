#!/usr/bin/env python3
"""Verify A64 checked pointer arithmetic and observe platform CPA levels."""

import argparse
import csv
from itertools import product
import pathlib
import re
import tarfile
import xml.etree.ElementTree as ET

import z3

from arm64_tlbi_contracts import archive_member


MASK = (1 << 64) - 1
DATA = (
    (0x20FFFFFFFFFFFFF8, 8, 0x20FFFFFFFFFFFFF8),
    (0x2000000000000000, 1, 0x2000000000000000),
    (0x8000000000000000, 2, 0x2000000000004000),
    (0x2040000000004000, 3, 0x2080000000004000),
    (3, -7 & MASK, 0x2000000000004000),
)
ADDRESSES = (
    (0x20FFFFFFFFFFFFFF, 1),
    (0x2000000000000000, -1),
    (0x2040000000004000, 0),
    (0x2000000000004000, 8),
)
LEVELS = (0, 1, 2)
SCTLR_ELX = (0, 1, 4, 5)


def read_arm(isa, registers):
    with tarfile.open(isa) as archive:
        shared = ET.parse(archive_member(archive, "/shared_pseudocode.xml"))
        helper = {e.attrib["name"].rsplit("/", 1)[-1]: "".join(e.itertext())
                  for e in shared.iter("ps") if e.get("name")}
        check = helper["PointerCheckAtEL"]
        for expression in ("base[55] != base[54]", "result[63:56] != base[63:56]",
                           "rv[63:55] = base[63:55]", "rv[54] = NOT(rv[55])",
                           "EffectiveCPTA(el)", "EffectiveCPTM(el)"):
            assert expression in check
        assert "PointerAddCheckAtEL(accdesc.el, result, base)" in helper["AddressAdd"]
        for control in ("EffectiveCPTA", "EffectiveCPTM"):
            assert all(x in helper[control] for x in ("FEAT_CPA2", "Halted()", "CPT", "TranslationRegime"))
        assert "EffectiveCPTA(el) == '0'" in helper["EffectiveCPTM"]
        assert all(text in helper["Z"] for text in
                   ("Unpredictable_SVEZEROUPPER", "ZeroExtend{MAX_VL}(value)", "[width-1:0] = value"))
        for form in ("addpt", "subpt", "maddpt", "msubpt", "addpt_z_zz", "subpt_z_zz",
                     "addpt_z_p_zz", "subpt_z_p_zz", "madpt_z_zzz", "mlapt_z_zzz"):
            page = ET.parse(archive_member(archive, f"/{form}.xml"))
            operation = "\n".join("".join(e.itertext()) for e in page.iter("pstext"))
            assert "FEAT_CPA" in operation
            assert ("PointerMultiplyAddCheck" if "m" in form else "PointerAddCheck") in operation
            if "_z_" in form:
                assert "CheckNonStreamingSVEEnabled()" in operation
            if "_p_" in form:
                assert "ActivePredicateElement" in operation
        for form in ("ldapur_fpsimd", "stlur_fpsimd"):
            page = ET.parse(archive_member(archive, f"/{form}.xml"))
            assert any("AddressAdd(address, offset, accdesc)" in "".join(e.itertext())
                       for e in page.iter("pstext"))
    with tarfile.open(registers) as archive:
        isar = ET.parse(archive_member(archive, "/AArch64-id_aa64isar3_el1.xml"))
        cpa = isar.find(".//field[field_name='CPA']")
        assert (cpa.findtext("field_lsb"), cpa.findtext("field_msb")) == ("0", "3")
        assert [e.text for e in cpa.iter("field_value")] == ["0b0000", "0b0001", "0b0010"]
        for el in (1, 2, 3):
            sctlr = ET.parse(archive_member(archive, f"/AArch64-sctlr2_el{el}.xml"))
            fields = {"CPTA": "9", "CPTM": "11"}
            if el != 3:
                fields.update(CPTA0="10", CPTM0="12")
            for name, bit in fields.items():
                assert sctlr.findtext(f".//field[field_name='{name}']/field_lsb") == bit
        esr = ET.parse(archive_member(archive, "/AArch64-esr_el1.xml"))
        dfsc = (e for e in esr.iter("field") if e.findtext("field_name") == "DFSC")
        assert any("Address size fault, level 0" in "".join(e.itertext()) for e in dfsc)
        assert any(e.findtext("field_name") == "WnR" and e.findtext("field_lsb") == "6"
                   for e in esr.iter("field"))


def controls(level, fields, flags):
    if level not in LEVELS:
        return -1
    privileged, user = fields & 5, fields >> 1 & 5
    selected = user if flags & 1 else privileged
    if level != 2 or flags & 2 or not selected & 1:
        return 0
    return 3 if selected & 4 else 1


def checked(result, base, enable, product_overflow=False):
    result &= MASK
    top = result >> 56
    base_top = base >> 56
    p55, p54 = (base >> 55) & 1, (base >> 54) & 1
    if (enable & 1 and (top != base_top or p55 != p54)) or (enable & 2 and product_overflow):
        return (base >> 55 << 55) + ((1 - p55) << 54) + (result % (1 << 54))
    return result


def signed(value):
    return value - (1 << 64) if value >> 63 else value


def registers(level, fields, data, form, vl):
    a, b, c = DATA[data]
    old = c if form == 9 else a
    # ConcreteEnvironment selects zero for SVEZEROUPPER, which preserves
    # storage above the current VL. Arm also permits zeroing that storage.
    upper = old if vl < 2048 else 0
    enabled = controls(level, fields, 0)
    if not level:
        if form < 4:
            return "aarch64.undefined_instruction", 0x9999, 0, 0, 0
        return "aarch64.undefined_instruction", old, old, old, upper
    if form in (2, 3, 8, 9):
        x, y, base = (a, b, c)
        p = signed(x) * signed(y)
        offset = -p if form == 3 else p
        value = checked(base + offset, base, enabled, not -(1 << 63) <= p < (1 << 63))
    else:
        offset = b << 3 if form < 2 else b
        if form in (1, 5, 7):
            offset = -offset
        value = checked(a + offset, a, enabled)
    if form < 4:
        return "-", value, 0, 0, 0
    other = a if form in (6, 7) else value
    return "-", value, other, other, upper


def check_compiled(compiled):
    observed = {"controls": {}, "decode": {}, "address": {}, "register": {}}
    for kind, *row in csv.reader(compiled):
        if kind == "controls":
            level, fields, flags, value = map(int, row)
            key = level, fields, flags
            expected = controls(*key)
        elif kind == "decode":
            level, form, value = map(int, row)
            key = level, form
            expected = int(level in (1, 2))
        elif kind == "address":
            level, fields, flags, base, offset, load, value = row
            key = int(level), int(fields), int(flags), int(base, 16), int(offset), int(load)
            value = int(value, 16)
            expected = checked(key[3] + key[4], key[3], controls(*key[:3]))
        elif kind == "register":
            key = tuple(map(int, row[:5]))
            value = row[5], *[int(v, 16) for v in row[6:]]
            expected = registers(*key)
        else:
            raise ValueError(f"unknown observation {kind}")
        assert key not in observed[kind]
        assert value == expected, (kind, key, value, expected)
        observed[kind][key] = value
    assert set(observed["controls"]) == set(product(range(16), range(16), range(4)))
    assert set(observed["decode"]) == set(product(LEVELS, range(10)))
    assert set(observed["address"]) == {(*config, *address, load) for config, address, load in
                                        product(product(LEVELS, range(16), range(4)), ADDRESSES, range(2))}
    assert set(observed["register"]) == {(*config, vl) for config in
                                         product(LEVELS, SCTLR_ELX, range(len(DATA)), range(10))
                                         for vl in ((128,) if config[3] < 4 else (128, 256, 2048))}
    return observed


def verify(observed):
    raw, base = z3.BitVecs("cpa_raw cpa_base", 64)
    wide = z3.BitVec("cpa_wide_product", 128)
    addition, multiply = z3.Bools("cpa_addition cpa_multiply")
    overflow = wide != z3.SignExt(64, z3.Extract(63, 0, wide))
    changed = z3.Extract(63, 56, raw) != z3.Extract(63, 56, base)
    p55, p54 = z3.Extract(55, 55, base), z3.Extract(54, 54, base)
    detect = z3.Or(z3.And(addition, z3.Or(changed, p55 != p54)), z3.And(multiply, overflow))
    marked = z3.Concat(z3.Extract(63, 55, base), ~p55, z3.Extract(53, 0, raw))
    result = z3.If(detect, marked, raw)
    solver = z3.Solver()
    solver.add(z3.Implies(multiply, addition))
    obligations = [
        z3.And(z3.Not(addition), result != raw),
        z3.And(z3.Not(detect), result != raw),
        z3.And(detect, z3.Extract(63, 55, result) != z3.Extract(63, 55, base)),
        z3.And(detect, z3.Extract(54, 54, result) == z3.Extract(55, 55, result)),
        z3.Extract(53, 0, result) != z3.Extract(53, 0, raw),
        overflow != z3.Or(wide < -(1 << 63), wide >= (1 << 63)),
    ]
    for obligation in obligations:
        assert solver.check(obligation) == z3.unsat

    # Refute a difference between the emitted memory addresses and the Arm
    # equation for every observed control combination and boundary operand.
    cases = []
    for (level, fields, flags, address, offset, _), output in observed["address"].items():
        enable = observed["controls"][level, fields, flags] & 1 != 0
        cases.append(z3.And(addition == enable, z3.Not(multiply), base == address,
                            raw == (address + offset) & MASK, result != output))
    assert solver.check(z3.Or(cases)) == z3.unsat
    return len(obligations) + 1


def emulator_cases(numbers, expected_level, compiled, memory):
    level, sve, *rows = numbers
    assert level == expected_level and sve == 1, (level, sve)
    combinations = [(fields, case, form) for fields in SCTLR_ELX
                    for cases, forms in [(range(len(DATA)), range(10)),
                                         (range(len(ADDRESSES)), range(10, 12) if memory else ())]
                    for case, form in product(cases, forms)]
    assert len(rows) == 6 * len(combinations)
    for (fields, data, form), start in zip(combinations, range(0, len(rows), 6), strict=True):
        index, flags, opcode, esr, low, high = rows[start:start + 6]
        assert (index, flags, opcode) == (data, fields, form)
        if form >= 10:
            load = form - 10
            address = compiled["address"][level, fields, 0, *ADDRESSES[data], load]
            assert (esr, low, high) == (0x96000000 | ((1 - load) << 6), address, 0), (
                level, fields, form, data, hex(esr), hex(low), hex(address))
        else:
            fault, lo, hi, _, _ = compiled["register"][level, fields, data, form, 128]
            assert (esr, low, high) == (0 if fault == "-" else 1 << 25, lo, hi), (
                level, fields, form, data, [hex(x) for x in (esr, low, high, lo, hi)])
    return len(combinations)


def emulator_numbers(text):
    return [int(line, 16) for line in text.splitlines() if re.fullmatch(r"[0-9a-f]{16}", line)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_xml")
    parser.add_argument("sysreg_xml")
    parser.add_argument("compiled", type=argparse.FileType("r", encoding="utf-8-sig"))
    parser.add_argument("--qemu", type=pathlib.Path)
    parser.add_argument("--fvp", type=pathlib.Path)
    args = parser.parse_args()
    read_arm(args.isa_xml, args.sysreg_xml)
    compiled = check_compiled(args.compiled)
    print("Verified", ", ".join(f"{len(values)} {kind} observations" for kind, values in compiled.items()))
    print(f"Z3 discharged {verify(compiled)} checked-pointer obligations")
    if args.qemu:
        count = emulator_cases(emulator_numbers(args.qemu.read_text(errors="replace")), 0, compiled, False)
        print(f"QEMU matched {count} instruction observations at level 0")
    if args.fvp:
        sections = re.split(r"^CPA_LEVEL=(\d+)$", args.fvp.read_text(errors="replace"), flags=re.M)
        assert list(map(int, sections[1::2])) == list(LEVELS)
        for level, section in zip(sections[1::2], sections[2::2], strict=True):
            count = emulator_cases(emulator_numbers(section), int(level), compiled, True)
            print(f"Arm FVP matched {count} register and fault-address observations at level {level}")


if __name__ == "__main__":
    main()
