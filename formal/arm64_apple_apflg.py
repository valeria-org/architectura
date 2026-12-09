#!/usr/bin/env python3
"""Check Apple APFLG bit identities and optionally run the native dispatch probe."""

import argparse
from pathlib import Path
import re
import subprocess
import tarfile
from xml.etree import ElementTree

from z3 import (
    And, BitVec, BitVecVal, Bool, Concat, Extract, If, Solver, UGE, ULT, Xor,
    ZeroExt, unsat,
)


def verify(description, implementation, specification):
    solver = Solver()
    solver.add(implementation != specification)
    result = solver.check()
    assert result == unsat, (description, result, solver.model() if str(result) == "sat" else None)


def arithmetic(width):
    a = BitVec("a", width)
    b = BitVec("b", width)
    carry_or_borrow = BitVec("carry_or_borrow", 1)
    extra = ZeroExt(width - 1, carry_or_borrow)
    a4 = ZeroExt(1, Extract(3, 0, a))
    b4 = ZeroExt(1, Extract(3, 0, b))
    extra4 = ZeroExt(4, carry_or_borrow)
    total = a + b + extra
    diff = a - b - extra
    verify(f"W{width} addition adjust", Extract(4, 4, a ^ b ^ total) == 1,
           UGE(a4 + b4 + extra4, 16))
    verify(f"W{width} subtraction adjust", Extract(4, 4, a ^ b ^ diff) == 1,
           ULT(a4, b4 + extra4))


def parity_and_guard():
    result = BitVec("result", 8)
    bits = [Extract(bit, bit, result) for bit in range(8)]
    count = sum(ZeroExt(3, bit) for bit in bits)
    odd = False
    for bit in bits:
        odd = Xor(odd, bit == 1)
    verify("low-byte parity", Extract(0, 0, count) == 0, odd == False)

    saved = BitVec("old_pa", 2)
    produced = BitVec("new_pa", 2)
    enabled = Bool("effective_actlr_enapflg")
    condition = Bool("ccmp_condition")
    selected = If(And(enabled, condition), produced, saved)
    verify("false CCMP or disabled APFLG preserves P/A", selected,
           If(enabled, If(condition, produced, saved), saved))


def pack_nzcv():
    standard = BitVec("standard_nzcv", 64)
    flags = BitVec("apple_pa", 2)
    enabled = Bool("effective_actlr_enapflg")
    masked = standard & BitVecVal(0xfffffffff3ffffff, 64)
    word = masked | If(enabled, ZeroExt(62, flags) << 26, BitVecVal(0, 64))
    verify("MRS preserves N/Z/C/V", Extract(31, 28, word), Extract(31, 28, standard))
    verify("MRS Apple view", Extract(27, 26, word), If(enabled, flags, BitVecVal(0, 2)))
    verify("MRS preserves other bits (upper)", Extract(63, 28, word), Extract(63, 28, standard))
    verify("MRS preserves other bits (lower)", Extract(25, 0, word), Extract(25, 0, standard))
    verify("MSR extracts P/A", Extract(1, 0, standard >> 26), Extract(27, 26, standard))


def flagm2():
    nzcv = BitVec("input_nzcv", 4)
    zcv = Extract(2, 0, nzcv)
    z, c, v = (Extract(bit, bit, zcv) for bit in (2, 1, 0))
    zero = BitVecVal(0, 1)
    saved = BitVec("flagm2_input_pa", 2)
    capable = Bool("aidr_apflg")
    enabled = Bool("effective_actlr_enapflg")
    updated = If(capable, If(enabled, BitVecVal(0, 2), saved), saved)
    preserve_mask = If(And(capable, enabled), BitVecVal(0, 2), BitVecVal(3, 2))
    for name, ordinary, table in (
        ("AXFLAG", Concat(zero, z | v, c & ~v, zero), (0, 4, 2, 4, 4, 4, 6, 4)),
        ("XAFLAG", Concat(~c & ~z, z & c, z | c, ~c & z), (8, 8, 2, 2, 3, 3, 6, 6)),
    ):
        expected = BitVecVal(table[0], 4)
        for value, converted in enumerate(table[1:], 1):
            expected = If(zcv == value, BitVecVal(converted, 4), expected)
        verify(f"{name} NZCV conversion and guarded P/A clear",
               Concat(ordinary, updated), Concat(expected, saved & preserve_mask))


def check_flagm2_xml(path):
    with tarfile.open(path) as archive:
        for name, expected in (("axflag", 0xd500405f), ("xaflag", 0xd500403f)):
            with archive.extractfile(f"ISA_A64_xml_A_profile-2026-09/{name}.xml") as file:
                root = ElementTree.parse(file).getroot()
            word = 0
            for box in root.findall(".//regdiagram/box"):
                width = int(box.get("width", "1"))
                # The canonical word uses the specified value of parenthesized bits.
                digits = "".join(
                    (cell.text or "").strip().strip("()") * int(cell.get("colspan", "1"))
                    for cell in box.findall("c")
                )
                assert len(digits) == width, (name, box.attrib, digits)
                word |= int(digits, 2) << (int(box.get("hibit")) + 1 - width)
            assert word == expected, (name, hex(word), hex(expected))
            decode = root.find(".//pstext[@section='Decode']")
            assert "if !IsFeatureImplemented(FEAT_FlagM2) then EndOfDecode(Decode_UNDEF)" in (
                "".join(decode.itertext())
            ), name
    print("Arm 2026-09 ISA XML confirms AXFLAG/XAFLAG canonical words and FlagM2 gating")


def saved_flags():
    flags = BitVec("interrupted_pa", 2)
    handler = BitVec("handler_pa", 2)
    bank1, bank2 = (BitVec(f"old_aspsr_el{el}", 64) for el in (1, 2))
    el2 = Bool("physical_bank_is_el2")
    bank_mask = BitVecVal(6, 64)
    pack = lambda bank: (bank & ~bank_mask) | (ZeroExt(62, flags) << 1)
    saved1 = If(el2, bank1, pack(bank1))
    saved2 = If(el2, pack(bank2), bank2)
    selected = If(el2, saved2, saved1)
    original = If(el2, bank2, bank1)
    verify("save writes just the selected ASPSR bank",
           If(el2, saved1, saved2), If(el2, bank1, bank2))
    verify("P/A save uses ASPSR bits 2:1",
           selected, Concat(Extract(63, 3, original), flags, Extract(0, 0, original)))
    verify("legal ERET restores the selected saved flags",
           Extract(1, 0, (selected & bank_mask) >> 1), flags)
    verify("an intervening exception overwrites just the same bank's saved P/A",
           (selected & ~bank_mask) | (ZeroExt(62, handler) << 1),
           Concat(Extract(63, 3, original), handler, Extract(0, 0, original)))
    print("4 Apple ASPSR bank and save/restore obligations proved")


def check_aspsr_words(isa_xml, header):
    source = header.read_text(encoding="utf-8")
    assert re.search(r"#define\s+ASPSR_APPLE_PF_SHIFT\s+1\b", source)
    expected = {"EL1": (0xd53ef860, 0xd51ef860),
                "EL12": (0xd53efce0, 0xd51efce0),
                "EL2": (0xd53ef8c0, 0xd51ef8c0)}
    with tarfile.open(isa_xml) as archive:
        for index, name in enumerate(("mrs", "msr_reg")):
            with archive.extractfile(f"ISA_A64_xml_A_profile-2026-09/{name}.xml") as file:
                root = ElementTree.parse(file).getroot()
            prefix = 0
            fields = {}
            for box in root.findall(".//regdiagram/box"):
                width = int(box.get("width", "1"))
                shift = int(box.get("hibit")) + 1 - width
                digits = "".join(cell.text or "" for cell in box.findall("c"))
                if digits and set(digits) <= {"0", "1"}:
                    prefix |= int(digits, 2) << shift
                else:
                    fields[box.get("name")] = (width, shift)
            for bank, words in expected.items():
                match = re.search(rf"SYS_IMP_APL_ASPSR_{bank}\s+sys_reg\(([^)]*)\)", source)
                assert match is not None, bank
                op0, op1, crn, crm, op2 = map(int, match.group(1).split(","))
                assert op0 in (2, 3)
                word = prefix
                for field, value in zip(("o0", "op1", "CRn", "CRm", "op2", "Rt"),
                                        (op0 & 1, op1, crn, crm, op2, 0)):
                    width, shift = fields[field]
                    assert 0 <= value < 1 << width
                    word |= value << shift
                assert word == words[index], (bank, name, hex(word))
    print("Arm ISA XML and pinned Aurora header confirm ASPSR_EL1/EL12/EL2 MRS/MSR encodings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, help="run the built checked-lift probe")
    parser.add_argument("--isa-xml", type=Path, help="check the Arm 2026-09 A64 ISA XML archive")
    parser.add_argument("--aspsr-header", type=Path, help="pinned Aurora apple_cpufeature.h")
    parser.add_argument("--exception-native", type=Path, help="run the built exception transition probe")
    args = parser.parse_args()
    if args.aspsr_header and not args.isa_xml:
        parser.error("--aspsr-header requires --isa-xml")
    for width in (32, 64):
        arithmetic(width)
    parity_and_guard()
    pack_nzcv()
    flagm2()
    print("13 Apple APFLG bit and guard obligations proved")
    saved_flags()
    if args.isa_xml:
        check_flagm2_xml(args.isa_xml)
    if args.aspsr_header:
        check_aspsr_words(args.isa_xml, args.aspsr_header)
    if args.native:
        subprocess.run([str(args.native.resolve())], check=True)
    if args.exception_native:
        result = subprocess.run([str(args.exception_native.resolve())], check=True, capture_output=True, text=True)
        expected = "Apple APFLG EL1/EL2 save and restore, ASPSR access, alias and TIDCP passed"
        assert expected in result.stdout.splitlines(), result.stdout
        print(result.stdout.strip())


if __name__ == "__main__":
    main()
