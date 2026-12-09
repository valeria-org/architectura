#!/usr/bin/env python3
"""Verify the Apple AFPCR_EL0 selector, access relations, and Arm trap syndrome."""

import argparse
from pathlib import Path
import re
import subprocess
import tarfile
from xml.etree import ElementTree

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, Not, Or, Solver, ULE, ZeroExt, unsat


ROOT = "ISA_A64_xml_A_profile-2026-09"
MRS = 0xd53ef2a0
MSR = 0xd51ef2a0


def verify_sources(isa_xml, xnu, aurora):
    xnu_text = xnu.read_text(encoding="utf-8")
    assert re.search(r"#define\s+ACTLR_EL1_EnAFP\s+\(1ULL\s*<<\s*5\)", xnu_text)
    aurora_text = aurora.read_text(encoding="utf-8")
    for label, bit in (("AIDR_APPLE_AFP_SHIFT", 23), ("ACTLR_APPLE_AFP_SHIFT", 5)):
        assert re.search(rf"#define\s+{label}\s+{bit}\b", aurora_text)
    for label, bit in (("AFPCR_APPLE_DAZ", 0), ("AFPCR_APPLE_FTZ", 1)):
        assert re.search(rf"#define\s+{label}\s+BIT\({bit}\)", aurora_text)
    selector = re.search(
        r"#define\s+SYS_IMP_APL_AFPCR_EL0\s+sys_reg\(([^)]*)\)", aurora_text
    )
    op0, op1, crn, crm, op2 = map(int, selector[1].split(","))
    assert op0 in (2, 3)
    fields = {"o0": op0 - 2, "op1": op1, "CRn": crn, "CRm": crm, "op2": op2}
    with tarfile.open(isa_xml) as archive:
        for mnemonic, base in (("mrs", MRS), ("msr_reg", MSR)):
            with archive.extractfile(f"{ROOT}/{mnemonic}.xml") as file:
                root = ElementTree.parse(file)
            diagram = root.find(".//regdiagram")
            for rt in range(32):
                word = 0
                for box in diagram.findall("box"):
                    width = int(box.get("width", "1"))
                    low = int(box.get("hibit")) + 1 - width
                    name = box.get("name")
                    if name == "Rt":
                        value = rt
                    elif name in fields:
                        value = fields[name]
                    else:
                        digits = "".join((cell.text or "").strip() for cell in box.findall("c"))
                        assert len(digits) == width, (name, width, digits)
                        value = int(digits, 2)
                    word |= value << low
                assert word == base | rt, (mnemonic, rt, hex(word))

        with archive.extractfile(f"{ROOT}/shared_pseudocode.xml") as file:
            root = ElementTree.parse(file)
        helper = next(
            "".join(entry.find("pstext").itertext())
            for entry in root.findall(".//ps")
            if entry.get("name").endswith("/AArch64_SystemAccessTrapSyndrome")
        )
        ec18 = helper.split("when 0x18", 1)[1].split("when 0x19", 1)[0]
        for target, source in (
            ("21:20", "20:19"), ("19:17", "7:5"), ("16:14", "18:16"),
            ("13:10", "15:12"), ("9:5", "4:0"), ("4:1", "11:8"), ("0", "21"),
        ):
            assert re.search(rf"iss\[{target}\]\s*= instr\[{source}\]", ec18), (target, source)
    print("Arm September 2026 ISA XML and pinned Apple/Aurora sources confirm 64 words and EC=0x18 ISS")


def verify_model():
    capable = Bool("aidr_has_apple_afp")
    enabled = Bool("effective_enafp")
    resolved_trap = Bool("guest_resolved_tidcp_trap")
    local = Bool("local_m2_el0_profile")
    read = Bool("mrs")
    rt = BitVec("rt", 5)
    value = BitVec("gpr_source", 64)
    source = If(rt == 31, BitVecVal(0, 64), value)
    before = BitVec("old_afpcr", 2)
    el = BitVec("current_el", 2)

    access = And(capable, local, Not(resolved_trap), el == 0)
    undef = And(access, Not(enabled))
    trapped = And(capable, resolved_trap, Or(el == 0, el == 1))
    writes_cell = And(access, enabled, Not(read))
    writes_gpr = And(access, enabled, read, rt != 31)
    after = If(writes_cell, Extract(1, 0, source), before)
    readout = ZeroExt(62, before)

    direction = If(read, BitVecVal(1, 32), BitVecVal(0, 32))
    raw = BitVecVal(MSR, 32) | (direction << 21) | ZeroExt(27, rt)
    esr = (
        BitVecVal(0x62000000, 32)
        | (ZeroExt(30, Extract(20, 19, raw)) << 20)
        | (ZeroExt(29, Extract(7, 5, raw)) << 17)
        | (ZeroExt(29, Extract(18, 16, raw)) << 14)
        | (ZeroExt(28, Extract(15, 12, raw)) << 10)
        | (ZeroExt(27, Extract(4, 0, raw)) << 5)
        | (ZeroExt(28, Extract(11, 8, raw)) << 1)
        | ZeroExt(31, Extract(21, 21, raw))
    )
    claims = (
        Implies(writes_cell, ZeroExt(62, after) == (source & 3)),
        Implies(Not(writes_cell), after == before),
        Implies(writes_gpr, Extract(63, 2, readout) == 0),
        Implies(writes_gpr, Extract(1, 0, readout) == before),
        Implies(And(writes_cell, rt == 31), after == 0),
        Implies(And(access, enabled, read, rt == 31), Not(writes_gpr)),
        Implies(Or(undef, trapped), And(Not(writes_gpr), after == before)),
        Implies(Not(capable), Not(Or(undef, trapped, writes_cell, writes_gpr))),
        Implies(el != 0, And(Not(writes_cell), Not(writes_gpr))),
        Implies(trapped, ULE(el, 1)),
        esr == (BitVecVal(0x623bbc04, 32) | (ZeroExt(27, rt) << 5) | direction),
    )
    for claim in claims:
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim
    print(f"{len(claims)} SMT obligations about AFPCR masking, faults, XZR, and trap syndrome")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive", type=Path)
    parser.add_argument("--xnu-header", type=Path, required=True)
    parser.add_argument("--aurora-header", type=Path, required=True)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    verify_sources(args.isa_archive, args.xnu_header, args.aurora_header)
    verify_model()
    if args.native:
        subprocess.run([str(args.native.resolve())], check=True)


if __name__ == "__main__":
    main()
