#!/usr/bin/env python3
"""Check September 2026 GCS control access, masks and trap priority."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
import tarfile
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, Int, Not, Or, Solver, ZeroExt, unsat

SYSREG_ROOT = "SysReg_xml_A_profile-2026-09"


def compact(element):
    return " ".join("".join(element.itertext()).split())


def ordered(text, *tokens):
    start = 0
    for token in tokens:
        start = text.index(token, start) + len(token)


def verify_arm(archive_path):
    masks = {0: 0x721, 1: 0x361, 2: 0x361, 3: 0x361}
    common = {"PCRSEL": 0, "RVCHKEN": 5, "PUSHMEn": 8, "STREn": 9}
    names = {0: "GCSCRE0_EL1", 1: "GCSCR_EL1", 2: "GCSCR_EL2", 3: "GCSCR_EL3", 12: "GCSCR_EL12"}
    with tarfile.open(archive_path, "r:*") as archive:
        for bank, op1, op2 in ((0, 0, 2), (1, 0, 0), (2, 4, 0), (3, 6, 0), (12, 5, 0)):
            register = names[bank]
            physical = 1 if bank == 12 else bank
            xml = ET.parse(archive.extractfile(f"{SYSREG_ROOT}/AArch64-{names[physical].lower()}.xml"))
            fields = xml.findall(".//field")
            bits = {field.findtext("field_name"): int(field.findtext("field_lsb")) for field in fields
                    if field.findtext("field_name")}
            assert bits == common | ({"nTR": 10} if physical == 0 else {"EXLOCKEN": 6})
            assert sum(1 << bit for bit in bits.values()) == masks[physical]
            for field in fields:
                if field.findtext("field_name") is None:
                    assert "RES0" in compact(field)
            for read in (False, True):
                mnemonic = f"MRS <Xt>, {register}" if read else f"MSR {register}, <Xt>"
                matches = [node for node in xml.findall(".//access_mechanism")
                           if node.findtext("encoding/access_instruction") == mnemonic]
                assert len(matches) == 1, (bank, read)
                node, = matches
                encoding = {item.attrib["n"]: int(item.attrib["v"], 2) for item in node.findall("encoding/enc")}
                assert encoding == {"op0": 3, "op1": op1, "CRn": 2, "CRm": 5, "op2": op2}
                operation = compact(node.find("access_permission"))
                assert "IsFeatureImplemented(FEAT_GCS)" in operation
                fgt = "HFGRTR_EL2()" if read else "HFGWTR_EL2()"
                if bank == 0:
                    ordered(operation, "EL3SDDUndefPriority()", "PSTATE.EL == EL0", "Undefined()", "PSTATE.EL == EL1",
                            fgt + ".nGCS_EL0", "SystemAccessTrap(EL2", "EL3SDDUndef()", "GCSCRE0_EL1()",
                            "PSTATE.EL == EL2", "EL3SDDUndef()", "GCSCRE0_EL1()", "PSTATE.EL == EL3", "GCSCRE0_EL1()")
                    assert all(token not in operation for token in ("NVMem", "nTR", "ELIsInHost"))
                elif bank == 1:
                    ordered(operation, "EL3SDDUndefPriority()", "PSTATE.EL == EL1", fgt + ".nGCS_EL1",
                            "EL3SDDUndef()", "IN {'111'}", "NVMem(0x8D0)", "GCSCR_EL1()", "PSTATE.EL == EL2",
                            "EL3SDDUndef()", "ELIsInHost(EL2)", "GCSCR_EL2()", "GCSCR_EL1()")
                elif bank == 2:
                    ordered(operation, "PSTATE.EL == EL2 && EL3SDDUndefPriority()", "PSTATE.EL == EL0",
                            "PSTATE.EL == EL1", "IN {'xx1'}", "SystemAccessTrap(EL2, 0x18)", "PSTATE.EL == EL2",
                            "EL3SDDUndef()", "GCSCR_EL2()")
                elif bank == 12:
                    assert "FEAT_VHE" in compact(node.find("access_condition"))
                    ordered(operation, "PSTATE.EL == EL2 && EL3SDDUndefPriority()", "PSTATE.EL == EL1", "== '101'",
                            "NVMem(0x8D0)", "IN {'xx1'}", "SystemAccessTrap(EL2, 0x18)", "PSTATE.EL == EL2",
                            "ELIsInHost(EL2)", "EL3SDDUndef()", "GCSCR_EL1()", "PSTATE.EL == EL3", "ELIsInHost(EL2)")
                elif read:
                    assert "HaveEL(EL3)" in operation and "SystemAccessTrap" not in operation
                else:
                    ordered(operation, "HaveEL(EL3)", "PSTATE.EL == EL3", "FGWTE3_EL3().GCSCR_EL3",
                            "SystemAccessTrap(EL3, 0x18)", "GCSCR_EL3()")
        fgwte = ET.parse(archive.extractfile(f"{SYSREG_ROOT}/AArch64-fgwte3_el3.xml"))
        gates = {field.findtext("field_name"): field.findtext("field_lsb") for field in fgwte.findall(".//field")}
        assert gates["GCSCR_EL3"] == "5" and gates["GCSPR_EL3"] == "6"


def verify_model():
    bank, el, nv, scr = (Int(name) for name in ("bank", "el", "nv", "scr"))
    read, has_el3, implemented, vhe, host2, fgt_r0, fgt_w0, fgt_r1, fgt_w1, fgw3 = (
        Bool(name) for name in ("read", "has_el3", "gcs", "vhe", "host2", "fgt_read0", "fgt_write0",
                                 "fgt_read1", "fgt_write1", "fgw3"))
    undef, c0, c1, c2, c3, trap2, trap3, nvmem = range(8)
    early = If(Or(bank == 0, bank == 1), Or(el == 1, el == 2), And(Or(bank == 2, bank == 12), el == 2))
    allowed = And(implemented, el != 0, Or(bank != 12, vhe), Not(And(has_el3, scr == 3, early)))

    def gate(outcome):
        return If(Or(Not(has_el3), scr == 0), outcome, If(scr == 1, trap3, undef))

    nv_odd = Or(nv == 1, nv == 3, nv == 5, nv == 7)
    fgt0 = If(read, fgt_r0, fgt_w0)
    fgt1 = If(read, fgt_r1, fgt_w1)
    r0 = If(el == 1, If(fgt0, trap2, gate(c0)), If(el == 2, gate(c0), c0))
    r1 = If(el == 1, If(fgt1, trap2, gate(If(nv == 7, nvmem, c1))),
            If(el == 2, gate(If(And(vhe, host2), c2, c1)), c1))
    r2 = If(el == 1, If(nv_odd, trap2, undef), If(el == 2, gate(c2), c2))
    r3 = If(And(el == 3, has_el3), If(And(Not(read), fgw3), trap3, c3), undef)
    r12 = If(el == 1, If(nv == 5, nvmem, If(nv_odd, trap2, undef)),
            If(Not(host2), undef, If(el == 2, gate(c1), c1)))
    result = If(allowed, If(bank == 0, r0, If(bank == 1, r1, If(bank == 2, r2, If(bank == 3, r3, r12)))), undef)
    cases = [
        Implies(Or(Not(implemented), el == 0, And(bank == 12, Not(vhe))), result == undef),
        Implies(And(allowed, bank == 0, el == 1, fgt0), result == trap2),
        Implies(And(allowed, bank == 0, el == 1, Not(fgt0), nv == 7), result == gate(c0)),
        Implies(And(allowed, bank == 0, el == 2, vhe, host2), result == gate(c0)),
        Implies(And(allowed, bank == 1, el == 1, fgt1), result == trap2),
        Implies(And(implemented, bank == 1, el == 1, fgt1, has_el3, scr == 3), result == undef),
        Implies(And(allowed, bank == 1, el == 1, Not(fgt1), nv == 7), result == gate(nvmem)),
        Implies(And(allowed, bank == 1, el == 2, vhe, host2), result == gate(c2)),
        Implies(And(allowed, bank == 2, el == 1, nv_odd), result == trap2),
        Implies(And(allowed, bank == 12, el == 1, nv == 5), result == nvmem),
        Implies(And(allowed, bank == 12, el == 1, nv == 7), result == trap2),
        Implies(And(allowed, bank == 12, el == 2, host2), result == gate(c1)),
        Implies(And(allowed, bank == 12, el == 3, host2), result == c1),
        Implies(And(allowed, bank == 3, el == 3, has_el3, read, fgw3), result == c3),
        Implies(And(allowed, bank == 3, el == 3, has_el3, Not(read), fgw3), result == trap3),
    ]
    raw, rt = BitVec("input_control", 64), BitVec("rt", 5)
    el0_mask = BitVecVal(0x721, 64)
    privileged_mask = BitVecVal(0x361, 64)
    normalized0, normalizedx = raw & el0_mask, raw & privileged_mask
    word = BitVecVal(0xd5182540, 32) | If(read, BitVecVal(1 << 21, 32), BitVecVal(0, 32)) | ZeroExt(27, rt)
    syndrome = BitVecVal(0x6234080a, 32) | (ZeroExt(27, Extract(4, 0, word)) << 5) | ZeroExt(31, Extract(21, 21, word))
    cases.extend((normalized0 & ~el0_mask == 0, normalizedx & ~privileged_mask == 0,
                  Extract(10, 10, normalized0) == Extract(10, 10, raw), Extract(6, 6, normalized0) == 0,
                  Extract(10, 10, normalizedx) == 0, Extract(6, 6, normalizedx) == Extract(6, 6, raw),
                  Extract(9, 5, syndrome) == rt,
                  Extract(0, 0, syndrome) == If(read, BitVecVal(1, 1), BitVecVal(0, 1))))
    for case in cases:
        solver = Solver()
        solver.add(el >= 0, el <= 3, scr >= 0, scr <= 3, Not(case))
        assert solver.check() == unsat, (case, solver)
    print(f"{len(cases)} SMT implications about GCSCR/GCSCRE0 bank selection, masks, Rt, direction and priorities")


def verify_live_controls(archive_path):
    root = "ISA_A64_xml_A_profile-2026-09"
    with tarfile.open(archive_path, "r:*") as archive:
        shared = ET.parse(archive.extractfile(f"{root}/shared_pseudocode.xml"))
        isb = ET.parse(archive.extractfile(f"{root}/isb.xml"))
    functions = {ps.get("name").rsplit("/", 1)[-1]: compact(ps) for ps in shared.iter("ps")}
    ordered(functions["GCSEnabled"], "UsingAArch32()", "SCR_EL3().GCSEn", "EL2Enabled()",
            "ELIsInHost(EL0)", "IsHCRXEL2Enabled()", "HCRX_EL2().GCSEn", "GCSPCRSelected(el)")
    ordered(functions["GetCurrentEXLOCKEN"], "Halted() || Restarting()", "GCSCR_EL1().EXLOCKEN")
    assert "GCSEnabled(PSTATE.EL)" in functions["AArch64_ChkFeat"]
    assert "InstructionSynchronizationBarrier()" in compact(isb.getroot())
    ordered(functions["AArch64_TakeException"], "SynchronizeContext()", "GetCurrentEXLOCKEN()")
    ordered(functions["AArch64_ExceptionReturn"], "SynchronizeContext()", "IllegalExceptionReturn{64}(")

    raw, first, last = (BitVec(name, 64) for name in ("effective", "first_write", "last_write"))
    accepted_a, accepted_b, isb_seen, entry, ret, exs, eis, eos = (
        Bool(name) for name in ("accept_a", "accept_b", "isb", "entry", "return", "exs", "eis", "eos")
    )
    bank = If(accepted_b, last, If(accepted_a, first, raw)) & 0x361
    cse = Or(isb_seen, And(entry, Or(Not(exs), eis)), And(ret, Or(Not(exs), eos)))
    effective = If(cse, bank, raw & 0x361)
    implemented, el3, scr, el2, host, hcrx, halted, locked = (
        Bool(name) for name in ("gcs", "el3", "scr", "el2", "host", "hcrx", "halted", "exlock")
    )
    pcr = Extract(0, 0, effective) == 1
    enabled = And(implemented, Or(Not(el3), scr), Or(Not(el2), host, hcrx), pcr)
    exlock = And(implemented, Not(halted), Extract(6, 6, effective) == 1)
    illegal_same_el = And(exlock, Not(locked))
    cases = [
        Implies(accepted_b, bank == last & 0x361),
        Implies(And(accepted_a, Not(accepted_b)), bank == first & 0x361),
        Implies(Not(cse), effective == raw & 0x361),
        Implies(cse, effective == bank),
        Implies(And(isb_seen, accepted_b), effective == last & 0x361),
        Implies(And(entry, exs, Not(eis), Not(isb_seen), Not(ret)), effective == raw & 0x361),
        Implies(And(ret, exs, Not(eos), Not(isb_seen), Not(entry)), effective == raw & 0x361),
        Implies(And(ret, eos, implemented, Not(halted), Not(locked), accepted_b),
                illegal_same_el == (Extract(6, 6, last) == 1)),
        Implies(And(el3, Not(scr)), Not(enabled)),
        Implies(And(el2, Not(host), Not(hcrx)), Not(enabled)),
        Implies(And(implemented, pcr, Not(el3), host), enabled),
        Implies(halted, Not(exlock)),
    ]
    for case in cases:
        solver = Solver()
        solver.add(Not(case))
        assert solver.check() == unsat, case
    print(f"{len(cases)} SMT implications about live controls and context synchronization")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("sysreg_archive", type=Path)
    parser.add_argument("--isa-archive", type=Path)
    parser.add_argument("--native", type=Path, help="optional decoded Rust probe executable")
    args = parser.parse_args()
    verify_arm(args.sysreg_archive)
    verify_model()
    if args.isa_archive:
        verify_live_controls(args.isa_archive)
    if args.native:
        subprocess.run([str(args.native.resolve())], check=True)


if __name__ == "__main__":
    main()
