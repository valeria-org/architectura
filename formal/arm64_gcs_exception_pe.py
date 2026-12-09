#!/usr/bin/env python3
"""Verify AArch64 EL0/EL1 exception-transition rules for the GCS PE profile."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
import tarfile
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, Int, IntVal, Not, Or, SignExt, Solver, unsat

ISA_ROOT = "ISA_A64_xml_A_profile-2026-09"


def compact(element):
    return " ".join("".join(element.itertext()).split())


def ordered(text, *tokens):
    start = 0
    for token in tokens:
        start = text.index(token, start) + len(token)


def verify_arm(archive_path):
    with tarfile.open(archive_path, "r:*") as archive:
        def page(name):
            return ET.parse(archive.extractfile(f"{ISA_ROOT}/{name}.xml"))

        for name in ("eret", "ereta"):
            execute = compact(page(name).find(".//pstext[@section='Execute']"))
            ordered(execute, "PSTATE.EL == EL0", "AArch64_CheckForERetTrap(", "ELR_ELx()")
            if name == "ereta":
                ordered(execute, "ELR_ELx()", "SP{64}()", "AuthIA(", "AuthIB(", "AArch64_ExceptionReturn(")
            assert "LoadCheckGCSRecord" not in execute

        helpers = {p.attrib["name"].rsplit("/", 1)[-1]: compact(p.find("pstext"))
                   for p in page("shared_pseudocode").findall(".//ps")}
        ordered(helpers["AArch64_TakeException"], "GetPSRFromPSTATE", "AArch64_ReportException",
                "PSTATE.EL == target_el", "GetCurrentEXLOCKEN()", "PSTATE.EXLOCK = '1'",
                "PSTATE.EXLOCK = '0'", "PSTATE.EL = target_el", "PSTATE.SP = '1'",
                "SPSR_ELx() = spsr", "ELR_ELx() = preferred_exception_return", "PSTATE.IL = '0'", "BranchTo")
        assert "spsr[34] = PSTATE.EXLOCK" in helpers["GetPSRFromPSTATE"]
        ordered(helpers["IllegalExceptionReturn"], "ELFromSPSR", "UInt(target) > UInt(PSTATE.EL)",
                "PSTATE.EXLOCK == '0'", "PSTATE.EL == target && GetCurrentEXLOCKEN()")
        ordered(helpers["SetPSTATEFromPSR"], "if illegal_psr_state then", "PSTATE.IL = '1'",
                "PSTATE.IL = spsr[20]", "PSTATE.EXLOCK = spsr[34]", "IsPACMEnabled()", "PSTATE.[N,Z,C,V] = spsr[31:28]")
        ordered(helpers["AArch64_ExceptionReturn"], "SynchronizeContext()", "IllegalExceptionReturn{64}(spsr)",
                "SetPSTATEFromPSR{64}(spsr, illegal_psr_state)", "ClearExclusiveLocal", "SendEventLocal",
                "if illegal_psr_state && spsr[4] == '1'", "new_pc[63:32] = ARBITRARY", "new_pc[1:0] = ARBITRARY",
                "AArch64_BranchAddr(new_pc, PSTATE.EL)", "BranchToAddr")
        assert "EventRegister = '1'" in helpers["SendEventLocal"]
        assert "SignExtend{64}(vaddress[msbit:0])" in helpers["AArch64_BranchAddr"]
        assert "EffectiveTBI(address, IsInstr, el)" in helpers["AddrTop"]


def verify_model():
    mode, saved_mode, kind = (Int(name) for name in ("mode", "saved_mode", "vector_kind"))
    lock, saved_lock, enabled, saved_il, tbi0, tbi1 = (Bool(s) for s in (
        "live_lock", "saved_lock", "exlock_enabled", "saved_il", "effective_tbi0", "effective_tbi1"))
    pc, vbar = BitVec("return_input", 64), BitVec("vbar", 64)
    legal_saved_mode = Or(saved_mode == 0, saved_mode == 4, saved_mode == 5)
    privilege = mode != 0
    same_el = And(privilege, saved_mode != 0)
    illegal = Or(Not(legal_saved_mode), And(same_el, enabled, Not(lock)))
    return_mode = If(illegal, mode, saved_mode)
    return_lock = If(illegal, lock, saved_lock)
    return_il = Or(illegal, saved_il)
    swap_sp = (mode == 5) != (return_mode == 5)
    upper = Extract(55, 55, pc) == 1
    remove_tag = If(upper, tbi1, tbi0)
    target = If(And(illegal, saved_mode >= 16), pc & BitVecVal(0x00000000fffffffc, 64),
                If(remove_tag, SignExt(8, Extract(55, 0, pc)), pc))
    exception_saved = lock
    exception_live = And(mode != 0, enabled)
    vector_group = If(mode == 5, BitVecVal(0x200, 64), If(mode == 0, BitVecVal(0x400, 64), BitVecVal(0, 64)))
    vector_offset = If(kind == 0, BitVecVal(0, 64), If(kind == 1, BitVecVal(0x80, 64),
                   If(kind == 2, BitVecVal(0x100, 64), BitVecVal(0x180, 64))))
    vector_pc = (vbar & BitVecVal(0xfffffffffffff800, 64)) | vector_group | vector_offset
    checks = [
        Implies(mode == 0, Not(privilege)),
        Implies(And(privilege, Not(legal_saved_mode)), illegal),
        Implies(And(privilege, saved_mode == 0), And(Not(illegal), return_mode == 0)),
        Implies(And(privilege, same_el, enabled, Not(lock)), And(illegal, return_il, Not(return_lock))),
        Implies(And(privilege, illegal), And(return_mode == mode, return_lock == lock, return_il, Not(swap_sp))),
        Implies(And(privilege, Not(illegal)), And(return_mode == saved_mode, return_lock == saved_lock, return_il == saved_il)),
        Implies(And(privilege, Not(illegal), mode == 5, saved_mode != 5), swap_sp),
        Implies(And(privilege, Not(illegal), mode == 4, saved_mode == 0), Not(swap_sp)),
        Implies(And(privilege, illegal, saved_mode >= 16), And(Extract(63, 32, target) == 0, Extract(1, 0, target) == 0,
                                                            Extract(31, 2, target) == Extract(31, 2, pc))),
        Implies(And(privilege, Or(Not(illegal), saved_mode < 16), remove_tag),
                And(Extract(55, 0, target) == Extract(55, 0, pc),
                    Extract(63, 56, target) == If(upper, BitVecVal(0xff, 8), BitVecVal(0, 8)))),
        Implies(And(privilege, Or(Not(illegal), saved_mode < 16), Not(remove_tag)), target == pc),
        Implies(And(mode == 0, lock), And(exception_saved, Not(exception_live))),
        Implies(And(mode != 0, Not(lock), enabled), And(Not(exception_saved), exception_live)),
        Implies(And(mode != 0, lock, Not(enabled)), And(exception_saved, Not(exception_live))),
        Implies(And(mode == 0, kind == 3), Extract(10, 0, vector_pc) == 0x580),
        Implies(And(mode == 5, kind == 2), Extract(10, 0, vector_pc) == 0x300),
        Implies(And(mode == 4, kind == 0), Extract(10, 0, vector_pc) == 0),
    ]
    # The state phase starts only after PAC for authenticated forms. PSTATE
    # then completes before local-monitor clear, event and branch.
    pac_traps = Bool("pac_traps")
    run = And(privilege, Not(pac_traps))
    status_step, clear_step, event_step, branch_step = (If(run, number, -1) for number in (1, 2, 3, 4))
    checks.extend((
        Implies(pac_traps, And(status_step == -1, clear_step == -1, event_step == -1, branch_step == -1)),
        Implies(run, And(IntVal(0) < status_step, status_step < clear_step, clear_step < event_step, event_step < branch_step)),
    ))
    for check in checks:
        solver = Solver()
        solver.add(Or(mode == 0, mode == 4, mode == 5), saved_mode >= 0, saved_mode < 32,
                   kind >= 0, kind < 4, Not(check))
        assert solver.check() == unsat, (check, solver)
    print(f"{len(checks)} SMT obligations about EL/mode, EXLOCK, vectors, return PC and effect ordering")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive", type=Path)
    parser.add_argument("--native", type=Path, help="optional decoded reference executable")
    args = parser.parse_args()
    verify_arm(args.isa_archive)
    verify_model()
    if args.native:
        subprocess.run([str(args.native.resolve())], check=True)


if __name__ == "__main__":
    main()
