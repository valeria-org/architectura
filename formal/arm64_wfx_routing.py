#!/usr/bin/env python3
"""Verify A64 WFx routing and effective wait-before-trap against Arm ASL."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
import tarfile
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, LShR, Not, Or, Solver, UGE, ULE, ZeroExt, unsat


ISA = "ISA_A64_xml_A_profile-2026-09"
SYSREG = "SysReg_xml_A_profile-2026-09"
NATIVE_PASS = "WFx native: trap priority, direct and redirected syndromes, delay and fast paths passed"
QEMU_PASS = "WFx QEMU: WFE/WFI EL1, EL2 and EL3 routing passed"
TIMED_PASS = "WFx QEMU: WFET/WFIT ESR, source register and ELR passed"


def flatten(element):
    return " ".join("".join(element.itertext()).split())


def check_order(text, *tokens):
    position = 0
    for token in tokens:
        position = text.index(token, position) + len(token)


def check_xml(isa_archive, sysreg_archive):
    with tarfile.open(isa_archive, "r:*") as source:
        page = ET.parse(source.extractfile(f"{ISA}/shared_pseudocode.xml"))
        helper = {entry.get("name", "").rsplit("/", 1)[-1]: flatten(entry) for entry in page.iter("ps")}

        check_order(
            helper["AArch64_CheckForWFxTrap"],
            "wfxtype IN {WFxType_WFE, WFxType_WFET}",
            "HaveEL(EL3) && EL3SDDUndefPriority() && PSTATE.EL != EL3",
            "SCR_EL3().TWE else SCR_EL3().TWI) == '1'; target_el = EL3",
            "if !trap && PSTATE.EL == EL0",
            "SCTLR_ELx().nTWE else SCTLR_ELx().nTWI) == '0'; target_el = EL1",
            "if !trap && PSTATE.EL IN {EL0, EL1} && EL2Enabled() && !IsInHost()",
            "HCR_EL2().TWE else HCR_EL2().TWI) == '1'; target_el = EL2",
            "if !trap && HaveEL(EL3) && PSTATE.EL != EL3",
            "SCR_EL3().TWE else SCR_EL3().TWI) == '1'; target_el = EL3",
        )
        assert "Halted() && EDSCR().SDD == '1'" in helper["EL3SDDUndef"]
        assert "EL3SDDUndef() && ImpDefBool(" in helper["EL3SDDUndefPriority"]
        delay = helper["WFETrapDelay"]
        assert "when EL1 => if !IsInHost()" in delay
        for reg in ["SCTLR_EL1", "SCTLR_EL2", "HCR_EL2", "SCR_EL3"]:
            assert f"{reg}().TWEDEn == '1'" in delay
            assert f"1 << (UInt({reg}().TWEDEL) + 8)" in delay
        assert "impdef func WaitForEventUntilDelay" in helper["WaitForEventUntilDelay"]

        for mnemonic, fast, timed in [
            ("WFE", "ClearEventRegister(); return;", False),
            ("WFET", "ClearEventRegister(); return;", True),
            ("WFI", "if AArch64_InterruptPending()", False),
            ("WFIT", "if (AArch64_InterruptPending()", True),
        ]:
            parts = [fast]
            if timed:
                parts.append("LocalTimeoutEvent(")
            parts.append(f"AArch64_CheckForWFxTrap(WFxType_{mnemonic})")
            if mnemonic.startswith("WFE"):
                parts.extend(["IsFeatureImplemented(FEAT_TWED)", "WFETrapDelay(target_el)",
                              "WaitForEventUntilDelay(delay_enabled, delay)"])
            parts.extend(["target_el == EL3 && EL3SDDUndef()", "Undefined();",
                          f"AArch64_WFxTrap(WFxType_{mnemonic}, target_el)"])
            check_order(helper[f"Hint_{mnemonic}"], *parts)

        trap = helper["AArch64_WFxTrap"]
        check_order(trap, "preferred_exception_return : bits(64) = ThisInstrAddr{}()",
                    "except.syndrome.iss[24:20] = ConditionSyndrome()",
                    "target_el == EL1 && EL2Enabled() && HCR_EL2().TGE == '1'",
                    "AArch64_TakeException(EL2, except, preferred_exception_return",
                    "AArch64_TakeException(target_el, except, preferred_exception_return")
        for mnemonic, ti in [("WFI", "00"), ("WFE", "01"), ("WFIT", "10"), ("WFET", "11")]:
            clause = f"when WFxType_{mnemonic} => except.syndrome.iss[1:0] = '{ti}';"
            if len(mnemonic) == 4:
                clause += " except.syndrome.iss[2] = '1'; // Register field is valid except.syndrome.iss[9:5] = ThisInstr()[4:0];"
            assert clause in trap
        assert "when Exception_WFxTrap => ec = 0x01;" in helper["AArch64_ExceptionClass"]
        assert "il = if ThisInstrLength() == 32 then '1' else '0';" in helper["AArch64_ExceptionClass"]
        assert "else syndrome[4] = '1'; syndrome[3:0] = '1110';" in helper["ConditionSyndrome"]

    with tarfile.open(sysreg_archive, "r:*") as source:
        for name, expected in {
            "sctlr_el1": {"nTWE": (18, 18), "nTWI": (16, 16), "TWEDEn": (45, 45), "TWEDEL": (49, 46)},
            "sctlr_el2": {"nTWE": (18, 18), "nTWI": (16, 16), "TWEDEn": (45, 45), "TWEDEL": (49, 46)},
            "hcr_el2": {"TWE": (14, 14), "TWI": (13, 13), "TGE": (27, 27), "TWEDEn": (59, 59), "TWEDEL": (63, 60)},
            "scr_el3": {"TWE": (13, 13), "TWI": (12, 12), "TWEDEn": (29, 29), "TWEDEL": (33, 30)},
            "id_aa64isar2_el1": {"WFxT": (3, 0)},
        }.items():
            register = ET.parse(source.extractfile(f"{SYSREG}/AArch64-{name}.xml"))
            actual = {field.findtext("field_name"): (int(field.findtext("field_msb")), int(field.findtext("field_lsb")))
                      for field in register.iter("field") if field.findtext("field_name") in expected}
            assert actual == expected, name


def verify_model():
    checks = 0

    def prove(claim):
        nonlocal checks
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim
        checks += 1

    el = BitVec("el", 2)
    event, timed, pending, expired, debug_nop, host, el2, tge, el3, sdd, priority = (
        Bool(name) for name in (
            "event", "timed", "pending", "expired", "debug_nop", "host",
            "el2", "tge", "el3", "sdd", "priority",
        )
    )
    os_event, os_interrupt, hyp_event, hyp_interrupt, mon_event, mon_interrupt = (
        Bool(name) for name in ("os_event", "os_interrupt", "hyp_event", "hyp_interrupt",
                               "mon_event", "mon_interrupt")
    )
    os = And(el == 0, If(event, os_event, os_interrupt))
    hyp = And(Or(el == 0, el == 1), el2, Not(host), If(event, hyp_event, hyp_interrupt))
    mon = And(el3, el != 3, If(event, mon_event, mon_interrupt))
    mon_priority = And(mon, sdd, priority)
    zero, one, two, three = (BitVecVal(value, 2) for value in range(4))
    selected = If(mon_priority, three, If(os, one, If(hyp, two, If(mon, three, zero))))
    routed = If(And(selected == 1, el2, tge), two, selected)
    undefined = And(selected == 3, sdd)
    admitted = And(Not(pending), Not(And(timed, Or(expired, debug_nop))))
    for condition, target in [
        (mon_priority, 3), (And(Not(mon_priority), os), 1),
        (And(Not(mon_priority), Not(os), hyp), 2),
        (And(Not(os), Not(hyp), mon), 3),
        (And(Not(os), Not(hyp), Not(mon)), 0),
    ]:
        prove(Implies(condition, selected == target))
    prove(Implies(And(selected == 1, el2, tge), routed == 2))
    prove(Implies(And(selected == 1, Not(And(el2, tge))), routed == 1))
    prove(Implies(selected != 1, routed == selected))
    prove(Implies(mon_priority, undefined))
    prove(Implies(host, Not(hyp)))
    prove(Implies(el == 3, selected == 0))
    prove(Implies(And(el == 0, event, os_event), os))
    prove(Implies(And(el == 0, Not(event), Not(os_interrupt)), Not(os)))

    os_delay, hyp_delay, mon_delay = (Bool(name) for name in ("os_delay", "hyp_delay", "mon_delay"))
    os_field, hyp_field, mon_field = (BitVec(name, 4) for name in ("os_field", "hyp_field", "mon_field"))
    delay_enabled = And(admitted, event, Or(
        And(selected == 1, os_delay), And(selected == 2, hyp_delay), And(selected == 3, mon_delay)))
    field = If(selected == 1, os_field, If(selected == 2, hyp_field, mon_field))
    cycles = BitVecVal(1, 32) << (ZeroExt(28, field) + 8)
    event_before_delay = Bool("event_before_delay")
    exit_selected = And(admitted, selected != 0, Not(And(delay_enabled, event_before_delay)))
    for fast in (pending, And(timed, expired), And(timed, debug_nop)):
        prove(Implies(fast, Not(exit_selected)))
        prove(Implies(fast, Not(delay_enabled)))
    prove(Implies(Not(event), Not(delay_enabled)))
    prove(Implies(And(delay_enabled, event_before_delay), Not(exit_selected)))
    prove(Implies(And(delay_enabled, Not(event_before_delay)), exit_selected))
    prove(Implies(And(delay_enabled, selected == 1, el2, tge), And(routed == 2, field == os_field)))
    prove(Implies(And(delay_enabled, selected == 2), field == hyp_field))
    prove(Implies(And(delay_enabled, selected == 3), field == mon_field))
    prove(UGE(cycles, 1 << 8))
    prove(ULE(cycles, 1 << 23))
    prove(LShR(cycles, 8) == BitVecVal(1, 32) << ZeroExt(28, field))

    register = BitVec("register", 5)
    esr = 0x07E00000 | If(event, BitVecVal(1, 32), BitVecVal(0, 32))
    esr = esr | If(timed, (ZeroExt(27, register) << 5) | 6, BitVecVal(0, 32))
    prove(Extract(31, 26, esr) == 1)
    prove(Extract(25, 20, esr) == 0x3E)
    prove(Extract(0, 0, esr) == If(event, BitVecVal(1, 1), BitVecVal(0, 1)))
    prove(Implies(timed, And(Extract(9, 5, esr) == register, Extract(2, 1, esr) == 3)))
    prove(Implies(Not(timed), Extract(9, 1, esr) == 0))
    return checks


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive", type=Path)
    parser.add_argument("sysreg_archive", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--qemu", type=Path)
    parser.add_argument("--expect-timed", action="store_true")
    args = parser.parse_args()
    check_xml(args.isa_archive, args.sysreg_archive)
    print(f"WFx September 2026 Arm XML and {verify_model()} SMT obligations passed")
    if args.native:
        result = subprocess.run([str(args.native.resolve()), "--routing"], check=True, text=True, capture_output=True)
        assert NATIVE_PASS in result.stdout.splitlines(), result.stdout
        print(NATIVE_PASS)
    if args.qemu:
        lines = args.qemu.read_text(encoding="utf-8").splitlines()
        assert QEMU_PASS in lines and not any("WFx QEMU: unexpected" in line for line in lines), lines
        if args.expect_timed:
            assert TIMED_PASS in lines, lines
        print(QEMU_PASS)
        if TIMED_PASS in lines:
            print(TIMED_PASS)


if __name__ == "__main__":
    main()
