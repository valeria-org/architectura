#!/usr/bin/env python3
"""Verify the A64 BTI fetch and retirement boundary against Arm XML and SMT."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
import tarfile
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, Not, Or, Solver, ZeroExt, unsat


ISA = "ISA_A64_xml_A_profile-2026-09"
SYSREG = "SysReg_xml_A_profile-2026-09"
NATIVE_PASS = "BTI native: live BTYPE, landing policy, priority and exception routing passed"
QEMU_PRESENT = "BTI QEMU: guarded branches, PAC, priority, ESR and ELR passed"
QEMU_ABSENT = "BTI QEMU: feature-absent hints retired"


def flatten(element):
    return " ".join("".join(element.itertext()).split())


def diagram(page, mask, fixed):
    observed_mask = observed_bits = 0
    for box in page.find(".//regdiagram").findall("box"):
        high = int(box.attrib["hibit"])
        bits = "".join((c.text or "").strip() for c in box.findall("c"))
        for index, bit in enumerate(bits):
            if bit in ("0", "1"):
                observed_mask |= 1 << (high - index)
                observed_bits |= int(bit) << (high - index)
    assert (observed_mask, observed_bits) == (mask, fixed), (observed_mask, observed_bits)


def check_order(text, *tokens):
    position = 0
    for token in tokens:
        position = text.index(token, position) + len(token)


def check_arm_xml(isa_archive, sysreg_archive):
    with tarfile.open(isa_archive, "r:*") as source:
        def page(name):
            return ET.parse(source.extractfile(f"{ISA}/{name}.xml")).getroot()

        for name, mask, fixed in [
            ("br", 0xFFFFFC1F, 0xD61F0000),
            ("blr", 0xFFFFFC1F, 0xD63F0000),
            ("ret", 0xFFFFFC1F, 0xD65F0000),
            ("bra", 0xFEFFF800, 0xD61F0800),
            ("blra", 0xFEFFF800, 0xD63F0800),
            ("bti", 0xFFFFFF3F, 0xD503241F),
            ("brk", 0xFFE0001F, 0xD4200000),
            ("hlt", 0xFFE0001F, 0xD4400000),
            ("paciasppc", 0xFFFFFFFF, 0xDAC1A3FE),
            ("pacibsppc", 0xFFFFFFFF, 0xDAC1A7FE),
            ("eret", 0xFFFFFFFF, 0xD69F03E0),
            ("ereta", 0xFFFFFBFF, 0xD69F0BFF),
            ("drps", 0xFFFFFFFF, 0xD6BF03E0),
        ]:
            diagram(page(name), mask, fixed)

        for name in ("br", "bra"):
            text = flatten(page(name))
            check_order(text, "if InGuardedPage", "if n == 16 || n == 17",
                        "BTypeNext = '01';", "BTypeNext = '11';", "BTypeNext = '01';",
                        "BranchType_INDIR")
        for name in ("bra", "blra"):
            for encoding in page(name).iter("encoding"):
                rule = encoding.get("bitdiffs", "")
                assert "Z == 1" in rule or ("Z == 0" in rule and "Rm == 11111" in rule)
        for name in ("blr", "blra"):
            check_order(flatten(page(name)), "BTypeNext = '10';", "X{64}(30) = PC64() + 4;",
                        "BranchType_INDCALL")
        for name in ("ret", "reta", "retasppcr_reg", "retasppc_imm"):
            check_order(flatten(page(name)), "BTypeNext = '00';", "BranchType_RET")
        check_order(flatten(page("bti")), "!IsFeatureImplemented(FEAT_BTI)",
                    "EndOfDecode(Decode_NOP)", "BTypeCompatible_BTI(op2[2:1])",
                    "SetBTypeNext('00');")
        assert "SetBTypeCompatible(TRUE)" in flatten(page("brk"))
        check_order(flatten(page("hlt")), "EDSCR().HDE == '0' || !HaltingAllowed()",
                    "EndOfDecode(Decode_UNDEF)", "SetBTypeCompatible(TRUE)")
        for name, branch, expected in [
            ("pacia", "'0011 001'", "PACIxSP"),
            ("pacib", "'0011 011'", "PACIxSP"),
            ("paciasppc", "", "PACIxSPPC"),
            ("pacibsppc", "", "PACIxSPPC"),
        ]:
            decode = next(ps for ps in page(name).iter("ps") if "SetBTypeCompatible" in flatten(ps))
            text = flatten(decode)
            absent = "EndOfDecode(Decode_NOP)" if branch else "EndOfDecode(Decode_UNDEF)"
            check_order(text, "!IsFeatureImplemented(FEAT_PAuth" + (")" if branch else "_LR)"),
                        absent, branch, f"pacinst : PACInstType = {expected};",
                        "SetBTypeCompatible(BTypeCompatible_PAC(pacinst))")

        shared = {entry.get("name", "").rsplit("/", 1)[-1]: flatten(entry)
                  for entry in page("shared_pseudocode").iter("ps")}
        check_order(shared["BTypeCompatible_BTI"],
                    "when '00' => return PSTATE.BTYPE == '00';",
                    "when '01' => return PSTATE.BTYPE != '11';",
                    "when '10' => return PSTATE.BTYPE != '10';",
                    "when '11' => return TRUE;")
        pac = shared["BTypeCompatible_PAC"]
        check_order(pac, "FEAT_PAuth_EnhCtl) && pacinst == PACIxSP",
                    "ELIsInHost(EL0)", "IsSCTLR2EL2Enabled() then SCTLR2_EL2().BTD0",
                    "IsSCTLR2EL1Enabled() then SCTLR2_EL1().BTD0",
                    "if btd == '1' then return IsZero(PSTATE.BTYPE);",
                    "PSTATE.BTYPE != '11'", "if PSTATE.EL == EL0 then 35 else 36",
                    "SCTLR_ELx()[index] == '0'")
        check_order(shared["EndOfDecode"], "BranchTargetCheck();", "Decode_NOP",
                    "Decode_UNDEF => Undefined();", "Decode_OK")
        check_order(shared["BranchTargetCheck"], "if Halted() then return;",
                    "elsif IsZero(PSTATE.BTYPE) then return;",
                    "elsif InGuardedPage && !BTypeCompatible",
                    "AArch64_BranchTargetException")
        check_order(shared["BranchTargetException"],
                    "preferred_exception_return : bits(64) = ThisInstrAddr{}()",
                    "except.syndrome.iss[1:0] = PSTATE.BTYPE",
                    "except.syndrome.iss[24:2] = Zeros{23}",
                    "target_el : bits(2) = EL1", "target_el = PSTATE.EL",
                    "PSTATE.EL == EL0 && EL2Enabled() && HCR_EL2().TGE == '1'",
                    "target_el = EL2", "AArch64_TakeException")
        assert "when Exception_BranchTarget => ec = 0x0D;" in shared["AArch64_ExceptionClass"]
        assert "il = if ThisInstrLength() == 32 then '1' else '0';" in shared["AArch64_ExceptionClass"]
        assert "Exception_BranchTarget} then zero_btype = FALSE" in shared["AArch64_TakeException"]
        assert "PSTATE.BTYPE = '00'" in shared["AArch64_TakeException"]
        assert "SetPSTATEFromPSR" in shared["AArch64_ExceptionReturn"]
        assert "Assigned to // PSTATE.BTYPE at the end of each cycle and then cleared to zero" in shared["BTypeNext"]
        assert "SetInGuardedPage(walkstate.guardedpage == '1' && s1perms.x == '1')" in shared["AArch64_S1CheckPermissions"]
        assert "SetInGuardedPage(FALSE)" in shared["AArch64_S1DisabledOutput"]

    with tarfile.open(sysreg_archive, "r:*") as source:
        for name, fields in [
            ("sctlr_el1", {"BT0": 35, "BT1": 36}), ("sctlr_el2", {"BT0": 35, "BT": 36}),
            ("sctlr_el3", {"BT": 36}), ("sctlr2_el1", {"BTD0": 23, "BTD": 24}),
            ("sctlr2_el2", {"BTD0": 23, "BTD": 24}), ("sctlr2_el3", {"BTD": 24}),
        ]:
            reg = ET.parse(source.extractfile(f"{SYSREG}/AArch64-{name}.xml"))
            actual = {field.findtext("field_name"): (int(field.findtext("field_msb")), int(field.findtext("field_lsb")))
                      for field in reg.iter("field") if field.findtext("field_name") in fields}
            assert actual == {field: (bit, bit) for field, bit in fields.items()}, name


def verify_model():
    checks = 0

    def prove(claim):
        nonlocal checks
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim
        checks += 1

    branch_type = BitVec("branch_type", 2)
    option = BitVec("option", 2)
    current_el = BitVec("current_el", 2)
    rn = BitVec("rn", 5)
    bti, prior_exit, halted, guarded, compatible, pauth, enhanced, btd, bt, hlt = (
        Bool(name) for name in (
            "bti", "prior_exit", "halted", "guarded", "compatible", "pauth",
            "enhanced", "btd", "bt", "hlt",
        )
    )
    is_veneer = Or(rn == 16, rn == 17)
    br_next = If(And(guarded, Not(is_veneer)), BitVecVal(3, 2), BitVecVal(1, 2))
    for constraint in (Not(guarded), rn == 16, rn == 17):
        prove(Implies(constraint, br_next == 1))
    prove(Implies(And(guarded, Not(is_veneer)), br_next == 3))

    bti_compat = If(option == 0, branch_type == 0,
                    If(option == 1, branch_type != 3,
                       If(option == 2, branch_type != 2, True)))
    for hint, allowed in enumerate([{0}, {0, 1, 2}, {0, 1, 3}, {0, 1, 2, 3}]):
        for incoming in range(4):
            prove(Implies(And(option == hint, branch_type == incoming), bti_compat == (incoming in allowed)))

    pac_base = Or(branch_type != 3, Not(bt))
    pac_sp = And(pauth, If(And(enhanced, btd), branch_type == 0, pac_base))
    pac_pc = And(pauth, pac_base)
    prove(Implies(And(pauth, branch_type == 3, bt), Not(pac_sp)))
    prove(Implies(And(pauth, Not(enhanced), Not(bt)), pac_sp))
    prove(Implies(And(pauth, enhanced, btd, branch_type != 0), Not(pac_sp)))
    prove(Implies(And(pauth, enhanced, btd, branch_type == 2), pac_pc))
    prove(Implies(Not(pauth), Not(pac_sp)))

    trap = And(bti, Not(prior_exit), Not(halted), guarded, branch_type != 0, Not(compatible))
    for stop in (Not(bti), halted, Not(guarded), branch_type == 0, prior_exit, compatible):
        prove(Implies(stop, Not(trap)))
    for body in (bti_compat, pac_sp, hlt):
        prove(Implies(And(bti, Not(prior_exit), Not(halted), guarded, branch_type != 0,
                          compatible == body), trap == Not(body)))
    el2, tge = Bool("el2"), Bool("tge")
    target_el = If(Or(current_el == 2, current_el == 3), current_el,
                   If(And(current_el == 0, el2, tge), BitVecVal(2, 2), BitVecVal(1, 2)))
    prove(Implies(And(current_el == 0, el2, tge), target_el == 2))
    prove(Implies(And(current_el == 0, Or(Not(el2), Not(tge))), target_el == 1))
    prove(Implies(current_el == 1, target_el == 1))
    prove(Implies(Or(current_el == 2, current_el == 3), target_el == current_el))
    esr = 0x36000000 | ZeroExt(30, branch_type)
    prove(Extract(31, 26, esr) == 0xD)
    prove(Extract(25, 25, esr) == 1)
    prove(Extract(24, 2, esr) == 0)
    prove(Extract(1, 0, esr) == branch_type)

    pstate = BitVec("post_body_pstate", 64)
    retired, status_owner = Bool("retired"), Bool("status_owner")
    next_type = BitVec("next_type", 2)
    state = If(And(bti, retired, Not(status_owner)), (pstate & ~0xC00) | (ZeroExt(62, next_type) << 10), pstate)
    prove(state & ~0xC00 == pstate & ~0xC00)
    prove(Implies(And(bti, retired, Not(status_owner)), Extract(11, 10, state) == next_type))
    for preserve in (Not(retired), Not(bti), status_owner):
        prove(Implies(preserve, state == pstate))
    return checks


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive", type=Path)
    parser.add_argument("sysreg_archive", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--qemu-present", type=Path)
    parser.add_argument("--qemu-absent", type=Path)
    args = parser.parse_args()
    check_arm_xml(args.isa_archive, args.sysreg_archive)
    print(f"BTI September 2026 Arm XML and {verify_model()} SMT obligations passed")
    if args.native:
        run = subprocess.run([str(args.native.resolve())], check=True, text=True, capture_output=True)
        assert NATIVE_PASS in run.stdout.splitlines(), run.stdout
        print(NATIVE_PASS)
    for path, marker in [(args.qemu_present, QEMU_PRESENT), (args.qemu_absent, QEMU_ABSENT)]:
        if path:
            lines = path.read_text(encoding="utf-8").splitlines()
            assert marker in lines and not any("BTI QEMU: unexpected" in line for line in lines), lines
            print(marker)


if __name__ == "__main__":
    main()
