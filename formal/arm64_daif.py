#!/usr/bin/env python3
"""Check A64 DAIF against Arm September 2026 XML, Z3 and focused replays."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
import tarfile
import xml.etree.ElementTree as ET

from z3 import (
    And, BitVec, BitVecVal, Bool, Concat, Extract, If, Implies, LShR,
    Not, Or, Solver, ZeroExt, unsat,
)


ISA = "ISA_A64_xml_A_profile-2026-09"
SYSREG = "SysReg_xml_A_profile-2026-09"
MASK = 0x3C0
NATIVE_PASS = "DAIF native: values, EL0 traps, PSTATE sharing and legacy bindings passed"
QEMU_PASS = "DAIF QEMU: EL2 and EL0 updates, EL1 and EL2 traps, ESR and ELR passed"


def flatten(element):
    return " ".join("".join(element.itertext()).split())


def xml_entry(source, path):
    return ET.parse(source.extractfile(path)).getroot()


def check_arm_xml(isa_archive, sysreg_archive):
    with tarfile.open(isa_archive, "r:*") as source:
        op = xml_entry(source, f"{ISA}/msr_imm.xml")
        diagram = op.find(".//regdiagram")
        fixed = variable = 0
        for box in diagram.findall("box"):
            text = "".join((c.text or "").strip() for c in box.findall("c"))
            width = int(box.attrib.get("width", "1"))
            low = int(box.attrib["hibit"]) - width + 1
            if len(text) == width and set(text) <= {"0", "1"}:
                fixed |= int(text, 2) << low
            else:
                variable |= ((1 << width) - 1) << low
        assert variable == 0x00070FE0
        assert fixed == 0xD500401F
        assert fixed | (3 << 16) | (6 << 5) == 0xD50340DF
        assert fixed | (3 << 16) | (7 << 5) == 0xD50340FF

        immediate = flatten(op)
        assert "when '011' => min_EL = EL0;" in immediate
        assert "let operand : bits(4) = CRm;" in immediate
        for selector, name, modify in [("110", "DAIFSet", "OR "), ("111", "DAIFClr", "AND NOT")]:
            assert f"when '011 {selector}' => field = PSTATEField_{name};" in immediate
            start = immediate.index(f"when PSTATEField_{name} =>")
            check = f"AArch64_CheckDAIFAccess(PSTATEField_{name});"
            updates = [
                f"PSTATE.{flag} = PSTATE.{flag} {modify}"
                + (f"operand[{bit}];" if name == "DAIFSet" else f"(operand[{bit}]);")
                for flag, bit in zip("DAIF", (3, 2, 1, 0), strict=True)
            ]
            position = immediate.index(check, start)
            for update in updates:
                position = immediate.index(update, position + 1)

        shared = {
            entry.get("name", "").rsplit("/", 1)[-1]: flatten(entry)
            for entry in xml_entry(source, f"{ISA}/shared_pseudocode.xml").iter("ps")
        }
        check = shared["AArch64_CheckDAIFAccess"]
        assert "EffectivelyAtEL0InHost() || (EffectivelyAtEL0NotInHost() && SCTLR_EL1().UMA == '0')" in check
        assert "AArch64_SystemAccessTraptoEL1orEL2(0x18);" in check
        assert "PSTATE.EL == EL0 && ELIsInHost(EL0)" in shared["EffectivelyAtEL0InHost"]
        assert "PSTATE.EL == EL0 && !ELIsInHost(EL0)" in shared["EffectivelyAtEL0NotInHost"]
        host = shared["ELIsInHost"]
        assert "!IsFeatureImplemented(FEAT_VHE) || ELUsingAArch32(EL2)" in host
        assert "when EL0 => return EL2Enabled() && EffectiveHCR_EL2_E2H()::HCR_EL2().TGE == '11';" in host
        target = shared["AArch64_SystemAccessTraptoEL1orEL2"]
        assert "if EL2Enabled() && HCR_EL2().TGE == '1' then EL2 else EL1" in target
        assert "AArch64_SystemAccessTrap(target_el, ec);" in target
        trap = shared["AArch64_SystemAccessTrap"]
        assert "preferred_exception_return : bits(64) = ThisInstrAddr{}();" in trap
        assert "AArch64_TakeException(target_el, except, preferred_exception_return, vect_offset)" in trap
        assert "when Exception_SystemRegisterTrap => ec = 0x18;" in shared["AArch64_ExceptionClass"]
        assert "il = if ThisInstrLength() == 32 then '1' else '0';" in shared["AArch64_ExceptionClass"]
        iss = shared["AArch64_SystemAccessTrapSyndrome"].split("when 0x18 =>", 1)[1]
        assert "instr = ThisInstr();" in iss
        for dst, src in [("21:20", "20:19"), ("19:17", "7:5"), ("16:14", "18:16"),
                         ("13:10", "15:12"), ("9:5", "4:0"), ("4:1", "11:8"), ("0", "21")]:
            assert f"except.syndrome.iss[{dst}] = instr[{src}];" in iss

    with tarfile.open(sysreg_archive, "r:*") as source:
        register = xml_entry(source, f"{SYSREG}/AArch64-daif.xml")
        accesses = {item.attrib["accessor"]: item for item in register.iter("access_mechanism")}
        for name, effect, op0, op2 in [
            ("MRS DAIF", "X{64}(t) = Zeros{54} :: PSTATE.[D,A,I,F] :: Zeros{6};", 3, 1),
            ("MSRregister DAIF", "PSTATE.[D,A,I,F] = X{64}(t)[9:6];", 3, 1),
            ("MSRimmediate DAIFSet", None, 0, 6),
            ("MSRimmediate DAIFClr", None, 0, 7),
        ]:
            access = accesses[name]
            enc = {e.attrib["n"]: int(e.attrib["v"], 2) for e in access.findall(".//enc")}
            assert enc.pop("op0") == op0 and enc.pop("op2") == op2
            assert enc.pop("op1") == 3 and enc.pop("CRn") == 4
            if effect:
                assert enc == {"CRm": 2}
                rules = flatten(access.find("access_permission"))
                assert "if !IsFeatureImplemented(FEAT_AA64) then Undefined();" in rules
                assert "elsif PSTATE.EL == EL0 then if EffectivelyAtEL0InHost() || SCTLR_EL1().UMA == '0' then AArch64_SystemAccessTraptoEL1orEL2(0x18);" in rules
                for level in (1, 2, 3):
                    assert f"elsif PSTATE.EL == EL{level} then {effect}" in rules
                assert rules.count(effect) == 4
            else:
                assert not enc

        for name, field, bit in [
            ("sctlr_el1", "UMA", 9),
            ("hcr_el2", "TGE", 27),
        ]:
            register = xml_entry(source, f"{SYSREG}/AArch64-{name}.xml")
            found = {(int(f.findtext("field_msb")), int(f.findtext("field_lsb")))
                     for f in register.iter("field") if f.findtext("field_name") == field}
            assert found == {(bit, bit)}


def prove_model():
    checked = 0

    def prove(claim):
        nonlocal checked
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim
        checked += 1

    pstate, source = (BitVec(name, 64) for name in ("pstate", "source"))
    amount = BitVec("amount", 4)
    el = BitVec("el", 2)
    el2, vhe_a64, e2h, tge, uma = (Bool(name) for name in ("el2", "vhe_a64", "e2h", "tge", "uma"))
    host = And(el2, vhe_a64, e2h, tge)
    trap = And(el == 0, Or(host, Not(uma)))
    target = If(And(el2, tge), BitVecVal(2, 2), BitVecVal(1, 2))
    prove(trap == Or(And(el == 0, host), And(el == 0, Not(host), Not(uma))))
    prove(Implies(And(el == 0, host), And(trap, target == 2)))
    prove(Implies(And(uma, Not(host)), Not(trap)))
    prove(Implies(el != 0, Not(trap)))
    prove(Implies(And(trap, Not(el2)), target == 1))
    prove(Implies(And(trap, el2, Not(tge)), target == 1))
    prove(Implies(And(trap, el2, tge), target == 2))

    immediate = ZeroExt(60, amount) << 6
    read = pstate & MASK
    write = (pstate & ~MASK) | (source & MASK)
    set_masks = pstate | immediate
    clear_masks = pstate & ~immediate
    prove(read == Concat(BitVecVal(0, 54), Extract(9, 6, pstate), BitVecVal(0, 6)))
    prove(Extract(9, 6, write) == Extract(9, 6, source))
    prove(((pstate & ~MASK) | (BitVecVal(0, 64) & MASK)) == (pstate & ~MASK))
    for op in (write, set_masks, clear_masks):
        prove(op & ~MASK == pstate & ~MASK)
        prove(Implies(trap, If(trap, pstate, op) == pstate))
    for bit in range(4):
        current = Extract(bit + 6, bit + 6, pstate)
        select = Extract(bit, bit, amount)
        prove(Extract(bit + 6, bit + 6, set_masks) == (current | select))
        prove(Extract(bit + 6, bit + 6, clear_masks) == (current & ~select))

    def syndrome(word):
        return (0x62000000 | ((LShR(word, 19) & 3) << 20)
                | ((LShR(word, 5) & 7) << 17) | ((LShR(word, 16) & 7) << 14)
                | ((LShR(word, 12) & 15) << 10) | ((word & 31) << 5)
                | ((LShR(word, 8) & 15) << 1) | (LShR(word, 21) & 1))

    word = BitVec("word", 32)
    esr = syndrome(word)
    prove(esr == Concat(
        BitVecVal(0x18, 6), BitVecVal(1, 1), BitVecVal(0, 3),
        Extract(20, 19, word), Extract(7, 5, word), Extract(18, 16, word),
        Extract(15, 12, word), Extract(4, 0, word), Extract(11, 8, word), Extract(21, 21, word),
    ))
    imm32 = ZeroExt(28, amount)
    for base, prefix in [(0xD50340DF, 0x620CD3E0), (0xD50340FF, 0x620ED3E0)]:
        prove(syndrome(base | (imm32 << 8)) == (prefix | (imm32 << 1)))
    rt = ZeroExt(27, BitVec("rt", 5))
    for base, prefix in [(0xD53B4220, 0x6232D005), (0xD51B4220, 0x6232D004)]:
        prove(syndrome(base | rt) == (prefix | (rt << 5)))
    return checked


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive", type=Path)
    parser.add_argument("sysreg_archive", type=Path)
    parser.add_argument("--native", type=Path, help="path to the compiled DAIF example")
    parser.add_argument("--qemu-log", type=Path, help="log from the standalone bare-metal replay")
    args = parser.parse_args()
    check_arm_xml(args.isa_archive, args.sysreg_archive)
    print(f"DAIF September 2026 XML and {prove_model()} SMT obligations passed")
    if args.native:
        result = subprocess.run([str(args.native.resolve())], check=True, capture_output=True, text=True)
        assert NATIVE_PASS in result.stdout.splitlines(), result.stdout
        print(NATIVE_PASS)
    if args.qemu_log:
        lines = args.qemu_log.read_text(encoding="utf-8").splitlines()
        assert QEMU_PASS in lines and not any("DAIF QEMU: unexpected" in line for line in lines), lines
        print(QEMU_PASS)


if __name__ == "__main__":
    main()
