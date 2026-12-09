#!/usr/bin/env python3
"""Check Arm's A64 stack-bank selection and explicit stack register accesses."""

import argparse
from pathlib import Path
import re
import subprocess
import tarfile
from xml.etree import ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, Not, Or, Solver, unsat


ISA = "ISA_A64_xml_A_profile-2026-09"
SYSREG = "SysReg_xml_A_profile-2026-09"
FORMS = {
    "currentel": (0xd5384240, None),
    "spsel": (0xd5384200, 0xd5184200),
    "sp_el0": (0xd5384100, 0xd5184100),
    "sp_el1": (0xd53c4100, 0xd51c4100),
    "sp_el2": (0xd53e4100, 0xd51e4100),
}
NATIVE = Path(__file__).resolve().parents[1] / "architectura/examples/arm64_stack_control_probe.rs"


def load(archive, name):
    with archive.extractfile(name) as file:
        return ET.parse(file).getroot()


def normalized(node):
    return " ".join("".join(node.itertext()).split())


def verify_arm(isa_path, sysreg_path):
    with tarfile.open(sysreg_path) as archive:
        for name, words in FORMS.items():
            register = load(archive, f"{SYSREG}/AArch64-{name}.xml")
            modes = {
                mechanism.get("accessor").split()[0]: mechanism
                for mechanism in register.findall(".//access_mechanism")
            }
            for operation, word in zip(("MRS", "MSRregister"), words):
                if word is None:
                    assert operation not in modes
                    continue
                mechanism = modes[operation]
                fields = {e.get("n"): int(e.get("v"), 2) for e in mechanism.findall(".//enc")}
                selector = sum(fields[key] << shift for key, shift in (
                    ("op0", 14), ("op1", 11), ("CRn", 7), ("CRm", 3), ("op2", 0)
                ))
                assert word == (0xd5200000 if operation == "MRS" else 0xd5000000) | (selector << 5)
                access = normalized(mechanism.find(".//pstext"))
                assert "PSTATE.EL == EL0 then Undefined()" in access
                if name == "currentel":
                    assert "EffectiveHCR_EL2_NVx() IN {'xx1'}" in access
                    assert "Zeros{60} :: '10' :: Zeros{2}" in access
                elif name == "spsel":
                    assert ("Zeros{63} :: PSTATE.SP" if operation == "MRS" else "PSTATE.SP = X{64}(t)[0]") in access
                elif name == "sp_el0":
                    assert access.count("PSTATE.SP == '0' then Undefined()") == 3
                elif name == "sp_el1":
                    nested = access.index("EffectiveHCR_EL2_NVx() IN {'1x1'}")
                    trap = access.index("EffectiveHCR_EL2_NVx() IN {'xx1'}")
                    assert nested < access.index("NVMem(0x240)") < trap
                    assert trap < access.index("AArch64_SystemAccessTrap(EL2, 0x18)")
                elif name == "sp_el2":
                    assert "PSTATE.EL == EL1 then Undefined()" in access
                    assert "PSTATE.EL == EL2 then Undefined()" in access
                    assert "PSTATE.EL == EL3" in access and "SP_EL2()" in access

    with tarfile.open(isa_path) as archive:
        immediate = load(archive, f"{ISA}/msr_imm.xml")
        rows = [list(map(normalized, row)) for row in immediate.findall(".//row")]
        assert any(row[:4] == ["xxxx", "000", "101", "SPSel"] for row in rows)
        decode = normalized(immediate.find(".//pstext[@section='Decode']"))
        operation = normalized(immediate.find(".//pstext[@section='Execute']"))
        assert "when '00x' => min_EL = EL1" in decode
        assert "when '000 101' => field = PSTATEField_SP" in decode
        assert "let operand : bits(4) = CRm" in decode
        assert "if UInt(PSTATE.EL) < UInt(min_EL) then Undefined()" in operation
        assert "when PSTATEField_SP => PSTATE.SP = operand[0]" in operation

    words = {int(word, 16) for word in re.findall(r"const (?:MRS_|MSR_|SPSEL_IMMEDIATE)[A-Z0-9_]*: u32 = (0x[0-9a-f_]+)", NATIVE.read_text())}
    assert words == {0xd50040bf, *(word for pair in FORMS.values() for word in pair if word is not None)}
    print("Arm September 2026 ISA and SysReg XML checked 10 CurrentEL, SPSel and SP_ELx encodings")


def verify_model():
    # The reference PE stores the selected SP separately from inactive banks.
    old_ps = BitVec("old_pstate", 64)
    old_active = BitVec("old_active_sp", 64)
    old_banks = [BitVec(f"old_sp_el{el}", 64) for el in range(4)]
    requested_sp = Bool("requested_SP")
    old_el = Extract(3, 2, old_ps)
    old_selection = Extract(0, 0, old_ps) == 1
    new_ps = (old_ps & ~1) | If(requested_sp, BitVecVal(1, 64), BitVecVal(0, 64))
    changed = old_selection != requested_sp
    claims = [new_ps & ~1 == old_ps & ~1, (Extract(0, 0, new_ps) == 1) == requested_sp]
    for level in range(1, 4):
        selecting_here = old_el == level
        old_bank = If(old_selection, BitVecVal(level, 2), BitVecVal(0, 2))
        new_active = If(changed, If(requested_sp, old_banks[level], old_banks[0]), old_active)
        new_banks = [If(And(changed, old_bank == index), old_active, bank) for index, bank in enumerate(old_banks)]
        claims += [
            Implies(And(selecting_here, changed, requested_sp), new_active == old_banks[level]),
            Implies(And(selecting_here, changed, Not(requested_sp)), new_active == old_banks[0]),
            Implies(And(selecting_here, Not(changed)), new_active == old_active),
        ]
        for index, old_bank_value in enumerate(old_banks):
            claims += [
                Implies(And(selecting_here, changed, old_bank == index), new_banks[index] == old_active),
                Implies(And(selecting_here, Or(Not(changed), old_bank != index)), new_banks[index] == old_bank_value),
            ]

    raw_nv = BitVec("effective_HCR_NVx", 3)
    el2_enabled = Bool("EL2Enabled")
    nv = If(el2_enabled, raw_nv, BitVecVal(0, 3))
    virtual = And(old_el == 1, (nv & 1) == 1)
    reported_el = If(virtual, BitVecVal(2, 2), old_el)
    nested = And(virtual, (nv & 4) == 4)
    trap = And(virtual, (nv & 4) == 0)
    claims += [
        Implies(virtual, reported_el == 2),
        Implies(Not(virtual), reported_el == old_el),
        Implies(Not(el2_enabled), And(Not(nested), Not(trap))),
        Implies(old_el != 1, And(Not(nested), Not(trap))),
        Implies(nested, Not(trap)),
        Implies(trap, Not(nested)),
        virtual == Or(nested, trap),
    ]
    for claim in claims:
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim
    print(f"{len(claims)} SMT obligations about live SP bank handoff and nested access routing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa", type=Path)
    parser.add_argument("sysreg", type=Path)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    verify_arm(args.isa, args.sysreg)
    verify_model()
    if args.native:
        output = subprocess.check_output([args.native.resolve()], text=True)
        assert "A64 stack control matched live SP banks, CurrentEL and nested access routing" in output
        print(output, end="")


if __name__ == "__main__":
    main()
