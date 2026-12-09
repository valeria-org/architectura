#!/usr/bin/env python3
"""Verify LS64 privilege checks and fault priority against September Arm XML."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
import tarfile
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Concat, Extract, If, Implies, Not, Or, Solver, unsat


ISA = "ISA_A64_xml_A_profile-2026-09"
SYSREG = "SysReg_xml_A_profile-2026-09"
FORMS = [
    ("ld64b", "LDST64B", "ALS", 2, False, "MemLoad64B"),
    ("st64b", "LDST64B", "ALS", 2, False, "MemStore64B"),
    ("st64bv", "ST64BV", "ASR", 0, False, "MemStore64BWithRet"),
    ("st64bv0", "ST64BV0", "AS0", 1, False, "MemStore64BWithRet"),
    ("lda64b", "LDST64B", "ALS", 8, True, "MemLoad64B"),
    ("stl64b", "LDST64B", "ALS", 8, True, "MemStore64B"),
    ("stl64bv", "ST64BV", "ASR", 6, True, "MemStore64BWithRet"),
    ("stl64bv0", "ST64BV0", "AS0", 7, True, "MemStore64BWithRet"),
]


def flatten(element):
    return " ".join("".join(element.itertext()).split())


def xml(source, name):
    return ET.parse(source.extractfile(f"{name}.xml")).getroot()


def in_order(text, *statements):
    offset = 0
    for statement in statements:
        offset = text.index(statement, offset) + len(statement)


def check_arm_xml(isa_archive, sysreg_archive):
    with tarfile.open(isa_archive) as source:
        shared = {
            entry.get("name", "").rsplit("/", 1)[-1]: flatten(entry)
            for entry in xml(source, f"{ISA}/shared_pseudocode").iter("ps")
        }
        for name, check, field, iss, ordered, transfer in FORMS:
            decode, op = map(flatten, xml(source, f"{ISA}/{name}").findall(".//ps"))
            capability = {"ALS": "LS64", "ASR": "LS64_V", "AS0": "LS64_ACCDATA"}[field]
            assert f"!IsFeatureImplemented(FEAT_{capability})" in decode
            assert ("!IsFeatureImplemented(FEAT_LSC64B)" in decode) == ordered
            assert f"acqrel : boolean = {str(ordered).upper()};" in decode
            guard = f"Check{check}Enabled"
            in_order(op, f"{guard}(acqrel)", "CheckSPAlignment();", f"{transfer}(address")
            if field == "AS0":
                in_order(op, f"{guard}(acqrel)", "ACCDATA_EL1()[31:0]", "CheckSPAlignment();")

            helper = shared[guard]
            normal_iss = iss - (6 if ordered else 0)
            assert f"if acqrel then 0x{normal_iss + 6:x}[24:0] else 0x{normal_iss:x}[24:0]" in helper
            in_order(
                helper,
                "if PSTATE.EL == EL0 then if !IsInHost() then",
                f"SCTLR_EL1().En{field} == '0'",
                "if EL2Enabled() && HCR_EL2().TGE == '1' then EL2 else EL1",
                f"SCTLR_EL2().En{field} == '0'",
                "if !trap && EL2Enabled() && ((PSTATE.EL == EL0 && !IsInHost()) || PSTATE.EL == EL1)",
                f"!IsHCRXEL2Enabled() || HCRX_EL2().En{field} == '0'",
                "AArch64_OtherInstrTrap(target_el, iss);",
            )
            if field == "AS0":
                in_order(
                    helper,
                    "PSTATE.EL != EL3 && HaveEL(EL3) && SCR_EL3().EnAS0 == '0' && EL3SDDUndefPriority()",
                    "SCTLR_EL1().EnAS0 == '0'",
                    "HCRX_EL2().EnAS0 == '0'",
                    "HaveEL(EL3) && SCR_EL3().EnAS0 == '0'",
                    "if target_el == EL3 && EL3SDDUndef() then Undefined()",
                )
            else:
                assert "SCR_EL3" not in helper
            mem = shared[transfer]
            in_order(mem, "AArch64_UnalignedAccessFaults", "AlignmentFault", "AArch64_TranslateAddress")

        assert "elsif accdesc.ls64 then return TRUE" in shared["AArch64_UnalignedAccessFaults"]
        assert "AlignDownSize(sp, 16)" in shared["CheckSPAlignment"]
        assert "Halted() && EDSCR().SDD == '1'" in shared["EL3SDDUndef"]
        assert 'ImpDefBool("EL3 trap priority when SDD == \'1\'")' in shared["EL3SDDUndefPriority"]
        in_order(
            shared["IsHCRXEL2Enabled"],
            "IsFeatureImplemented(FEAT_HCX)",
            "ELUsingAArch32(EL2)",
            "HaveEL(EL3) && SCR_EL3().HXEn == '0'",
            "return EL2Enabled()",
        )
        assert "EffectiveHCR_EL2_E2H()::HCR_EL2().TGE == '11'" in shared["ELIsInHost"]
        exception = shared["AArch64_ExceptionClass"]
        assert "Exception_OtherTrap => ec = 0x0A" in exception
        assert "Exception_SPAlignment => ec = 0x26" in exception

    with tarfile.open(sysreg_archive) as source:
        for register, fields in {
            "sctlr_el1": {"EnALS": 56, "EnASR": 54, "EnAS0": 55},
            "sctlr_el2": {"EnALS": 56, "EnASR": 54, "EnAS0": 55},
            "hcrx_el2": {"EnALS": 1, "EnASR": 2, "EnAS0": 0},
            "scr_el3": {"EnAS0": 36, "ADEn": 37, "HXEn": 38},
        }.items():
            page = xml(source, f"{SYSREG}/AArch64-{register}")
            found = {
                field.findtext("field_name"): (int(field.findtext("field_msb")), int(field.findtext("field_lsb")))
                for field in page.findall(".//field")
                if field.findtext("field_name") in fields
            }
            assert found == {name: (bit, bit) for name, bit in fields.items()}, register
        accdata = xml(source, f"{SYSREG}/AArch64-accdata_el1")
        assert any(
            field.findtext("field_name") == "ACCDATA"
            and field.findtext("field_msb") == "31"
            and field.findtext("field_lsb") == "0"
            for field in accdata.findall(".//field")
        )


def check_model():
    checks = 0

    def prove(claim):
        nonlocal checks
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim
        checks += 1

    el = BitVec("el", 2)
    el2, el3, e2h, tge, hc, hcrx_enabled, en_as0, sdd, priority = (
        Bool(var) for var in ("has_el2", "has_el3", "host_e2h", "tge", "hcrx_bit",
                              "hcrx_enabled", "scr_en_as0", "debug_sdd", "early_el3")
    )
    sctlr1, sctlr2, features, uses_sp, check_sp = (
        Bool(var) for var in ("sctlr1", "sctlr2", "features", "uses_sp", "check_sp")
    )
    raw_low = BitVec("address_low", 6)
    host = And(el2, e2h, tge)
    trap2gate = And(el2, Or(el == 1, And(el == 0, Not(host))), Not(And(hcrx_enabled, hc)))
    allowed, trap1, trap2, trap3, undef = (BitVecVal(value, 3) for value in range(5))
    for _, _, field, iss, _, _ in FORMS:
        guarded = And(field == "AS0", el != 3, el3, Not(en_as0))
        early = And(guarded, sdd, priority)
        sctlr_gate = And(el == 0, Not(If(host, sctlr2, sctlr1)))
        # State-machine reading of Arm's trap variable and the EL3 override.
        lower = If(sctlr_gate, If(And(el2, tge), trap2, trap1), allowed)
        lower = If(And(lower == allowed, trap2gate), trap2, lower)
        late = If(And(lower == allowed, guarded), If(sdd, undef, trap3), lower)
        official = If(Or(Not(features), early), undef, late)
        # Mutually exclusive cases of the Rust policy by exception level.
        implementation = If(
            Or(Not(features), early), undef,
            If(And(el == 0, host, Not(sctlr2)), trap2,
               If(And(el == 0, Not(host), Not(sctlr1)), If(And(el2, tge), trap2, trap1),
                  If(trap2gate, trap2, If(guarded, If(sdd, undef, trap3), allowed)))),
        )
        prove(official == implementation)
        prove((implementation == allowed) == And(features, Not(sctlr_gate), Not(trap2gate), Not(guarded)))
        prove(Implies(features, (implementation == trap3) == And(guarded, Not(sdd), Not(sctlr_gate), Not(trap2gate))))
        prove(Implies(And(features, el == 3), implementation == allowed))
        prove(Implies(And(features, el == 0, host, sctlr2, Not(guarded)), implementation == allowed))
        prove(Implies(And(features, sctlr_gate, Not(early), Not(And(el2, tge))), implementation == trap1))
        prove(Implies(And(features, guarded, sdd, priority), implementation == undef))
        syndrome = BitVecVal(0x2a000000 | iss, 32)
        prove(And(Extract(31, 26, syndrome) == 0x0a, Extract(25, 25, syndrome) == 1, Extract(24, 0, syndrome) == iss))

        sp_failed = And(uses_sp, check_sp, Extract(3, 0, raw_low) != 0)
        address_fault = If(implementation != allowed, 0, If(sp_failed, 1, If(raw_low != 0, 2, 0)))
        prove(Implies(implementation != allowed, address_fault == 0))
        prove((address_fault == 1) == And(implementation == allowed, sp_failed))
        prove((address_fault == 2) == And(implementation == allowed, Not(sp_failed), raw_low != 0))

    xt, accdata = BitVec("xt", 64), BitVec("accdata", 64)
    prove(Concat(Extract(63, 32, xt), Extract(31, 0, accdata))
          == (xt & 0xffffffff00000000) | (accdata & 0xffffffff))
    return checks


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive", type=Path)
    parser.add_argument("sysreg_archive", type=Path)
    parser.add_argument("--native", type=Path, help="run the decoded reference probe")
    args = parser.parse_args()
    check_arm_xml(args.isa_archive, args.sysreg_archive)
    print(f"LS64 September XML and {check_model()} SMT obligations passed")
    if args.native:
        probe = subprocess.run([str(args.native.resolve())], check=True, capture_output=True, text=True)
        assert "LS64 verified 154 directed decoded access cases" in probe.stdout.splitlines(), probe.stdout
        print(probe.stdout.strip())


if __name__ == "__main__":
    main()
