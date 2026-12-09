#!/usr/bin/env python3
"""Verify AArch64 EL2/EL3 exception transitions against September 2026 Arm."""

from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from z3 import (
    And, BitVec, BitVecVal, Bool, Extract, If, Implies, IntVal, Not, Or,
    SignExt, Solver, UGT, ZeroExt, unsat,
)

ISA_ROOT = "ISA_A64_xml_A_profile-2026-09"
SYSREG_ROOT = "SysReg_xml_A_profile-2026-09"
FIXTURE = Path(__file__).resolve().parents[1] / "architectura/tests/reference/fixtures/arm64_gcs_higher_exception_qemu_probe.S"


def compact(element):
    return " ".join("".join(element.itertext()).split())


def ordered(text, *tokens):
    start = 0
    for token in tokens:
        start = text.index(token, start) + len(token)


def verify_arm(isa_path, register_path):
    with tarfile.open(isa_path, "r:*") as archive:
        def page(name):
            return ET.parse(archive.extractfile(f"{ISA_ROOT}/{name}.xml"))

        eret = compact(page("eret").find(".//pstext[@section='Execute']"))
        ereta = compact(page("ereta").find(".//pstext[@section='Execute']"))
        ordered(eret, "PSTATE.EL == EL0", "AArch64_CheckForERetTrap(", "ELR_ELx()", "AArch64_ExceptionReturn(target, SPSR_ELx())")
        ordered(ereta, "PSTATE.EL == EL0", "AArch64_CheckForERetTrap(", "ELR_ELx()", "SP{64}()",
                "AuthIA(", "AuthIB(", "AArch64_ExceptionReturn(target, SPSR_ELx())")

        helpers = {p.attrib["name"].rsplit("/", 1)[-1]: compact(p.find("pstext"))
                   for p in page("shared_pseudocode").findall(".//ps")}
        ordered(helpers["AArch64_CheckForERetTrap"], "PSTATE.EL == EL1 && EL2Enabled()", "HFGITR_EL2().ERET == '1'",
                "EffectiveHCR_EL2_NVx()[0] == '1'", "EffectiveHCRX_EL2_NVTGE() == '1'",
                "NVHCR_EL2().TGE == '0' && SPSR_EL1()[3:2] == '0x'", "ThisInstrAddr{}()", "Exception_ERetTrap",
                "except.syndrome.iss[1] = '0'", "except.syndrome.iss[1] = '1'", "pac_uses_key_a then '0' else '1'",
                "AArch64_TakeException(EL2")
        ordered(helpers["EffectiveHCRX_EL2_NVTGE"], "FEAT_NV3", "SCR2_EL3().NV3En == '0'",
                "EffectiveHCR_EL2_NVx() != '101'", "!IsHCRXEL2Enabled()", "HCRX_EL2().NVTGE")
        ordered(helpers["ELFromSPSR"], "el = spsr[3:2]", "!Halted() && IsFeatureImplemented(FEAT_NV3)",
                "spsr[3:2] == '10' && PSTATE.EL == EL1", "EffectiveHCRX_EL2_NVTGE() == '1'", "el = EL1",
                "!HaveEL(el)", "spsr[1] == '1'", "el == EL0 && spsr[0] == '1'", "effective_nse_ns == '10'",
                "!IsSecureEL2Enabled() && EffectiveSCR_EL3_NS() == '0'")
        ordered(helpers["IllegalExceptionReturn"], "ELFromSPSR", "UInt(target) > UInt(PSTATE.EL)", "ELUsingAArch32K(target)",
                "target == EL1 && HCR_EL2().TGE == '1'", "!IsSecureBelowEL3() || IsSecureEL2Enabled()",
                "spsr[3:2] == '01'", "EffectiveHCR_EL2_NVx() == '101'", "NVHCR_EL2().TGE == '1'",
                "PSTATE.EXLOCK == '0'", "PSTATE.EL == target && GetCurrentEXLOCKEN()")
        ordered(helpers["AArch64_CallSupervisor"], "NextInstrAddr{}()", "Exception_SupervisorCall",
                "UInt(PSTATE.EL) > UInt(EL1)", "AArch64_TakeException(PSTATE.EL")
        ordered(helpers["AArch64_TakeException"], "SCTLR_EL(target_el).EIS == '1'", "SynchronizeContext()",
                "UInt(target_el) > UInt(PSTATE.EL)", "target_el == EL3", "ELUsingAArch32(EL2)", "ELUsingAArch32(EL1)",
                "IsInHost() && PSTATE.EL == EL0 && target_el == EL2", "ELUsingAArch32(EL0)",
                "ELUsingAArch32(target_el - 1)", "if lower_32 then 0x600 else 0x400", "PSTATE.SP == '1'",
                "vect_offset + 0x200", "VBAR_EL(target_el)[63:11]", "GetPSRFromPSTATE",
                "EffectiveHCR_EL2_NVx() IN {'x01', '111'}", "spsr[3:2] = '10'")
        ordered(helpers["AArch64_ExceptionReturn"], "SynchronizeContext()", "IllegalExceptionReturn{64}(spsr)",
                "SetPSTATEFromPSR", "ClearExclusiveLocal", "SendEventLocal", "illegal_psr_state && spsr[4] == '1'",
                "new_pc[63:32] = ARBITRARY", "new_pc[1:0] = ARBITRARY", "AArch64_BranchAddr(new_pc, PSTATE.EL)", "BranchToAddr")
        ordered(helpers["EffectiveTBI"], "when EL1", "TCR_EL1().TBI1", "when EL2", "FEAT_VHE",
                "ELIsInHost(el)", "TCR_EL2().TBI1", "tbi = TCR_EL2().TBI;", "when EL3", "tbi = TCR_EL3().TBI;", "tbid == '0'")
        ordered(helpers["AArch64_BranchAddr"], "msbit == 63", "el IN {EL0, EL1} || ELIsInHost(el)",
                "SignExtend{64}", "ZeroExtend{64}")

    with tarfile.open(register_path, "r:*") as archive:
        def register(name):
            return ET.parse(archive.extractfile(f"{SYSREG_ROOT}/AArch64-{name}.xml")).getroot()

        esr = compact(register("esr_el2"))
        assert "0b011010 Trapped ERET, ERETAA, or ERETAB" in esr
        assert "0b1000 EL2 with SP_EL0 (EL2t)" in compact(register("spsr_el2"))
        assert "0b1001 EL2 with SP_EL2 (EL2h)" in compact(register("spsr_el2"))
        assert "0b1100 EL3 with SP_EL0 (EL3t)" in compact(register("spsr_el3"))
        assert "0b1101 EL3 with SP_EL3 (EL3h)" in compact(register("spsr_el3"))
        fgt = register("hfgitr_el2")
        assert any(field.findtext("field_name") == "ERET" and field.findtext("field_lsb") == "51"
                   for field in fgt.findall(".//field"))


def verify_model():
    current, saved = BitVec("current_el", 2), BitVec("saved_mode", 5)
    nv, lower_security = BitVec("effective_nvx", 3), BitVec("effective_scr_nse_ns", 2)
    el2, fgt, nv3, nv3en, hcrx, nvtge_bit, halted, nvtge_tge = (
        Bool(n) for n in ("el2_enabled", "effective_fgt_eret", "nv3", "nv3en", "hcrx_enabled", "nvtge_bit",
                          "halted", "nvhcr_tge"))
    is_a32 = Extract(4, 4, saved) == 1
    saved_el = Extract(3, 2, saved)
    nvtge = And(nv3, nv3en, hcrx, nv == 5, nvtge_bit)
    remap = And(Not(is_a32), Not(halted), nvtge, current == 1, saved_el == 2)
    physical = If(remap, BitVecVal(1, 2), saved_el)
    coarse = And(Extract(0, 0, nv) == 1,
                 Or(Not(nvtge), And(Not(nvtge_tge), Extract(1, 1, saved_el) == 0)))
    traps = And(current == 1, el2, Or(fgt, coarse))

    has_el3, rme, secure_el2, implemented_dst, width_a64, hcr_tge, below_secure = (
        Bool(n) for n in ("has_el3", "rme", "secure_el2_enabled", "target_implemented", "target_a64", "hcr_tge",
                          "below_el3_secure"))
    enabled_lock, locked = Bool("effective_exlocken"), Bool("live_exlock")
    valid = And(Not(is_a32), Extract(1, 1, saved) == 0,
                Or(physical != 0, Extract(0, 0, saved) == 0), implemented_dst,
                Not(And(rme, physical != 3, lower_security == 2)),
                Not(And(physical == 2, has_el3, Extract(0, 0, lower_security) == 0, Not(secure_el2))))
    illegal = Or(Not(valid), UGT(physical, current), Not(width_a64),
                 And(el2, physical == 1, hcr_tge, Or(Not(below_secure), secure_el2)),
                 And(Not(halted), nvtge, current == 1, saved_el == 1, nvtge_tge),
                 And(current == physical, enabled_lock, Not(locked)))
    actual = If(illegal, current, physical)

    auth, key_b, pac_aborts = (Bool(s) for s in ("authenticated_instruction", "key_b", "pac_aborts"))
    pc, source_sp = BitVec("pc", 64), BitVec("source_sp", 64)
    syndrome = BitVecVal(0x6a000000, 32) | If(auth, If(key_b, BitVecVal(3, 32), BitVecVal(2, 32)), BitVecVal(0, 32))
    auth_starts = And(current != 0, auth, Not(traps))
    tbi, tbid, authenticated_extension, vhe, e2h, el2_a64 = (
        Bool(n) for n in ("selected_tbi", "selected_tbid", "pauth_implemented", "vhe", "effective_e2h", "el2_a64"))
    ignore_top = And(tbi, Or(Not(authenticated_extension), Not(tbid)))
    host = And(vhe, e2h, el2, el2_a64, Or(actual == 2, And(actual == 0, hcr_tge)))
    two_ranges = Or(actual == 0, actual == 1, host)
    raw_target = BitVec("raw_target", 64)
    normalized = If(And(illegal, is_a32), raw_target & BitVecVal(0x00000000fffffffc, 64),
                    If(ignore_top, If(two_ranges, SignExt(8, Extract(55, 0, raw_target)),
                                       ZeroExt(8, Extract(55, 0, raw_target))), raw_target))
    entry_level = BitVec("entry_level", 2)
    vector_lower32, spx = Bool("entry_vector_uses_aarch32_lower_group"), Bool("entry_source_spx")
    vector_group = If(UGT(entry_level, current), If(vector_lower32, IntVal(0x600), IntVal(0x400)),
                      If(spx, IntVal(0x200), IntVal(0)))
    cases = [
        Implies(Or(current != 1, Not(el2)), Not(traps)),
        Implies(And(current == 1, el2, fgt), And(traps, Not(auth_starts))),
        Implies(And(current == 1, el2, Not(fgt), Extract(0, 0, nv) == 1, Not(nvtge)), traps),
        Implies(And(current == 1, el2, Not(fgt), nvtge, saved_el == 2), Not(traps)),
        Implies(And(current == 1, el2, Not(fgt), nvtge, saved_el == 1, Not(nvtge_tge)), traps),
        Implies(And(current == 1, el2, Not(fgt), Not(halted), nvtge, saved_el == 1, nvtge_tge),
                And(Not(traps), illegal)),
        Implies(remap, physical == 1),
        Implies(And(remap, enabled_lock, Not(locked)), illegal),
        Implies(And(current == 3, rme, lower_security == 2, physical != 3), And(illegal, actual == 3)),
        Implies(And(current == 3, has_el3, Not(secure_el2), physical == 2, Extract(0, 0, lower_security) == 0), illegal),
        Implies(UGT(physical, current), illegal),
        Implies(And(traps, Not(auth)), syndrome == 0x6a000000),
        Implies(And(traps, auth, Not(key_b)), And(syndrome == 0x6a000002, Not(auth_starts))),
        Implies(And(traps, auth, key_b), And(syndrome == 0x6a000003, Not(auth_starts))),
        Implies(And(Not(And(illegal, is_a32)), Not(ignore_top)), normalized == raw_target),
        Implies(And(Not(And(illegal, is_a32)), ignore_top, Not(two_ranges)), Extract(63, 56, normalized) == 0),
        Implies(And(Not(And(illegal, is_a32)), ignore_top, two_ranges, Extract(55, 55, raw_target) == 1),
                Extract(63, 56, normalized) == 0xff),
        Implies(And(illegal, is_a32), And(Extract(63, 32, normalized) == 0, Extract(1, 0, normalized) == 0,
                                         Extract(31, 2, normalized) == Extract(31, 2, raw_target))),
        Implies(And(UGT(entry_level, current), Not(vector_lower32)), vector_group == 0x400),
        Implies(And(UGT(entry_level, current), vector_lower32), vector_group == 0x600),
        Implies(And(entry_level == current, spx), vector_group == 0x200),
        Implies(And(entry_level == current, Not(spx)), vector_group == 0),
    ]
    # Model input latching at the architectural instruction boundaries.
    trap_elr = pc
    pac_modifier = source_sp
    return_commit = And(current != 0, Not(traps), Or(Not(auth), And(auth_starts, Not(pac_aborts))))
    cases.extend((Implies(traps, And(trap_elr == pc, Not(return_commit))),
                  Implies(And(auth_starts, pac_aborts), Not(return_commit)),
                  Implies(auth_starts, pac_modifier == source_sp),
                  Implies(actual == 3, Not(two_ranges)),
                  Implies(And(actual == 2, host), two_ranges)))
    for case in cases:
        solver = Solver()
        solver.add(Not(case))
        assert solver.check() == unsat, (case, solver)
    print(f"{len(cases)} SMT implications about ERET FGT/NV3, EL legality, vectors and target addresses")


def verify_qemu(args):
    with TemporaryDirectory(prefix="arm64-higher-eret-") as temporary:
        scratch = Path(temporary)
        obj, image = (scratch / name for name in ("probe.o", "probe.elf"))
        subprocess.run([args.assembler, "-triple=aarch64-none-elf", "-filetype=obj", str(FIXTURE),
                        "-o", str(obj)], check=True)
        subprocess.run([args.linker, "-Ttext=0x40200000", str(obj), "-o", str(image)], check=True)
        scenarios = [
            ("virt,virtualization=on", "EL2 banks, signed return and ERET/A/B FGT"),
            ("virt,virtualization=on,secure=on", "EL3 and EL2 banks, signed return and ERET/A/B FGT"),
        ]
        for machine, expected in scenarios:
            result = subprocess.run([args.qemu, "-M", machine, "-cpu", "max", "-accel", "tcg,thread=single", "-smp", "1",
                                     "-m", "128", "-nographic", "-monitor", "none", "-serial", "none", "-nic", "none",
                                     "-semihosting-config", "enable=on,target=native", "-kernel", str(image)],
                                    capture_output=True, text=True, timeout=10)
            assert result.returncode == 0 and expected in result.stderr, (machine, result.stderr)
            print(result.stderr.strip())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive", type=Path)
    parser.add_argument("sysreg_archive", type=Path)
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    parser.add_argument("--assembler", default="llvm-mc")
    parser.add_argument("--linker", default="ld.lld.exe" if os.name == "nt" else "ld.lld")
    parser.add_argument("--skip-qemu", action="store_true")
    args = parser.parse_args()
    verify_arm(args.isa_archive, args.sysreg_archive)
    verify_model()
    if not args.skip_qemu:
        verify_qemu(args)


if __name__ == "__main__":
    main()
