#!/usr/bin/env python3
"""Verify A64 EXLOCK-protected ELR/SPSR writes and exception boundaries."""

from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, Int, Not, Or, Solver, ZeroExt, unsat

ISA_ROOT = "ISA_A64_xml_A_profile-2026-09"
SYSREG_ROOT = "SysReg_xml_A_profile-2026-09"
FIXTURE = Path(__file__).resolve().parents[1] / "architectura/tests/reference/fixtures/arm64_gcs_exlock_qemu_probe.S"


def compact(element):
    return " ".join("".join(element.itertext()).split())


def ordered(text, *tokens):
    start = 0
    for token in tokens:
        start = text.index(token, start) + len(token)


def verify_arm(isa_archive, sysreg_archive):
    for path in (isa_archive, sysreg_archive):
        assert path.is_file(), path
    with tarfile.open(sysreg_archive, "r:*") as archive:
        for register, offset in (("ELR", "0x230"), ("SPSR", "0x160")):
            op2 = int(register == "ELR")
            for bank, op1 in ((1, 0), (2, 4), (3, 6), (12, 5)):
                file_bank = 1 if bank == 12 else bank
                dom = ET.parse(archive.extractfile(f"{SYSREG_ROOT}/AArch64-{register.lower()}_el{file_bank}.xml"))
                choices = [item for item in dom.findall(".//access_mechanism")
                           if item.findtext("encoding/access_instruction") == f"MSR {register}_EL{bank}, <Xt>"]
                assert len(choices) == 1, (register, bank)
                write = choices[0]
                encoding = {item.attrib["n"]: int(item.attrib["v"], 2) for item in write.findall("encoding/enc")}
                assert encoding == {"op0": 3, "op1": op1, "CRn": 4, "CRm": 0, "op2": op2}
                operation = compact(write.find("access_permission"))
                if bank == 1:
                    ordered(operation, "!IsFeatureImplemented(FEAT_AA64)", "PSTATE.EL == EL0", "PSTATE.EL == EL1",
                            "!(EffectiveHCR_EL2_NVx() IN {'x11'})", "EXLOCKException()", "== '011'",
                            "AArch64_SystemAccessTrap(EL2, 0x18)", "IN {'111'}", f"NVMem({offset})",
                            f"{register}_EL1() = X{{64}}(t)", "PSTATE.EL == EL2", "ELIsInHost(EL2)", "EXLOCKException()",
                            f"{register}_EL2() = X{{64}}(t)", f"{register}_EL1() = X{{64}}(t)", "PSTATE.EL == EL3")
                elif bank == 2:
                    ordered(operation, "PSTATE.EL == EL1", "IN {'xx1'}", "EXLOCKException()", "IN {'1x1'}",
                            f"{register}_EL1() = X{{64}}(t)", "IN {'xx1'}", "AArch64_SystemAccessTrap(EL2, 0x18)",
                            "PSTATE.EL == EL2", "EXLOCKException()", f"{register}_EL2() = X{{64}}(t)",
                            "PSTATE.EL == EL3", f"{register}_EL2() = X{{64}}(t)")
                elif bank == 3:
                    ordered(operation, "PSTATE.EL == EL0", "PSTATE.EL == EL1", "PSTATE.EL == EL2", "PSTATE.EL == EL3",
                            "EXLOCKException()", f"{register}_EL3() = X{{64}}(t)")
                else:
                    assert "FEAT_VHE" in compact(write.find("access_condition"))
                    ordered(operation, "PSTATE.EL == EL1", "== '101'", f"NVMem({offset})", "IN {'xx1'}",
                            "AArch64_SystemAccessTrap(EL2, 0x18)", "PSTATE.EL == EL2", "ELIsInHost(EL2)",
                            f"{register}_EL1() = X{{64}}(t)", "PSTATE.EL == EL3", "ELIsInHost(EL2)",
                            f"{register}_EL1() = X{{64}}(t)")
                    assert "EXLOCKException" not in operation
    with tarfile.open(isa_archive, "r:*") as archive:
        d = ET.parse(archive.extractfile(f"{ISA_ROOT}/shared_pseudocode.xml"))
        targets = {"EXLOCKException", "AArch64_TakeException", "GetPSRFromPSTATE", "AArch64_ExceptionReturn",
                   "IllegalExceptionReturn", "SetPSTATEFromPSR", "EffectiveHCR_EL2_NVx"}
        helpers = {key: compact(p.find("pstext")) for p in d.findall(".//ps")
                   if (key := p.attrib["name"].rsplit("/", 1)[-1]) in targets}
        ordered(helpers["EXLOCKException"], "Exception_GCSFail", "iss[24] = '0'", "iss[23:20] = '0001'",
                "iss[19:0] = Zeros{20}", "AArch64_TakeException(PSTATE.EL")
        ordered(helpers["AArch64_TakeException"], "GetPSRFromPSTATE", "PSTATE.EL == target_el",
                "GetCurrentEXLOCKEN()", "PSTATE.EXLOCK = '1'", "PSTATE.EL = target_el", "SPSR_ELx() = spsr")
        assert "spsr[34] = PSTATE.EXLOCK" in helpers["GetPSRFromPSTATE"]
        ordered(helpers["AArch64_ExceptionReturn"], "SynchronizeContext()", "IllegalExceptionReturn{64}(spsr)",
                "SetPSTATEFromPSR{64}(spsr, illegal_psr_state)", "ClearExclusiveLocal", "SendEventLocal", "BranchToAddr")
        assert "PSTATE.EL == target && GetCurrentEXLOCKEN()" in helpers["IllegalExceptionReturn"]
        ordered(helpers["SetPSTATEFromPSR"], "if illegal_psr_state then", "PSTATE.IL = '1'",
                "PSTATE.EXLOCK = spsr[34]", "State that is reinstated regardless")
        assert "Constraint_NVNV1_01 => return '010'" in helpers["EffectiveHCR_EL2_NVx"]


def verify_model():
    el, reg, nv = Int("el"), Int("reg"), Int("nv")
    aa64, gcs, vhe, host_el2, enabled, live = (
        Bool(name) for name in ("aa64", "gcs", "vhe", "host_el2", "enabled", "live")
    )
    host = And(vhe, host_el2)
    lock = And(gcs, enabled, live)
    undefined, bank1, bank2, bank3, nvmem, exlock, trap = range(7)
    is_el1, is_el2, is_el3, is_el12 = (reg == regnum for regnum in (1, 2, 3, 12))
    active = And(aa64, el != 0, Or(vhe, Not(is_el12)))
    nv_odd = Or(nv == 1, nv == 3, nv == 5, nv == 7)
    machine_el1 = If(is_el1, If(nv == 3, trap, If(nv == 7, nvmem, If(lock, exlock, bank1))),
                 If(is_el2, If(nv_odd, If(lock, exlock, If(nv >= 5, bank1, trap)), undefined),
                 If(is_el12, If(nv == 5, nvmem, If(nv_odd, trap, undefined)), undefined)))
    machine_el2 = If(Or(is_el2, And(is_el1, host)), If(lock, exlock, bank2),
                 If(Or(is_el1, And(is_el12, host)), bank1, undefined))
    machine_el3 = If(is_el3, If(lock, exlock, bank3), If(is_el2, bank2,
                 If(Or(is_el1, And(is_el12, host)), bank1, undefined)))
    machine = If(active, If(el == 1, machine_el1, If(el == 2, machine_el2, machine_el3)), undefined)

    assumptions = [Or(el == 0, el == 1, el == 2, el == 3), Or(is_el1, is_el2, is_el3, is_el12),
                   Or(nv == 0, nv == 1, nv == 2, nv == 3, nv == 5, nv == 7)]
    checks = [
        Implies(Or(Not(aa64), el == 0, And(is_el12, Not(vhe))), machine == undefined),
        Implies(And(active, el == 1, is_el1, nv == 2, lock), machine == exlock),
        Implies(And(active, el == 1, is_el1, nv == 3), machine == trap),
        Implies(And(active, el == 1, is_el1, nv == 7), machine == nvmem),
        Implies(And(active, el == 1, is_el2, nv_odd, lock), machine == exlock),
        Implies(And(active, el == 1, is_el2, nv_odd, Not(lock), nv >= 5), machine == bank1),
        Implies(And(active, el == 1, is_el2, Or(nv == 0, nv == 2)), machine == undefined),
        Implies(And(active, el == 1, is_el12, nv == 5), machine == nvmem),
        Implies(And(active, el == 1, is_el12, Or(nv == 1, nv == 3, nv == 7)), machine == trap),
        Implies(And(active, el == 2, is_el1, Not(host)), machine == bank1),
        Implies(And(active, el == 2, is_el1, host, lock), machine == exlock),
        Implies(And(active, el == 2, is_el1, host, Not(lock)), machine == bank2),
        Implies(And(active, el > 1, is_el12), machine == If(host, bank1, undefined)),
        Implies(And(active, el == 3, is_el2), machine == bank2),
        Implies(And(active, el == 3, is_el3, lock), machine == exlock),
        Implies(machine == exlock, lock),
    ]
    rt, off = BitVec("rt", 5), BitVec("op2", 3)
    word = BitVecVal(0xd51c_4000, 32) | (ZeroExt(29, off) << 5) | ZeroExt(27, rt)
    iss = (ZeroExt(30, Extract(20, 19, word)) << 20) | (ZeroExt(29, Extract(7, 5, word)) << 17) | (
        ZeroExt(29, Extract(18, 16, word)) << 14) | (ZeroExt(28, Extract(15, 12, word)) << 10) | (
        ZeroExt(27, Extract(4, 0, word)) << 5) | (ZeroExt(28, Extract(11, 8, word)) << 1)
    checks.extend((Extract(9, 5, iss) == rt, Extract(19, 17, iss) == off, Extract(0, 0, iss) == 0))

    # These are architectural boundaries for the separate driver-owned entry
    # and return paths. They are not claims about the current Rust driver.
    same_el, other_illegal, return_aa64, saved = (Bool(s) for s in ("same_el", "other_illegal", "return_aa64", "saved"))
    illegal = Or(other_illegal, And(gcs, enabled, same_el, Not(live)))
    next_lock = If(And(gcs, return_aa64, Not(illegal)), saved, live)
    entry_saved, entry_next = live, If(gcs, And(same_el, enabled), live)
    checks.extend((
        Implies(And(gcs, enabled, same_el, Not(live)), illegal),
        Implies(illegal, next_lock == live),
        Implies(And(gcs, return_aa64, Not(illegal)), next_lock == saved),
        Implies(And(gcs, Not(same_el)), Not(entry_next)),
        Implies(And(gcs, Not(live), same_el, enabled), And(Not(entry_saved), entry_next)),
    ))
    for check in checks:
        solver = Solver()
        solver.add(*assumptions, Not(check))
        assert solver.check() == unsat, (check, solver)
    print(f"{len(checks)} SMT obligations about MSR guards, banks, raw Rt and exception boundaries")


def verify_qemu(args):
    with TemporaryDirectory(prefix="arm64-gcs-exlock-") as temporary:
        scratch = Path(temporary)
        obj, image, log = (scratch / name for name in ("probe.o", "probe.elf", "qemu.log"))
        subprocess.run([args.assembler, "-triple=aarch64-none-elf", "-filetype=obj", str(FIXTURE),
                        "-o", str(obj)], check=True)
        subprocess.run([args.linker, "-Ttext=0x40200000", str(obj), "-o", str(image)], check=True)
        result = subprocess.run([args.qemu, "-M", "virt", "-cpu", "max", "-accel", "tcg,thread=single", "-smp", "1",
                                 "-m", "128", "-display", "none", "-monitor", "none", "-serial", "none", "-nic", "none",
                                 "-semihosting-config", "enable=on,target=native", "-d", "int", "-D", str(log),
                                 "-kernel", str(image)], capture_output=True, text=True, timeout=30)
        trace = log.read_text()
        summary = "gcs-exlock: guarded ELR/SPSR writes and illegal-return syndrome passed"
        differences = {
            "gcs-exlock: PSTATE.EXLOCK clear after same-EL entry",
            "gcs-exlock: PSTATE.EXLOCK clear after authenticated return",
        }
        lines = result.stderr.splitlines()
        assert result.returncode == 0 and lines and lines[-1] == summary, (result.stderr, trace)
        assert len(set(lines)) == len(lines) and set(lines[:-1]) <= differences, lines
        assert trace.count("0xb6100000") == 2, trace
        print(result.stderr.strip())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive", type=Path)
    parser.add_argument("sysreg_archive", type=Path)
    parser.add_argument("--native", type=Path, help="optional decoded Rust probe executable")
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    parser.add_argument("--assembler", default="llvm-mc")
    parser.add_argument("--linker", default="ld.lld.exe" if os.name == "nt" else "ld.lld")
    parser.add_argument("--skip-qemu", action="store_true")
    args = parser.parse_args()
    verify_arm(args.isa_archive, args.sysreg_archive)
    verify_model()
    if args.native:
        subprocess.run([str(args.native.resolve())], check=True)
    if not args.skip_qemu:
        verify_qemu(args)


if __name__ == "__main__":
    main()
