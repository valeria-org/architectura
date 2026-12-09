#!/usr/bin/env python3
"""Verify AArch64 GCSPR instruction encodings, access matrix and emulator cases."""

from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, Int, Not, Or, Solver, ZeroExt, unsat

SYSREG_ROOT = "SysReg_xml_A_profile-2026-09"
ISA_ROOT = "ISA_A64_xml_A_profile-2026-09"
FIXTURE = Path(__file__).resolve().parents[1] / "architectura/tests/reference/fixtures/arm64_gcspr_qemu_probe.S"


def compact(element):
    return " ".join("".join(element.itertext()).split())


def ordered(text, *tokens):
    start = 0
    for token in tokens:
        start = text.index(token, start) + len(token)


def verify_arm(isa_path, register_path):
    with tarfile.open(register_path, "r:*") as archive:
        for bank, op1 in ((0, 3), (1, 0), (2, 4), (3, 6), (12, 5)):
            register = f"GCSPR_EL{bank}"
            file_bank = 1 if bank == 12 else bank
            xml = ET.parse(archive.extractfile(f"{SYSREG_ROOT}/AArch64-gcspr_el{file_bank}.xml"))
            assert any(field.findtext("field_lsb") == "0" and field.findtext("field_msb") == "2"
                       and "RES0" in compact(field) for field in xml.findall(".//field"))
            for read in (False, True):
                mnemonic = f"MRS <Xt>, {register}" if read else f"MSR {register}, <Xt>"
                matches = [node for node in xml.findall(".//access_mechanism")
                           if node.findtext("encoding/access_instruction") == mnemonic]
                assert len(matches) == 1, (bank, read)
                node, = matches
                encoding = {item.attrib["n"]: int(item.attrib["v"], 2) for item in node.findall("encoding/enc")}
                assert encoding == {"op0": 3, "op1": op1, "CRn": 2, "CRm": 5, "op2": 1}
                operation = compact(node.find("access_permission"))
                fgt = "HFGRTR_EL2()" if read else "HFGWTR_EL2()"
                if bank == 0:
                    if read:
                        ordered(operation, "EL3SDDUndefPriority()", "PSTATE.EL == EL0", "GCSCRE0_EL1().nTR == '0'",
                                "SystemAccessTraptoEL1orEL2", "EffectivelyAtEL0NotInHost()", fgt + ".nGCS_EL0",
                                "EL3SDDUndef()", "GCSPR_EL0()", "PSTATE.EL == EL1", fgt + ".nGCS_EL0")
                    else:
                        ordered(operation, "EL3SDDUndefPriority()", "PSTATE.EL == EL0", "Undefined()",
                                "PSTATE.EL == EL1", fgt + ".nGCS_EL0", "EL3SDDUndef()", "GCSPR_EL0()")
                elif bank == 1:
                    ordered(operation, "EL3SDDUndefPriority()", "PSTATE.EL == EL1", fgt + ".nGCS_EL1",
                            "EL3SDDUndef()", "IN {'111'}", "NVMem(0x8C0)", "GCSPR_EL1()", "PSTATE.EL == EL2",
                            "EL3SDDUndef()", "ELIsInHost(EL2)", "GCSPR_EL2()", "GCSPR_EL1()")
                elif bank == 2:
                    ordered(operation, "PSTATE.EL == EL2 && EL3SDDUndefPriority()", "PSTATE.EL == EL0",
                            "PSTATE.EL == EL1", "IN {'xx1'}", "SystemAccessTrap(EL2, 0x18)", "PSTATE.EL == EL2",
                            "EL3SDDUndef()", "GCSPR_EL2()")
                elif bank == 12:
                    assert "FEAT_VHE" in compact(node.find("access_condition"))
                    ordered(operation, "PSTATE.EL == EL2 && EL3SDDUndefPriority()", "PSTATE.EL == EL1", "== '101'",
                            "NVMem(0x8C0)", "IN {'xx1'}", "SystemAccessTrap(EL2, 0x18)", "PSTATE.EL == EL2",
                            "ELIsInHost(EL2)", "EL3SDDUndef()", "GCSPR_EL1()", "PSTATE.EL == EL3", "ELIsInHost(EL2)")
                elif read:
                    assert "SystemAccessTrap" not in operation
                else:
                    ordered(operation, "HaveEL(EL3)", "PSTATE.EL == EL3", "FGWTE3_EL3().GCSPR_EL3",
                            "SystemAccessTrap(EL3, 0x18)", "GCSPR_EL3()")
    with tarfile.open(isa_path, "r:*") as archive:
        root = ET.parse(archive.extractfile(f"{ISA_ROOT}/shared_pseudocode.xml"))
        helpers = {p.attrib["name"].rsplit("/", 1)[-1]: compact(p.find("pstext")) for p in root.findall(".//ps")}
        assert "EL2Enabled() && HCR_EL2().TGE == '1'" in helpers["AArch64_SystemAccessTraptoEL1orEL2"]
        for index in range(4):
            assert f"GCSPR_EL{index}().PTR::'000'" in helpers["GetCurrentGCSPointer"]
            assert f"GCSPR_EL{index}().PTR = ptr[63:3]" in helpers["SetCurrentGCSPointer"]


def verify_model():
    bank, el, nv, scr = (Int(name) for name in ("bank", "el", "nv", "scr"))
    read, has_el3, implemented, vhe, host0, host2, ntr, tge, fgt_r0, fgt_w0, fgt_r1, fgt_w1, fgw3 = (
        Bool(name) for name in ("read", "has_el3", "gcs", "vhe", "host0", "host2", "ntr", "tge",
                                 "fgt_read0", "fgt_write0", "fgt_read1", "fgt_write1", "fgw3"))
    undef, ptr0, ptr1, ptr2, ptr3, trap1, trap2, trap3, nvmem = range(9)
    early = If(bank == 0, If(read, el != 3, Or(el == 1, el == 2)),
            If(bank == 1, Or(el == 1, el == 2), And(Or(bank == 2, bank == 12), el == 2)))
    allowed = And(implemented, Or(bank != 12, vhe), Not(And(has_el3, scr == 3, early)))
    def gate(outcome):
        return If(Or(Not(has_el3), scr == 0), outcome, If(scr == 1, trap3, undef))
    nv_odd = Or(nv == 1, nv == 3, nv == 5, nv == 7)
    fgt0 = If(read, fgt_r0, fgt_w0)
    fgt1 = If(read, fgt_r1, fgt_w1)
    r0 = If(el == 0, If(Not(read), undef, If(Not(ntr), If(tge, trap2, trap1),
            If(And(fgt0, Not(host0)), trap2, gate(ptr0)))), If(el == 1, If(fgt0, trap2, gate(ptr0)),
            If(el == 2, gate(ptr0), ptr0)))
    r1 = If(el == 0, undef, If(el == 1, If(fgt1, trap2, gate(If(nv == 7, nvmem, ptr1))),
            If(el == 2, gate(If(And(vhe, host2), ptr2, ptr1)), ptr1)))
    r2 = If(el == 0, undef, If(el == 1, If(nv_odd, trap2, undef), If(el == 2, gate(ptr2), ptr2)))
    r3 = If(And(el == 3, has_el3), If(And(Not(read), fgw3), trap3, ptr3), undef)
    r12 = If(el == 0, undef, If(el == 1, If(nv == 5, nvmem, If(nv_odd, trap2, undef)),
            If(Not(host2), undef, If(el == 2, gate(ptr1), ptr1))))
    result = If(allowed, If(bank == 0, r0, If(bank == 1, r1, If(bank == 2, r2, If(bank == 3, r3, r12)))), undef)
    cases = [
        Implies(Not(implemented), result == undef),
        Implies(And(bank == 0, el == 0, Not(read)), result == undef),
        Implies(And(allowed, bank == 0, el == 0, read, Not(ntr)), result == If(tge, trap2, trap1)),
        Implies(And(implemented, bank == 0, el == 0, read, has_el3, scr == 3), result == undef),
        Implies(And(allowed, bank == 0, el == 0, read, ntr, fgt_r0, Not(host0)), result == trap2),
        Implies(And(allowed, bank == 0, el == 0, read, ntr, fgt_r0, host0), result == gate(ptr0)),
        Implies(And(allowed, bank == 1, el == 1, fgt1), result == trap2),
        Implies(And(implemented, bank == 1, el == 1, fgt1, has_el3, scr == 3), result == undef),
        Implies(And(allowed, bank == 1, el == 1, Not(fgt1), nv == 7), result == gate(nvmem)),
        Implies(And(allowed, bank == 1, el == 2, vhe, host2), result == gate(ptr2)),
        Implies(And(allowed, bank == 2, el == 1, nv_odd), result == trap2),
        Implies(And(allowed, bank == 12, el == 1, nv == 5), result == nvmem),
        Implies(And(allowed, bank == 12, el == 1, nv == 7), result == trap2),
        Implies(And(allowed, bank == 12, el == 2, host2), result == gate(ptr1)),
        Implies(And(allowed, bank == 12, el == 3, host2), result == ptr1),
        Implies(And(allowed, bank == 3, el == 3, has_el3, read, fgw3), result == ptr3),
        Implies(And(allowed, bank == 3, el == 3, has_el3, Not(read), fgw3), result == trap3),
    ]
    operand, rt = BitVec("input_pointer", 64), BitVec("rt", 5)
    sanitized = operand & BitVecVal(0xfffffffffffffff8, 64)
    raw_input = If(rt == 31, BitVecVal(0, 64), operand)
    word = BitVecVal(0xd51b2520, 32) | If(read, BitVecVal(1 << 21, 32), BitVecVal(0, 32)) | ZeroExt(27, rt)
    syndrome = BitVecVal(0x6232c80a, 32) | (ZeroExt(27, Extract(4, 0, word)) << 5) | ZeroExt(31, Extract(21, 21, word))
    cases.extend((Extract(2, 0, sanitized) == 0, Extract(63, 3, sanitized) == Extract(63, 3, operand),
                  Implies(rt == 31, raw_input == 0), Extract(9, 5, syndrome) == rt,
                  Extract(0, 0, syndrome) == If(read, BitVecVal(1, 1), BitVecVal(0, 1))))
    for case in cases:
        solver = Solver()
        solver.add(el >= 0, el <= 3, scr >= 0, scr <= 3, Not(case))
        assert solver.check() == unsat, (case, solver)
    print(f"{len(cases)} SMT implications about GCSPR access priority, banks, Rt, direction and RES0")


def verify_qemu(args):
    with TemporaryDirectory(prefix="arm64-gcspr-") as temporary:
        scratch = Path(temporary)
        obj, image = (scratch / name for name in ("probe.o", "probe.elf"))
        subprocess.run([args.assembler, "-triple=aarch64-none-elf", "-filetype=obj", str(FIXTURE),
                        "-o", str(obj)], check=True)
        subprocess.run([args.linker, "-Ttext=0x40200000", str(obj), "-o", str(image)], check=True)
        for machine, expected in (("virt", "EL1 direct, EL0 permissions"), ("virt,virtualization=on", "EL2 VHE aliases")):
            log = scratch / "qemu.log"
            result = subprocess.run([args.qemu, "-M", machine, "-cpu", "max", "-accel", "tcg,thread=single", "-smp", "1",
                                     "-m", "128", "-nographic", "-monitor", "none", "-serial", "none",
                                     "-semihosting-config", "enable=on,target=native", "-d", "int", "-D", str(log),
                                     "-kernel", str(image)], capture_output=True, text=True, timeout=30)
            trace = log.read_text()
            assert result.returncode == 0 and expected in result.stderr, (machine, result.stderr, trace)
            if machine == "virt":
                assert "0x6232cbeb" in trace, trace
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
