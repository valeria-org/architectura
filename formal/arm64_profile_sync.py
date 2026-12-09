#!/usr/bin/env python3
"""Verify PSB/TSB feature gates and fine-grained trap admission."""
from argparse import ArgumentParser
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, Not, Or, Solver, ULE, unsat


FIXTURE = Path(__file__).resolve().parents[1] / "architectura/tests/reference/fixtures/arm64_profile_sync_qemu_probe.S"
ISA_ROOT = "ISA_A64_xml_A_profile-2026-09"
SYSREG_ROOT = "SysReg_xml_A_profile-2026-09"


def flatten(element):
    return " ".join("".join(element.itertext()).split())


def check_arm_xml(isa_archive, sysreg_archive):
    with tarfile.open(isa_archive, "r:*") as source:
        def read(name):
            return ET.parse(source.extractfile(f"{ISA_ROOT}/{name}.xml")).getroot()

        shared = {entry.get("name", "").rsplit("/", 1)[-1]: flatten(entry)
                  for entry in read("shared_pseudocode").iter("ps")}
        for name, word, feature, fgt, version, enable, register, field, iss, effect in [
            ("psb", 0xd503223f, "SPE", "FGT", "SPEv1p5", "FGTEn", "HFGITR_EL2",
             "PSBCSYNC", 3, "ProfilingSynchronizationBarrier"),
            ("tsb", 0xd503225f, "TRF", "FGT2", "TRBEv1p1", "FGTEn2", "HFGITR2_EL2",
             "TSBCSYNC", 4, "TraceSynchronizationBarrier"),
        ]:
            page = read(name)
            diagram = page.find(".//regdiagram")
            observed = covered = 0
            for box in diagram.findall("box"):
                bits = "".join((cell.text or "").strip() for cell in box.findall("c"))
                width = int(box.attrib.get("width", "1"))
                assert re.fullmatch(r"[01]+", bits) and len(bits) == width
                start = int(box.attrib["hibit"]) - width + 1
                observed |= int(bits, 2) << start
                covered |= ((1 << width) - 1) << start
            assert covered == 0xffffffff and observed == word, name
            check = f"Check{name.upper()}Trap"
            operation = flatten(page)
            absent = f"!IsFeatureImplemented(FEAT_{feature}) then EndOfDecode(Decode_NOP)"
            assert operation.index(absent) < operation.index(f"{check}();") < operation.index(f"{effect}();")
            trap = shared[check]
            conditions = (
                f"IsFeatureImplemented(FEAT_{fgt}) && IsFeatureImplemented(FEAT_{version})",
                "PSTATE.EL IN {EL0, EL1} && EL2Enabled() && !IsInHost()",
                f"(!HaveEL(EL3) || SCR_EL3().{enable} == '1')",
                f"{register}().{field} == '1'",
                "let target_el : bits(2) = EL2",
                f"0x{iss:x}[24:0]",
                "AArch64_OtherInstrTrap(target_el, iss);",
            )
            assert all(condition in trap for condition in conditions), name
        exception = shared["AArch64_OtherInstrTrap"]
        assert "ThisInstrAddr{}();" in exception
        assert "ExceptionSyndrome(Exception_OtherTrap)" in exception
        assert "except.syndrome.iss = iss;" in exception
        assert "AArch64_TakeException(target_el, except, preferred_exception_return, vect_offset)" in exception
        esr = shared["AArch64_ExceptionClass"]
        assert "when Exception_OtherTrap => ec = 0x0A;" in esr
        assert "il = if ThisInstrLength() == 32 then '1' else '0';" in esr

    with tarfile.open(sysreg_archive, "r:*") as source:
        for name, expected in {
            "HFGITR_EL2": {"PSBCSYNC": (63, 63)},
            "HFGITR2_EL2": {"TSBCSYNC": (0, 0)},
            "SCR_EL3": {"FGTEn": (27, 27), "FGTEn2": (59, 59)},
        }.items():
            path = f"{SYSREG_ROOT}/AArch64-{name.lower()}.xml"
            page = ET.parse(source.extractfile(path))
            found = {field.findtext("field_name"): (int(field.findtext("field_msb")), int(field.findtext("field_lsb")))
                     for field in page.findall(".//field")
                     if field.findtext("field_name") in expected}
            assert found == expected, name


def check_model():
    def prove(claim):
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim

    level = BitVec("level", 2)
    el2, host, el3 = (Bool(name) for name in ("el2", "host", "el3"))
    spe, fgt, spe_v1p5, fgt_en, psb_bit = (Bool(name) for name in ("spe", "fgt", "spe_v1p5", "fgt_en", "psb_bit"))
    trf, fgt2, trbe_v1p1, fgt_en2, tsb_bit = (Bool(name) for name in ("trf", "fgt2", "trbe_v1p1", "fgt_en2", "tsb_bit"))
    lower_el = And(ULE(level, 1), el2, Not(host))
    for primary, fine, minor, enable, bit, iss in [
        (spe, fgt, spe_v1p5, fgt_en, psb_bit, 3),
        (trf, fgt2, trbe_v1p1, fgt_en2, tsb_bit, 4),
    ]:
        eligible = And(fine, minor, lower_el, Or(Not(el3), enable), bit)
        nop, trap, guest = (BitVecVal(value, 2) for value in range(3))
        outcome = If(Not(primary), nop, If(eligible, trap, guest))
        syndrome = BitVecVal((0x0a << 26) | (1 << 25) | iss, 32)
        prove((outcome == nop) == Not(primary))
        prove((outcome == trap) == And(primary, eligible))
        prove((outcome == guest) == And(primary, Not(eligible)))
        prove(Implies(And(primary, Or(Not(el2), Not(ULE(level, 1)), host)), outcome == guest))
        prove(Implies(And(primary, el3, Not(enable)), outcome == guest))
        prove(Implies(And(primary, Not(el3), fine, minor, lower_el, bit), outcome == trap))
        prove(Extract(31, 26, syndrome) == 0x0a)
        prove(Extract(25, 25, syndrome) == 1)
        prove(Extract(24, 0, syndrome) == iss)


def check_qemu(args):
    with tempfile.TemporaryDirectory(prefix="arm64-profile-sync-") as directory:
        path = Path(directory)
        obj, image = path / "profile_sync.o", path / "profile_sync.elf"
        subprocess.run(
            [args.assembler, "-triple=aarch64-none-elf", "-filetype=obj", str(FIXTURE), "-o", str(obj)],
            check=True,
        )
        subprocess.run([args.linker, "-Ttext=0x40200000", str(obj), "-o", str(image)], check=True)
        run = subprocess.run(
            [args.qemu, "-M", "virt", "-cpu", "cortex-a53", "-accel", "tcg", "-nographic",
             "-monitor", "none", "-serial", "none",
             "-semihosting-config", "enable=on,target=native", "-kernel", str(image)],
            capture_output=True, text=True, timeout=30,
        )
        expected = "profile sync: feature-absent PSB and TSB retired"
        assert run.returncode == 0 and expected in run.stdout + run.stderr, run
        print(f"cortex-a53: {expected}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive")
    parser.add_argument("sysreg_archive")
    parser.add_argument("--native", help="path to the decoded arm64_profile_sync_probe executable")
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    parser.add_argument("--assembler", default="llvm-mc")
    parser.add_argument("--linker", default="ld.lld")
    args = parser.parse_args()
    check_arm_xml(args.isa_archive, args.sysreg_archive)
    check_model()
    print("Arm September 2026 ISA/SysReg and 18 PSB/TSB SMT properties passed")
    check_qemu(args)
    if args.native:
        subprocess.run([args.native], check=True)
