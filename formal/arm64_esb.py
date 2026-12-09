#!/usr/bin/env python3
"""Verify the masked A64 ESB model against Arm ASL and QEMU TCG."""
from argparse import ArgumentParser
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Extract, If, Implies, Not, Or, Solver, ULE, unsat


FIXTURE = Path(__file__).resolve().parents[1] / "architectura/tests/reference/fixtures/arm64_esb_qemu_probe.S"
ISA_ROOT = "ISA_A64_xml_A_profile-2026-09"


def check_arm_xml(archive):
    with tarfile.open(archive, "r:*") as source:
        def read(name):
            return ET.parse(source.extractfile(f"{ISA_ROOT}/{name}.xml")).getroot()

        esb = read("esb")
        diagram = esb.find(".//regdiagram")
        observed = 0
        covered = 0
        for box in diagram.findall("box"):
            bits = "".join((cell.text or "").strip() for cell in box.findall("c"))
            width = int(box.attrib.get("width", "1"))
            assert re.fullmatch(r"[01]+", bits) and len(bits) == width
            start = int(box.attrib["hibit"]) - width + 1
            observed |= int(bits, 2) << start
            covered |= ((1 << width) - 1) << start
        assert covered == 0xffffffff and observed == 0xd503221f

        def flat(element):
            return " ".join("".join(element.itertext()).split())

        operation = flat(esb)
        assert "!IsFeatureImplemented(FEAT_RAS) then EndOfDecode(Decode_NOP)" in operation
        chain = ["SynchronizeErrors();", "AArch64_ESBOperation();",
                 "AArch64_vESBOperation();", "AArch64_dESBOperation();",
                 "TakeUnmaskedSErrorInterrupts();"]
        assert [operation.index(step) for step in chain] == sorted(operation.index(step) for step in chain)
        assert "PSTATE.EL IN {EL0, EL1} && EL2Enabled()" in operation

        shared = {entry.get("name", "").rsplit("/", 1)[-1]: flat(entry)
                  for entry in read("shared_pseudocode").iter("ps")}
        virtual = shared["AArch64_vESBOperation"]
        assert "EffectiveTGE() == '0'" in virtual
        assert "(EffectiveHCR_AMO() == '1' || EffectiveHCRX_EL2_TMEA() == '1')" in virtual
        assert "PSTATE.A == '1' || Halted() || ExternalDebugInterruptsDisabled(EL1)" in virtual
        assert "target[31] = '1'" in virtual and "target[24:0] = VSESR_EL2()[24:0]" in virtual
        assert virtual.index("VDISR_EL2() = target") < virtual.index("ClearPendingVirtualSError()")
        assert "return HCR_EL2().VSE == '1'" in shared["IsVirtualSErrorPending"]
        assert "HCR_EL2().VSE = '0'" in shared["ClearPendingVirtualSError"]


def check_state():
    def prove(claim):
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim

    level = BitVec("level", 2)
    hcr, vdisr, vsesr = (BitVec(name, 64) for name in ("hcr", "vdisr", "vsesr"))
    ras, el2, tge, amo, tmea, masked = (Bool(name) for name in ("ras", "el2", "tge", "amo", "tmea", "masked"))
    routes = And(ras, el2, ULE(level, 1), Not(tge), Or(amo, tmea))
    pending = Extract(8, 8, hcr) == 1
    defer = And(routes, pending, masked)
    out_vdisr = If(defer, BitVecVal(1 << 31, 64) | vsesr & ((1 << 25) - 1), vdisr)
    out_hcr = If(defer, hcr & ~(1 << 8), hcr)
    prove(Implies(defer, Extract(31, 31, out_vdisr) == 1))
    prove(Implies(defer, Extract(24, 0, out_vdisr) == Extract(24, 0, vsesr)))
    prove(Implies(defer, Extract(63, 32, out_vdisr) == 0))
    prove(Implies(defer, Extract(30, 25, out_vdisr) == 0))
    prove(Implies(defer, (out_hcr ^ hcr) == (1 << 8)))
    prove(Implies(Not(defer), And(out_hcr == hcr, out_vdisr == vdisr)))
    prove(Implies(And(ras, el2, ULE(level, 1), Not(tge), Not(amo), tmea, pending, masked), defer))
    prove(Implies(And(routes, pending, Not(masked)), Not(defer)))
    prove(Implies(Or(Not(ras), Not(el2), Not(ULE(level, 1)), tge), Not(defer)))


def check_qemu(args):
    with tempfile.TemporaryDirectory(prefix="arm64-esb-") as directory:
        path = Path(directory)
        obj, image = path / "esb.o", path / "esb.elf"
        subprocess.run(
            [args.assembler, "-triple=aarch64-none-elf", "-filetype=obj", str(FIXTURE), "-o", str(obj)],
            check=True,
        )
        subprocess.run([args.linker, "-Ttext=0x40200000", str(obj), "-o", str(image)], check=True)
        for cpu, expected in {
            "max": "esb: four masked virtual SError cases passed",
            "cortex-a53": "esb: RAS-absent hint retired",
        }.items():
            run = subprocess.run(
                [args.qemu, "-M", "virt,virtualization=on", "-cpu", cpu, "-accel", "tcg",
                 "-nographic", "-monitor", "none", "-serial", "none",
                 "-semihosting-config", "enable=on,target=native",
                 "-device", f"loader,file={image},cpu-num=0"],
                capture_output=True, text=True, timeout=30,
            )
            assert run.returncode == 0 and expected in run.stdout + run.stderr, (cpu, run)
            print(f"{cpu}: {expected}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive")
    parser.add_argument("--native", help="path to the checked-lift arm64_esb_probe executable")
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    parser.add_argument("--assembler", default="llvm-mc")
    parser.add_argument("--linker", default="ld.lld")
    args = parser.parse_args()
    check_arm_xml(args.isa_archive)
    check_state()
    print("Arm September 2026 ASL and nine ESB SMT properties passed")
    check_qemu(args)
    if args.native:
        subprocess.run([args.native], check=True)
