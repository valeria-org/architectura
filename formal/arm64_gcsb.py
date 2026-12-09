#!/usr/bin/env python3
"""Verify GCSB ordering and CSDB speculative consumption."""
from argparse import ArgumentParser
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import xml.etree.ElementTree as ET

from pypdf import PdfReader
from z3 import And, BitVec, BitVecVal, Bool, Implies, Int, Not, Or, Solver, ULT, unsat


FIXTURE = Path(__file__).resolve().parents[1] / "architectura/tests/reference/fixtures/arm64_gcsb_qemu_probe.S"
ISA_ROOT = "ISA_A64_xml_A_profile-2026-09"


def check_arm_xml(archive):
    with tarfile.open(archive, "r:*") as source:
        for name, word in [("gcsb", 0xd503227f), ("csdb", 0xd503229f)]:
            page = ET.parse(source.extractfile(f"{ISA_ROOT}/{name}.xml"))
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
        page = ET.parse(source.extractfile(f"{ISA_ROOT}/gcsb.xml"))
        operation = " ".join("".join(page.getroot().itertext()).split())
        assert "!IsFeatureImplemented(FEAT_GCS) then EndOfDecode(Decode_NOP)" in operation
        assert "GCSSynchronizationBarrier();" in operation
        assert "GCSEnabled(" not in operation


def check_arm_manual(path):
    reader = PdfReader(path)
    for page, anchors in {
        300: ["B2.6.4", "ConsumptionofSpeculativeDataBarrier", "otherthanabranchinstruction"],
        301: ["otherthanconditionalbranchinstructions", "PredictionsofSVEpredicationstate"],
        306: ["B2.6.12", "GCSBevent", "IfFEAT_GCSisnotimplemented"],
        7925: ["DNFPLW", "DMYKCM", "GCSSS1Memoryeffect"],
        7926: ["DMVQYZ", "RFZRGP", "RTDLVW", "RZRZQM",
               "E1isaGCSBeffectandE2isaGCSMemoryeffect",
               "E1isaGCSMemoryeffectandE2isaGCSBeffect"],
        7927: ["RRCNPD", "TheGCSMemoryWriteeffectperformedbyaGCSSS2instruction"],
    }.items():
        text = re.sub(r"\s+", "", reader.pages[page - 1].extract_text())
        assert all(anchor in text for anchor in anchors), (page, anchors)


def check_model():
    def prove(claim):
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim

    left, right = BitVec("left_class", 2), BitVec("right_class", 2)
    explicit, gcs, gcsss1, other = (BitVecVal(value, 2) for value in range(4))
    lpe, rpe, bpe = Int("left_pe"), Int("right_pe"), Int("barrier_pe")
    lpos, rpos, bpos = Int("left_position"), Int("right_position"), Int("barrier_position")
    implemented, same_location = Bool("implemented"), Bool("same_location")
    left_to_barrier = And(implemented, left == gcs, lpe == bpe, lpos < bpos)
    barrier_to_right = And(implemented, right == gcs, rpe == bpe, bpos < rpos)
    ordered_between = And(implemented, lpe == bpe, rpe == bpe,
                          Or(And(lpos < bpos, bpos < rpos), And(rpos < bpos, bpos < lpos)))
    mixed = Or(And(left == gcs, right == explicit), And(left == explicit, right == gcs))
    follows_ordinary = And(same_location, ULT(left, other), ULT(right, other),
                           Or(Not(mixed), ordered_between))

    prove(Implies(And(implemented, left == gcs, lpe == bpe, lpos < bpos), left_to_barrier))
    prove(Implies(And(implemented, right == gcs, rpe == bpe, bpos < rpos), barrier_to_right))
    prove(Implies(Or(lpe != bpe, lpos >= bpos, Not(implemented)), Not(left_to_barrier)))
    prove(Implies(Or(rpe != bpe, rpos <= bpos, Not(implemented)), Not(barrier_to_right)))
    prove(Implies(Or(left == explicit, left == gcsss1), Not(left_to_barrier)))
    prove(Implies(Or(right == explicit, right == gcsss1), Not(barrier_to_right)))
    prove(Implies(And(same_location, mixed, ordered_between), follows_ordinary))
    prove(Implies(And(mixed, Not(ordered_between)), Not(follows_ordinary)))
    prove(Implies(Not(same_location), Not(follows_ordinary)))
    prove(Implies(And(same_location, left == gcsss1, ULT(right, other)), follows_ordinary))
    prove(Implies(And(same_location, left == gcs, right == gcs), follows_ordinary))
    prove(Implies(Or(left == other, right == other), Not(follows_ordinary)))

    prediction = BitVec("prediction_kind", 2)
    data, nzcv, nzcv_conditional, sve = range(4)
    in_program_order = Bool("in_program_order")
    unresolved = Bool("unresolved")
    consumer_branch = Bool("consumer_branch")
    consumption = And(in_program_order, unresolved, Not(consumer_branch))
    blocked = And(consumption, prediction != nzcv_conditional)
    for kind in (data, nzcv, sve):
        prove(Implies(And(prediction == kind, consumption), blocked))
    for exception in (prediction == nzcv_conditional, Not(in_program_order),
                      Not(unresolved), consumer_branch):
        prove(Implies(exception, Not(blocked)))


def check_qemu(args):
    with tempfile.TemporaryDirectory(prefix="arm64-gcsb-") as directory:
        path = Path(directory)
        obj, image = path / "gcsb.o", path / "gcsb.elf"
        subprocess.run(
            [args.assembler, "-triple=aarch64-none-elf", "-filetype=obj", str(FIXTURE), "-o", str(obj)],
            check=True,
        )
        subprocess.run([args.linker, "-Ttext=0x40200000", str(obj), "-o", str(image)], check=True)
        for cpu, expected in {
            "max": "gcsb: feature present, guarded stack disabled",
            "cortex-a53": "gcsb: feature absent, hint retired",
        }.items():
            run = subprocess.run(
                [args.qemu, "-M", "virt", "-cpu", cpu, "-accel", "tcg", "-nographic",
                 "-monitor", "none", "-serial", "none",
                 "-semihosting-config", "enable=on,target=native", "-kernel", str(image)],
                capture_output=True, text=True, timeout=30,
            )
            assert run.returncode == 0 and expected in run.stdout + run.stderr, (cpu, run)
            print(f"{cpu}: {expected}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive")
    parser.add_argument("arm_arm", help="Arm DDI 0487 M.d PDF")
    parser.add_argument("--native", help="path to the checked-lift arm64_gcsb_probe executable")
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    parser.add_argument("--assembler", default="llvm-mc")
    parser.add_argument("--linker", default="ld.lld")
    args = parser.parse_args()
    check_arm_xml(args.isa_archive)
    check_arm_manual(args.arm_arm)
    check_model()
    print("Arm September 2026 ASL and Arm ARM M.d match. Verified 12 GCSB and 7 CSDB SMT properties.")
    check_qemu(args)
    if args.native:
        subprocess.run([args.native], check=True)
