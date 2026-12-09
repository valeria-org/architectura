#!/usr/bin/env python3
"""Check Arm authenticated GCS transfer XML, ordered state, and QEMU."""

from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import tarfile
import tempfile
import xml.etree.ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, If, Implies, Not, Or, Solver, unsat

ISA_ROOT = "ISA_A64_xml_A_profile-2026-09"
FIXTURE = Path(__file__).resolve().parents[1] / "architectura/tests/reference/fixtures/arm64_gcs_pauth_qemu_probe.S"


def ordered(text, *tokens):
    start = 0
    for token in tokens:
        start = text.index(token, start) + len(token)


def verify_arm(archive):
    words = {
        "blra": [0xd73f0bc9, 0xd73f0fc9, 0xd63f0bdf, 0xd63f0fdf],
        "reta": [0xd65f0bff, 0xd65f0fff],
        "retasppc_imm": [0x5500007f, 0x5520007f],
        "retasppcr_reg": [0xd65f0be9, 0xd65f0fe9],
        "ereta": [0xd69f0bff, 0xd69f0fff],
    }
    with tarfile.open(archive, "r:*") as source:
        def page(name):
            return ET.parse(source.extractfile(f"{ISA_ROOT}/{name}.xml"))

        for name, examples in words.items():
            xml = page(name)
            operation = " ".join("".join(xml.find(".//pstext[@section='Execute']").itertext()).split())
            decode = " ".join("".join(xml.find(".//pstext[@section='Decode']").itertext()).split())
            for box in xml.findall(".//iclass/regdiagram/box"):
                width = int(box.attrib.get("width", "1"))
                field = "".join((cell.text or "").strip() for cell in box.findall("c"))
                if len(field) != width or not all(bit in "01x" for bit in field):
                    continue
                offset = int(box.attrib["hibit"]) - width + 1
                for word in examples:
                    actual = f"{(word >> offset) & ((1 << width) - 1):0{width}b}"
                    assert all(expected in ("x", observed) for expected, observed in zip(field, actual)), (name, word, field, actual)
            if name == "blra":
                ordered(operation, "AuthIA(", "AuthIB(", "GCSPCREnabled(PSTATE.EL)",
                        "AddGCSRecord(PC64() + 4)", "BTypeNext = '10'", "X{64}(30) = PC64() + 4",
                        "BranchTo{64}(target, BranchType_INDCALL")
            elif name == "ereta":
                ordered(operation, "Undefined()", "AArch64_CheckForERetTrap(", "ELR_ELx()",
                        "AuthIA(", "AuthIB(", "AArch64_ExceptionReturn(target, SPSR_ELx())")
                assert "LoadCheckGCSRecord" not in operation
            else:
                ordered(operation, "AuthIA", "AuthIB", "GCSPCREnabled(PSTATE.EL)",
                        "GCSInstType_PRETAA else GCSInstType_PRETAB", "target = LoadCheckGCSRecord(target, inst_type)",
                        "SetCurrentGCSPointer(GetCurrentGCSPointer() + 8)", "BTypeNext = '00'", "BranchTo{64}(target, BranchType_RET")
                assert ("opc[0] == '0'" if name == "retasppc_imm" else "M == '0'") in decode

        helpers = {}
        for entry in page("shared_pseudocode").findall(".//ps"):
            name = entry.attrib["name"].rsplit("/", 1)[-1]
            helpers[name] = " ".join("".join(entry.find("pstext").itertext()).split())
        ordered(helpers["LoadCheckGCSRecord"], "GetCurrentGCSPointer()", "recorded_va = Mem{64}",
                "GCSReturnValueCheckEnabled(PSTATE.EL) && (recorded_va != vaddress)",
                "GCSDataCheckException(gcsinst_type)", "return recorded_va")
        syndrome = helpers["GCSDataCheckException"]
        ordered(syndrome, "GCSInstType_PRETAA =>", "'00010'", "GCSInstType_PRETAB =>", "'00011'")
        ordered(syndrome, "elsif is_reta == TRUE", "except.syndrome.iss[9:5] = '11110'")
        assert "PSTATE.EL == target && GetCurrentEXLOCKEN()" in helpers["IllegalExceptionReturn"]
        assert "GCSPCRSelected(el) && GCSEnabled(el)" in helpers["GCSPCREnabled"]
        assert "return GCSPCRSelected(el)" in helpers["GCSEnabled"]


def verify_model():
    active, is_call, traps, access_fault, check_enabled, key_b = (
        Bool(name) for name in ("active", "is_call", "traps", "access_fault", "check_enabled", "key_b")
    )
    target, record, pc, pointer = (BitVec(name, 64) for name in ("target", "record", "pc", "pointer"))
    lr = BitVec("prior_lr", 64)
    go = Not(traps)
    accesses = And(go, active)
    read = And(accesses, Not(is_call))
    write = And(accesses, is_call, Not(access_fault))
    check = And(read, Not(access_fault))
    mismatch = And(check, check_enabled, target != record)
    fail_access = And(accesses, access_fault)
    move = And(accesses, Not(fail_access), Not(mismatch))
    transfer = And(go, Not(Or(fail_access, mismatch)))
    write_link = And(transfer, is_call)
    selected_target = If(And(transfer, move, Not(is_call)), record, target)
    next_pointer = If(move, If(is_call, pointer - 8, pointer + 8), pointer)
    next_lr = If(write_link, pc + 4, lr)
    syndrome = BitVecVal(0xb60003c2, 32) | If(key_b, BitVecVal(1, 32), BitVecVal(0, 32))

    # Form an independent case split over Arm's architectural stops.
    cases = [
        Implies(traps, And(Not(accesses), Not(write_link), Not(transfer), next_pointer == pointer, next_lr == lr)),
        Implies(And(go, Not(active)), And(Not(accesses), transfer, next_pointer == pointer, selected_target == target)),
        Implies(And(go, active, is_call, access_fault), And(Not(write), Not(write_link), Not(transfer), next_pointer == pointer)),
        Implies(And(go, active, is_call, Not(access_fault)), And(write, write_link, transfer, next_pointer == pointer - 8,
                                                               next_lr == pc + 4, selected_target == target)),
        Implies(And(go, active, Not(is_call), access_fault), And(read, Not(check), Not(move), Not(transfer))),
        Implies(And(go, active, Not(is_call), Not(access_fault), check_enabled, target != record),
                And(read, mismatch, Not(transfer), next_pointer == pointer, next_lr == lr)),
        Implies(And(go, active, Not(is_call), Not(access_fault), Or(Not(check_enabled), target == record)),
                And(read, transfer, next_pointer == pointer + 8, selected_target == record, next_lr == lr)),
        Implies(And(mismatch, key_b), syndrome == 0xb60003c3),
        Implies(And(mismatch, Not(key_b)), syndrome == 0xb60003c2),
    ]
    for case in cases:
        solver = Solver()
        solver.add(Not(case))
        assert solver.check() == unsat, case
    print(f"{len(cases)} SMT implications about ordered PAC, GCS faults and committed state")


def verify_qemu(args):
    with tempfile.TemporaryDirectory(prefix="arm64-gcs-pauth-") as directory:
        scratch = Path(directory)
        obj, image = scratch / "probe.o", scratch / "probe.elf"
        subprocess.run([args.assembler, "-triple=aarch64-none-elf", "-filetype=obj", str(FIXTURE),
                        "-o", str(obj)], check=True)
        subprocess.run([args.linker, "-Ttext=0x40200000", str(obj), "-o", str(image)], check=True)
        log = scratch / "qemu.log"
        result = subprocess.run([args.qemu, "-M", "virt", "-cpu", "max", "-accel", "tcg,thread=single",
                                 "-smp", "1", "-m", "128", "-nographic", "-monitor", "none", "-serial", "none",
                                 "-semihosting-config", "enable=on,target=native", "-d", "int", "-D", str(log),
                                 "-kernel", str(image)], capture_output=True, text=True, timeout=30)
        trace = log.read_text()
        assert result.returncode == 0 and "gcs-pauth: six supported call/return forms" in result.stderr, (result.stderr, trace)
        for syndrome in ("0xb60003c2", "0xb60003c3", "0x10096000047"):
            assert syndrome in trace, (syndrome, trace)
        print(result.stderr.strip())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive", type=Path)
    parser.add_argument("--native", type=Path, help="optional decoded Rust probe executable")
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    parser.add_argument("--assembler", default="llvm-mc")
    parser.add_argument("--linker", default="ld.lld.exe" if os.name == "nt" else "ld.lld")
    parser.add_argument("--skip-qemu", action="store_true")
    args = parser.parse_args()
    verify_arm(args.isa_archive)
    verify_model()
    if args.native:
        subprocess.run([str(args.native.resolve())], check=True)
    if not args.skip_qemu:
        verify_qemu(args)


if __name__ == "__main__":
    main()
