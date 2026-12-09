#!/usr/bin/env python3
"""Verify GCS store encodings and checks against Arm XML and QEMU."""

import argparse
import os
import re
import subprocess
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "architectura/tests/reference/fixtures/arm64_gcs_store_qemu_probe.S"
)
RELEASE = "ISA_A64_xml_A_profile-2026-09"
MASK = 0xFFFFFC00


def verify_xml(archive):
    with tarfile.open(archive) as source:
        def read(name):
            return ET.parse(source.extractfile(f"{RELEASE}/{name}.xml")).getroot()

        for name, base in (("gcsstr", 0xD91F0C00), ("gcssttr", 0xD91F1C00)):
            doc = read(name)
            mask = word = 0
            for box in doc.find(".//regdiagram").findall("box"):
                bits = "".join("".join(box.itertext()).split())
                if not bits:
                    assert box.attrib["name"] in ("Rn", "Rt")
                    assert box.attrib["width"] == "5"
                    continue
                shift = int(box.attrib["hibit"]) + 1 - len(bits)
                mask |= ((1 << len(bits)) - 1) << shift
                word |= int(bits, 2) << shift
            assert (mask, word) == (MASK, base)
            decode, execute = (" ".join("".join(t.itertext()).split()) for t in doc.iter("pstext"))
            assert "if !IsFeatureImplemented(FEAT_GCS) then EndOfDecode(Decode_UNDEF);" in decode
            assert "AArch64_IsUnprivAccessPriv()" in execute if name == "gcssttr" else (
                "effective_el : bits(2) = PSTATE.EL" in execute
            )
            terms = (
                "if effective_el == PSTATE.EL then CheckGCSSTREnabled()",
                "CreateAccDescGCS(MemOp_STORE, privileged)",
                "CheckSPAlignment()",
                "Mem{64}(address, accdesc) = X{64}(t)",
            )
            assert [execute.index(term) for term in terms] == sorted(execute.index(term) for term in terms)

        shared = {
            entry.attrib["name"].rsplit("/", 1)[-1]: " ".join("".join(entry.itertext()).split())
            for entry in read("shared_pseudocode").iter("ps")
        }
    trap = shared["CheckGCSSTREnabled"]
    assert trap.index("GCSCR_EL1().STREn") < trap.index("HFGITR_EL2().nGCSSTR_EL1")
    assert "EL2Enabled() && HCR_EL2().TGE == '1'" in trap
    syndrome = shared["GCSSTRTrapException"]
    for field in ("iss[23:20] = '0010'", "iss[14:10] = ThisInstr()[9:5]", "iss[9:5] = ThisInstr()[4:0]"):
        assert field in syndrome
    assert re.search(r"Exception_GCSFail\s*=>\s*ec = 0x2D", shared["AArch64_ExceptionClass"])
    desc = shared["CreateAccDescGCS"]
    assert "NewAccDesc(AccessType_GCS)" in desc
    assert "accdesc.el = if !privileged then EL0 else PSTATE.EL" in desc
    assert "accdesc.write = memop == MemOp_STORE" in desc
    assert "accdesc.atomicop = FALSE" in shared["NewAccDesc"]
    assert "accdesc.tagchecked = FALSE" in shared["NewAccDesc"]
    assert "accdesc.acctype == AccessType_GCS then return TRUE" in shared["AArch64_UnalignedAccessFaults"]
    assert "sp != AlignDownSize(sp, 16)" in shared["CheckSPAlignment"]
    assert "s1perms.gcs == '0' then fault.statuscode = Fault_Permission" in shared["AArch64_S1CheckPermissions"]
    print("Arm September 2026 XML matches both 1,024-word forms and their guarded access checks")


def verify_qemu(args):
    with tempfile.TemporaryDirectory(prefix="arm64-gcs-store-") as directory:
        scratch = Path(directory)
        obj, image = scratch / "probe.o", scratch / "probe.elf"
        subprocess.run(
            [args.assembler, "-triple=aarch64-none-elf", "-filetype=obj", str(FIXTURE), "-o", str(obj)],
            check=True,
        )
        subprocess.run([args.linker, "-Ttext=0x40200000", str(obj), "-o", str(image)], check=True)
        for cpu in ("max", "cortex-a53"):
            log = scratch / f"{cpu}.log"
            run = subprocess.run(
                [
                    args.qemu, "-M", "virt", "-cpu", cpu, "-accel", "tcg",
                    "-nographic", "-monitor", "none", "-serial", "none",
                    "-semihosting-config", "enable=on,target=native", "-d", "int", "-D", str(log),
                    "-kernel", str(image),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert run.returncode == 0, (cpu, run.stdout, run.stderr)
            lines = run.stderr.splitlines()
            trace = log.read_text()
            if cpu == "max":
                assert "gcs-store: 7 common guarded cases passed" in lines, lines
                assert len([line for line in lines if "misaligned SP" in line]) == 1, lines
                assert len([line for line in lines if "ordinary STR" in line]) == 1, lines
                for syndrome in ("0xb6207d20", "0xb6205920", "0x10096000061", "0x1009600004f"):
                    assert syndrome in trace, (cpu, syndrome)
                assert "...with FAR 0x103001" in trace
                assert "...with FAR 0x102000" in trace
            else:
                assert lines == ["gcs-store: both forms undefined"], lines
                assert len(re.findall(r"^Taking exception \d+ \[Undefined Instruction\]", trace, re.M)) == 2
            for line in lines:
                print(f"{cpu}: {line}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive", type=Path)
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    parser.add_argument("--assembler", default="llvm-mc")
    parser.add_argument("--linker", default="ld.lld.exe" if os.name == "nt" else "ld.lld")
    args = parser.parse_args()
    verify_xml(args.isa_archive)
    verify_qemu(args)


if __name__ == "__main__":
    main()
