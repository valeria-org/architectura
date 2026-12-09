#!/usr/bin/env python3
"""Check scalar A64 prefetch forms and non-faulting hint contracts."""

import argparse
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

import z3

from arm64_structured_cpa import address_add
from arm64_tlbi_contracts import archive_member


FORMS = ("prfm_imm", "prfm_reg", "prfum", "prfm_lit")


def verify_arm(archive):
    with tarfile.open(archive) as source:
        for form in FORMS:
            page = ET.parse(archive_member(source, f"/{form}.xml"))
            operation = next(ps for ps in page.iter("ps") if ps.get("secttype") == "Operation")
            body = "".join(operation.find("pstext").itertext())
            assert "CheckSPAlignment" not in body and "Prefetch(address, t[4:0], supports_ir)" in body
            assert ("AddressAdd(address, offset, accdesc)" in body) == (form != "prfm_lit")
            assert ("IsFeatureImplemented(FEAT_PCDPHINT)" in body) == (form == "prfm_imm")
        shared = ET.parse(archive_member(source, "/shared_pseudocode.xml"))
        helpers = {ps.get("name", "").rsplit("/", 1)[-1]: "".join(ps.itertext())
                   for ps in shared.iter("ps")}
        assert all(pattern in helpers["Prefetch"] for pattern in
                   ("'00xxx'", "'01xxx'", "'10xxx'", "'11000' where supports_ir", "=> return;"))
        assert "must not cause a\n// synchronous abort" in helpers["Hint_Prefetch"]


def verify_compiled(probe):
    run = subprocess.run([probe, "--prefetch"], capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(run.stderr)
    cases = set()
    range_prefetch = 0
    for row in run.stdout.splitlines():
        form, base, enabled, ir, hint, address = row.split(",")
        form, base, enabled, hint = int(form), int(base, 16), bool(int(enabled)), int(hint)
        ir = bool(int(ir))
        assert (form, base, enabled, ir, hint) not in cases, row
        cases.add((form, base, enabled, ir, hint))
        if form == 1 and hint >= 24:
            assert address == "RPRFM", row
            range_prefetch += 1
        elif hint >= 24 and (hint != 24 or form != 0 or not ir):
            assert address == "-", row
        else:
            expected = 0x1008 if form == 3 else address_add(base, (8, 16, -8)[form], enabled)
            assert int(address, 16) == expected, row
    assert len(cases) == len(FORMS) * 3 * 2 * 2 * 32
    return len(cases) - range_prefetch, range_prefetch


def verify_smt():
    hint = z3.BitVec("hint", 5)
    immediate, feature = z3.Bools("immediate feature")
    top = z3.Extract(4, 3, hint)
    asl = z3.Or(top == 0, top == 1, top == 2, z3.And(hint == 24, immediate, feature))
    statically_allocated = z3.Or(z3.ULT(hint, 24), z3.And(hint == 24, immediate))
    can_emit = z3.And(statically_allocated, z3.Or(hint != 24, feature))
    solver = z3.Solver()
    solver.add(asl != can_emit)
    assert solver.check() == z3.unsat


def verify_range(archive, probe=None):
    with tarfile.open(archive) as source:
        page = ET.parse(source.extractfile("ISA_A64_xml_A_profile-2026-09/rprfm_reg.xml"))
    decode = "".join(page.find(".//pstext[@section='Decode']").itertext())
    operation = "".join(page.find(".//pstext[@section='Execute']").itertext())
    assert "if !IsFeatureImplemented(FEAT_RPRFM) then EndOfDecode(Decode_NOP)" in decode
    assert "option[2]::option[0]::S::Rt[2:0]" in decode
    for token in ("SP{64}() else X{64}(n)", "SInt(metadata[59:38])",
                  "UInt(metadata[37:22]) + 1", "SInt(metadata[21:0])",
                  "reuse = -1", "32768 << (15 - UInt(metadata[63:60]))",
                  "Hint_RangePrefetch(address, length, stride, count, reuse, operation)"):
        assert token in operation, token
    assert "CheckSPAlignment" not in operation
    mask = value = 0
    for box in page.findall(".//regdiagram/box"):
        bit = int(box.attrib["hibit"])
        for cell in box.findall("c"):
            digit = (cell.text or "").strip()
            width = int(cell.attrib.get("colspan", "1"))
            if digit in ("0", "1"):
                assert width == 1
                mask |= 1 << bit
                value |= int(digit) << bit
            bit -= width

    word = z3.BitVec("range_word", 32)
    metadata = z3.BitVec("range_metadata", 64)
    length = metadata & 0x3f_ffff
    stride = z3.LShR(metadata, 38) & 0x3f_ffff
    reuse = z3.LShR(metadata, 60)
    def signed_22(value):
        return z3.If(value >= 1 << 21, value - (1 << 22), value)
    contracts = (
        ((word & mask) == value, (word & 0xffe0_4c18) == 0xf8a0_4818),
        (z3.Concat(z3.Extract(15, 15, word), z3.Extract(13, 12, word), z3.Extract(2, 0, word)),
         z3.Extract(5, 0, ((z3.LShR(word, 15) & 1) << 5) |
                    ((z3.LShR(word, 12) & 3) << 3) | (word & 7))),
        (z3.SignExt(42, z3.Extract(21, 0, metadata)), signed_22(length)),
        (z3.SignExt(42, z3.Extract(59, 38, metadata)), signed_22(stride)),
        (z3.ZeroExt(48, z3.Extract(37, 22, metadata)) + 1,
         (z3.LShR(metadata, 22) & 0xffff) + 1),
        (z3.If(reuse == 0, z3.BitVecVal(-1, 64), 32768 << (15 - reuse)),
         z3.If(reuse == 0, z3.BitVecVal(-1, 64), 32768 << ((15 - reuse) & 15))),
    )
    for expected, implemented in contracts:
        solver = z3.Solver()
        solver.add(expected != implemented)
        assert solver.check() == z3.unsat
    print(f"RPRFM September XML and {len(contracts)} SMT obligations passed")
    if probe:
        result = subprocess.run([probe, "--range-prefetch"], check=True, capture_output=True, text=True)
        assert result.stdout.strip() == "RPRFM: 256 decoded range hints and 64 feature-disabled no-ops passed"
        print(result.stdout.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("qemu", type=Path, nargs="*")
    parser.add_argument("--range-qemu", type=Path, help="output of the RPRFM retirement fixture")
    args = parser.parse_args()
    verify_arm(args.archive)
    verify_smt()
    count, range_prefetch = verify_compiled(args.probe)
    verify_range(args.archive, args.probe)
    for log in args.qemu:
        assert log.read_text().strip() == "128 scalar prefetch instructions retired without a fault"
    if args.range_qemu:
        range_result = args.range_qemu.read_text().strip()
        assert range_result in (
            "RPRFM: 64 encodings retired with FEAT_RPRFM",
            "RPRFM: 64 encodings retired without FEAT_RPRFM",
        )
        print(range_result)
    print(f"4 Arm forms, 1 SMT hint decoding obligation, {count} compiled cases, "
          f"{range_prefetch} RPRFM route checks, {128 * len(args.qemu)} QEMU observations")


if __name__ == "__main__":
    main()
