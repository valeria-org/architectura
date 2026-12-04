#!/usr/bin/env python3
"""Verify structured ASIMD permissions and allocation tag checks."""

import argparse
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

import z3

from arm64_structured_memory import elements, encoding_corpus
from arm64_tlbi_contracts import archive_member


NATIVE_WORDS = {
    0x4C407040, 0x4C4073E0, 0x4CDF73E0, 0x4C007040,
    0x4C0073E0, 0x4C9F73E0, 0x4D40C040, 0x0D400040,
}
# The reference adapter checks each architectural member before transferring it.
MEMBER_FAULT_WORDS = {0x4C9FA040, 0x4C9FA3E0, 0x4C00A3E0}


def verify_arm(archive):
    with tarfile.open(archive) as source:
        pages = [f"{op}{registers}_advsimd_{form}"
                 for op, registers, form in product(("ld", "st"), range(1, 5), ("mult", "sngl"))]
        pages += [f"ld{registers}r_advsimd" for registers in range(1, 5)]
        for name in pages:
            page = ET.parse(archive_member(source, f"/{name}.xml"))
            text = "\n".join("".join(section.itertext()) for section in page.iter("pstext"))
            assert "tagchecked : boolean = wback || n != 31" in text, name
            assert "CreateAccDescASIMD(" in text, name
        shared = ET.parse(archive_member(source, "/shared_pseudocode.xml"))
        functions = {
            ps.get("name", "").rsplit("/", 1)[-1]: " ".join(
                "".join(ps.find("pstext").itertext()).split())
            for ps in shared.iter("ps") if ps.find("pstext") is not None
        }
        descriptor = functions["CreateAccDescASIMD"]
        assert "accdesc.pan = TRUE" in descriptor
        assert "accdesc.streamingsve = InStreamingMode()" in descriptor
        assert "No tag checking of SIMD&FP loads and stores in Streaming SVE mode" in descriptor
        assert "accdesc.tagchecked = FALSE; else accdesc.tagchecked = tagchecked;" in descriptor
        check = functions["AArch64_AllocationTagCheck"]
        assert "memaddrdesc.memattrs.tags == MemTag_AllocationTagged" in check
        assert "if ltag != readtag then fault.statuscode = Fault_TagCheck" in check
        tcf = functions["AArch64_EffectiveTCF"]
        for expression in (
            "Regime_EL3 => tcf = SCTLR_EL3().TCF;",
            "Regime_EL2 => tcf = SCTLR_EL2().TCF;",
            "Regime_EL20 => tcf = if el == EL0 then SCTLR_EL2().TCF0 else SCTLR_EL2().TCF;",
            "Regime_EL10 => tcf = if el == EL0 then SCTLR_EL1().TCF0 else SCTLR_EL1().TCF;",
            "ConstrainUnpredictableBits{2}(Unpredictable_RESTCF)",
            "if read then return TCFType_Sync; else return TCFType_Async;",
        ):
            assert expression in tcf, expression
        report = functions["AArch64_ReportTagCheckFault"]
        for el, register in enumerate(("TFSRE0_EL1", "TFSR_EL1", "TFSR_EL2", "TFSR_EL3")):
            assert f"when EL{el} =>" in report and f"{register}().TF0" in report
            assert (f"{register}().TF1" in report) == (el != 3)
        assert "AArch64_ReportTagCheckFault(accdesc.el, memaddrdesc.vaddress[55])" in (
            functions["AArch64_CheckTag"]
        )
        return len(pages)


def verify_registers(archive):
    with tarfile.open(archive) as source:
        for register in ("tfsre0_el1", "tfsr_el1", "tfsr_el2", "tfsr_el3",
                         "sctlr_el1", "sctlr_el2", "sctlr_el3"):
            document = ET.parse(archive_member(source, f"/AArch64-{register}.xml"))
            fields = {
                field.findtext("field_name"): field.findtext("field_lsb")
                for field in document.iter("field")
            }
            if register.startswith("tfsr"):
                assert fields["TF0"] == "0"
                assert fields.get("TF1") == (None if register == "tfsr_el3" else "1")
            else:
                assert fields["TCF"] == "40"
                assert fields.get("TCF0") == (None if register == "sctlr_el3" else "38")
                assert fields["ITFSB"] == "37"
    return 7


def expected(word, flags):
    streaming, suppress, matching, mixed, pan, unaligned = (
        flags & (1 << bit) != 0 for bit in range(6))
    width, members = elements(word)
    writeback = bool(word & 1 << 23)
    sp = word >> 5 & 31 == 31
    tagchecked = writeback or not sp
    mode, bank = (flags >> 6) & 7, (1, 0, 2, 3)[(flags >> 9) & 3]
    writes = word & 1 << 22 == 0
    async_mode = mode in (1, 5) or (mode == 2 and writes)
    bits = 8 if flags & 8192 else 0
    if pan and bank != 0:
        return "pan", 0, "0", 0, bits
    if tagchecked and not (streaming and suppress) and mode not in (3, 4):
        matching_bytes = 1 if unaligned else 16
        first_mismatch = None
        if mixed and len(members) * width > matching_bytes:
            first_mismatch = matching_bytes // width
        if not mixed and not matching:
            first_mismatch = 0
        if first_mismatch is not None:
            if not async_mode:
                return "tag", 0, str(first_mismatch * width), first_mismatch, bits
            upper = bool(flags & 2048)
            bits |= 1 << (bank * 2 + upper)
    if not writeback:
        increment = 0
    elif word >> 16 & 31 == 31:
        increment = len(members) * width
    else:
        increment = 73
    return "ok", increment, "-", len(members), bits


def verify_native(paths, results, async_modes=False):
    comparisons = 0
    columns = 6 if async_modes else 4
    for path in paths:
        words = [int(value, 16) for value in path.read_text().splitlines()
                 if re.fullmatch(r"[a-f0-9]{16}", value)]
        assert words and len(words) % columns == 0, path
        for word, flags, esr, writeback, *async_values in zip(
                *(words[i::columns] for i in range(columns))):
            probe_flags = (flags & 7) | (flags >> 3) << 6 | 3 << 9 if async_modes else flags
            status, expected_writeback, _, _, expected_status_register = results[word, probe_flags]
            assert status in {"tag", "ok"}, (path, word, flags)
            if status == "tag":
                assert esr >> 26 & 63 == 0x25 and esr & 63 == 0x11, (
                    path, word, flags, esr)
                assert bool(esr & 64) == (word & (1 << 22) == 0)
            else:
                assert esr == 0, (path, word, flags, esr)
            assert writeback == expected_writeback, (path, word, flags, writeback)
            if async_modes:
                status_register, data = async_values
                assert status_register == expected_status_register >> 6, (
                    path, word, flags, status_register)
                if status == "ok":
                    assert data == (0x7f if word & 1 << 22 else 0xa5), (path, word, flags, data)
            comparisons += 1
    return comparisons


def prove_admission():
    rn = z3.BitVec("Rn", 5)
    logical, allocation = z3.BitVecs("logical_tag allocation_tag", 4)
    writeback, streaming, suppress, allowed, mte = z3.Bools(
        "writeback streaming suppress allowed effective_synchronous_MTE")
    checked = z3.And(z3.Or(rn != 31, writeback), mte,
                     z3.Not(z3.And(streaming, suppress)))
    result = z3.If(z3.Not(allowed), 1, z3.If(z3.And(checked, logical != allocation), 2, 0))
    impossible = [
        z3.And(z3.Not(allowed), result != 1),
        z3.And(allowed, rn == 31, z3.Not(writeback), result != 0),
        z3.And(allowed, streaming, suppress, result != 0),
        z3.And(allowed, logical == allocation, result != 0),
        z3.And(allowed, writeback, mte, logical != allocation,
               z3.Not(z3.And(streaming, suppress)), result != 2),
        z3.And(allowed, rn != 31, mte, logical != allocation,
               z3.Not(z3.And(streaming, suppress)), result != 2),
    ]
    for violation in impossible:
        solver = z3.Solver()
        solver.add(violation)
        assert solver.check() == z3.unsat
    return len(impossible)


def prove_async():
    mode = z3.BitVec("tcf", 2)
    bank = z3.BitVec("access_el", 2)
    upper, physical_upper, read, allowed, checked, mismatch, dsb, ld, st, exception, itfsb = (
        z3.Bools("upper physical_upper read allowed checked mismatch dsb ld st exception itfsb")
    )
    visible, pending, known_bit = z3.BitVecs("visible pending known_bit", 8)
    faults = z3.And(allowed, checked, mismatch)
    async_mode = z3.Or(mode == 2, z3.And(mode == 3, z3.Not(read)))
    sync_mode = z3.Or(mode == 1, z3.And(mode == 3, read))
    synchronous_exit = z3.And(faults, sync_mode)
    tag_bit = z3.BitVecVal(1, 8) << (z3.ZeroExt(6, bank) * 2 + z3.If(
        upper, z3.BitVecVal(1, 8), z3.BitVecVal(0, 8)))
    recorded = z3.If(z3.And(faults, async_mode), tag_bit, z3.BitVecVal(0, 8))
    complete = z3.Or(z3.And(dsb, z3.Or(ld, z3.Not(st))), z3.And(exception, itfsb))
    new_pending = pending | recorded
    after = z3.If(complete, visible | new_pending, visible)

    impossible = [
        z3.And(faults, mode == 2, z3.Or(synchronous_exit, recorded == 0)),
        z3.And(faults, mode == 3, read, z3.Or(z3.Not(synchronous_exit), recorded != 0)),
        z3.And(faults, mode == 3, z3.Not(read), z3.Or(synchronous_exit, recorded == 0)),
        z3.And(z3.Not(faults), z3.Or(synchronous_exit, recorded != 0)),
        z3.And(recorded != 0, bank == 0, upper != physical_upper,
               recorded == z3.If(physical_upper, z3.BitVecVal(2, 8), z3.BitVecVal(1, 8))),
        z3.And(dsb, st, z3.Not(ld), z3.Not(exception), after != visible),
        z3.And(z3.Not(dsb), exception, z3.Not(itfsb), after != visible),
        z3.And(dsb, ld, recorded != 0, after & recorded != recorded),
        z3.And(dsb, z3.Not(st), z3.Not(ld), recorded != 0, after & recorded != recorded),
        z3.And(exception, itfsb, recorded != 0, after & recorded != recorded),
        z3.And(visible & known_bit == known_bit, after & known_bit != known_bit),
    ]
    for violation in impossible:
        solver = z3.Solver()
        solver.add(violation)
        assert solver.check() == z3.unsat
    return len(impossible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("probe")
    parser.add_argument("--qemu", type=Path, nargs="*", default=[])
    parser.add_argument("--qemu-async", type=Path, nargs="*", default=[])
    parser.add_argument("--register-xml", type=Path)
    args = parser.parse_args()
    pages = verify_arm(args.archive)
    registers = verify_registers(args.register_xml) if args.register_xml else 0
    variants = set(product(encoding_corpus(), (0, 7)))
    variants.update(product(NATIVE_WORDS | MEMBER_FAULT_WORDS, range(64)))
    for word, mode, el, flags in product(
            NATIVE_WORDS, (1, 2, 3, 4, 5), (0, 1, 2, 3),
            (0, 1, 2, 3, 4, 5, 6, 7, 8, 24, 40, 63, 4096, 8192, 12288)):
        if mode == 5 and el != 1:
            continue
        variants.add((word, mode << 6 | el << 9 | flags))
        if el != 3:
            variants.add((word, mode << 6 | el << 9 | flags | 2048))
    wanted = {(word, flags): expected(word, flags) for word, flags in variants}
    inputs = "".join(f"{word:08x} {flags}\n" for word, flags in sorted(wanted))
    process = subprocess.run([args.probe], input=inputs, text=True, capture_output=True)
    if process.returncode:
        raise RuntimeError(process.stderr)
    results = {}
    for row in process.stdout.splitlines():
        word, flags, status, writeback, offset, count, bits = row.split()
        key = int(word, 16), int(flags)
        assert key not in results, key
        results[key] = status, int(writeback), offset, int(count), int(bits)
        assert results[key] == wanted[key], (row, wanted[key])
    assert results == wanted
    native = verify_native(args.qemu, results)
    native_async = verify_native(args.qemu_async, results, async_modes=True)
    print(f"{pages} Arm instruction pages and {registers} register pages, {len(results)} compiled "
          f"cases, {prove_admission() + prove_async()} SMT obligations and "
          f"{native + native_async} native QEMU comparisons ({native_async} asynchronous/asymmetric)")


if __name__ == "__main__":
    main()
