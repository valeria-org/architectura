#!/usr/bin/env python3
"""Verify AdvSIMD structure-access guards against Arm XML and emulator logs."""

import argparse
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

import z3

from arm64_structured_memory import encoding_corpus, expected
from arm64_tlbi_contracts import archive_member


FP, STREAMING, SP_ALIGNMENT = 0x1FE00000, 0x76000001, 0x9A000000


def verify_arm(archive, sysregs):
    with tarfile.open(archive) as source:
        pages = [f"{op}{registers}_advsimd_{form}"
                 for op, registers, form in product(("ld", "st"), range(1, 5), ("mult", "sngl"))]
        pages += [f"ld{registers}r_advsimd" for registers in range(1, 5)]
        for name in pages:
            page = ET.parse(archive_member(source, f"/{name}.xml"))
            operation = next(ps for ps in page.iter("ps") if ps.get("secttype") == "Operation")
            text = " ".join("".join(operation.find("pstext").itertext()).split())
            assert text.index("AArch64_CheckFPAdvSIMDEnabled()") < text.index("CheckSPAlignment()")
            assert text.index("CheckSPAlignment()") < text.index("Mem{")
        shared = ET.parse(archive_member(source, "/shared_pseudocode.xml"))
        functions = {ps.get("name", "").rsplit("/", 1)[-1]: "".join(ps.find("pstext").itertext())
                     for ps in shared.iter("ps") if ps.find("pstext") is not None}
        simd = functions["AArch64_CheckFPAdvSIMDEnabled"]
        assert simd.index("AArch64_CheckFPEnabled();") < simd.index("PSTATE.SM ==")
        assert all(term in simd for term in ("FEAT_SME", "!IsFullA64Enabled()", "SMEExceptionType_Streaming"))
        check_sp = functions["CheckSPAlignment"]
        assert all(term in check_sp for term in ("EL0", "SCTLR_ELx().SA0", "SCTLR_ELx().SA", "AlignDownSize(sp, 16)"))
        streaming = " ".join(functions["SMEAccessTrap"].split())
        assert "when SMEExceptionType_Streaming => except.syndrome.iss[2:0] = '001'" in streaming
        assert "Exception_SPAlignment" in functions["AArch64_SPAlignmentFault"]
        assert "Exception_Uncategorized" in functions["AArch64_AdvSIMDFPAccessTrap"]
        condition = " ".join(functions["ConditionSyndrome"].split())
        assert "else syndrome[4] = '1'; syndrome[3:0] = '1110'; end;" in condition
    with tarfile.open(sysregs) as source:
        for name, fields in {
            "cptr_el3": {"TFP": (10, 10), "ESM": (12, 12)},
            "sctlr_el3": {"SA": (3, 3), "A": (1, 1)},
            "smcr_el3": {"FA64": (31, 31)},
            "id_aa64smfr0_el1": {"FA64": (63, 63)},
            "id_aa64pfr1_el1": {"SME": (27, 24)},
        }.items():
            path = next(path for path in source.getnames()
                        if path.lower().endswith(f"/aarch64-{name}.xml"))
            register = ET.parse(source.extractfile(path))
            found = {f.findtext("field_name"): (f.findtext("field_msb"), f.findtext("field_lsb"))
                     for f in register.iter("field")}
            for field, interval in fields.items():
                assert found[field] == tuple(map(str, interval)), (name, field)
        path = next(path for path in source.getnames()
                    if path.lower().endswith("/aarch64-esr_el3.xml"))
        register = ET.parse(source.extractfile(path))
        ec = next(field for field in register.iter("field") if field.findtext("field_name") == "EC")
        values = [" ".join("".join(entry.itertext()).split()) for entry in ec.iter("field_value_instance")]
        for code, description in (
            (FP, "Advanced SIMD or floating-point functionality"),
            (STREAMING, "Access to SME functionality"),
            (SP_ALIGNMENT, "SP alignment fault exception."),
        ):
            prefix = f"0b{code >> 26:06b} "
            assert any(value.startswith(prefix) and description in value for value in values)


def outcome(word, flags, enforce_sa=True):
    fp_denied, sa, unaligned, streaming, fa64, memory_fault = (
        flags & (1 << bit) != 0 for bit in range(6))
    uses_sp = word >> 5 & 31 == 31
    status = (FP if fp_denied else STREAMING if streaming and not fa64
              else SP_ALIGNMENT if uses_sp and sa and enforce_sa and unaligned else 0)
    if status or memory_fault:
        return status, 0, bool(memory_fault and not status)
    return 0, expected(word, 0)[1], False


def verify_smt():
    fp_denied, streaming, fa64, sa, uses_sp, page_fault = z3.Bools(
        "fp_denied streaming fa64 sa uses_sp page_fault")
    sp = z3.BitVec("sp", 64)
    is_unaligned = (sp & 15) != 0
    fp = fp_denied
    sm = z3.And(z3.Not(fp), streaming, z3.Not(fa64))
    sp_fault = z3.And(z3.Not(fp), z3.Not(sm), uses_sp, sa, is_unaligned)
    attempt = z3.Not(z3.Or(fp, sm, sp_fault))
    complete = z3.And(attempt, z3.Not(page_fault))
    after = z3.If(complete, sp + 16, sp)
    violations = [
        is_unaligned != (z3.URem(sp, 16) != 0),
        z3.And(fp_denied, z3.Or(sm, sp_fault, attempt)),
        z3.And(z3.Not(fp_denied), streaming, z3.Not(fa64), z3.Not(sm)),
        z3.And(sp_fault, z3.Not(uses_sp)),
        z3.And(z3.Not(fp_denied), z3.Or(z3.Not(streaming), fa64),
               uses_sp, sa, is_unaligned, z3.Not(sp_fault)),
        z3.And(z3.Or(fp, sm, sp_fault), attempt),
        z3.And(z3.Or(fp, sm, sp_fault, page_fault), after != sp),
    ]
    for violation in violations:
        solver = z3.Solver()
        solver.add(violation)
        assert solver.check() == z3.unsat
    return len(violations)


def verify_native(paths, enforce_sa):
    native_words, observations, alternative_sp = set(), 0, 0
    for path in paths:
        log = path.read_text()
        if enforce_sa:
            assert "FVP_DONE=0" in log
            log = log.split("FVP_BEGIN", 1)[1].split("FVP_DONE=0", 1)[0]
        fields = [int(line, 16) for line in log.splitlines() if re.fullmatch(r"[a-f0-9]{16}", line.strip())]
        assert fields and len(fields) % 4 == 0
        for word, flags, esr, writeback in zip(fields[::4], fields[1::4], fields[2::4], fields[3::4]):
            assert (esr, writeback, False) == outcome(word, flags, enforce_sa), (path, word, flags)
            alternative_sp += outcome(word, flags)[0] == SP_ALIGNMENT and esr == 0
            native_words.add(word)
            observations += 1
    return native_words, observations, alternative_sp


def verify_compiled(probe, native_words):
    # Each decoded form checks the priority chain, the enabled streaming path,
    # and a data fault after the guards. The native forms cover the whole matrix.
    queries = set(product(encoding_corpus(), (7, 14, 30, 34)))
    queries.update(product(native_words, range(64)))
    data = "".join(f"{word:08x} {flags}\n" for word, flags in sorted(queries))
    result = subprocess.run([probe, "--access"], input=data, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(result.stderr)
    for line in result.stdout.splitlines():
        word, flags, syndrome, writeback, data_abort = line.split()
        key = int(word, 16), int(flags)
        queries.remove(key)
        got = int(syndrome, 16), int(writeback), bool(int(data_abort))
        assert got == outcome(*key), (line, outcome(*key))
    assert not queries
    return len(result.stdout.splitlines())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("sysregs")
    parser.add_argument("probe")
    parser.add_argument("--qemu", type=Path, nargs="*", default=[])
    parser.add_argument("--fvp", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    verify_arm(args.archive, args.sysregs)
    qemu_words, qemu_runs, qemu_sp = verify_native(args.qemu, enforce_sa=False)
    fvp_words, fvp_runs, _ = verify_native(args.fvp, enforce_sa=True)
    cases = verify_compiled(args.probe, qemu_words | fvp_words)
    print(f"{cases:,} compiled access cases and {verify_smt()} SMT obligations")
    print(f"{qemu_runs} QEMU and {fvp_runs} Arm FVP observations matched their access profiles")
    print(f"QEMU allowed {qemu_sp} transfers that would fault under Arm's SP check")


if __name__ == "__main__":
    main()
