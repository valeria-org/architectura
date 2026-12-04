#!/usr/bin/env python3
"""Verify structured ASIMD Device alignment and translation fault precedence."""

import argparse
from pathlib import Path
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import z3

from arm64_tlbi_contracts import archive_member


def verify_arm(archive):
    with tarfile.open(archive) as source:
        shared = ET.parse(archive_member(source, "/shared_pseudocode.xml"))
        functions = {
            entry.get("name", "").rsplit("/", 1)[-1]: " ".join(
                "".join(entry.find("pstext").itertext()).split())
            for entry in shared.iter("ps") if entry.find("pstext") is not None
        }
    mem = functions["Mem"]
    assert mem.count("ConstrainUnpredictable(Unpredictable_DEVPAGE2)") == 2
    assert mem.count("if c == Constraint_NONE then aligned = TRUE; end;") == 2
    for stage in ("S1", "S2"):
        alignment = functions[f"AArch64_{stage}HasAlignmentFaultDueToMemType"]
        assert "elsif !aligned then return !(ImpDefBool(" in alignment
        assert '"Device location supports unaligned access"' in alignment
        translation = functions[f"AArch64_{stage}Translate"]
        walk = translation.index(f"AArch64_{stage}Walk")
        alignment = translation.index(f"AArch64_{stage}HasAlignmentFaultDueToMemType")
        permission = translation.index(f"AArch64_{stage}CheckPermissions")
        assert walk < alignment < permission
        assert "if fault.statuscode == Fault_None && fault_perm.statuscode != Fault_None then fault = fault_perm;" in translation


def prove_fault_order():
    aligned, after_first, allow_page, enforce, walk, device, supports, allowed, tag_mismatch = (
        z3.Bools("aligned after_first allow_page enforce walk device supports permitted tag_mismatch")
    )
    effective_alignment = z3.Or(aligned, z3.And(after_first, allow_page))
    early_alignment = z3.And(enforce, z3.Not(aligned))
    device_alignment = z3.And(device, z3.Not(effective_alignment), z3.Not(supports))
    tag_fault = z3.And(z3.Not(device), tag_mismatch)
    result = z3.If(early_alignment, 1, z3.If(z3.Not(walk), 3,
                  z3.If(device_alignment, 1, z3.If(z3.Not(allowed), 2,
                  z3.If(tag_fault, 4, 0)))))
    cases = (
        [early_alignment, result != 1],
        [z3.Not(early_alignment), z3.Not(walk), device_alignment, result != 3],
        [z3.Not(early_alignment), walk, device_alignment, z3.Not(allowed), result != 1],
        [z3.Not(early_alignment), walk, device, aligned, z3.Not(allowed), result != 2],
        [z3.Not(early_alignment), walk, device, allowed, after_first, allow_page, result != 0],
        [z3.Not(early_alignment), walk, device, allowed, z3.Not(aligned),
         z3.Not(after_first), allow_page, z3.Not(supports), result != 1],
        [z3.Not(early_alignment), walk, device, supports, allowed, result != 0],
        [device, result == 4],
        [z3.Not(early_alignment), walk, z3.Not(device), tag_mismatch, z3.Not(allowed), result != 2],
        [z3.Not(early_alignment), walk, z3.Not(device), tag_mismatch, allowed, result != 4],
    )
    for violation in cases:
        solver = z3.Solver()
        solver.add(*violation)
        assert solver.check() == z3.unsat
    return len(cases)


def compiled_cases(probe):
    stdout = subprocess.run([probe, "--device"], capture_output=True, text=True, check=True).stdout
    cases = []
    for row in stdout.splitlines():
        index, kind, far, writeback = row.split()
        cases.append((int(index), int(kind), int(far, 16), int(writeback)))
    assert tuple(row[0] for row in cases) == (*range(10), 4, 5)
    return dict((row[0], row[1:]) for row in cases[:10]), dict(
        (row[0], row[1:]) for row in cases[10:])


def compare_native(log, allowed, faulted):
    text = log.read_text(errors="replace")
    if "FVP_BEGIN" in text:
        assert "FVP_DONE=0" in text
        text = text.split("FVP_BEGIN", 1)[1].split("FVP_DONE=0", 1)[0]
    raw = tuple(int(value.strip(), 16) for value in text.splitlines()
                if re.fullmatch(r"[a-f0-9]{16}", value.strip()))
    assert len(raw) == 40
    selections = {}
    for index, esr, far, writeback in zip(*(raw[i::4] for i in range(4))):
        if esr:
            assert esr >> 26 == 0x25 and bool(esr & 64) == (index in {5, 6, 7})
            kind = {0x21: 1, 0x0f: 2, 0x07: 3}[esr & 63]
        else:
            kind = 0
        result = (kind, far, writeback)
        if index in faulted:
            assert result in {allowed[index], faulted[index]}, (log, index, result)
            selections[index] = "Allow" if result == allowed[index] else "Fault"
        else:
            assert result == allowed[index], (log, index, result, allowed[index])
    return f"{log.name}: DEVPAGE2 load {selections[4]}, store {selections[5]}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("probe")
    parser.add_argument("native", type=Path, nargs="*")
    options = parser.parse_args()
    verify_arm(options.archive)
    count = prove_fault_order()
    allowed, faulted = compiled_cases(options.probe)
    for log in options.native:
        print(compare_native(log, allowed, faulted))
    print(f"Arm Mem and stage 1/2 checks, {len(allowed) + len(faulted)} compiled cases, "
          f"{count} SMT obligations and {10 * len(options.native)} native comparisons")
