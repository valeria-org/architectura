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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("qemu", type=Path, nargs="*")
    args = parser.parse_args()
    verify_arm(args.archive)
    verify_smt()
    count, range_prefetch = verify_compiled(args.probe)
    for log in args.qemu:
        assert log.read_text().strip() == "128 scalar prefetch instructions retired without a fault"
    print(f"4 Arm forms, 1 SMT hint decoding obligation, {count} compiled cases, "
          f"{range_prefetch} RPRFM route checks, {128 * len(args.qemu)} QEMU observations")


if __name__ == "__main__":
    main()
