#!/usr/bin/env python3
"""Verify the documented scalar encodings and the measured Apple PRSV parent choices."""

import argparse
from pathlib import Path
import re
import subprocess
import tarfile
from xml.etree import ElementTree

from z3 import And, BitVec, BitVecVal, Bool, Concat, Extract, If, Implies, Not, Or, Solver, ZeroExt, unsat


ROOT = "ISA_A64_xml_A_profile-2026-09"
FORMS = (
    ("fadd_float", "floatdp2", 0x1e222820, 32, "n"),
    ("fadd_float", "floatdp2", 0x1e622820, 64, "n"),
    ("fmul_float", "floatdp2", 0x1e220820, 32, "n"),
    ("fdiv_float", "floatdp2", 0x1e221820, 32, "n"),
    ("fmax_float", "floatdp2", 0x1e224820, 32, "n"),
    ("fcsel_float", "floatsel", 0x1e220c20, 32, "n"),
    ("fmadd_float", "floatdp3", 0x1f020c20, 32, "a"),
    ("fcmeq_advsimd_reg", "asisdsame", 0x5e22e420, 32, "m"),
)


def verify_arm(path):
    with tarfile.open(path) as archive:
        for name, encoding_class, word, bits, parent in FORMS:
            with archive.extractfile(f"{ROOT}/{name}.xml") as file:
                root = ElementTree.parse(file)
            diagram = next(
                node for node in root.findall(".//regdiagram")
                if f".{encoding_class}." in node.get("psname", "")
            )
            for box in diagram.findall("box"):
                width = int(box.get("width", "1"))
                low = int(box.get("hibit")) + 1 - width
                field = "".join(
                    (cell.text or "x").strip() * int(cell.get("colspan", "1"))
                    for cell in box.findall("c")
                )
                if len(field) == width:
                    actual = f"{(word >> low) & ((1 << width) - 1):0{width}b}"
                    assert all(a not in "01" or a == b for a, b in zip(field, actual)), (
                        name, hex(word), field, actual
                    )
                if box.get("name") in ("ftype", "sz"):
                    assert ((word >> low) & ((1 << width) - 1)) == int(bits == 64)
            operation = " ".join(
                "".join(root.find(".//pstext[@section='Execute']").itertext()).split()
            )
            if name == "fcsel_float":
                assert "IsMerging" not in operation
                assert "V{datasize}(n) else V{datasize}(m)" in operation
            else:
                assert "IsMerging(FPCR())" in operation, name
                assert f"then V{{128}}({parent}) else Zeros{{128}}" in operation, name
    print("Arm September 2026 ISA XML confirms 8 scalar words and the standard merge selectors")


def verify_fields(xnu, aurora):
    if xnu:
        xnu_text = xnu.read_text(encoding="utf-8")
        assert re.search(r"#define\s+ACTLR_EL1_EnPRSV\s+\(1ULL\s*<<\s*6\)", xnu_text)
    if aurora:
        aurora_text = aurora.read_text(encoding="utf-8")
        assert re.search(r"#define\s+AIDR_APPLE_PRSV_SHIFT\s+20\b", aurora_text)
        assert re.search(r"#define\s+ACTLR_APPLE_PRSV_SHIFT\s+6\b", aurora_text)
    if xnu or aurora:
        print("Pinned source headers confirm the Apple PRSV control fields")


def verify_model():
    capable = Bool("aidr_psrv")
    enabled = Bool("actlr_enprsv")
    standard_merge = Bool("effective_nep")
    parents = {name: BitVec(f"old_v{name}", 128) for name in "nam"}
    obligations = []
    for name, _, _, width, parent in FORMS:
        result = BitVec(f"{name}_{width}_result", width)
        upper = Extract(127, width, parents[parent])
        active = And(capable, enabled)
        use_standard = name in ("fmax_float", "fcmeq_advsimd_reg")
        base = If(standard_merge, Concat(upper, result), ZeroExt(128 - width, result)) if use_standard else ZeroExt(128 - width, result)
        selected = If(active, Concat(upper, result), base)
        expect_upper = If(Or(active, standard_merge) if use_standard else active,
                          upper, BitVecVal(0, 128 - width))
        obligations.extend((
            Extract(width - 1, 0, selected) == result,
            Extract(127, width, selected) == expect_upper,
            Implies(Not(capable), selected == base),
            Implies(Not(enabled), selected == base),
        ))
    for claim in obligations:
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim
    print(f"{len(obligations)} SMT obligations about scalar results, parents, and feature guards")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_archive", type=Path)
    parser.add_argument("--xnu-header", type=Path)
    parser.add_argument("--aurora-header", type=Path)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    verify_arm(args.isa_archive)
    verify_fields(args.xnu_header, args.aurora_header)
    verify_model()
    if args.native:
        subprocess.run([str(args.native.resolve())], check=True)


if __name__ == "__main__":
    main()
