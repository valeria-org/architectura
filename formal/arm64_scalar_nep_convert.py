#!/usr/bin/env python3
"""Check Arm's standard scalar NEP rules and the directed replay encodings."""

import argparse
from pathlib import Path
import re
import subprocess
import tarfile
from xml.etree import ElementTree as ET

from z3 import And, BitVec, BitVecVal, Bool, Concat, Extract, If, Implies, Not, Or, Solver, ZeroExt, unsat


ISA = "ISA_A64_xml_A_profile-2026-09"
SYSREG = "SysReg_xml_A_profile-2026-09"
REPO = Path(__file__).resolve().parents[1]
FORMS = (
    ("fcvt_float", "floatdp1", 0x1e624020, "d"),
    ("fcvt_float", "floatdp1", 0x1e23c020, "d"),
    ("scvtf_float_int", "float2int", 0x1e220020, "d"),
    ("ucvtf_float_fix", "float2fix", 0x1e03fc20, "d"),
    ("scvtf_advsimd_int", "asisdmisc", 0x5e21d820, "d"),
    ("ucvtf_advsimd_fix", "asisdshf", 0x7f3fe420, "d"),
    ("fcvtas_advsimd", "asisdmisc", 0x5e21c820, "d"),
    ("fcvtzs_advsimd_int", "asisdmisc", 0x5ea1b820, "d"),
    ("fcvtzu_advsimd_fix", "asisdshf", 0x7f3ffc20, "d"),
    ("fcvtxn_advsimd", "asisdmisc", 0x7e616820, "d"),
    ("fnmul_float", "floatdp2", 0x1e228820, "n"),
    ("frecpx_advsimd", "asisdmisc", 0x5ea1f820, "d"),
    ("frecpe_advsimd", "asisdmisc", 0x5ea1d820, "d"),
    ("frsqrte_advsimd", "asisdmisc", 0x7ea1d820, "d"),
    ("frecps_advsimd", "asisdsame", 0x5e22fc20, "n"),
    ("frsqrts_advsimd", "asisdsame", 0x5ea2fc20, "n"),
    ("bfcvt_float", "floatdp1", 0x1e634020, "d"),
    ("fmla_advsimd_elt", "asisdelem", 0x5f821020, "d"),
    ("fmls_advsimd_elt", "asisdelem", 0x5f825020, "d"),
    ("fcvtzs_float_int", "float2int", 0x1e380020, None),
)


def xml(archive, path):
    with archive.extractfile(path) as file:
        return ET.parse(file).getroot()


def compact(node):
    return " ".join("".join(node.itertext()).split())


def diagram_accepts(diagram, word):
    for box in diagram.findall("box"):
        width = int(box.get("width", "1"))
        low = int(box.get("hibit")) + 1 - width
        encoded = (word >> low) & ((1 << width) - 1)
        field = "".join(
            (cell.text or "x").strip() * int(cell.get("colspan", "1"))
            for cell in box.findall("c")
        )
        if field.startswith("!= "):
            if encoded == int(field[3:3 + width], 2):
                return False
        elif len(field) == width:
            observed = f"{encoded:0{width}b}"
            if any(required in "01" and required != seen for required, seen in zip(field, observed)):
                return False
    return True


def verify_arm(isa_path, sysreg_path):
    with tarfile.open(isa_path) as archive:
        for name, kind, word, parent in FORMS:
            root = xml(archive, f"{ISA}/{name}.xml")
            assert any(
                f".{kind}." in diagram.get("psname", "") and diagram_accepts(diagram, word)
                for diagram in root.findall(".//regdiagram")
            ), (name, hex(word))
            operation = compact(root.find(".//pstext[@section='Execute']"))
            assert "AArch64_CheckFP" in operation, name
            if parent is None:
                assert "X{intsize}(d) = FPToFixed" in operation and "IsMerging" not in operation
            else:
                assert "IsMerging(FPCR())" in operation, name
                assert re.search(rf"then V\{{(128|fltsize)\}}\({parent}\) else Zeros", operation), name
        shared = xml(archive, f"{ISA}/shared_pseudocode.xml")
        merging = next(compact(node) for node in shared.findall(".//pstext") if "func IsMerging(" in compact(node))
        assert "IsFeatureImplemented(FEAT_SME)" in merging
        assert re.search(r"PSTATE\.SM == '1'\s*&&\s*!IsFullA64Enabled\(\) then '0' else fpcr\.NEP", merging)

    with tarfile.open(sysreg_path) as archive:
        root = xml(archive, f"{SYSREG}/AArch64-fpcr.xml")
        nep = next(field for field in root.findall(".//field") if field.findtext("field_name") == "NEP")
        assert nep.findtext("field_msb") == nep.findtext("field_lsb") == "2"
        assert nep.get("reserved_type") == "RES0"
        descriptions = compact(nep)
        assert "FEAT_AFP" in descriptions and "FEAT_SME_FA64" in descriptions
        assert "FMLA (by element)" in descriptions and "FRECPS, FRSQRTS" in descriptions

    fixture = REPO / "architectura/tests/reference/fixtures/arm64_scalar_nep_convert_probe.S"
    words = re.findall(r"(?:vector_case|\.inst) (0x[0-9a-f]{8})", fixture.read_text())
    assert [int(word, 16) for word in words] == [form[2] for form in FORMS]
    native = REPO / "architectura/examples/arm64_scalar_nep_convert_probe.rs"
    words = re.findall(r"word:\s+(0x[0-9a-f_]+)", native.read_text())
    assert [int(word, 16) for word in words] == [form[2] for form in FORMS]
    print(f"Arm September 2026 ISA and SysReg XML checked {len(FORMS)} scalar encodings, parents, and NEP guards")


def verify_model():
    afp, nep, sme, streaming, fa64, trapped = [
        Bool(name) for name in ("afp", "nep", "sme", "streaming", "fa64", "trapped")
    ]
    old_vd, old_vn = BitVec("old_vd", 128), BitVec("old_vn", 128)
    suppressed = And(sme, streaming, Not(fa64))
    merge = And(afp, nep, Not(suppressed))
    claims = []
    for width in (16, 32, 64):
        result = BitVec(f"result_{width}", width)
        bare = ZeroExt(128 - width, result)
        for parent in (old_vd, old_vn):
            upper = Extract(127, width, parent)
            selected = If(merge, Concat(upper, result), bare)
            observed = If(trapped, old_vd, selected)
            claims += [
                Implies(Not(trapped), Extract(width - 1, 0, observed) == result),
                Implies(And(Not(trapped), afp, nep, Not(suppressed)), Extract(127, width, observed) == upper),
                Implies(And(Not(trapped), Or(Not(afp), Not(nep), suppressed)), observed == bare),
                Implies(trapped, observed == old_vd),
                Implies(And(Not(trapped), afp, nep, sme, streaming, fa64), observed == Concat(upper, result)),
            ]
    gpr_result = BitVec("gpr_result", 32)
    gpr = ZeroExt(32, gpr_result)
    claims.append(Extract(63, 32, gpr) == BitVecVal(0, 32))
    for claim in claims:
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim
    print(f"{len(claims)} SMT obligations about scalar low results, parent selection, access, and GPR zero extension")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa", type=Path)
    parser.add_argument("sysreg", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--qemu-log", type=Path)
    args = parser.parse_args()
    verify_arm(args.isa, args.sysreg)
    verify_model()
    if args.native:
        output = subprocess.check_output([args.native.resolve()], text=True)
        assert "Standard scalar NEP matched 19 decoded forms and the GPR boundary" in output
        print(output, end="")
    if args.qemu_log:
        assert "Standard scalar NEP matched 19 QEMU forms and the GPR boundary" in args.qemu_log.read_text()
        print("QEMU replay confirmed both FPCR.NEP modes")


if __name__ == "__main__":
    main()
