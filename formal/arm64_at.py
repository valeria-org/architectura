#!/usr/bin/env python3
"""Check cold AT, PAR and NZCV against Arm's SysReg XML and emulator traces."""
import argparse
import tarfile
import xml.etree.ElementTree as ET
from pathlib import Path

from z3 import And, BitVec, BitVecVal, Bool, Extract, Implies, LShR, Not, Solver, ZeroExt, unsat


AT = {
    "s1e1r": 0xD5087800,
    "s1e1w": 0xD5087820,
    "s1e0r": 0xD5087840,
    "s1e0w": 0xD5087860,
    "s1e1rp": 0xD5087900,
    "s1e1wp": 0xD5087920,
    "s1e1a": 0xD5087940,
    "s1e2r": 0xD50C7800,
    "s1e2w": 0xD50C7820,
    "s1e2a": 0xD50C7940,
    "s1e3r": 0xD50E7800,
    "s1e3w": 0xD50E7820,
    "s1e3a": 0xD50E7940,
    "s12e1r": 0xD50C7880,
    "s12e1w": 0xD50C78A0,
    "s12e0r": 0xD50C78C0,
    "s12e0w": 0xD50C78E0,
}


def check_xml(archive):
    with tarfile.open(archive, "r:*") as source:
        members = {member.name.rsplit("/", 1)[-1].lower(): member for member in source}
        for operation, word in AT.items():
            path = f"aarch64-at-{operation}.xml"
            root = ET.parse(source.extractfile(members[path]))
            expected = {"op0": (word >> 19) & 3, "op1": (word >> 16) & 7,
                        "CRn": (word >> 12) & 15, "CRm": (word >> 8) & 15,
                        "op2": (word >> 5) & 7}
            actual = {entry.get("n"): int(entry.get("v"), 2)
                      for entry in root.findall(".//encoding/enc")}
            assert expected == actual, operation
            if operation.startswith("s12"):
                access = " ".join("".join(root.getroot().itertext()).split())
                assert "HCR_EL2().[DC,VM] == '00'" in access
                assert "TranslationStage_12" in access
            elif operation.startswith(("s1e2", "s1e3")):
                level = operation[3]
                permission = {"r": "Read", "w": "Write", "a": "Any"}[operation[-1]]
                access = " ".join("".join(root.getroot().itertext()).split())
                assert f"TranslationStage_1, EL{level}, ATAccess_{permission}" in access
                if permission == "Any":
                    assert "FEAT_ATS1A" in access
                if level == "2":
                    assert "!EL2Enabled()" in access

        reg = ET.parse(source.extractfile(members["aarch64-par_el1.xml"]))
        fields = {(field.findtext("field_name"), field.findtext("field_msb"),
                   field.findtext("field_lsb")) for field in reg.findall(".//field")}
        for field in [("F", "0", "0"), ("FST", "6", "1"), ("SH", "8", "7"),
                      ("PTW", "8", "8"), ("S", "9", "9"), ("NS", "9", "9"),
                      ("PA[47:12]", "47", "12"), ("ATTR", "63", "56")]:
            assert field in fields, field

        reg = ET.parse(source.extractfile(members["aarch64-nzcv.xml"]))
        selector = {entry.get("n"): int(entry.get("v"), 2)
                    for entry in reg.findall(".//encoding/enc")}
        assert selector == {"op0": 3, "op1": 3, "CRn": 4, "CRm": 2, "op2": 0}
        access = " ".join("".join(entry.itertext()) for entry in reg.findall(".//pstext"))
        assert "Zeros{32} :: PSTATE.[N,Z,C,V] :: Zeros{28}" in access
        assert "PSTATE.[N,Z,C,V] = X{64}(t)[31:28]" in access


def check_bitfields():
    def widen(value):
        return ZeroExt(64 - value.size(), value)

    def prove(claim):
        solver = Solver()
        solver.add(~claim)
        assert solver.check() == unsat, claim

    address = BitVec("address", 52)
    attrs = BitVec("attrs", 8)
    sh = BitVec("shareability", 2)
    ns = BitVec("ns", 1)
    impdef = BitVec("success_impdef", 1)
    success = (widen(attrs) << 56 | widen(address) & 0x000FFFFFFFFFF000
               | 1 << 11 | widen(impdef) << 10 | widen(ns) << 9 | widen(sh) << 7)
    for hi, lo, expected in [(63, 56, attrs), (55, 52, 0), (51, 12, Extract(51, 12, address)),
                             (11, 11, 1), (10, 10, impdef), (9, 9, ns), (8, 7, sh), (6, 0, 0)]:
        prove(Extract(hi, lo, success) == expected)

    kind, level = BitVec("fault_kind", 2), BitVec("walk_level", 2)
    high = BitVec("fault_impdef", 16)
    status = widen(kind) * 4 + widen(level)
    secondstage, table_walk = BitVec("secondstage", 1), BitVec("table_walk", 1)
    fault = widen(high) << 48 | 1 << 11 | widen(secondstage) << 9 | widen(table_walk) << 8 | status << 1 | 1
    for hi, lo, expected in [(63, 48, high), (47, 12, 0), (11, 11, 1), (10, 10, 0),
                             (9, 9, secondstage), (8, 8, table_walk), (7, 7, 0),
                             (6, 1, Extract(5, 0, status)), (0, 0, BitVecVal(1, 1))]:
        prove(Extract(hi, lo, fault) == expected)

    nzcv = BitVec("nzcv", 4)
    mrs = widen(nzcv) << 28
    msr_source = BitVec("msr_source", 64)
    msr = Extract(31, 28, msr_source)
    prove(Extract(31, 28, mrs) == nzcv)
    prove(mrs & ~0xF0000000 == 0)
    prove(widen(msr) << 28 == msr_source & 0xF0000000)


def check_stage2(archive):
    with tarfile.open(archive, "r:*") as source:
        shared = ET.parse(source.extractfile("ISA_A64_xml_A_profile-2026-09/shared_pseudocode.xml"))
    asl = {ps.get("name").split("/")[-1]: " ".join("".join(ps.itertext()).split())
           for ps in shared.iter("ps")}
    walk = asl["AArch64_S1Walk"]
    nested = walk.index("AArch64_S2Translate(fault, walkaddress")
    assert nested < walk.index("return (s2fault,", nested) < walk.index("FetchDescriptor{N}", nested)
    assert "fault.secondstage = TRUE" in asl["AArch64_S2Translate"]
    assert "fault.s2fs1walk = accdesc.acctype == AccessType_TTW" in asl["AArch64_S2Translate"]
    assert "PAR_EL1().PTW = if addrdesc.fault.s2fs1walk" in asl["AArch64_EncodePAR"]
    assert "PAR_EL1().S = if addrdesc.fault.secondstage" in asl["AArch64_EncodePAR"]
    assert "tablebase.address OR index" in asl["AArch64_S2SLTTEntryAddress"]
    assert "msb = (iasize - 1)" in asl["AArch64_TTEntryAddressBounds"]
    at = asl["AArch64_AT"]
    assert at.index("IsExternalAbort(fault)") < at.index("AArch64_Abort(addrdesc.fault)")
    assert "fault.level = walkstate.level" in asl["AArch64_S2Walk"]
    assert "walkparams.ptw == '1' && memtype == MemType_Device" in asl["AArch64_S2CheckPermissions"]
    assert "result[0] = NOT memattrs.xs" in asl["EncodePARAttrs"]
    assert "memattrs.xs = s2_memattrs.xs AND s1_memattrs.xs" in asl["S2CombineS1MemAttrs"]
    table = asl["AArch64_S1NextWalkStateTable"]
    leaf = asl["AArch64_S1NextWalkStateLeaf"]
    assert "descriptor[63]" in table
    assert "tablebase.paspace = if nstable == '0' then PAS_Secure else PAS_NonSecure" in table
    assert "tablebase.paspace = currentstate.baseaddress.paspace" in table
    assert "descriptor[5]" in leaf
    assert "baseaddress.paspace = if ns == '0' then PAS_Secure else PAS_NonSecure" in leaf
    assert "FINAL_LEVEL - (((iasize-1) - granulebits) DIVRM stride)" in asl["AArch64_S1StartLevel"]
    assert "tablebase.address OR index" in asl["AArch64_S1SLTTEntryAddress"]
    assert "leafbase[51:48] = descriptor[15:12]" in asl["AArch64_S1LeafBase"]
    assert "tablebase[51:48] = descriptor[15:12]" in asl["AArch64_NextTableBase"]
    assert "AArch64_S1OAOutOfRange(oa.address, walkparams)" in walk
    assert "address[NUM_PABITS-1:oasize]" in asl["AArch64_OAOutOfRange"]
    consistency = asl["AArch64_S2InconsistentSL"]
    assert "sl_min_iasize + (stride-1) + 4" in consistency
    assert "levels * stride" in consistency
    start = asl["AArch64_S2StartLevel"]
    assert "when TGx_16KB => case walkparams.sl0 of when '00' => return 3;" in start
    assert "when TGx_64KB => case walkparams.sl0 of when '00' => return 3;" in start
    assert "tgx == TGx_64KB && (AArch64_PAMax() >= 52" in asl["AArch64_S2LeafBase"]
    assert "leafbase[51:48] = descriptor[15:12]" in asl["AArch64_S2LeafBase"]
    assert "tsize = Max(tsize, 6)" in asl["AArch64_S2TTBaseAddress"]
    assert "tablebase[51:6] = ttbr[5:2]::ttbr[47:6]" in asl["AArch64_S2TTBaseAddress"]

    base, ipa = BitVec("first_table_base", 64), BitVec("ipa", 64)
    cases = 0
    geometries = (
        (12, (39, 30, 21, 12), 16, 48, False),
        (14, (36, 25, 14), 16, 48, False),
        (16, (42, 29, 16), 17, 48, False),
        (16, (42, 29, 16), 17, 52, True),
    )
    for granule, shifts, minimum, maximum, output_52 in geometries:
        for level, shift in enumerate(reversed(shifts)):
            assert shift == granule + level * (granule - 3)
            for bits in range(max(minimum, shift + 1), min(maximum, shift + granule + 1) + 1):
                index_bits = bits - shift
                index_mask = (1 << (index_bits + 3)) - 1
                alignment = max(index_bits + 3, 6) if output_52 else index_bits + 3
                offset = (LShR(ipa, shift) << 3) & index_mask
                direct_index = ZeroExt(64 - index_bits, Extract(bits - 1, shift, ipa)) << 3
                address = base | offset
                solver = Solver()
                solver.add(~Implies((base & ((1 << alignment) - 1)) == 0,
                                   (address == base + direct_index) & ((address & index_mask) == direct_index)))
                assert solver.check() == unsat, (granule, shift, bits)
                cases += 1
    print(f"Arm ASL matches nested fault precedence and first-table geometry. Verified {cases} legal index widths.")


def check_secure_walk():
    start = Bool("start_secure")
    nstable = [Bool(f"nstable_{level}") for level in range(3)]
    leaf_ns = Bool("leaf_ns")
    fetch = [start]
    for switch in nstable:
        fetch.append(And(fetch[-1], Not(switch)))
    output = And(fetch[-1], Not(leaf_ns))
    claims = [Implies(Not(before), Not(after)) for before, after in zip(fetch, fetch[1:])]
    claims.extend([
        Implies(Not(start), Not(output)),
        Implies(leaf_ns, Not(output)),
        output == And(start, *(Not(switch) for switch in nstable), Not(leaf_ns)),
    ])
    for claim in claims:
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim
    print(f"Verified {len(claims)} Secure and Non-secure descriptor and output properties.")


def check_stage1_geometry():
    va, base, descriptor = (BitVec(name, 64) for name in ("va", "table_base", "descriptor"))

    def prove(claim):
        solver = Solver()
        solver.add(Not(claim))
        assert solver.check() == unsat, claim

    cases = 0
    for page_shift, minimum, maximum in ((12, 16, 48), (14, 16, 48), (16, 17, 52)):
        stride = page_shift - 3
        for width in range(minimum, maximum + 1):
            levels = (width - 1 - page_shift) // stride
            offset_bits = page_shift + levels * stride
            index_mask = (1 << (width - offset_bits + 3)) - 1
            offset = (LShR(va, offset_bits) << 3) & index_mask
            direct_index = ZeroExt(64 - (width - offset_bits), Extract(width - 1, offset_bits, va)) << 3
            prove(Implies(base & index_mask == 0, (base | offset) == base + direct_index))
            top = 56
            range_mask = ((1 << top) - 1) ^ ((1 << width) - 1)
            prove((va & range_mask == range_mask) == (Extract(top - 1, width, va) == (1 << (top - width)) - 1))
            cases += 2
    high = (LShR(descriptor, 12) & 15) << 48
    for offset_bits in (16, 29, 42):
        offset_mask = (1 << offset_bits) - 1
        pa = high | (descriptor & 0x0000FFFFFFFFF000 & ~offset_mask) | (va & offset_mask)
        prove(Extract(51, 48, pa) == Extract(15, 12, descriptor))
        prove((pa & offset_mask) == va & offset_mask)
        cases += 2
    print(f"Verified {cases} stage-1 initial-table, tagged upper-address, and 64 KiB PA properties.")


def compare_qemu_geometry(reference_path, qemu_path):
    reference = Path(reference_path).read_text().split()
    qemu = Path(qemu_path).read_text().split()
    assert len(reference) == len(qemu) == 11
    for row, (expected, observed) in enumerate(zip(reference, qemu), 1):
        # QEMU only assembles OA[51:48] when the selected size exceeds 48.
        known_truncation = row == 11 and (expected, observed) == ("0000000000000803", "ff00000000234b80")
        assert expected == observed or known_truncation, (row, expected, observed)
    matches = sum(expected == observed for expected, observed in zip(reference, qemu))
    print(f"Stage-1 AT geometry: {matches}/11 exact QEMU matches, {11 - matches} known output-size difference(s).")


def compare_qemu_stage2_geometry(reference_path, qemu_path):
    reference = Path(reference_path).read_text().split()
    qemu = Path(qemu_path).read_text().split()
    assert len(reference) == len(qemu) == 10
    for row, (expected, observed) in enumerate(zip(reference, qemu), 1):
        known_truncation = row == 10 and (expected, observed) == ("0000000000000a07", "ff0000004180db80")
        assert expected == observed or known_truncation, (row, expected, observed)
    matches = sum(expected == observed for expected, observed in zip(reference, qemu))
    print(f"Stage-2 AT geometry: {matches}/10 exact QEMU matches, {10 - matches} known output-size difference(s).")


def compare_qemu_privileged(reference_path, qemu_path):
    reference = Path(reference_path).read_text().split()
    qemu = Path(qemu_path).read_text().split()
    assert len(reference) == len(qemu) == 13
    for row, (expected, observed) in enumerate(zip(reference, qemu), 1):
        assert expected == observed, (row, expected, observed)
    print("Non-secure EL2 and Secure EL3 AT: 13/13 exact QEMU matches.")


def compare_qemu_stage2(reference_path, qemu_path):
    reference = Path(reference_path).read_text().split()
    qemu = Path(qemu_path).read_text().split()
    assert len(reference) == len(qemu) == 18
    assert reference[0] == qemu[0] == "0000000000000001", "FEAT_XS enumeration"
    known_differences = {
        # QEMU strips XS from the reported Device and Normal NC attributes.
        5: ("0500000042000b00", "0400000042000b00"),
        # QEMU's HCR.PTW helper leaves the fault level at 0.
        12: ("0000000000000b1f", "0000000000000b19"),
        14: ("4000000043000b00", "4400000043000b00"),
    }
    for row, (expected, observed) in enumerate(zip(reference[1:], qemu[1:]), 1):
        assert expected == observed or (expected, observed) == known_differences.get(row), (
            row, expected, observed
        )
    matches = sum(expected == observed for expected, observed in zip(reference[1:], qemu[1:]))
    print(f"Stage-2 AT: {matches}/17 exact QEMU matches, {17 - matches} known reporting differences.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sysreg_archive", help="Arm A-profile September 2026 SysReg XML release")
    parser.add_argument("--isa-archive", help="check the shared stage-2 ASL and geometry")
    parser.add_argument("--qemu-stage2", nargs=2, metavar=("REFERENCE", "QEMU"),
                        help="compare output from the nested AT fixtures")
    parser.add_argument("--qemu-privileged", nargs=2, metavar=("REFERENCE", "QEMU"),
                        help="compare output from the EL2 and EL3 AT fixtures")
    parser.add_argument("--qemu-geometry", nargs=2, metavar=("REFERENCE", "QEMU"),
                        help="compare output for variable stage-1 table geometry")
    parser.add_argument("--qemu-stage2-geometry", nargs=2, metavar=("REFERENCE", "QEMU"),
                        help="compare 16 and 64 KiB stage-2 table geometry")
    args = parser.parse_args()
    check_xml(args.sysreg_archive)
    check_bitfields()
    print(f"Arm SysReg matches {len(AT)} AT selectors, PAR fields and NZCV. Verified 20 SMT properties.")
    if args.isa_archive:
        check_stage2(args.isa_archive)
        check_secure_walk()
        check_stage1_geometry()
    if args.qemu_stage2:
        compare_qemu_stage2(*args.qemu_stage2)
    if args.qemu_privileged:
        compare_qemu_privileged(*args.qemu_privileged)
    if args.qemu_geometry:
        compare_qemu_geometry(*args.qemu_geometry)
    if args.qemu_stage2_geometry:
        compare_qemu_stage2_geometry(*args.qemu_stage2_geometry)
