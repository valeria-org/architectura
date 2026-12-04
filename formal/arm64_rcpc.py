#!/usr/bin/env python3
"""Check A64 RCpc profile admission and ordered SIMD lane execution."""

import argparse
import csv
import pathlib
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from itertools import product

import z3

from arm64_encoding_audit import diagram_selectors, read_index
from arm64_tlbi_contracts import archive_member
from arm64_ordered_simd import arm_units, load_value


def read_arm(isa, registers):
    with tarfile.open(registers) as archive:
        reg = ET.parse(archive_member(archive, "/AArch64-id_aa64isar1_el1.xml"))
        field = reg.find(".//field[field_name='LRCPC']")
        assert (field.findtext("field_msb"), field.findtext("field_lsb")) == ("23", "20")
        values = {int(value.findtext("field_value"), 2): " ".join("".join(value.itertext()).split())
                  for value in field.iter("field_value_instance")}
        assert set(values) == set(range(5))
        assert "FEAT_SVE2p3" in values[4]
        assert "LDAP1" in values[3] and "STL1" in values[3] and "LDIAPP" in values[3]
        isar3 = ET.parse(archive_member(archive, "/AArch64-id_aa64isar3_el1.xml"))
        lscp = isar3.find(".//field[field_name='LSCP']")
        assert (lscp.findtext("field_msb"), lscp.findtext("field_lsb")) == ("47", "44")
        separate = "".join(lscp.itertext())
        assert all(mnemonic in separate for mnemonic in ("LDAP", "LDAPP", "STLP"))
        assert "FEAT_LSC64B" in separate and "As 0b0001" in " ".join(separate.split())
    with tarfile.open(isa) as archive:
        for operation, name in (("ldap1", "LOAD"), ("stl1", "STORE")):
            reg = ET.parse(archive_member(archive, f"/{operation}_advsimd_sngl.xml"))
            code = " ".join("".join(node.itertext()) for node in reg.iter("pstext"))
            assert "FEAT_AdvSIMD" in code and "FEAT_LRCPC3" in code
            assert f"CreateAccDescASIMDAcqRel(MemOp_{name}, tagchecked)" in code
            assert code.index("AArch64_CheckFPAdvSIMDEnabled()") < code.index("CheckSPAlignment()")


def encoding_requirements(isa):
    words = {}
    rows = 0
    arms = ("FEAT_LRCPC", "FEAT_LRCPC2", "FEAT_LRCPC3", "FEAT_SVE_LRCPC")
    index = list(read_index(isa, "2026-09"))
    selected = []
    for row in index:
        dependencies = set(re.findall(r"FEAT_[A-Za-z0-9_]+", row.features))
        level = max((index + 1 for index, tag in enumerate(arms) if tag in dependencies), default=0)
        pair = "FEAT_LSCP" in dependencies
        file = row.key.split(":", 1)[0]
        if not (level or pair or file in ("stlr.xml", "ldar.xml")):
            continue
        fixed_fp = file in ("ldapur_fpsimd.xml", "stlur_fpsimd.xml")
        lane = file in ("ldap1_advsimd_sngl.xml", "stl1_advsimd_sngl.xml")
        assert not fixed_fp or "FEAT_FP" in dependencies
        assert not lane or "FEAT_AdvSIMD" in dependencies
        selected.append((row, (level, fixed_fp, lane, pair)))
    with tarfile.open(isa) as archive:
        forms = {}
        for file in sorted({row.key.split(":")[0] for row, _ in selected}):
            page = ET.parse(archive_member(archive, f"/{file}"))
            for group in page.findall(".//iclass"):
                diagram = diagram_selectors(group.find("regdiagram"))
                for encoding in group.findall("encoding"):
                    forms[file, encoding.get("name")] = diagram + diagram_selectors(encoding)
    for row, requirements in selected:
        file, encoding, _ = row.key.split(":")
        # The index groups decoder classes. The instruction page also fixes
        # fields such as the unused Rs in the no-offset encodings.
        row.selectors.extend(forms[file, encoding])
        candidates = row.candidates(3)
        assert candidates, row.key
        for word in candidates:
            assert words.setdefault(word, requirements) == requirements, (row.key, hex(word))
        rows += 1
    assert {v[0] for v in words.values()} == set(range(5))
    assert any(v[1] for v in words.values()) and any(v[2] for v in words.values())
    assert any(v[3] and v[0] == 0 for v in words.values())
    return words, rows


def admits(profile, level, fp, neon, lscp):
    max_level = (profile & 15).bit_length()
    return (max_level >= level and (not fp or profile & 16 != 0)
            and (not neon or profile & 32 != 0) and (not lscp or profile & (64 | 128) != 0))


def check_profile_proofs(masks):
    flags = z3.BitVec("a64_decoder_features", 8)
    def enabled(n): return z3.Extract(n, n, flags) == 1
    solver = z3.Solver()
    for (level, fp, neon, lscp), mask in masks.items():
        member = z3.Or(*(flags == bit for bit in range(256) if mask >> bit & 1))
        rank = z3.Or(*(enabled(bit) for bit in range(level - 1, 4))) if level else True
        requirements = z3.And(rank, enabled(4) if fp else True, enabled(5) if neon else True,
                              z3.Or(enabled(6), enabled(7)) if lscp else True)
        assert solver.check(member != requirements) == z3.unsat
        if lscp:
            assert solver.check(member, flags == 64) == z3.sat
            assert solver.check(member, flags == 128) == z3.sat
            assert solver.check(member, flags == 15) == z3.unsat
    return len(masks) + 3


SEED = (0x8786858483828180, 0x8f8e8d8c8b8a8988)


def expected_lane(load, lane, flags, stage, offset):
    endian = "big" if flags & 4 else "little"
    granule = 16 if flags & 8 else 0
    unit = arm_units(64, granule, (flags & 3) | 4, offset)
    order = "-"
    register = list(SEED)
    memory = load_value(offset, 64, "big")
    stores = 0
    if stage in (5, 7):
        fault = "aarch64.undefined_instruction"
    elif stage in (1, 3):
        fault = "probe.simd.access"
    elif stage == 2 and offset % 16:
        fault = "aarch64.sp.alignment"
    else:
        order = "AcquirePerLocation" if load else "Release"
        fault = "-" if unit else "aarch64.ordered_simd.alignment"
        if unit and load:
            register[lane] = load_value(offset, 64, endian)
        elif unit:
            memory = int.from_bytes(SEED[lane].to_bytes(8, endian), "big")
            stores = 8 // unit
    return (fault, order, *register, memory, stores)


def check_lane_order(rows):
    count = 0
    for flags, offset, fragments in ((8, 0, 1), (9, 12, 8)):
        ld = rows[1, 0, flags, 0, offset]
        st = rows[0, 1, flags, 0, offset]
        assert ld[1] == "AcquirePerLocation" and st[1] == "Release" and st[-1] == fragments
        init, prior_write, later_read = z3.Ints("lane_init lane_prior lane_later")
        loads = [z3.Int(f"lane_load_{i}") for i in range(fragments)]
        stores = [z3.Int(f"lane_store_{i}") for i in range(fragments)]
        solver = z3.Solver()
        solver.add(init < prior_write, init < later_read,
                   *(prior_write < st for st in stores), *(ld < later_read for ld in loads))
        for slot in range(fragments):
            assert solver.check(stores[slot] < loads[slot], later_read < prior_write) == z3.unsat
            count += 1
        if fragments > 1:
            for times in (loads, stores):
                assert solver.check(times[0] < times[-1]) == z3.sat
                assert solver.check(times[-1] < times[0]) == z3.sat
                count += 2
    return count


def check_emulator(path, expected_level):
    numbers = [int(line, 16) for line in path.read_text(errors="replace").splitlines()
               if re.fullmatch(r"[0-9a-f]{16}", line)]
    level, lse2, lscp, *results = numbers
    assert level == expected_level, (path, level)
    assert lscp in (0, 1, 2), (path, lscp)
    fault_ud = 1 << 25
    for observed, required in zip(results[:8], (0, 1, 2, 2, 3, 3, 3, 3), strict=True):
        assert observed == (0 if required <= level else fault_ud), (path, required, hex(observed))
    assert results[8:11] == ([0] * 3 if lscp else [fault_ud] * 3), (path, lscp, results[8:11])
    results = results[11:]
    assert len(results) == 7 * 8 * 2 * 17, (path, len(results))
    for (flags, lane, offset), start in zip(product(range(8), range(2), range(17)), range(0, len(results), 7)):
        key, ld_fault, low, high, st_fault, first, last = results[start:start + 7]
        assert key == (flags << 16 | lane << 8 | offset), (path, key)
        endian = "big" if flags & 4 else "little"
        vector = [0x9999999999999999] * 2
        endpoints = (offset, offset + 7)
        if level < 3:
            expected_faults = (fault_ud, fault_ud)
        elif arm_units(64, 16 if lse2 else 0, (flags & 3) | 4, offset) == 0:
            expected_faults = (0x96000021, 0x96000061)
        else:
            expected_faults = (0, 0)
            vector[lane] = load_value(offset, 64, endian)
            stored = SEED[lane].to_bytes(8, endian)
            endpoints = (stored[0], stored[-1])
        assert (ld_fault, st_fault) == expected_faults, (path, key, ld_fault, st_fault)
        assert [low, high] == vector and (first, last) == endpoints, (path, key, low, high, first, last)
    print(f"{path.name}: RCpc {level} and LSCP {lscp} matched 11 instruction checks and {len(results) // 7} lane cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_xml")
    parser.add_argument("sysreg_xml")
    parser.add_argument("probe")
    parser.add_argument("--emulator", nargs=2, metavar=("LEVEL", "LOG"), action="append", default=[])
    args = parser.parse_args()
    read_arm(args.isa_xml, args.sysreg_xml)
    words, encoding_rows = encoding_requirements(args.isa_xml)
    result = subprocess.run([args.probe], input="".join(f"{word:08x}\n" for word in words),
                            stdout=subprocess.PIPE, text=True, check=True)
    observed, ids, lanes, masks = set(), set(), {}, {}
    capabilities = ("-", "lrcpc", "lrcpc2", "lrcpc3", "sve_lrcpc")
    for kind, *row in csv.reader(result.stdout.splitlines()):
        if kind == "id":
            field, sve, level = map(int, row[:3])
            available = field < 4 or (field == 4 and sve)
            key = field, sve
            assert key not in ids
            ids.add(key)
            assert (level, row[3]) == ((field, capabilities[field]) if available else (255, "-")), row
        elif kind == "decode":
            word, mask = map(lambda value: int(value, 16), row)
            assert word not in observed
            observed.add(word)
            requirements = words[word]
            expected = sum(int(admits(flag, *requirements)) << flag for flag in range(256))
            assert mask == expected, (hex(word), requirements, hex(mask), hex(expected))
            assert masks.setdefault(requirements, mask) == mask
        elif kind == "lane":
            key = tuple(map(int, row[:5]))
            observation = (*row[5:7], *(int(value, 16) for value in row[7:10]), int(row[10]))
            assert key not in lanes and observation == expected_lane(*key), (key, observation, expected_lane(*key))
            lanes[key] = observation
        else:
            raise ValueError(f"unknown observation {kind}")
    assert set(words) == observed and ids == set(product(range(16), range(2)))
    assert set(lanes) == {(*case, offset) for case in product(range(2), range(2), range(16), range(8))
                          for offset in range(17 if case[3] == 0 else 2)}
    print(f"Verified {encoding_rows} Arm encoding rows over {len(words) * 256} decoder/profile combinations and all {len(ids)} ID cases")
    print(f"Verified {len(lanes)} executed lane instances and {check_profile_proofs(masks) + check_lane_order(lanes)} bounded Z3 obligations")
    for level, path in args.emulator:
        check_emulator(pathlib.Path(path), int(level))


if __name__ == "__main__":
    main()
