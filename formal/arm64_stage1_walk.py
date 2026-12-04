#!/usr/bin/env python3
"""Verify the cold 4 KiB stage-1 descriptor walk and concrete load outcomes."""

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
    descriptor_type = functions["AArch64_DecodeDescriptorType"]
    assert "if descriptor[0] == '0' then return DescriptorType_Invalid" in descriptor_type
    assert ("if descriptor[1] == '1' then if level == FINAL_LEVEL then "
            "return DescriptorType_Leaf; else return DescriptorType_Table;") in descriptor_type
    assert ("when TGx_4KB => return ((level == 0 && (ds == '1' || d128 == '1')) "
            "|| level == 1 || level == 2)") in functions["AArch64_BlockDescSupported"]
    bounds = functions["AArch64_TTEntryAddressBounds"]
    assert "let stride : integer{} = granulebits - descsizelog2;" in bounds
    assert "(levels * stride + granulebits)" in bounds
    for form in ("AArch64_S1SLTTEntryAddress", "AArch64_S1TTEntryAddress"):
        address = functions[form]
        assert "ia[msb:lsb]::Zeros{descsizelog2}" in address
        assert "descaddress.address = tablebase.address OR index;" in address
    assert "if va[55] == '0' then return VARange_LOWER" in functions["AArch64_GetVARange"]
    walk = functions["AArch64_S1Walk"]
    assert walk.index("FetchDescriptor") < walk.index("AArch64_DecodeDescriptorType")
    assert walk.index("AArch64_S1OAOutOfRange(oa.address") < walk.index("Fault_AccessFlag")
    assert "descriptor[10] == '0' && walkparams.ha == '0'" in walk
    assert "walkparams.ee, walkaddress, walkaccess, fault" in walk
    translate = functions["AArch64_S1Translate"]
    assert translate.index("AArch64_VAIsOutOfRange") < translate.index("AArch64_S1Walk")
    assert translate.index("AArch64_S1Walk") < translate.index("AArch64_S1CheckPermissions")
    assert "ia[ia_msb-1:0]" in functions["Stage1OA"]
    assert "permissions.ap[2:1] = descriptor[7:6]" in functions["AArch64_S1ApplyOutputPerms"]
    assert "ap_table = descriptor[62:61]" in functions["AArch64_S1ApplyTablePerms"]
    perms = functions["AArch64_S1DirectBasePermissions"]
    assert "let pan : bit = PSTATE.PAN AND (ur OR uw OR (walkparams.epan AND ux));" in perms


def prove_walk():
    va, second_va, table_base, descriptor = z3.BitVecs("va va2 table desc", 64)
    checks = []
    aligned = table_base & 0xfff == 0
    shifts = (39, 30, 21, 12)
    for shift in shifts:
        index_bits = z3.Extract(shift + 8, shift, va)
        index = z3.ZeroExt(55, index_bits) << 3
        address = table_base | index
        checks.append((aligned, address != table_base + index))
        checks.append((aligned, z3.Or(address & 7 != 0,
                                      address & ~0xfff != table_base & ~0xfff)))
        other_index = z3.ZeroExt(55, z3.Extract(shift + 8, shift, second_va)) << 3
        checks.append((aligned, index != other_index, address == (table_base | other_index)))

    block_or_page = shifts[1:]
    for shift in block_or_page:
        offset_mask = (1 << shift) - 1
        leaf_mask = 0x0000fffffffff000 & ~offset_mask
        physical_address = (descriptor & leaf_mask) | (va & offset_mask)
        checks.append((physical_address & offset_mask != va & offset_mask,))
        checks.append((physical_address & ~offset_mask != descriptor & leaf_mask,))

    levels = z3.BitVecs("d0 d1 d2 d3", 2)
    root_ok = z3.Bool("root_ok")
    reached = [root_ok]
    for kind in levels[:3]:
        reached.append(z3.And(reached[-1], kind == 3))
    for level in range(3):
        checks.append((reached[level + 1], z3.Or(z3.Not(reached[level]), levels[level] != 3)))
    leaf = [z3.And(reached[level], levels[level] == low_bits)
            for level, low_bits in ((1, 1), (2, 1), (3, 3))]
    checks.append((reached[0], levels[0] == 1, z3.Or(*leaf)))
    checks.append((reached[3], levels[3] == 1, z3.Or(*leaf)))
    checks.append((reached[1], levels[1] == 1, reached[2]))
    checks.append((reached[2], levels[2] == 1, reached[3]))
    checks.append((z3.Not(root_ok), z3.Or(*reached)))

    address_ok, af, permitted = z3.Bools("address_ok af permitted")
    # 1 is address-size fault, 2 access-flag fault, 3 permission fault.
    result = z3.If(z3.Not(address_ok), 1, z3.If(z3.Not(af), 2, z3.If(permitted, 0, 3)))
    checks.extend((
        (z3.Not(address_ok), result != 1),
        (address_ok, z3.Not(af), result != 2),
        (address_ok, af, z3.Not(permitted), result != 3),
    ))

    user_leaf, read_only_leaf, hpd, pan = z3.Bools("user_leaf read_only_leaf hpd pan")
    table_permissions = z3.BitVecs("ap0 ap1 ap2", 2)
    merged = z3.If(hpd, z3.BitVecVal(0, 2),
                   table_permissions[0] | table_permissions[1] | table_permissions[2])
    user_access = z3.And(user_leaf, merged & 1 == 0)
    data_writable = z3.And(z3.Not(read_only_leaf), merged & 2 == 0)
    el1_read = z3.Not(z3.And(pan, user_access))
    checks.extend((
        (hpd, user_access != user_leaf),
        (z3.Not(hpd), table_permissions[1] & 1 != 0, user_access),
        (z3.Not(hpd), table_permissions[0] & 2 != 0, data_writable),
        (pan, user_access, el1_read),
        (pan, z3.Not(hpd), table_permissions[1] & 1 != 0, z3.Not(el1_read)),
    ))

    ascending_bytes = [z3.Extract(i * 8 + 7, i * 8, descriptor) for i in range(8)]
    big_endian_value = z3.Concat(*ascending_bytes)
    checks.extend((
        (z3.Concat(*reversed(ascending_bytes)) != descriptor,),
        (z3.Extract(63, 56, big_endian_value) != ascending_bytes[0],),
        (z3.Extract(7, 0, big_endian_value) != ascending_bytes[7],),
    ))
    for violation in checks:
        solver = z3.Solver()
        solver.add(*violation)
        assert solver.check() == z3.unsat, violation
    return len(checks)


def words(text):
    return tuple(int(row, 16) for row in text.splitlines()
                 if re.fullmatch(r"[a-f0-9]{16}", row.strip()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("probe")
    parser.add_argument("--qemu", type=Path, action="append", default=[])
    parser.add_argument("--qemu-big", type=Path, action="append", default=[])
    parser.add_argument("--qemu-pan", type=Path)
    args = parser.parse_args()
    verify_arm(args.archive)
    obligations = prove_walk()
    compiled = words(subprocess.run([args.probe, "--pan"], capture_output=True,
                                    text=True, check=True).stdout)
    fault = 1 << 63
    expected = (0x101, 0x202, 0x303, fault | 0xb, fault | 7, fault | 7, fault | 6,
                fault | 5, fault | 4, fault | 4, fault | 3, fault | 2, 0x101)
    assert compiled == expected + (fault | 0xf, 0x101), compiled
    big_endian = words(subprocess.run([args.probe, "--big"], capture_output=True,
                                      text=True, check=True).stdout)
    assert big_endian == expected, big_endian
    for path in args.qemu:
        assert words(path.read_text()) == compiled[:-2], path
    for path in args.qemu_big:
        assert words(path.read_text()) == big_endian, path
    if args.qemu_pan:
        assert words(args.qemu_pan.read_text()) == compiled, args.qemu_pan
    comparisons = (len(args.qemu) + len(args.qemu_big)) * len(expected)
    comparisons += len(compiled) if args.qemu_pan else 0
    print(f"Arm ASL stage-1 contracts, {obligations} SMT obligations and {comparisons} QEMU comparisons")
