#!/usr/bin/env python3
"""Verify A64 ordered SIMD transfer footprints, fault gating, and ordering."""

import argparse
import csv
import pathlib
import re
import tarfile
import xml.etree.ElementTree as ET
from itertools import product

import z3

from arm64_tlbi_contracts import archive_member


WIDTHS = (8, 16, 32, 64, 128)
GRANULES = (0, 16, 32, 64, 128, -1)
SELECTOR = 0x50410004
REGISTER_SEED = 0x99999999999999999999999999999999
STORE_VALUE = 0x8f8e8d8c8b8a89888786858483828180


def read_arm(isa, registers):
    with tarfile.open(isa) as archive:
        for instr, memop in (("ldapur", "LOAD"), ("stlur", "STORE")):
            operation = ET.parse(archive_member(archive, f"/{instr}_fpsimd.xml"))
            code = " ".join("".join(node.itertext()) for node in operation.iter("pstext"))
            assert "FEAT_LRCPC3" in code and "FEAT_FP" in code
            assert f"CreateAccDescASIMDAcqRel(MemOp_{memop}, tagchecked)" in code
            assert "Mem{datasize}(address, accdesc)" in code
            assert code.index("AArch64_CheckFPAdvSIMDEnabled()") < code.index("CheckSPAlignment()")
            assert code.index("CheckSPAlignment()") < code.index("AddressAdd(address, offset, accdesc)")
            assert "SignExtend{}(imm9)" in code and "let tagchecked : boolean = n != 31" in code
        shared = ET.parse(archive_member(archive, "/shared_pseudocode.xml"))
    functions = {node.get("name", "").split("/")[-1]: "".join(node.itertext())
                 for node in shared.iter("ps") if node.get("name")}
    descriptor = functions["CreateAccDescASIMDAcqRel"]
    assert re.search(r"accdesc\.acqpc\s*= memop == MemOp_LOAD", descriptor)
    assert re.search(r"accdesc\.relsc\s*= memop == MemOp_STORE", descriptor)
    check_simd = functions["AArch64_CheckFPAdvSIMDEnabled"]
    assert check_simd.index("AArch64_CheckFPEnabled()") < check_simd.index("SMEAccessTrap(")
    assert "SCTLR_ELx().SA" in functions["CheckSPAlignment"]
    assert "AlignDownSize(sp, 16)" in functions["CheckSPAlignment"]
    assert "SCTLR_ELx().EE" in functions["BigEndian"] and "SCTLR_ELx().E0E" in functions["BigEndian"]
    mem = functions["Mem"]
    assert mem.count("accdesc.acctype == AccessType_ASIMD && bytes == 16 && IsAlignedSize(address, 8)") == 2
    assert "access can be observed in any order" in mem
    assert "AllInSCAGranule(address, bytes)" in mem
    assert "value = BigEndianReverse{size}(value)" in mem
    for fn in ("AArch64_MemSingleRead", "AArch64_MemSingleWrite"):
        code = functions[fn]
        assert "IsWBShareable(memaddrdesc.memattrs)" in code
        assert 'ImpDefBool("FEAT_LSE2: access is atomic")' in code
    with tarfile.open(registers) as archive:
        esr = ET.parse(archive_member(archive, "/AArch64-esr_el1.xml"))
        trap_iss = esr.find(".//fields[@id='fieldset_0-24_0_7']")
        cond = trap_iss.find("field[field_name='COND']")
        assert cond.findtext("field_lsb") == "20"
        assert "0b1110" in "".join(cond.itertext())
        assert any("CPACR_EL1" in "".join(node.itertext())
                   for node in esr.findall(".//field_value_instance[field_value='0b000111']"))
        for el in (1, 2, 3):
            sctlr = ET.parse(archive_member(archive, f"/AArch64-sctlr_el{el}.xml"))
            naa = sctlr.find(".//field[field_name='nAA']")
            report = " ".join(" ".join(naa.itertext()).split())
            assert naa.findtext("field_lsb") == "6"
            assert "single naturally aligned 16-byte quantity" in report
            assert all(f"{name} (SIMD&FP)" in report for name in ("LDAPUR", "STLUR", "LDAP1", "STL1"))
            assert "When FEAT_LSE2 is implemented" in report


def arm_units(bits, granule, flags, offset):
    size = bits // 8
    natural = offset % size == 0
    if not natural:
        spans_quantity = offset // 16 != (offset + size - 1) // 16
        if (granule == 0 or flags & 2 or (spans_quantity and not flags & 1)
                or (flags & 16 and not flags & 4)):
            return 0
    halves = size == 16 and offset % 8 == 0
    candidate = 8 if halves else size
    if natural:
        return candidate
    end = offset + size
    inside = granule == -1 or all(
        start // granule == (start + candidate - 1) // granule
        for start in range(offset, end, candidate))
    return candidate if inside and flags & (4 | 8) else 1


def load_value(offset, bits, endian="little"):
    return int.from_bytes(bytes(range(offset, offset + bits // 8)), endian)


def check_compiled(compiled):
    plans, lifts, guest = {}, {}, {}
    for tag, *row in csv.reader(compiled):
        if tag == "plan":
            bits, granule, flags, offset, units = map(int, row)
            key = bits, granule, flags, offset
            assert key not in plans
            plans[key] = units
            assert units == arm_units(*key), (key, units, arm_units(*key))
        elif tag == "lift":
            word, bits, granule, flags, offset, fault, low, high, order, width, writes, policy, mask = row
            word, bits, granule, flags, offset = int(word, 16), *map(int, (bits, granule, flags, offset))
            key = word, bits, granule, flags, offset
            assert key not in lifts
            result = bool(int(fault)), int(low, 16) | int(high, 16) << 64, order, int(width), int(writes), int(policy), int(mask, 16)
            lifts[key] = result
            load = bool(word & 1 << 22)
            unit = arm_units(bits, granule, flags, offset)
            if unit and load:
                expected = False, load_value(offset, bits), "AcquirePerLocation", bits, 0, SELECTOR, 0
            elif unit:
                touched = ((1 << (bits // 8)) - 1) << offset
                expected = False, STORE_VALUE, "Release", bits, bits // 8 // unit, SELECTOR, touched
            else:
                expected = True, REGISTER_SEED if load else STORE_VALUE, "-", 0, 0, 0, 0
            assert result == expected, (key, result, expected)
        elif tag == "guest":
            word, width, flags, base, fault, order, event_width, writes, address, low, high, memory, mask = row
            key = int(word, 16), int(width), int(flags), int(base, 16)
            observed = (fault, order, int(event_width), int(writes), int(address, 16),
                        int(low, 16) | int(high, 16) << 64, int(memory, 16), int(mask, 16))
            assert key not in guest
            guest[key] = observed
            expected = expected_guest(*key)
            assert observed == expected, (key, observed, expected)
        else:
            raise ValueError(f"unknown observation {tag}")
    assert set(plans) == {(b, g, f, o) for (b, g, f) in product(WIDTHS, GRANULES, range(32))
                         for o in range(max(g, 32))}
    forms = [(0x1d800820 if bits == 128 else 0x1d000820 | size << 30, bits)
             for size, bits in enumerate(WIDTHS)]
    assert set(lifts) == {(word | load << 22, b, g, f, o) for (word, b), load, g, f, o in
                          product(forms, range(2), (0, 16, 32), (4, 5, 6, 7), range(17))}
    keys = set()
    sample_offsets = (-256, -17, -16, -1, 0, 1, 7, 8, 15, 16, 255)
    profiles = (0x03, 0x41, 0x43, 0x4d, 0x4f, 0x5f, 0x63, 0x83, 0xc3, 0xe3)
    for (word, bits), load, rn, flags, base in product(forms, range(2), (1, 31), profiles, (0x4000, 0x4001)):
        offsets = range(-256, 256) if (bits, load, rn, flags, base) == (8, 1, 1, 0x43, 0x4000) else sample_offsets
        word = word & ~0x3e0 | load << 22 | rn << 5
        tagged_base = base | (0xcd << 56 if flags & 128 else 0)
        keys.update((word | (imm & 511) << 12, bits, flags, tagged_base) for imm in offsets)
    assert set(guest) == keys
    return plans, lifts, guest


def expected_guest(word, bits, flags, base):
    load = bool(word & 1 << 22)
    imm9 = word >> 12 & 511
    offset = imm9 - 512 if imm9 >= 256 else imm9
    effective = (base + offset) & ((1 << (56 if flags & 128 else 64)) - 1)
    is_sp = word >> 5 & 31 == 31
    normal = bool(flags & 64 and flags & 2 and (flags & 12 != 12 or flags & 16))
    vector = REGISTER_SEED if load else STORE_VALUE
    memory = bytes(range(16))
    fault, order, event_width, writes, address, mask = "-", "-", 0, 0, 0, 0
    if not flags & 64:
        fault = "aarch64.undefined_instruction"
    elif not normal:
        fault = "probe.simd.access"
    elif is_sp and flags & 1 and base % 16:
        fault = "aarch64.sp.alignment"
    else:
        address = effective
        order = "AcquirePerLocation" if load else "Release"
        event_width = bits
        unit = arm_units(bits, 32, 5, address)
        endian = "big" if flags & 32 else "little"
        size = bits // 8
        if not unit:
            fault = "aarch64.ordered_simd.alignment"
        elif load:
            vector = int.from_bytes(memory[:size], endian)
        else:
            data = STORE_VALUE & ((1 << bits) - 1)
            memory = data.to_bytes(size, endian) + memory[size:]
            writes = size // unit
            mask = (1 << size) - 1
    return fault, order, event_width, writes, address, vector, int.from_bytes(memory, "big"), mask


def check_guest_addressing(guest):
    field = z3.BitVec("ordered_simd_imm9", 9)
    base = z3.BitVecVal(0x4000, 64)
    addresses = [guest[0x1d400820 | immediate << 12, 8, 0x43, 0x4000][4]
                 for immediate in range(512)]

    def lookup(values, bit):
        if len(values) == 1:
            return z3.BitVecVal(values[0], 64)
        half = len(values) // 2
        return z3.If(z3.Extract(bit, bit, field) == 0,
                     lookup(values[:half], bit - 1), lookup(values[half:], bit - 1))

    solver = z3.Solver()
    assert solver.check(lookup(addresses, 8) != base + z3.SignExt(55, field)) == z3.unsat

    # Compare fault priority and memory gating with equal effective addresses.
    # The four bad cases have an unaligned base and a signed offset of -1.
    sp, fp, streaming = z3.Bools("ordered_simd_unaligned_sp fp_enabled streaming_enabled")
    samples = [(False, True, True, 0x1dc00be0, 0x43, 0x4000),
               (True, True, True, 0x1ddffbe0, 0x43, 0x4001),
               (True, False, True, 0x1ddffbe0, 0x41, 0x4001),
               (True, True, False, 0x1ddffbe0, 0x4f, 0x4001),
               (True, False, False, 0x1ddffbe0, 0x4d, 0x4001)]
    conditions = []
    kinds = {"-": 0, "probe.simd.access": 1, "aarch64.sp.alignment": 2}
    for unaligned, fp_ok, streaming_ok, word, flags, original in samples:
        cond = z3.And(sp == unaligned, fp == fp_ok, streaming == streaming_ok)
        fault, order, *_ = guest[word, 128, flags, original]
        solver.add(z3.Implies(cond, z3.And(
            z3.Int("simd_fault") == kinds[fault],
            z3.Bool("simd_memory") == (order != "-"))))
        conditions.append(cond)
    solver.add(z3.Or(conditions))
    expected = z3.If(z3.Not(z3.And(fp, streaming)), 1, z3.If(sp, 2, 0))
    assert solver.check(z3.Int("simd_fault") != expected) == z3.unsat
    assert solver.check(z3.Bool("simd_memory") != (expected == 0)) == z3.unsat
    return 3


def check_ordering(plans, lifts):
    count = 0
    for config in ((128, 16, 4, 0), (128, 16, 5, 8), (128, 16, 5, 1),
                   (128, 32, 5, 1), (64, 16, 5, 3)):
        bits, granule, flags, offset = config
        size = bits // 8
        unit = plans[config]
        assert unit > 0
        width_code = 0x1d800820 if bits == 128 else 0xdd000820
        store = lifts[width_code, bits, granule, flags, offset]
        load = lifts[width_code | 1 << 22, bits, granule, flags, offset]
        transactions = size // unit
        assert store[4] == transactions
        payload_write, payload_read = z3.Ints("payload_write payload_read")
        releases = [z3.Int(f"publish_{i}") for i in range(transactions)]
        acquires = [z3.Int(f"observe_{i}") for i in range(transactions)]
        ordered = z3.Solver()
        if store[2] == "Release":
            ordered.add(*(payload_write < w for w in releases))
        if load[2] == "AcquirePerLocation":
            ordered.add(*(r < payload_read for r in acquires))
        for publish, observe in zip(releases, acquires):
            assert ordered.check(publish < observe, payload_read < payload_write) == z3.unsat
            count += 1
        if transactions > 1:
            for immediate in (releases, acquires):
                assert ordered.check(immediate[0] < immediate[-1]) == z3.sat
                assert ordered.check(immediate[0] > immediate[-1]) == z3.sat
                count += 2

        # A concurrent snapshot can observe different units on different sides
        # of a publication. Every byte within an indivisible unit has one timestamp.
        snapshot, low, high = z3.Ints("snapshot first_byte last_byte")
        edges = [low == high] if transactions == 1 else []
        assert ordered.check(low < snapshot, snapshot < high, *edges) == (
            z3.unsat if transactions == 1 else z3.sat)
        count += 1
    return count


def check_emulator(path, positive):
    # Lines are framed by the simulator when using FVP inside the Linux VM.
    numbers = [int(line, 16) for line in path.read_text(errors="replace").splitlines()
               if re.fullmatch(r"[0-9a-f]{16}", line)]
    feature_rcpc, feature_lse2, *results = numbers
    assert (feature_rcpc >= 3) == positive, (path, feature_rcpc)
    assert len(results) == 7 * 8 * len(WIDTHS) * 17, (path, len(results))
    for (flags, bits, offset), start in zip(product(range(8), WIDTHS, range(17)), range(0, len(results), 7)):
        key, ld_fault, low, high, st_fault, first, last = results[start:start + 7]
        assert key == (flags << 16 | bits << 8 | offset), (path, key)
        size = bits // 8
        if not positive:
            lf = sf = 1 << 25  # EC=0, IL=1, undefined instruction
        else:
            granule = 16 if feature_lse2 else 0
            lf, sf = (0, 0) if arm_units(bits, granule, (flags & 3) | 4, offset) else (0x96000021, 0x96000061)
        expected = REGISTER_SEED if lf else load_value(offset, bits, "big" if flags & 4 else "little")
        assert (ld_fault, st_fault) == (lf, sf), (path, flags, bits, offset, ld_fault, st_fault, lf, sf)
        assert low | high << 64 == expected, (path, flags, bits, offset, hex(low | high << 64), hex(expected))
        endpoints = (0x80, 0x80 + size - 1)
        expected = (offset, offset + size - 1) if sf else endpoints[::-1] if flags & 4 else endpoints
        assert (first, last) == expected, (path, flags, bits, offset, first, last, expected)
    print(f"{path.name}: {'validated' if positive else 'rejected'} all {len(results) // 7} operand, control, and byte-order combinations")


def check_guest_emulator(path):
    numbers = [int(line, 16) for line in path.read_text(errors="replace").splitlines()
               if re.fullmatch(r"[0-9a-f]{16}", line)]
    rcpc, lse2, *results = numbers
    assert rcpc >= 3 and lse2, (path, rcpc, lse2)
    assert len(results) == 7 * 2 * len(WIDTHS) * 8, (path, len(results))
    for (flags, bits, mode), start in zip(product((1, 5), WIDTHS, range(8)), range(0, len(results), 7)):
        key, ld_fault, low, high, st_fault, first, last = results[start:start + 7]
        assert key == (flags << 16 | bits << 8 | mode), (path, key)
        expected = 0x1fe00000 if mode in (5, 6) else 0x9a000000 if mode == 3 else 0
        size = bits // 8
        value = REGISTER_SEED if expected else int.from_bytes(bytes(range(size)), "big" if flags & 4 else "little")
        endpoints = (0, size - 1) if expected else (0x80 + size - 1, 0x80) if flags & 4 else (0x80, 0x80 + size - 1)
        assert (ld_fault, st_fault) == (expected, expected), (path, key, ld_fault, st_fault, expected)
        assert low | high << 64 == value and (first, last) == endpoints, (path, key, low, high, first, last)
    print(f"{path.name}: matched all {len(results) // 7} guest controls and signed-offset cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_xml")
    parser.add_argument("sysreg_xml")
    parser.add_argument("compiled", type=argparse.FileType("r", encoding="utf-8-sig"))
    parser.add_argument("--qemu", type=pathlib.Path, action="append", default=[])
    parser.add_argument("--fvp", type=pathlib.Path)
    parser.add_argument("--fvp-guest", type=pathlib.Path)
    args = parser.parse_args()
    read_arm(args.isa_xml, args.sysreg_xml)
    plans, lifts, guest = check_compiled(args.compiled)
    print(f"Verified {len(plans)} SIMD transfer plans, {len(lifts)} data alignment cases, and {len(guest)} guest control executions")
    print(f"Z3 verified {check_ordering(plans, lifts) + check_guest_addressing(guest)} bounded SIMD obligations")
    for path in args.qemu:
        check_emulator(path, positive=False)
    if args.fvp:
        check_emulator(args.fvp, positive=True)
    if args.fvp_guest:
        check_guest_emulator(args.fvp_guest)


if __name__ == "__main__":
    main()
