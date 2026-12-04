#!/usr/bin/env python3
"""Verify A64 FEAT_LSUI register pairs against Arm XML and emulator logs."""
import argparse
import csv
import pathlib
import tarfile
import xml.etree.ElementTree as ET
from itertools import product

import z3

from arm64_ordinary_address import numbers
from arm64_tlbi_contracts import archive_member


BOUNDARY = 0x12000
FIRST = 0x11121314151617180102030405060708
SECOND = 0x31323334353637382122232425262728
PATTERN = (0x1122334455667788, 0x99AABBCCDDEEFF00, 0x1234567887654321, 0xFEDCBA9876543210)
UNKNOWN = 0x7788
UNDEF = "aarch64.undefined_instruction"


def verify_arm(archive):
    with tarfile.open(archive) as files:
        for operation, bank in product(("ldtp", "ldtnp", "sttp", "sttnp"), ("gen", "fpsimd")):
            page = ET.parse(archive_member(files, f"/{operation}_{bank}.xml"))
            all_code = "\n".join("".join(node.itertext()) for node in page.iter("pstext"))
            code = next("".join(node.itertext()) for node in page.iter("ps")
                        if node.get("secttype") == "Operation")
            assert "FEAT_LSUI" in all_code
            assert ("FEAT_FP" in all_code) == (bank == "fpsimd")
            assert "FEAT_THE" not in all_code
            assert "SignExtend{64}(imm7)" in all_code
            assert f"nontemporal : boolean = {'TRUE' if 'n' in operation else 'FALSE'}" in all_code
            assert ("wback || " if 'n' not in operation else "= ") + "n != 31" in all_code
            assert "Constraint_WBSUPPRESS" in all_code if operation == "ldtp" and bank == "gen" else "Constraint_WBSUPPRESS" not in all_code
            assert "Unpredictable_WBOVERLAPST" in all_code if operation == "sttp" and bank == "gen" else "Unpredictable_WBOVERLAPST" not in all_code
            assert ("AArch64_CheckFPEnabled()" in code) == (bank == "fpsimd")
            assert "acquire" not in code.lower() and "release" not in code.lower()
            assert "ispair : boolean = TRUE" in code
            assert code.index("AArch64_IsUnprivAccessPriv()") < code.index("CheckSPAlignment()") < code.index("AddressAdd(") < code.index("Mem{")
            assert ("if postindex then" in code) == ('n' not in operation)
            if operation == "ldtp" and bank == "gen":
                assert "data1 = ARBITRARY" in code and "data2 = ARBITRARY" in code
            elif operation.startswith("ld"):
                assert "if rt_unknown then" in code
                assert f"{'V' if bank == 'fpsimd' else 'X'}{{datasize}}(t) = ARBITRARY" in code
        shared = ET.parse(archive_member(files, "/shared_pseudocode.xml"))
    functions = {ps.get("name", "").split("/")[-1]: "".join(ps.itertext()) for ps in shared.iter("ps")}
    memory = functions["Mem"]
    assert "bytes == 32 && accdesc.ispair && IsAlignedSize(address, 32)" in memory
    assert "bytes == 32 && IsAlignedSize(address, 8)" in memory and "for i = 0 to 3" in memory
    assert "AllInSCAGranule(address, bytes)" in memory
    assert "NUM_SCA_GRANULE_BYTES" in functions["AllInSCAGranule"]
    assert "Unpredictable_CPACHECK" in functions["AddressIncrement"]
    assert "PointerAddCheckAtEL(accdesc.el" in functions["AddressAdd"]


def expected(word, base, mode, big, wb_choice, rt_choice):
    width = 16 if word & (1 << 26) else 8
    mask = (1 << (width * 8)) - 1
    addressing = (word >> 23) & 3
    imm7 = (word >> 15) & 127
    update = base + (imm7 - 128 * (imm7 >= 64)) * width
    address = base if addressing == 1 else update
    tagchecked = addressing in (1, 3) or ((word >> 5) & 31) != 31
    load = bool(word & (1 << 22))
    rn, first, second = (word >> 5) & 31, word & 31, (word >> 10) & 31
    source = ({first: FIRST & mask, second: SECOND & mask} | ({rn: base, 31: 0} if width == 8 else {}))
    space = bytearray((i * 7 + 3) & 255 for i in range(width * 2))
    endian = "big" if big else "little"
    fault, descriptor, units, reads = "-", 0, [], 0
    writeback = addressing in (1, 3)
    active, unknown_wb, unknown_first, unknown_second = True, False, False, False
    use_second = load
    if mode == 4 or mode == 8 and width == 16:
        fault, active = UNDEF, False
    if active and width == 8 and writeback and rn != 31 and rn in (first, second):
        if wb_choice == 0 and load:
            writeback = False
        elif wb_choice == 1 and load:
            unknown_wb = True
        elif wb_choice == 1:
            unknown_first, unknown_second = first == rn, second == rn
        elif wb_choice >= 2:
            fault, active = (UNDEF if wb_choice == 2 else "-"), False
    if active and load and first == second:
        if rt_choice:
            fault, active = (UNDEF if rt_choice == 1 else "-"), False
        else:
            unknown_first = True
            use_second = unknown_second = width == 8 and addressing != 0
    if active and mode == 5 and width == 16:
        fault, active = "probe.fp", False
    if active and rn == 31 and base % 16:
        fault, active = "aarch64.sp.alignment", False
    if active:
        descriptor = sum(int(flag) << i for i, flag in enumerate(
            (big, True, unknown_first, unknown_second, writeback, unknown_wb,
             use_second, tagchecked, addressing == 0)))
        unit = 16 if mode == 1 and width == 8 else 8
        fault_name = "probe.translation" if mode == 7 else "aarch64.unprivileged.permission"
        if mode == 6 and address % width:
            fault = "aarch64.pair.alignment"
        elif load:
            if mode in (2, 7) and address + width * 2 > BOUNDARY:
                fault = fault_name
            else:
                reads = 1
                if width != 8 or first != 31:
                    source[first] = UNKNOWN if unknown_first else int.from_bytes(space[:width], endian)
                if use_second and (width != 8 or second != 31):
                    source[second] = UNKNOWN if unknown_second else int.from_bytes(space[width:], endian)
        else:
            packed = (UNKNOWN if unknown_first else source[first]).to_bytes(width, endian)
            packed += (UNKNOWN if unknown_second else source[second]).to_bytes(width, endian)
            for offset in range(0, width * 2, unit):
                if mode in (2, 7) and address + offset >= BOUNDARY:
                    fault = fault_name
                    break
                space[offset:offset + unit] = packed[offset:offset + unit]
                units.append(unit)
        if fault == "-" and writeback:
            base = UNKNOWN if unknown_wb else update
            if width == 8 and rn != 31:
                source[rn] = base
        elif width == 8 and rn != 31 and load:
            base = source[rn]
    regs = tuple(source[r] >> shift & ((1 << 64) - 1)
                 for r in (first, second) for shift in range(0, width * 8, 64))
    return fault, descriptor, base, reads, tuple(units), regs, space.hex()


def verify_lifts(path):
    count = 0
    coverage = set()
    with open(path, newline="") as source:
        for word, base, mode, big, wb, rt, fault, flags, updated, reads, units, regs, mem in csv.reader(source):
            case = (int(word, 16), int(base, 16), int(mode), int(big), int(wb), int(rt))
            found = (fault, int(flags, 16), int(updated, 16), int(reads),
                     tuple(map(int, filter(None, units.split("+")))),
                     tuple(int(value, 16) for value in regs.split("+")), mem)
            wanted = expected(*case)
            assert found == wanted, (word, base, mode, big, wb, rt, found, wanted)
            coverage.add(case)
            count += 1
    assert count == len(coverage) == 8224
    return count


def verify_native(path, big, available, partial=False):
    records = numbers(path.read_text(errors="replace").split("FVP_BEGIN")[-1])
    assert records and records[0] == available, path
    cursor = 1
    endian = "big" if big else "little"
    pattern = b"".join(v.to_bytes(8, "little") for v in PATTERN) + bytes(16)
    seed = FIRST.to_bytes(16, "little") + SECOND.to_bytes(16, "little")
    for index in range(16):
        wide = index >= 8
        width = 16 if wide else 8
        load, mode = index % 8 < 4, index % 4
        count = width // 4
        actual = records[cursor:cursor + 3 + count]
        cursor += len(actual)
        data = bytearray(pattern)
        offset = width if mode == 1 else 0
        initial = seed if wide else seed[:16]
        if available and load:
            initial = data[offset:offset + 2 * width]
        elif available:
            data[offset:offset + 2 * width] = initial
        if not load:
            initial = data[:2 * width]
        members = [int.from_bytes(initial[i:i + width], endian) for i in (0, width)]
        result = [limb >> shift & ((1 << 64) - 1) for limb in members for shift in range(0, width * 8, 64)]
        assert actual == [index, 0 if available else 0x02000000,
                          0 if available and mode in (1, 3) else width, *result], (path, actual, result)
    assert records[cursor:cursor + 3] == [0x9A000000 if available else 0x02000000, 0x789, 0], path
    cursor += 3
    if not partial:
        assert records[cursor:] == [], path
        return 17
    for width in (8, 16):
        offset = 16 - width
        data = bytes(offset) + seed[:width] + bytes(16)
        expected = [0x96000047, 16, offset]
        expected += [int.from_bytes(data[i:i + 8], "little") for i in range(0, 32, 8)]
        assert records[cursor:cursor + 7] == expected, path
        cursor += 7
    assert records[cursor:] == [], path
    return 2


def prove():
    checks = 0
    def obligation(claim):
        nonlocal checks
        solver = z3.Solver()
        solver.add(z3.Not(claim))
        assert solver.check() == z3.unsat, solver.model()
        checks += 1

    base = z3.BitVec("base", 64)
    imm = z3.BitVec("imm7", 7)
    post, abort, execute, writeback = z3.Bools("post abort execute writeback")
    for width in (8, 16):
        arithmetic = z3.SignExt(57, imm) * width
        negative = z3.If(z3.ULT(imm, 64), z3.BitVecVal(0, 64), z3.BitVecVal(128, 64))
        derived = (z3.ZeroExt(57, imm) - negative) * width
        obligation(arithmetic == derived)
        target = z3.If(post, base, base + arithmetic)
        obligation(z3.Implies(post, target == base))
        commit = z3.And(execute, writeback, z3.Not(abort))
        obligation(z3.Implies(z3.Or(abort, z3.Not(execute)), z3.Not(commit)))
        a, b = z3.BitVecs("a b", width * 8)
        for big in (False, True):
            value = z3.Concat(a, b) if big else z3.Concat(b, a)
            low = z3.Extract(width * 8 - 1, 0, value)
            high = z3.Extract(width * 16 - 1, width * 8, value)
            obligation(z3.And((high if big else low) == a, (low if big else high) == b))
            for unit in (1, 8, width * 2):
                fragments = [z3.Extract((offset + unit) * 8 - 1, offset * 8, value)
                             for offset in range(0, width * 2, unit)]
                if not big:
                    fragments.reverse()
                visible = z3.Int("completed_units")
                for i, fragment in enumerate(fragments):
                    saved = z3.BitVec(f"old{i}", unit * 8)
                    result = z3.If(z3.And(execute, i < visible), fragment, saved)
                    obligation(z3.Implies(z3.Or(z3.Not(execute), visible <= i), result == saved))
                observer, written, next_written = z3.Ints("observer first_write second_write")
                first_visible = written < observer
                # All bytes of one physical unit share its visibility point.
                for byte in range(unit):
                    shift = byte * 8
                    new_byte = z3.Extract(shift + 7, shift, fragments[0])
                    old_byte = z3.BitVec(f"old_byte_{byte}", 8)
                    observed = z3.If(first_visible, new_byte, old_byte)
                    obligation(z3.Implies(z3.Not(first_visible), observed == old_byte))
                    obligation(z3.Implies(first_visible, observed == new_byte))
                if len(fragments) > 1:
                    solver = z3.Solver()
                    solver.add(written < observer, observer < next_written)
                    assert solver.check() == z3.sat
                    checks += 1
                # Unordered pairs have indivisible units without an acquire
                # or release edge. Both orderings relative to a different
                # location must remain possible in the absence of other edges.
                a_time, b_time = z3.Ints("pair_unit other_location")
                for before in (a_time < b_time, b_time < a_time):
                    solver = z3.Solver()
                    solver.add(written == a_time, before)
                    assert solver.check() == z3.sat
                    checks += 1
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-archive", required=True, type=pathlib.Path)
    parser.add_argument("--lifts", required=True, type=pathlib.Path)
    parser.add_argument("--fvp-little", required=True, type=pathlib.Path)
    parser.add_argument("--fvp-big", required=True, type=pathlib.Path)
    parser.add_argument("--fvp-partial", required=True, type=pathlib.Path)
    parser.add_argument("--qemu", required=True, nargs="+", type=pathlib.Path)
    args = parser.parse_args()
    verify_arm(args.arm_archive)
    lifts = verify_lifts(args.lifts)
    native = verify_native(args.fvp_little, False, 1) + verify_native(args.fvp_big, True, 1)
    native += verify_native(args.fvp_partial, False, 1, partial=True)
    disabled = sum(verify_native(path, False, 0) for path in args.qemu)
    print(f"8 Arm pages, {lifts} checked executions, {prove()} SMT obligations, "
          f"{native} FVP observations and {disabled} QEMU feature-disabled observations")


if __name__ == "__main__":
    main()
