#!/usr/bin/env python3
"""Verify executable A64 LSUI atomics and native LSUI observations."""
import argparse
import csv
import pathlib
import tarfile
import xml.etree.ElementTree as ET
from itertools import product

import z3

from arm64_ordinary_address import numbers
from arm64_tlbi_contracts import archive_member


INITIAL = bytes.fromhex("f500edfe0000808067abff517fc01191")
SOURCE, HIGH = 0xFEDCBA9876543210, 0x12345678AABBCCDD
INITIAL_RESULT = 0xBDEC037C40000004
ORDER = ("Relaxed", "Release", "Acquire", "AcquireRelease")
UNDEF = "aarch64.undefined_instruction"


def verify_arm(archive):
    with tarfile.open(archive) as files:
        for operation in ("ldtadd", "ldtclr", "ldtset", "swpt", "cast", "caspt",
                          "ldtxr", "ldatxr", "sttxr", "stltxr"):
            page = ET.parse(archive_member(files, f"/{operation}.xml"))
            sections = {node.get("secttype"): "".join(node.find("pstext").itertext())
                        for node in page.iter("ps") if node.find("pstext") is not None}
            code = "\n".join(sections.values())
            assert "FEAT_LSUI" in code and "FEAT_THE" not in code
            assert "AArch64_IsUnprivAccessPriv()" in code
            assert "tagchecked : boolean = n != 31" in code and "CheckSPAlignment()" in code
            if operation in ("ldtadd", "ldtclr", "ldtset", "swpt"):
                assert "A == '1' && Rt != '11111'" in code
                op = {"ldtadd": "ADD", "ldtclr": "BIC", "ldtset": "ORR", "swpt": "SWP"}[operation]
                assert "CreateAccDescAtomicOp(MemAtomicOp_" + op in code
            elif operation == "cast":
                assert "A == '1' && s != 31" in code
                assert "X{64}(s) = MemAtomic{64}" in code
            elif operation == "caspt":
                assert "Rs[0] == '1' || Rt[0] == '1'" in code
                assert "A == '1'" in code and "&& s != 31" not in code
                assert "then s1::s2 else s2::s1" in code
            elif operation.startswith("ld"):
                assert "AArch64_SetExclusiveMonitors" in code
            else:
                assert code.index("Unpredictable_DATAOVERLAP") < code.index("Unpredictable_BASEOVERLAP")
                assert "if AArch64_ExclusiveMonitorsPass" in code
        shared = ET.parse(archive_member(files, "/shared_pseudocode.xml"))
    functions = {ps.get("name", "").split("/")[-1]: "".join(ps.itertext()) for ps in shared.iter("ps")}
    code = functions["MemAtomic"]
    assert code.index("AArch64_UnalignedAccessFaults") < code.index("AArch64_TranslateAddress") < code.index("PhysMemRead")
    assert "PhysMemWrite" in code and "Unpredictable_WRITEFAILEDCAS" in code
    assert "accdesc.exclusive || accdesc.atomicop" in functions["AArch64_UnalignedAccessFaults"]
    assert "!AllInSCAGranule(address, size)" in functions["AArch64_UnalignedAccessFaults"]


def reference(word, offset, granule, flags, permissions):
    comparison = (word >> 24) in (0x49, 0xC9)
    pair = word >> 24 == 0x49
    width = 16 if pair else 8 if comparison or word & (1 << 30) else 4
    rn, rs, rt = (word >> 5) & 31, (word >> 16) & 31, word & 31
    endian = "big" if flags & 1 else "little"
    seed = INITIAL[:width]
    writes, access_el = 0, -1
    fault, order, fail_order = "-", "-", "-"
    result = int.from_bytes(seed[:8], endian) if comparison and flags & 2 else INITIAL_RESULT
    result_high = int.from_bytes(seed[8:], endian) if pair and rs != 30 else 0
    if flags & 8:
        fault = UNDEF
    elif rn == 31 and offset % 16:
        fault = "aarch64.sp.alignment"
    elif offset % width and (flags & 32 or not granule or granule > 1 and offset % granule + width > granule):
        fault = "aarch64.unprivileged.atomic.alignment"
    else:
        access_el = int(bool(flags & 16))
        if permissions and access_el == 0:
            fault = "aarch64.unprivileged.permission"
    if fault == "-":
        if comparison:
            acquire = bool(word & (1 << 22)) and rs != 31
            release = bool(word & (1 << 15))
            expected = (0 if rs == 31 else result).to_bytes(8, endian)
            desired = SOURCE.to_bytes(8, endian)
            if pair:
                expected += result_high.to_bytes(8, endian)
                desired += HIGH.to_bytes(8, endian)
            if expected == seed:
                seed, writes = desired, 1
            else:
                writes = int(bool(flags & 4))
            result = int.from_bytes(INITIAL[:8], endian)
            if pair and rs != 30:
                result_high = int.from_bytes(INITIAL[8:], endian)
            fail_order = f"Explicit({'Acquire' if acquire else 'Relaxed'})"
        else:
            acquire = bool(word & (1 << 23)) and rt != 31
            release = bool(word & (1 << 22))
            result = int.from_bytes(seed, endian)
            updated = {0: result + SOURCE, 1: result & ~SOURCE, 3: result | SOURCE, 8: SOURCE}
            seed = (updated[(word >> 12) & 15] % (1 << (width * 8))).to_bytes(width, endian)
            writes, fail_order = 1, "NotApplicable"
        order = ORDER[2 * acquire + release]
    if (rs if comparison else rt) == 31:
        result = 0
    return access_el, fault, order, fail_order, writes, result, result_high, seed.hex()


def verify_lifts(path):
    cases = set()
    with path.open(newline="") as source:
        for word, offset, granule, flags, permissions, el, fault, order, fail, writes, result, high, mem in csv.reader(source):
            case = (int(word, 16), int(offset), int(granule), int(flags), int(permissions))
            expected = reference(*case)
            actual = (int(el), fault, order, fail, int(writes), int(result, 16), int(high, 16), mem)
            assert actual == expected, (word, case[1:], actual, expected)
            assert case not in cases, case
            cases.add(case)
    assert len(cases) == 28480
    return len(cases)


def verify_native(path, available, big):
    actual = numbers(path.read_text(errors="replace").split("FVP_BEGIN")[-1])
    assert actual and actual[0] == available, path
    expected = [available]
    fault = 0 if available else 0x02000000
    for op, _, width in product(range(4), range(4), (32, 64)):
        old = 0 if width == 32 and big else 0x35
        new = (old + 0x16, old & ~0x16, old | 0x16, 0x16)[op]
        if width == 32 and big:
            new = new << 32 | 0x35
        expected += [fault, new if available else 0x35, old if available else 0x99]
    for pair, _, match in product((False, True), range(4), (False, True)):
        expected += [fault, 0x35 if available or match else 0x60, 0x79,
                     0x16 if available and match else 0x35,
                     0x28 if available and match and pair else 0x79]
    for _, _, width in product(range(2), range(2), (32, 64)):
        old = 0 if width == 32 and big else 0x35
        new = (0x16 << 32 | 0x35) if width == 32 and big else 0x16
        expected += [fault, old if available else 0x99,
                     fault, 0 if available else 0x99,
                     fault, 1 if available else 0x99,
                     new if available else 0x35]
    if available:
        # EL3 Data Abort, WnR set, level-2 permission fault.
        denied = 0x9600004E
        expected += [denied, 0x60, denied, 0x99, 0, 0x35, denied, 0x99, 0x35]
    assert len(actual) == len(expected), (path, len(actual), len(expected))
    for index, (seen, wanted) in enumerate(zip(actual, expected, strict=True)):
        assert seen == wanted, (path, index, hex(seen), hex(wanted))
    return (50, 9) if available else (48, 8)


def prove():
    checks = 0

    def check(constraints, status):
        nonlocal checks
        solver = z3.Solver()
        solver.add(*constraints)
        assert solver.check() == status
        checks += 1

    cmp_ok, rewrite, write_permitted, read_permitted, aligned = z3.Bools(
        "matches rewrite write_permission read_permission alignment")
    active = z3.And(aligned, read_permitted, write_permitted)
    for bits in (32, 64, 128):
        pre, rhs, next_val = z3.BitVecs("prior desired other_writer", bits)
        observed = z3.If(active, pre, next_val)
        check([active, observed != pre], z3.unsat)
        check([z3.Not(active), observed != next_val], z3.unsat)
        for old_write in (False, True):
            transferred = z3.If(z3.And(active, z3.Or(cmp_ok, rewrite)),
                                z3.If(cmp_ok, rhs, pre), pre)
            check([rewrite == old_write, z3.Not(cmp_ok), transferred != pre], z3.unsat)
            check([rewrite == old_write, active, cmp_ok, transferred != rhs], z3.unsat)
            check([rewrite == old_write, z3.Not(active), transferred != pre], z3.unsat)
        before, rmw, after, competitor = z3.Ints("before atomic_point after other_write")
        # The same transaction point supplies the observed and replaced value.
        check([before == rmw, rmw == after, before < competitor, competitor < after], z3.unsat)

    # A failed comparison can still acquire. A release-only mismatch that
    # has no write supplies no release event to a competing acquire.
    payload_write, publish, observed_flag, payload_read = z3.Ints("payload_write publish observed_flag payload_read")
    for fail, acquire in product((False, True), repeat=2):
        edges = [payload_write < publish, publish < observed_flag, payload_read < payload_write]
        if acquire:
            edges.append(observed_flag < payload_read)
        check([cmp_ok != fail, *edges], z3.unsat if acquire else z3.sat)
    returns_value, encoded_acquire, encoded_release = z3.Bools("returns_value encoded_acquire encoded_release")
    acquire = z3.And(returns_value, encoded_acquire)
    check([z3.Not(returns_value), acquire], z3.unsat)
    check([z3.Not(returns_value), encoded_release], z3.sat)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-archive", required=True, type=pathlib.Path)
    parser.add_argument("--lifts", required=True, type=pathlib.Path)
    parser.add_argument("--fvp-little", required=True, type=pathlib.Path)
    parser.add_argument("--fvp-big", required=True, type=pathlib.Path)
    parser.add_argument("--qemu", required=True, nargs="+", type=pathlib.Path)
    args = parser.parse_args()
    verify_arm(args.arm_archive)
    lifts = verify_lifts(args.lifts)
    fvp = [verify_native(path, True, big)
           for path, big in ((args.fvp_little, False), (args.fvp_big, True))]
    qemu = [verify_native(path, False, False) for path in args.qemu]
    print(f"10 Arm pages, {lifts} checked RMW and CAS executions, {prove()} SMT checks")
    print("Native atomic and exclusive observations "
          f"FVP {sum(n for n, _ in fvp)} + {sum(n for _, n in fvp)}, "
          f"QEMU feature-disabled {sum(n for n, _ in qemu)} + {sum(n for _, n in qemu)}")


if __name__ == "__main__":
    main()
