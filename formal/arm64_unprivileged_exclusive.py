#!/usr/bin/env python3
"""Verify A64 FEAT_LSUI exclusives and the selected Normal-memory monitor policies."""
import argparse
import csv
import pathlib
import tarfile
import xml.etree.ElementTree as ET
from itertools import product

import z3

from arm64_ordinary_address import numbers
from arm64_tlbi_contracts import archive_member


BASE, ALIAS, READ_ONLY = 0x11000, 0x12000, 0x13000
DATA, SENTINEL = 0xFEDCBA9876543210, 0xFEDCA98780000055
INITIAL = b"12345678abcdefgh"
ALIGN = "aarch64.unprivileged.atomic.alignment"
SP_ALIGN = "aarch64.sp.alignment"
UNDEF = "aarch64.undefined_instruction"
DENIED = "aarch64.unprivileged.permission"


def verify_arm(archive):
    with tarfile.open(archive) as files:
        for mnemonic in ("ldtxr", "ldatxr", "sttxr", "stltxr"):
            page = ET.parse(archive_member(files, f"/{mnemonic}.xml"))
            code = "\n".join("".join(node.itertext()) for node in page.iter("pstext"))
            assert "FEAT_LSUI" in code
            assert "AArch64_IsUnprivAccessPriv()" in code
            assert "tagchecked : boolean = n != 31" in code
            assert f"acqrel : boolean = {'TRUE' if mnemonic in ('ldatxr', 'stltxr') else 'FALSE'}" in code
            if mnemonic.startswith("ld"):
                assert code.index("CheckSPAlignment()") < code.index("AArch64_SetExclusiveMonitors(") < code.index("Mem{")
            else:
                assert code.index("Unpredictable_DATAOVERLAP") < code.index("Unpredictable_BASEOVERLAP")
                assert code.count("Constraint_UNKNOWN, Constraint_UNDEF, Constraint_NOP") == 2
                assert code.index("CheckSPAlignment()") < code.index("AArch64_ExclusiveMonitorsPass(") < code.index("Mem{")
                assert "var status : bit = '1'" in code
        shared = ET.parse(archive_member(files, "/shared_pseudocode.xml"))
    functions = {ps.get("name", "").split("/")[-1]: "".join(ps.itertext()) for ps in shared.iter("ps")}
    load = functions["AArch64_SetExclusiveMonitors"]
    assert load.index("AArch64_TranslateAddress") < load.index("MarkExclusiveLocal")
    store = functions["AArch64_ExclusiveMonitorsPass"]
    assert store.index("AArch64_IsExclusiveVA(") < store.index("AArch64_TranslateAddress")
    assert store.index("AArch64_TranslateAddress") < store.index("IsExclusiveLocal") < store.index("ClearExclusiveLocal")
    assert "IsExclusiveGlobal" in store and "Shareability_NSH" in store
    assert "optional IMPLEMENTATION DEFINED test" in functions["AArch64_IsExclusiveVA"]
    assert "accdesc.exclusive || accdesc.atomicop" in functions["AArch64_UnalignedAccessFaults"]
    assert "AllInSCAGranule" in functions["AArch64_UnalignedAccessFaults"]


def verify_erg(archive):
    with tarfile.open(archive) as files:
        page = ET.parse(archive_member(files, "/AArch64-ctr_el0.xml"))
    field = next(field for field in page.iter("field") if field.findtext("field_name") == "ERG")
    text = " ".join("".join(field.itertext()).split())
    assert "23:20" in text and "Log2 of the number of words" in text
    assert "0b0000 is deprecated" in text
    assert "0b0001 and values greater than 0b1001 are reserved" in text


def expected(scenario, mode, flags, granule, size, orders, data_choice, base_choice):
    width = 8 if size else 4
    endian = "big" if flags & 1 else "little"
    fault_first = bool(flags & 2)
    invalidate_local = bool(flags & 4)
    lse2 = bool(flags & 8)
    strict_align = bool(flags & 16)
    mem = bytearray(INITIAL)
    load_addr = READ_ONLY if scenario == 20 else BASE + int(scenario in (10, 13))

    def aligned(address, length):
        return address % length == 0 or lse2 and not strict_align and address % 16 + length <= 16

    load_fault = "-"
    marks, old, mark = 0, SENTINEL, None
    if scenario == 12:
        load_fault = UNDEF
    elif scenario == 13:
        load_fault = SP_ALIGN
    elif scenario not in (5, 6):
        if not aligned(load_addr, width):
            load_fault = ALIGN
        else:
            offset = load_addr % 4096
            marks, mark = 1, (load_addr, offset, width)
            if scenario != 19:
                old = int.from_bytes(mem[offset:offset + width], endian)
    # Scenario 11 faults on a later load from an unmapped page. Its earlier
    # mark remains available when the embedding has yet to deliver an exception.
    if scenario == 1 or scenario == 4 and invalidate_local or scenario == 8 and granule > 16:
        mark = None

    def attempt(target, count, previous_status, remap=False, overlap=False):
        nonlocal mark
        if scenario == 12:
            return UNDEF, 0, 0, previous_status
        payload = DATA
        if overlap:
            selected = []
            if scenario in (14, 16, 17):
                selected.append(data_choice)
                payload = BASE
            if scenario in (15, 16):
                selected.append(base_choice)
                target = BASE
            for selection in selected:
                if selection == 1:
                    return UNDEF, 0, 0, previous_status
                if selection == 2:
                    return "-", 0, 0, previous_status
            if scenario == 13:
                return SP_ALIGN, 0, 0, previous_status
        known_miss = mark is None or mode == 0 and (mark[0] != target or mark[2] != count)
        if known_miss and not fault_first:
            mark = None
            return "-", 1, 0, 0 if scenario == 17 and overlap else 1
        if not aligned(target, count):
            return ALIGN, 0, 0, previous_status
        if target & ~0xFFF == READ_ONLY:
            return DENIED, 0, 0, previous_status
        backing = target % 4096 + (0x1000 if remap else 0)
        matches = False
        if mark is not None:
            va, pa, ld_width = mark
            if mode == 2:
                matches = (pa // granule * granule <= backing
                           and backing + count <= ((pa + ld_width - 1) // granule + 1) * granule)
            else:
                matches = (mode == 1 or va == target) and backing == pa and count == ld_width
        mark = None
        if matches:
            assert not remap
            mem[backing:backing + count] = (payload % (1 << (count * 8))).to_bytes(count, endian)
        return "-", 1, int(matches), 0 if matches or scenario == 17 and overlap else 1

    target = {2: BASE + 8, 3: ALIAS, 5: READ_ONLY, 6: BASE + 1, 7: READ_ONLY,
              10: BASE + 1, 13: BASE + 1, 20: READ_ONLY}.get(scenario, BASE)
    previous = {14: DATA, 15: BASE, 16: BASE, 17: 0}.get(scenario, SENTINEL)
    st_width = 12 - width if scenario == 18 else width
    store = attempt(target, st_width, previous, remap=scenario == 9, overlap=True)
    first = mem.hex()
    retry = attempt(load_addr, width, SENTINEL)
    return (load_fault, marks, old, *store, first, *retry, mem.hex())


def verify_lifts(path):
    seen = {}
    with path.open(newline="") as stream:
        for row in csv.reader(stream):
            case = tuple(map(int, row[:8]))
            load, marks, old, store, clear, writes, status, first, retry, clears2, writes2, status2, last = row[8:]
            actual = (load, int(marks), int(old, 16), store, int(clear), int(writes), int(status, 16),
                      first, retry, int(clears2), int(writes2), int(status2, 16), last)
            wanted = expected(*case)
            assert actual == wanted, (case, actual, wanted)
            assert case not in seen
            seen[case] = (store, int(status, 16), retry, int(status2, 16))
    assert len(seen) == 67008
    return seen


def verify_native(path, fvp, lifts):
    actual = numbers(path.read_text(errors="replace").split("FVP_BEGIN")[-1])
    assert actual and (actual[0] == 0 or 2 <= actual[0] <= 9), (path, actual)
    granule = 4 << actual[0]
    if fvp:
        assert granule >= 16
    actual = actual[1:]
    expected = [
        0, 0x35, 0, 1,              # successful attempt, exhausted mark
        1, 1,                       # CLREX
        2, 0 if fvp else 1, 1,      # other address within the granule
        3, 0 if fvp else 1, 0x16 if fvp else 0x35,
        4, 0,                       # same-value local store
        5, 0x9600004E if fvp else 0, 0x99 if fvp else 1,
        6, 0, 1,                    # unaligned address with empty monitor
        7, 0x9600004E, 0x35, 0x99,  # write permission with live mark
        8, 0,                       # zero-register load still establishes
    ]
    assert actual[:-4] == expected, (path, actual, expected)
    assert actual[-4] == 9, path
    outcome = tuple(actual[-3:])
    if fvp:
        assert outcome == (0x02000000, 0x16, 0x35), (path, outcome)
    else:
        assert outcome == (0, 0, 0x16), (path, outcome)
    # Compare statuses with the emitted execution using each observed
    # matching and fault-priority profile at its advertised granule.
    cursor = 0
    mode, flags = (2, 10) if fvp else (0, 0)
    for scenario, size, fields, status_at, fault_at in [
        (0, 1, 3, 1, None), (1, 1, 1, 0, None), (2, 1, 2, 0, None),
        (3, 1, 2, 0, None), (4, 1, 1, 0, None), (5, 1, 2, 1, 0),
        (6, 1, 2, 1, 0), (20, 1, 3, 2, 0), (19, 0, 1, 0, None),
    ]:
        assert actual[cursor] == {19: 8, 20: 7}.get(scenario, scenario)
        observation = actual[cursor + 1:cursor + 1 + fields]
        op = lifts[(scenario, mode, flags, granule, size, 3, 0, 0)]
        native_fault = 0 if fault_at is None else observation[fault_at]
        if native_fault:
            assert native_fault == 0x9600004E and op[0] == DENIED, (path, scenario, op)
        else:
            assert op[:2] == ("-", observation[status_at]), (path, scenario, op)
        if scenario in (0, 2):
            assert op[2:] == ("-", observation[-1]), (path, scenario, op)
        cursor += fields + 1
    return 10


def prove():
    checks = 0

    def verify(expectation, *constraints):
        nonlocal checks
        solver = z3.Solver()
        solver.add(*constraints)
        assert solver.check() == expectation
        checks += 1

    active, mark, translated, va_match, pa_match, use_va, early_fault = z3.Bools(
        "active mark translated VA_match PA_match use_VA early_fault")
    admissible = z3.And(mark, z3.Or(z3.Not(use_va), va_match))
    checked = z3.And(active, z3.Or(early_fault, admissible))
    succeeds = z3.And(checked, translated, admissible, pa_match)
    architectural_fault = z3.And(checked, z3.Not(translated))
    clears = z3.And(active, z3.Not(architectural_fault))
    next_mark = z3.And(mark, z3.Not(clears))
    for selected_va, selected_priority in product((False, True), repeat=2):
        profile = (use_va == selected_va, early_fault == selected_priority)
        verify(z3.unsat, *profile, z3.Not(active), z3.Or(clears, checked, succeeds))
        verify(z3.unsat, *profile, succeeds, z3.Or(z3.Not(translated), z3.Not(mark), z3.Not(pa_match)))
        verify(z3.unsat, *profile, clears, next_mark)
        verify(z3.unsat, *profile, architectural_fault, z3.Or(clears, succeeds))
        verify(z3.sat, *profile, active, translated, mark, va_match, pa_match, succeeds)
        verify(z3.sat if selected_priority else z3.unsat, *profile,
               active, z3.Not(mark), z3.Not(translated), architectural_fault)
        verify(z3.unsat if selected_va else z3.sat, *profile,
               mark, active, translated, pa_match, z3.Not(va_match), succeeds)

    payload, published, acquired, observed = z3.Ints("payload release acquire observed")
    # The acquire/release chain rules out stale payload only if the
    # store-exclusive writes the signal that the load-exclusive observes.
    for release, acquire, success in product((False, True), repeat=3):
        edges = [observed < payload]
        if release and success:
            edges.append(payload < published)
        if success:
            edges.append(published < acquired)
        if acquire:
            edges.append(acquired < observed)
        verify(z3.unsat if release and acquire and success else z3.sat, *edges)
    established, notified, attempted = z3.Ints("established notified attempted")
    overlaps = z3.Bool("external_write_overlaps_granule")
    live = z3.And(established < attempted,
                  z3.Not(z3.And(overlaps, established < notified, notified < attempted)))
    verify(z3.unsat, established < notified, notified < attempted, overlaps, live)
    verify(z3.sat, established < notified, notified < attempted, z3.Not(overlaps), live)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-archive", required=True, type=pathlib.Path)
    parser.add_argument("--sysreg-archive", required=True, type=pathlib.Path)
    parser.add_argument("--lifts", required=True, type=pathlib.Path)
    parser.add_argument("--fvp", required=True, nargs="+", type=pathlib.Path)
    parser.add_argument("--qemu", required=True, nargs="+", type=pathlib.Path)
    args = parser.parse_args()
    verify_arm(args.arm_archive)
    verify_erg(args.sysreg_archive)
    lifts = verify_lifts(args.lifts)
    fvp = sum(verify_native(path, True, lifts) for path in args.fvp)
    qemu = sum(verify_native(path, False, lifts) for path in args.qemu)
    print(f"4 Arm instruction pages plus CTR_EL0, {len(lifts)} checked reservation scenarios, {prove()} SMT checks")
    print(f"{fvp} FVP LSUI observations, {qemu} QEMU ordinary-exclusive observations")


if __name__ == "__main__":
    main()
