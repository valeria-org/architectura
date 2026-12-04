#!/usr/bin/env python3
"""Verify ordinary A64 address preparation, faults and committed writeback."""

import argparse
import csv
import json
import pathlib
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from itertools import product

import z3

from arm64_cpa import MASK, checked
from arm64_tlbi_contracts import archive_member


STORE = {1, 3, 5, 7, 10, 12, 14, 16}
POST = set(range(11, 15))
PRE_MAPPED = {21}
STACK = {15, 16}
SIMD = {6, 7}
FIRST, SECOND = 0x9999, 0x3333
SEED1, SEED2 = 0x1122334455667788, 0x99aabbccddeeff00
TAG_MASK = (1 << 56) - 1
ORDINARY_PAGE = re.compile(
    r"(?:(?:(?:ldr|str)_(?:imm|reg|lit)|ldur|stur|ldp|stp|ldnp|stnp)_(?:gen|fpsimd)"
    r"|(?:ldr(?:b|h|sb|sh|sw)|str(?:b|h))_(?:imm|reg|lit)"
    r"|ldur(?:b|h|sb|sh|sw)|stur(?:b|h)|ldpsw)\.xml"
)


def read_arm(isa):
    with tarfile.open(isa) as archive:
        def operation(page):
            root = ET.parse(archive_member(archive, f"/{page}"))
            return "\n".join("".join(e.itertext()) for e in root.iter("pstext")
                             if e.attrib.get("section") == "Execute")

        pages = {pathlib.PurePosixPath(member.name).name for member in archive
                 if ORDINARY_PAGE.fullmatch(pathlib.PurePosixPath(member.name).name)}
        assert pages
        for page in sorted(pages):
            code = operation(page)
            memory = code.index("Mem{")
            if "fpsimd" in page:
                first = memory if "_lit" in page else code.index("CheckSPAlignment()")
                assert code.index("AArch64_CheckFPEnabled()") < first, page
            if "_lit" in page:
                assert "PC64() + offset" in code and "AddressAdd(" not in code, page
                continue
            assert code.index("CheckSPAlignment()") < code.index("AddressAdd(") < memory, page
            if "_imm" in page or page.startswith(("ldp_", "stp_", "ldpsw.")):
                assert "if !postindex then" in code, page
                after = code[memory:]
                assert after.index("AddressAdd(") < after.index("SP{64}() = address"), page
        return len(pages)


def original(index):
    if index in STACK:
        return 17
    if index in POST:
        return 0x2000000000000010
    if index in {2, 3, 7, 8}:
        return 0x2000000000000000
    if index == 19:
        return 0x20fffff800000008
    if index in PRE_MAPPED:
        return 0x2000000000000018
    return 0x20fffffffffffff8


def expected(index, level, enable, inject, fp):
    base = original(index)
    if index in STACK or (index in SIMD and not fp):
        fault = "aarch64.sp.alignment" if index in STACK else "probe.simd.trap"
        return fault, 0, 0, base, FIRST, SECOND, 0, False, False
    if index == 20:
        address, updated = 0x1010, 0
    else:
        delta = -32 if index in POST else -8 if index in {2, 3, 7, 8} | PRE_MAPPED else 8
        if index == 19:
            delta = 0xffffffff << 3
        updated = checked(base + delta, base, int(level == 2 and enable))
        address = (base if index in POST else updated) & (TAG_MASK if index in POST | PRE_MAPPED else MASK)
    if inject:
        return "probe.data.abort", address, updated, base, FIRST, SECOND, 0, False, False
    if index == 20:
        return "-", address, updated, base, SEED1, SECOND, 0, True, False
    first = SEED1 if index in {11, 13} | PRE_MAPPED else FIRST
    second = SEED2 if index == 13 else SECOND
    stored = {12: 16, 14: 8}.get(index, 0)
    return "-", address, updated, updated, first, second, stored, True, True


def check_compiled(log):
    observed = {}
    for row in csv.reader(log):
        key = tuple(map(int, row[:5]))
        fault = row[5]
        address, updated, wb, first, second = [int(value, 16) for value in row[6:11]]
        footprint, access_step, writeback_step = map(int, row[11:])
        result = fault, address, updated, wb, first, second, footprint, bool(access_step), bool(writeback_step)
        assert key not in observed
        assert result == expected(*key), (key, result, expected(*key))
        observed[key] = result, access_step, writeback_step
    cases = {(i, i not in POST | PRE_MAPPED | STACK | {20}, True) for i in range(22)}
    cases.update((i, True, True) for i in POST | PRE_MAPPED)
    cases.update((i, True, False) for i in SIMD)
    assert set(observed) == {(i, level, enable, inj, fp)
                             for level, enable in product(range(3), range(2))
                             for i, inj, fp in cases}
    return observed


def verify(observed):
    # Each row binds the actual event positions recorded by the executor.
    # The symbolic case selection leaves the proof free to seek any violation.
    access, wb, case = z3.Ints("ordinary_access ordinary_writeback ordinary_case")
    faults, postindex, preindex = z3.Bools("ordinary_faults ordinary_postindex ordinary_preindex")
    address, logical = z3.BitVecs("ordinary_address ordinary_logical", 64)
    solver = z3.Solver()
    solver.add(z3.Or([
        z3.And(case == sequence, access == access_step, wb == writeback_step,
               faults == (result[0] != "-"), postindex == (key[0] in POST), preindex == (key[0] in PRE_MAPPED),
               address == result[1], logical == result[2])
        for sequence, (key, (result, access_step, writeback_step)) in enumerate(observed.items())
    ]))
    for invalid in (
        z3.And(wb > 0, z3.Or(access == 0, wb <= access)),
        z3.And(faults, wb > 0),
        z3.And(faults, access > 0),
        z3.And(postindex, address != 16),
        z3.And(postindex, z3.Not(faults), wb == 0),
        z3.And(postindex, logical == address),
        z3.And(preindex, address != (logical & TAG_MASK)),
    ):
        assert solver.check(invalid) == z3.unsat
    return 7


def emulator_cases(numbers, expected_level, compiled, qemu=False):
    level, *rows = numbers
    assert level == expected_level and len(rows) == 2 * 21 * 8, (level, len(rows))
    keys = set()
    unchecked_sp = 0
    for i in range(0, len(rows), 8):
        case, enable, esr, far, wb, first, second, stored = rows[i:i + 8]
        key = case, level, enable, case not in POST | PRE_MAPPED | STACK, True
        assert key not in keys
        keys.add(key)
        (fault, address, _, base, low, high, _, _, _), *_ = compiled[key]
        if qemu and case in STACK and esr == 0:
            data = (FIRST, (FIRST << 8) | 0x17) if case in STORE else (0x17, 0x17)
            assert (wb, first, second, stored) == (16, data[0], 0, data[1]), key
            unchecked_sp += 1
            continue
        assert (wb, first) == (base, low), (key, wb, base, first, low)
        if case in STACK:
            assert esr == 0x9a000000 and second == 0 and stored == 0x17, (key, esr, stored)
        elif fault == "-":
            assert (esr, second, stored) == (0, high, FIRST if case in STORE else SEED1), (
                key, esr, second, stored)
        else:
            expected_esr = 0x96000000 | ((case in STORE) << 6)
            assert (esr, far, second, stored) == (expected_esr, address, high, 0), (
                key, hex(esr), hex(far), hex(address))
    return len(keys) - unchecked_sp, unchecked_sp


def numbers(text):
    return [int(line, 16) for line in text.splitlines() if re.fullmatch(r"[0-9a-f]{16}", line)]


def check_routes(report, executable):
    rows = [row for row in json.loads(pathlib.Path(report).read_text(encoding="utf-8-sig"))
            if re.match(r"^(ldr|str|ldur|stur|ldp_|stp_|ldnp_|stnp_|ldpsw)", row["row"])]
    assert rows
    covered = 0
    queries = "".join(f'{row["witness"]}\n' for row in rows)
    observed = subprocess.run([executable, "--address-routes"], input=queries, text=True,
                              check=True, stdout=subprocess.PIPE).stdout
    for row, (word, count) in zip(rows, csv.reader(observed.splitlines()), strict=True):
        assert row["witness"] == word and row["status"] == "lifted", row
        expected = ORDINARY_PAGE.fullmatch(row["row"].split(":", 1)[0]) is not None
        assert int(count) == int(expected), (row["row"], count, expected)
        covered += expected
    print(f"Verified the prepared address route in {covered} of {len(rows)} encoding witnesses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_xml")
    parser.add_argument("compiled", type=argparse.FileType("r", encoding="utf-8-sig"))
    parser.add_argument("--qemu", type=pathlib.Path)
    parser.add_argument("--fvp", type=pathlib.Path)
    parser.add_argument("--routes", nargs=2, metavar=("ENCODING_REPORT", "PROBE"))
    args = parser.parse_args()
    pages = read_arm(args.isa_xml)
    print(f"Checked address sequencing in {pages} Arm instruction pages")
    observed = check_compiled(args.compiled)
    print(f"Verified {len(observed)} compiled address, transfer and writeback observations")
    print(f"Z3 discharged {verify(observed)} bounded address and commit obligations")
    if args.routes:
        check_routes(*args.routes)
    if args.qemu:
        count, unchecked_sp = emulator_cases(numbers(args.qemu.read_text(errors="replace")), 0, observed, qemu=True)
        print(f"QEMU matched {count} observations at CPA level 0 and completed {unchecked_sp} SP alignment fault cases")
    if args.fvp:
        sections = re.split(r"^CPA_LEVEL=(\d+)$", args.fvp.read_text(errors="replace"), flags=re.M)
        assert list(map(int, sections[1::2])) == [0, 1, 2]
        for level, section in zip(sections[1::2], sections[2::2], strict=True):
            count, _ = emulator_cases(numbers(section), int(level), observed)
            print(f"Arm FVP matched {count} observations at CPA level {level}")


if __name__ == "__main__":
    main()
