#!/usr/bin/env python3
"""Check compiled LORegion controls, physical selection, and ordering."""

import argparse
import csv
import pathlib
import re
import tarfile
import xml.etree.ElementTree as ET
from itertools import product

import z3

from arm64_ordinary_address import numbers
from arm64_tlbi_contracts import archive_member


REGISTERS = {0: "lorsa", 1: "lorea", 2: "lorn", 3: "lorc", 7: "lorid"}
FINE = {0: 23, 1: 20, 2: 22, 3: 19, 7: 21}
LOCATIONS = (0, 0xffff, 0x10000, 0x1ffff, 0x20000, 0x2ffff, 0x30000,
             0x3ffff, 0x40000, 0x4ffff, 0x50000, 0x5ffff, 0x60000,
             0x6ffff, 0x70000, 0x8000000040000)
DESCRIPTORS = ((1, 2, 2, True, True), (2, 3, 1, True, False),
               (4, 4, 2, True, True), (5, 5, 1, False, False), (6, 6, 3, True, False))
ORDERS = ("AcquireLimitedRegion", "ReleaseLimitedRegion", "Acquire", "Release")
SENTINEL = 0x8888
NO_REGION = 256


def read_arm(archive):
    with tarfile.open(archive) as files:
        def root(name):
            return ET.parse(archive_member(files, f"/AArch64-{name}.xml"))

        def field(reg, name):
            return root(reg).find(f".//field[field_name='{name}']")

        def content(node):
            return " ".join(" ".join(node.itertext()).split())

        for reg, name in REGISTERS.items():
            assert field("hfgrtr_el2", f"{name.upper()}_EL1").findtext("field_lsb") == str(FINE[reg])
            entries = root(f"{name}_el1").findall(".//access_permission")
            assert len(entries) == (1 if reg == 7 else 2), name
            for i, entry in enumerate(entries):
                pseudocode = content(entry)
                assert "IsFeatureImplemented(FEAT_LOR)" in pseudocode
                assert pseudocode.index("EL3SDDUndefPriority()") < pseudocode.index("PSTATE.EL == EL0 then")
                group = pseudocode.split("elsif PSTATE.EL == EL1 then", 1)[1].split("elsif PSTATE.EL == EL2 then", 1)[0]
                fine = "HFGRTR" if i == 0 else "HFGWTR"
                assert group.index("HCR_EL2().TLOR") < group.index(f"{fine}_EL2()") < group.index("SCR_EL3().TLOR")
                assert ("SCR_EL3().NS == '0'" in group) == (reg != 7)
                assert "AArch64_SystemAccessTrap(EL2, 0x18)" in group
                assert "AArch64_SystemAccessTrap(EL3, 0x18)" in group
                if i == 1:
                    assert field("hfgwtr_el2", f"{name.upper()}_EL1").findtext("field_lsb") == str(FINE[reg])
        assert "cached in a TLB" in content(field("lorc_el1", "EN"))
        assert "LORN_EL1 , LOREA_EL1 , and LORSA_EL1 are RES0" in content(field("lorc_el1", "DS"))
        assert "does not match any LORegion" in content(field("lorn_el1", "Num"))
        assert "0x0000" in content(field("lorsa_el1", "SA"))
        assert "0xFFFF" in content(field("lorea_el1", "EA[47:16]"))
        assert "Non-secure and Realm" in content(field("lorsa_el1", "RL"))
        assert field("lorid_el1", "RL").findtext("field_lsb") == "63"
        assert field("lorid_el1", "LD").findtext("field_lsb") == "16"
        assert field("lorid_el1", "LR").findtext("field_lsb") == "0"
        assert "behave as LoadAcquire and StoreRelease" in content(field("lorid_el1", "LR"))


def expected_gate(el, flags, register, read, rt):
    implemented, ns, scr_trap, el2, coarse, fine, priority_undef, ordinary_undef = (
        bool(flags & (1 << bit)) for bit in range(8))
    value = SENTINEL if rt != 31 else 0
    el3_trap = scr_trap and el in (1, 2)
    if not implemented or el == 0 or (register == 7 and not read):
        return "aarch64.lor.undefined", 0, value
    if (el3_trap and priority_undef) or (register != 7 and not ns):
        return "aarch64.lor.undefined", 0, value
    fg_selected = register in ((0, 7) if read else (1, 3))
    if el == 1 and el2 and (coarse or (fine and fg_selected)):
        target = 2
    elif el3_trap and ordinary_undef:
        return "aarch64.lor.undefined", 0, value
    elif el3_trap:
        target = 3
    else:
        return "-", 0, 0 if read else value
    # EC=0x18. For the LOR register group, Op0=3, Op1=0, CRn=10 and CRm=4.
    return f"aarch64.lor.trap_el{target}", 0x62302808 | register << 17 | rt << 5 | read, value


def expected_native(descriptors, regions, realm):
    identity = realm << 63 | descriptors << 16 | regions
    empty = (0,) * 4
    configured = (1, 0x0000300040010001 | realm << 1, 0x0000300040030000,
                  3 & (1 << max(0, regions - 1).bit_length()) - 1)
    if descriptors == 0:
        return (identity, *empty, *empty, *empty)
    outside = (descriptors << 2 | 1, 0, 0, 0) if descriptors.bit_count() > 1 else configured
    return (identity, *empty, *configured, *outside)


def expected_match(priority, realm, enabled, cached, space, address):
    if not (enabled if cached == 0 else cached == 2):
        return NO_REGION
    block = address // 65536
    matches = [number for low, high, number, valid, rl in DESCRIPTORS
               if valid and number < 3 and low <= block <= high
               and (space == 0 or (space == 1 and realm and rl))]
    return matches[-1 if priority else 0] if matches else NO_REGION


def retained(region):
    return "".join(str(int(region in (NO_REGION, effect))) for effect in (NO_REGION, 0, 1, 2))


def compiled_result(log):
    registers, gates, scopes = {}, {}, {}
    for kind, *row in csv.reader(log):
        if kind == "native":
            key = tuple(map(int, row[:3]))
            result = tuple(map(int, row[3:]))
            assert key not in registers and result == expected_native(*key), (key, result, expected_native(*key))
            registers[key] = result
        elif kind == "gate":
            key = tuple(map(int, row[:4]))
            rt = int(row[4])
            result = row[5], int(row[6]), int(row[7])
            assert key not in gates and result == expected_gate(*key, rt), (key, result, expected_gate(*key, rt))
            gates[key] = result
        else:
            assert kind == "scope"
            key = tuple(map(int, row[:7]))
            result = int(row[7]), int(row[8]), row[9], row[10], row[11]
            region = expected_match(*key[:6])
            scope = region if key[6] < 2 else NO_REGION
            expected = region, scope, ORDERS[key[6]], ORDERS[(key[6] % 2) + 2], retained(scope)
            assert key not in scopes and result == expected, (key, result, expected)
            scopes[key] = result
    assert set(registers) == {(0, 0, 0), (3, 3, 0), (4, 4, 0), (4, 4, 1),
                              (0, 4, 0), (4, 0, 0), (1, 3, 0), (5, 3, 0)}
    assert set(gates) == set(product(range(4), range(256), REGISTERS, range(2)))
    assert set(scopes) == set(product(range(2), range(2), range(2), range(3), range(4), LOCATIONS, range(4)))
    return registers, gates, scopes


def prove_ranges():
    start, end = z3.BitVecs("start end", 40)
    location = z3.BitVec("pa", 56)
    block = z3.Extract(55, 16, location)
    lower = z3.Concat(start, z3.BitVecVal(0, 16))
    upper = z3.Concat(end, z3.BitVecVal(0xffff, 16))
    interval = z3.And(z3.ULE(lower, location), z3.ULE(location, upper))
    block_match = z3.And(z3.ULE(start, block), z3.ULE(block, end))
    solver = z3.Solver()
    assert solver.check(interval != block_match) == z3.unsat
    assert solver.check(z3.ULT(end, start), interval) == z3.unsat
    assert solver.check(z3.ULE(start, end), z3.Not(z3.substitute(interval, (location, lower)))) == z3.unsat
    assert solver.check(z3.ULE(start, end), z3.Not(z3.substitute(interval, (location, upper)))) == z3.unsat
    return 4


def prove_scopes(scopes):
    # Bind the ordering causes to the decisions made by the two compiled PE
    # configurations. Both load the publication at the same physical address.
    anchor = 0x20000
    write, publish, observe, read = z3.Ints("payload_write publish observe payload_read")
    count = 0
    for wp, rp, ws, rs, wf, rf in product(range(2), range(2), range(2), range(2), range(2), range(2)):
        # Candidate block 1 is in region 2 and block 3 is in region 1.
        writer_location = 0x10000 if ws == 0 else 0x30000
        reader_location = 0x10000 if rs == 0 else 0x30000
        release = scopes[wp, 0, wf, 0, 0, anchor, 1]
        acquire = scopes[rp, 0, rf, 0, 0, anchor, 0]
        writer_region = scopes[wp, 0, wf, 0, 0, writer_location, 3][0]
        reader_region = scopes[rp, 0, rf, 0, 0, reader_location, 2][0]
        w_edge = release[4][(NO_REGION, 0, 1, 2).index(writer_region)] == "1"
        r_edge = acquire[4][(NO_REGION, 0, 1, 2).index(reader_region)] == "1"
        solver = z3.Solver()
        solver.add(publish < observe)
        if w_edge:
            solver.add(write < publish)
        if r_edge:
            solver.add(observe < read)
        should_order = (not wf or wp == ws) and (not rf or rp == rs)
        assert solver.check(read < write) == (z3.unsat if should_order else z3.sat)
        # A separate dependence re-establishes the corresponding ordering cause.
        assert solver.check(write < publish, observe < read, read < write) == z3.unsat
        count += 2
    return count


def check_native(path, registers, gates):
    text = path.read_text(errors="replace")
    sections = re.split(r"^LOR_COUNTS=\d+\s*$", text, flags=re.MULTILINE)
    count = 0
    for section in sections[1:] if len(sections) > 1 else sections:
        data = numbers(section)
        lo, *results = data
        if lo == 0:
            assert not results
            count += 1
            continue
        assert lo == 1 and len(results) in (13, 17, 18, 21), (path, data)
        identity = results[0]
        descriptors = identity >> 16 & 255
        regions = identity & 255
        realm = identity >> 63
        assert tuple(results[:13]) == registers[descriptors, regions, realm], (path, data)
        count += 14
        if len(results) >= 17:
            assert results[13:17] == [gates[key][1] for key in (
                (1, 11, 0, 1), (1, 27, 0, 1), (1, 27, 3, 0), (1, 27, 7, 1))], (path, data)
            count += 4
        if len(results) >= 18:
            if results[17]:
                assert results[18:] == [gates[key][1] for key in (
                    (1, 43, 0, 1), (1, 43, 3, 0), (1, 43, 2, 1))], (path, data)
            else:
                assert len(results) == 18
            count += len(results) - 17
    print(f"{path.name} matched {count} observations")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sysreg_xml")
    parser.add_argument("compiled", type=argparse.FileType("r", encoding="utf-8-sig"))
    parser.add_argument("--emulator", type=pathlib.Path, action="append", default=[])
    args = parser.parse_args()
    read_arm(args.sysreg_xml)
    regs, gates, scopes = compiled_result(args.compiled)
    print(f"Verified {len(regs)} register profiles, {len(gates)} checked accesses, and {len(scopes)} physical scope decisions")
    print(f"Z3 discharged {prove_ranges() + prove_scopes(scopes)} bounded ordering and interval obligations")
    for path in args.emulator:
        check_native(path, regs, gates)


if __name__ == "__main__":
    main()
