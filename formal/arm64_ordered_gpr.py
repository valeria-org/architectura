#!/usr/bin/env python3
"""Check ordered scalar execution against Arm XML, native traces, and Z3."""

import argparse
import csv
import pathlib
import re
import tarfile
import xml.etree.ElementTree as ET
from itertools import product

import z3

from arm64_cpa import checked
from arm64_ordinary_address import numbers
from arm64_tlbi_contracts import archive_member


WIDTHS = (8, 16, 32, 64)
GRANULES = (0, 16, 32, 64, 128, -1)
ACQUIRE = ("Acquire", "AcquirePerLocation", "AcquireLimitedRegion")
RELEASE = ("Release", "Release", "ReleaseLimitedRegion")
LOAD_SEED = 0x9999999999999999
STORE_SEED = 0x8786858483828180
ADDRESS_SEED = 0x1122334455667788
SENTINEL = 0x9999
ADDRESSES = (0x20fffffffffffff8, 0x2000000000000000, 0x2000000000000000,
             0x2000000000000000, 0x2000000000000010, 0x2000000000000018,
             17, 17, 0x20fffffffffffff8, 16, 16, 16)
DELTAS = (8, -8, -8, -8, 8, -8, 0, 0, 8, 0, 0, 0)
DATA_FAULT = "aarch64.ordered_gpr.alignment"


def read_arm(isa, registers):
    groups = (
        ("CreateAccDescAcqRel", ("ldar", "ldarb", "ldarh", "stlr", "stlrb", "stlrh")),
        ("CreateAccDescLDAcqPC", ("ldapr", "ldaprb", "ldaprh", "ldapur_gen", "ldapurb", "ldapurh",
                                "ldapursb", "ldapursh", "ldapursw")),
        ("CreateAccDescAcqRel", ("stlur_gen", "stlurb", "stlurh")),
        ("CreateAccDescLOR", ("ldlar", "ldlarb", "ldlarh", "stllr", "stllrb", "stllrh")),
    )
    with tarfile.open(isa) as archive:
        for descriptor, names in groups:
            for name in names:
                root = ET.parse(archive_member(archive, f"/{name}.xml"))
                sections = {section: "\n".join("".join(e.itertext()) for e in root.iter("pstext")
                                                if e.get("section") == section)
                            for section in ("Decode", "Execute")}
                code = sections["Execute"]
                mem = code.index("Mem{")
                assert descriptor in code and code.index("CheckSPAlignment()") < mem, name
                if name.startswith(("ldapur", "stlur")) or name == "stlr":
                    assert code.index("CheckSPAlignment()") < code.index("AddressAdd(") < mem, name
                elif name == "ldapr":
                    assert mem < code.index("AddressAdd(") < code.index("SP{64}() = address"), name
                    assert "offset : integer = 1 << UInt(size)" in sections["Decode"]
                else:
                    assert "AddressAdd(" not in code, name
                if name == "stlr":
                    assert mem < code.index("SP{64}() = address")
                    assert "offset : integer = -1 * (1 << UInt(size))" in sections["Decode"]
        shared = ET.parse(archive_member(archive, "/shared_pseudocode.xml"))
    functions = {e.get("name", "").split("/")[-1]: "".join(e.itertext()) for e in shared.iter("ps")}
    for name, fields in {
        "CreateAccDescAcqRel": {"acqsc": "acqsc", "relsc": "memop == MemOp_STORE"},
        "CreateAccDescLDAcqPC": {"acqpc": "acquire"},
        "CreateAccDescLOR": {"limitedordered": "TRUE", "acqsc": "acqsc", "relsc": "memop == MemOp_STORE"},
    }.items():
        for field, value in fields.items():
            assert re.search(rf"accdesc\.{field}\s*= {value}", functions[name]), (name, field)
    alignment = functions["AArch64_UnalignedAccessFaults"]
    assert "AlignmentEnforced()" in alignment and "!AllInAlignedQuantity{64}(address, size, 16)" in alignment
    assert "SCTLR_ELx().nAA == '0'" in alignment
    assert "AllInAlignedQuantity{64}(address, size, NUM_SCA_GRANULE_BYTES)" in functions["AllInSCAGranule"]
    for name in ("AArch64_MemSingleRead", "AArch64_MemSingleWrite"):
        code = functions[name]
        assert "IsWBShareable(memaddrdesc.memattrs)" in code
        assert 'ImpDefBool("FEAT_LSE2: access is atomic")' in code
    with tarfile.open(registers) as archive:
        sctlr = ET.parse(archive_member(archive, "/AArch64-sctlr_el1.xml"))
        naa = sctlr.find(".//field[field_name='nAA']")
        description = " ".join(" ".join(naa.itertext()).split())
        assert naa.findtext("field_lsb") == "6"
        assert "single naturally aligned 16-byte quantity" in description
        assert "When FEAT_LSE2 is implemented" in description
        assert all(re.search(rf"\b{name}\b", description)
                   for name in ("LDAR", "LDAPR", "LDLAR", "STLR", "STLLR", "STLUR"))
    return sum(len(names) for _, names in groups)


def unit_bytes(granule, flags, width, offset):
    size = width // 8
    if offset % size == 0:
        return size
    last = offset + size - 1
    if granule == 0 or flags & 2 or (not flags & 1 and offset // 16 != last // 16):
        return 0
    fits = granule == -1 or offset // granule == last // granule
    return size if fits and flags & (4 | 8) else 1


def expected_lift(family, width, granule, flags, offset, store):
    size = width // 8
    units = unit_bytes(granule, (flags & 3) | 4, width, offset)
    low, high = offset, offset + size - 1
    original = STORE_SEED if store else LOAD_SEED
    if not units:
        return DATA_FAULT, "-", original, 0, low, high, 0
    endian = "big" if flags & 4 else "little"
    if not store:
        loaded = int.from_bytes(bytes(range(low, high + 1)), endian)
        return "-", ACQUIRE[family], loaded, 0, low, high, 0
    value = (STORE_SEED % (1 << width)).to_bytes(size, endian)
    return "-", RELEASE[family], original, size // units, value[0], value[-1], ((1 << size) - 1) << offset


def expected_address(index, level, enable):
    base = ADDRESSES[index]
    if index in (6, 7):
        return "aarch64.sp.alignment", 0, 0, base, SENTINEL, 0x17, "-", False, False
    delta = DELTAS[index]
    updated = checked(base + delta, base, int(level == 2 and enable))
    access = base if index in (4, 8) else updated
    if index < 4:
        return "probe.data.abort", access, updated, base, SENTINEL, ADDRESS_SEED, "-", False, False
    if index in (4, 5, 8):
        access &= 0xff if index == 8 else (1 << 56) - 1
        data, stored = (SENTINEL, SENTINEL) if index == 5 else (ADDRESS_SEED, ADDRESS_SEED)
        order = RELEASE[0] if index == 5 else ACQUIRE[1]
        return "-", access, updated, updated, data, stored, order, True, True
    return "-", access, updated, base, SENTINEL, ADDRESS_SEED, ACQUIRE[index - 9], True, False


def check_compiled(log):
    plans, lifts, addresses = {}, {}, {}
    for category, *row in csv.reader(log):
        if category == "plan":
            *values, result = map(int, row)
            key = tuple(values)
            assert key not in plans and result == unit_bytes(*key), (key, result, unit_bytes(*key))
            plans[key] = result
        elif category == "lift":
            key = tuple(map(int, row[:6]))
            fault, order, value, writes, first, last, mask = row[6:]
            result = fault, order, int(value, 16), int(writes), int(first, 16), int(last, 16), int(mask, 16)
            assert key not in lifts and result == expected_lift(*key), (key, result, expected_lift(*key))
            lifts[key] = result
        else:
            assert category == "address"
            key = tuple(map(int, row[:3]))
            values = tuple(int(value, 16) for value in row[4:9])
            access, wb = map(int, row[10:])
            result = row[3], *values, row[9], bool(access), bool(wb)
            assert key not in addresses and result == expected_address(*key), (key, result, expected_address(*key))
            addresses[key] = result, access, wb
    assert set(plans) == {(g, f, w, a) for g, f, w in product(GRANULES, range(16), WIDTHS)
                          for a in range(max(g, 32))}
    assert set(lifts) == set(product(range(3), WIDTHS, (0, 16, 32), range(8), range(17), range(2)))
    assert set(addresses) == set(product(range(len(ADDRESSES)), range(3), range(2)))
    return plans, lifts, addresses


def address_proofs(addresses):
    case, access, wb = z3.Ints("case access writeback")
    fault, postindex = z3.Bools("fault postindex")
    actual_base, initial_base = z3.BitVecs("actual_base initial_base", 64)
    solver = z3.Solver()
    solver.add(z3.Or([
        z3.And(case == i, access == first, wb == last, fault == (result[0] != "-"),
               postindex == (key[0] in (4, 8)), actual_base == result[3], initial_base == ADDRESSES[key[0]])
        for i, (key, (result, first, last)) in enumerate(addresses.items())
    ]))
    violations = (z3.And(wb > 0, z3.Or(access == 0, wb <= access)),
                  z3.And(fault, z3.Or(access > 0, actual_base != initial_base)),
                  z3.And(postindex, z3.Or(wb == 0, actual_base == initial_base)))
    for invalid in violations:
        assert solver.check(invalid) == z3.unsat
    return len(violations)


def ordering_proofs(lifts):
    checks = 0
    for family, (granule, offset) in product(range(3), ((16, 0), (16, 9), (32, 9))):
        prefix = family, 64, granule, 1, offset
        load, store = (lifts[(*prefix, is_store)] for is_store in range(2))
        count = store[3]
        payload_write, payload_read = z3.Ints("payload_write payload_read")
        publishes = [z3.Int(f"publish_{i}") for i in range(count)]
        observes = [z3.Int(f"observe_{i}") for i in range(count)]
        scoped_release, matching_write = z3.Bools("release_in_region write_in_same_region")
        scoped_acquire, matching_read = z3.Bools("acquire_in_region read_in_same_region")
        orders_write = z3.Or(z3.Not(scoped_release), matching_write)
        orders_read = z3.Or(z3.Not(scoped_acquire), matching_read)
        solver = z3.Solver()
        if store[1] == "Release":
            solver.add(*(payload_write < p for p in publishes))
        elif store[1] == "ReleaseLimitedRegion":
            solver.add(*(z3.Implies(orders_write, payload_write < p) for p in publishes))
        if load[1] in ("Acquire", "AcquirePerLocation"):
            solver.add(*(a < payload_read for a in observes))
        elif load[1] == "AcquireLimitedRegion":
            solver.add(*(z3.Implies(orders_read, a < payload_read) for a in observes))
        for publish, observe in zip(publishes, observes):
            stale = (publish < observe, payload_read < payload_write)
            assert solver.check(orders_write, orders_read, *stale) == z3.unsat
            for scope in (z3.And(z3.Not(orders_write), orders_read),
                          z3.And(orders_write, z3.Not(orders_read))):
                assert solver.check(scope, *stale) == (z3.sat if family == 2 else z3.unsat)
            # Each PE's anchor outside every region falls back to ordinary ordering.
            assert solver.check(z3.Not(scoped_release), z3.Not(scoped_acquire), *stale) == z3.unsat
            checks += 4
        if count > 1:
            for unit in (publishes, observes):
                assert solver.check(unit[0] < unit[-1]) == z3.sat
                assert solver.check(unit[0] > unit[-1]) == z3.sat
                checks += 2
    # Store buffering: each read sees initialization, before the other PE's release.
    # A preceding original release adds the cross-address local edge for RCsc.
    publish0, observe0, publish1, observe1 = z3.Ints("publish0 observe0 publish1 observe1")
    for family in range(2):
        load = lifts[family, 64, 16, 0, 0, 0]
        store = lifts[family, 64, 16, 0, 0, 1]
        solver = z3.Solver()
        solver.add(observe0 < publish1, observe1 < publish0)
        if load[1] == "Acquire" and store[1] == "Release":
            solver.add(publish0 < observe0, publish1 < observe1)
        assert solver.check() == (z3.unsat if family == 0 else z3.sat)
        checks += 1
    return checks


def emulator(path, family, lifts):
    rcpc, lse2, *results = numbers(path.read_text(errors="replace"))
    assert (family != 1 or rcpc >= 2) and lse2 in (0, 1)
    lo = results.pop(0) if family == 2 else None
    assert lo in (None, 0, 1)
    keys = list(product(range(8), WIDTHS, range(17)))
    assert len(results) == 7 * len(keys), (path, len(results))
    for (flags, width, offset), start in zip(keys, range(0, len(results), 7)):
        key, ld_fault, low, high, st_fault, first, last = results[start:start + 7]
        assert key == (flags << 16 | width << 8 | offset), (path, key)
        prefix = family, width, 16 * lse2, flags, offset
        load, store = (lifts[(*prefix, is_store)] for is_store in range(2))
        expected = (0 if load[0] == "-" else 0x96000021, load[2], 0,
                    0 if store[0] == "-" else 0x96000061, store[4], store[5])
        if lo == 0:
            expected = 0x02000000, LOAD_SEED, 0, 0x02000000, offset, offset + width // 8 - 1
        actual = ld_fault, low, high, st_fault, first, last
        assert actual == expected, (path, prefix, actual, expected)
    features = f"LRCPC={rcpc}, LSE2={lse2}" if lo is None else f"LO={lo}, LSE2={lse2}"
    print(f"{path.name} matched {len(keys)} combinations at {features}")


def emulator_addresses(path, addresses):
    levels = re.split(r"^CPA_LEVEL=(\d+)\s*$", path.read_text(errors="replace"), flags=re.MULTILINE)[1:]
    assert len(levels) == 6
    for i, (level, log) in enumerate(zip(levels[::2], levels[1::2])):
        assert int(level) == i
        data = numbers(log)
        assert data[0] == i and len(data) == 1 + 16 * 8
        for (enable, index), start in zip(product(range(2), range(8)), range(1, len(data), 8)):
            assert tuple(data[start:start + 2]) == (index, enable)
            esr, far, base, reg, second, memory = data[start + 2:start + 8]
            (fault, access, _, actual_base, actual_reg, storage, *_), *_ = addresses[index, i, enable]
            if fault == "aarch64.sp.alignment":
                assert (esr, second, memory) == (0x9a000000, 0, storage)
            elif fault == "probe.data.abort":
                assert (esr, far, second, memory) == (0x96000000 | ((index in (1, 3)) << 6), access, 0x3333, 0)
            else:
                assert (esr, second, memory) == (0, 0x3333, storage)
            assert (base, reg) == (actual_base, actual_reg), (index, i, enable)
    print(f"{path.name} matched 48 address, fault, and writeback cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_xml")
    parser.add_argument("sysreg_xml")
    parser.add_argument("compiled", type=argparse.FileType("r", encoding="utf-8-sig"))
    parser.add_argument("--rcsc", type=pathlib.Path, action="append", default=[])
    parser.add_argument("--rcpc", type=pathlib.Path, action="append", default=[])
    parser.add_argument("--lor", type=pathlib.Path, action="append", default=[])
    parser.add_argument("--fvp-addresses", type=pathlib.Path)
    args = parser.parse_args()
    pages = read_arm(args.isa_xml, args.sysreg_xml)
    plans, lifts, addresses = check_compiled(args.compiled)
    print(f"Checked {pages} Arm instruction pages, {len(plans)} plans, {len(lifts)} transfers, and {len(addresses)} address traces")
    print(f"Z3 verified {ordering_proofs(lifts) + address_proofs(addresses)} bounded obligations")
    for family, paths in enumerate((args.rcsc, args.rcpc, args.lor)):
        for path in paths:
            emulator(path, family, lifts)
    if args.fvp_addresses:
        emulator_addresses(args.fvp_addresses, addresses)


if __name__ == "__main__":
    main()
