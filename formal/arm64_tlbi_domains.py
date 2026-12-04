#!/usr/bin/env python3
"""Verify AArch64 TLBI domain and recipient selection against Arm's XML."""

import argparse
import csv
import pathlib
import tarfile
import xml.etree.ElementTree as ET
from itertools import product

import z3

from arm64_tlbi_contracts import archive_member, read_selectors


TABLE = (
    0x7f6a725d654c5331, 0x4eed3fcc2eab198a, 0xffe6e8c4c2a2ae80, 0x967e845a71385e16,
)


def read_rt_rules(archive_path, selectors):
    rules = {}
    with tarfile.open(archive_path) as archive:
        for word, (mnemonic, token, _) in selectors.items():
            path = f"/AArch64-{mnemonic.lower()}-{token.removesuffix('NXS').lower()}.xml"
            if path not in rules:
                root = ET.parse(archive_member(archive, path)).getroot()
                for node in root.iter("para"):
                    prose = " ".join(" ".join(node.itertext()).split())
                    if "CONSTRAINED UNPREDICTABLE" in prose:
                        assert "Rt" in prose and "0b11111" in prose, path
                        rules[path] = (True, not prose.startswith("If FEAT_TLBID"))
                        break
                else:
                    rules[path] = (False, False)
            for rt in range(32):
                if mnemonic == "TLBIP" and rt % 2 and rt != 31:
                    continue
                yield word | rt, (False, False) if rt == 31 else rules[path]


def admissible_widths(physical, virtual_bits):
    # TLBIDIDR_EL1 sets the field bounds. TLBIDomains explicitly specifies
    # TD0 selection when the virtual width is zero.
    return (physical == 0 and virtual_bits == 0
            or 1 <= physical <= 8 and 0 <= virtual_bits <= 5
            or 9 <= physical <= 16 and 0 <= virtual_bits <= 4)


def reference(physical, virtual_bits, case, operand):
    if physical == 0:
        domain = 0
    elif case in (0, 3, 16):
        domain = operand % (2 ** physical)
    elif case in (1, 2, 6, 9, 11, 15, 17):
        index = 0 if case in (6, 15) else operand % (2 ** virtual_bits)
        # Interpret the virtual register bank as a little-endian array of
        # 32 entries at eight bits or 16 entries at sixteen bits.
        storage = b"".join(register.to_bytes(8, "little") for register in TABLE)
        size = 1 if physical <= 8 else 2
        entry = storage[size * index:size * (index + 1)]
        domain = int.from_bytes(entry, "little") % (2 ** physical)
    else:
        domain = 0
    if case in (0, 1, 5, 13, 15, 17):
        return "InnerShareable", domain
    if case == 6:
        return "ForcedInnerShareable", domain
    if case == 7:
        return "InnerShareableCnp", domain
    if case in (8, 14):
        return "Local", domain
    if case == 9 or case in (2, 3, 11, 16) and domain >= 128:
        return "OuterShareableWithoutInner", domain
    return "OuterShareable", domain


def check_recipient_masks(masks):
    issuer, inner, outer, cnp, domain = z3.Bools("issuer inner outer cnp domain")
    peers = (issuer, inner, outer, cnp, domain)
    eligibility = {
        "Local": z3.BoolVal(False),
        "InnerShareable": inner,
        "ForcedInnerShareable": inner,
        "InnerShareableCnp": cnp,
        "OuterShareable": outer,
        "OuterShareableWithoutInner": z3.And(outer, z3.Not(inner)),
    }
    solver = z3.Solver()
    for (scope, selected), mask in masks.items():
        from_guest = z3.Or(*(
            z3.And(*(
                variable if peer >> bit & 1 else z3.Not(variable)
                for bit, variable in enumerate(peers)
            ))
            for peer in range(32) if mask >> peer & 1
        ))
        expected = z3.Or(
            issuer, z3.And(eligibility[scope], domain if selected else z3.BoolVal(True)))
        assert solver.check(from_guest != expected) == z3.unsat, (scope, selected)
    return len(masks)


def check_maintenance_order(deliveries):
    # A release publishes completion after DSB. The reader acquires and
    # synchronizes before looking up an existing cached translation.
    publish, acquire, invalidate, lookup = z3.Ints("publish acquire invalidate lookup")
    solver = z3.Solver()
    solver.add(publish < acquire, acquire < lookup)
    for physical, virtual_bits, case, operand, peer, stale in [
        (6, 3, 0, 0xabc0, 2, False),    # Zero ID broadcasts to the inner peer.
        (6, 3, 1, 0xabc0, 2, True),     # Virtual zero remaps to a different domain.
        (6, 3, 1, 0xabc0, 18, False),   # The same remap reaches a member of its domain.
        (16, 4, 2, 0xabc7, 22, True),  # Wide outer ID excludes inner peers.
        (16, 4, 2, 0xabc7, 20, False), # The same ID reaches an outer-only member.
        (8, 3, 7, 0xabc7, 2, True),    # CnP partition excludes this inner peer.
        (8, 3, 7, 0xabc7, 10, False),  # CnP partition includes it.
    ]:
        mask = deliveries[physical, virtual_bits, case, operand][2]
        completed = [invalidate < publish] if mask >> peer & 1 else []
        assert solver.check(lookup < invalidate, *completed) == (
            z3.sat if stale else z3.unsat), (case, peer)
    return 7


def check_qemu(path):
    files = sorted(path.glob("tlbi-domain-qemu-*.txt"))
    assert files, path
    for file in files:
        values = {key: int(value, 16) for key, value in
                  (line.split("=", 1) for line in file.read_text().splitlines() if "=" in line)}
        assert values["mmfr4.trap"] == 0 and (values["mmfr4"] >> 40 & 15) == 0, file
        for name in ("local", "ish"):
            key = "tlbi_reserved_rt_" + name
            assert values[key] == 10 and values[key + ".trap"] == 0, (file, key)
        assert values["tlbi.reserved_rt_trap"] == 0, file
        assert values["tlbi.reserved_rt_lookup_trap"] == 0x26, file
    print(f"QEMU observed the XZR-compatible reserved-register outcome on {len(files)} CPU models")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aarchmrs")
    parser.add_argument("sysreg_xml")
    parser.add_argument("compiled", type=argparse.FileType("r", encoding="utf-8-sig"))
    parser.add_argument("--qemu", type=pathlib.Path)
    args = parser.parse_args()
    rt_rules = dict(read_rt_rules(args.sysreg_xml, read_selectors(args.aarchmrs)))
    widths, constrained, deliveries, masks = {}, {}, {}, {}
    bindings = None
    for tag, *row in csv.reader(args.compiled):
        if tag == "width":
            physical, virtual_bits, accepted = map(int, row)
            key = physical, virtual_bits
            assert key not in widths
            widths[key] = bool(accepted)
        elif tag == "rt":
            word = int(row[0], 16)
            assert word not in constrained
            constrained[word] = tuple(bool(int(value)) for value in row[1:])
        elif tag == "delivery":
            physical, virtual_bits, case = map(int, row[:3])
            operand = int(row[3], 16)
            scope, domain, mask = row[4], int(row[5]), int(row[6], 16)
            key = physical, virtual_bits, case, operand
            assert key not in deliveries
            deliveries[key] = scope, domain, mask
            assert masks.setdefault((scope, bool(domain)), mask) == mask, key
        elif tag == "bindings":
            assert bindings is None
            bindings = int(row[0])
        else:
            raise ValueError(f"Unknown observation {tag}")
    assert bindings == 11
    assert constrained == rt_rules
    assert widths == {key: admissible_widths(*key) for key in product(range(32), repeat=2)}
    assert set(deliveries) == {
        (physical, virtual_bits, case, operand)
        for (physical, virtual_bits), case, operand in product(
            (key for key, supported in widths.items() if supported),
            range(18), range(0xabc0, 0xabe0))
    }
    for key, (scope, domain, _) in deliveries.items():
        assert (scope, domain) == reference(*key), key
    recipient_count = check_recipient_masks(masks)
    ordering_count = check_maintenance_order(deliveries)
    print(f"Verified {len(widths)} width encodings, {len(constrained)} Rt cases, "
          f"{len(deliveries)} delivery cases and {bindings} executable guest bindings")
    print(f"Z3 verified {recipient_count} recipient predicates and "
          f"{ordering_count} two-PE completion obligations")
    if args.qemu:
        check_qemu(args.qemu)


if __name__ == "__main__":
    main()
