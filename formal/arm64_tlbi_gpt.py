#!/usr/bin/env python3
"""Check compiled PA invalidation effects and ordering against Arm RME and SMMUv3."""

import argparse
import csv
import pathlib
import re
import tarfile
import unicodedata
import xml.etree.ElementTree as ET
from itertools import product

import z3
from pypdf import PdfReader

from arm64_tlbi_contracts import archive_member
from arm64_tlbi_ranges import spec_range_facts


NAMES = ("paall", "paallos", "rpaos", "rpalos")
BASES = (0, 0x40400000)
BLOCKS = ((0, 12, 0, False), (0x1000, 12, 0, False), (0, 12, 0, True),
          (0x1000, 21, 2, False), (0x40000000, 16, 1, False))


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


def read_rules(isa, registers, rme, smmu):
    _, _, _, _, sizes, _, size_bounds = spec_range_facts(isa, registers)
    rme_pages = PdfReader(rme).pages
    gpt_operations = normalized(rme_pages[42].extract_text() + rme_pages[43].extract_text())
    assert all(phrase in gpt_operations for phrase in (
        "next-level address of those level 2 Table descriptors",
        "applies to any TLB entry derived from GPC configuration register fields",
        "always behave as though they are issued without an nXS qualifier",
        "over-invalidation is permitted",
    ))
    smmu_pages = PdfReader(smmu).pages
    support, ordering, root_id = [normalized(smmu_pages[i].extract_text()) for i in (123, 159, 565)]
    assert all(phrase in support for phrase in ("TLBI *PA* instructions from PEs that are executing in EL3",
                                                "Outer Shareable", "regardless of the values"))
    assert all(phrase in ordering for phrase in ("CMD_SYNC guarantees that no Events relating to GPT",
        "errors reported in the SMMU_ROOT_GPF_FARor SMMU_ROOT_GPT_CFG_FARregisters",
        "are already observable"))
    root_mask = sum(1 << int(re.search(rf"{name}, bit \[(\d+)\]", root_id)[1])
                    for name in ("ROOT_IMPL", "BGPTM"))
    forms = {}
    with tarfile.open(registers) as archive:
        gpccr = ET.parse(archive_member(archive, "/AArch64-gpccr_el3.xml"))
        pgs = gpccr.find(".//field[field_name='PGS']")
        for name in NAMES:
            reg = ET.parse(archive_member(archive, f"/AArch64-tlbi-{name}.xml"))
            operands = {e.attrib["n"]: int(e.attrib["v"], 2) for e in reg.iter("enc")}
            encoding = (0xd5080000 | operands["op1"] << 16 | operands["CRn"] << 12
                        | operands["CRm"] << 8 | operands["op2"] << 5)
            description = normalized("".join(reg.find(".//reg_purpose").itertext()))
            if is_range := ("range-based" in description):
                description += normalized("".join(reg.find(".//field[field_name='SIZE']").itertext()))
                assert "different values at the broadcasting PE and receiving PE" in description
                assert "If SIZE is a reserved value" in description
            forms[encoding | (0 if is_range else 31)] = (
                is_range, "Outer Shareable domain" in description, "final level" in description)
        granules = {}
        for value in pgs.iter("field_value_instance"):
            size = re.search(r"(\d+)\s*KB", normalized("".join(value.itertext())), re.I)
            if size:
                granules[int(value.findtext("field_value"), 2)] = (int(size[1]) << 10).bit_length() - 1
    assert size_bounds == (48, 44) and len(granules) == 3 and root_mask == 3
    return forms, granules, sizes, root_mask


def required_effect(key, rules):
    word, base_index, sender, size, receiver, topology, root_id = key
    forms, granules, sizes, root_mask = rules
    is_range, outer, final = forms[word]
    base = BASES[base_index]
    valid = True
    covered = 0x1f
    if is_range:
        valid = sender in granules and size in sizes
        if valid:
            length = 2 ** max(granules[sender], sizes[size])
            valid = base % length == 0
            covered = 0
            for slot, (offset, bits, tag, table) in enumerate(BLOCKS):
                first = (base + offset) // 2 ** bits * 2 ** bits
                if (max(base, first) < min(base + length, first + 2 ** bits)
                        and not (table and final) and (receiver != 4 or tag == sender)):
                    covered |= 1 << slot
    same_pgs = not is_range or receiver in (sender, 4)
    pe = valid and (topology == 0 or (outer and topology >= 2 and same_pgs))
    device = valid and outer and topology >= 2 and same_pgs and root_id & root_mask == root_mask
    cache = covered | covered << 5 | (0 if is_range else (1 << 10 | 1 << 12))
    sources = covered | (0 if is_range else 1 << 5)
    # Each source has the two distinct reporting deadlines after an ordinary OSH DSB.
    deadlines = sum(3 << (2 * slot) for slot in range(6) if sources >> slot & 1)
    return pe, cache if pe else 0, device, cache if device else 0, deadlines if device else 0


def check_ordering(rows):
    paall, paallos, rpaos, rpalos = (0xd50e879f, 0xd50e819f, 0xd50e8460, 0xd50e84e0)
    snapshots = {
        "broadcast": rows[rpaos, 1, 0, 0, 0, 3, 3],
        "local": rows[paall, 1, 0, 0, 0, 3, 3],
        "leaf": rows[rpalos, 1, 0, 0, 0, 3, 3],
        "no_capability": rows[paallos, 1, 0, 0, 0, 3, 1],
        "all": rows[paallos, 1, 0, 0, 0, 3, 3],
        "other_pgs": rows[rpaos, 1, 0, 0, 1, 3, 3],
        "reserved": rows[rpaos, 1, 0, 16, 0, 3, 3],
    }
    evicted, old_access, dsb, publish, acquire, lookup, sync, root, event = z3.Ints(
        "gpt_evict gpt_old_access gpt_dsb gpt_publish gpt_acquire gpt_lookup gpt_sync gpt_root gpt_event")
    timeline = [dsb < publish, publish < acquire, acquire < lookup, acquire < sync,
                old_access < root, old_access < event]
    solver = z3.Solver()
    solver.add(*timeline)
    obligations = 0
    for name, slot, needed in (("broadcast", 0, True), ("broadcast", 1, False),
                               ("broadcast", 2, True), ("leaf", 2, False),
                               ("local", 0, False), ("other_pgs", 0, False), ("reserved", 0, False)):
        # A published invalidation prevents a later synchronized lookup using an evicted entry.
        edges = [evicted <= dsb] if snapshots[name][1] >> slot & 1 else []
        assert solver.check(lookup < evicted, *edges) == (z3.unsat if needed else z3.sat)
        obligations += 1
    for name, slot, fence, needed in (("broadcast", 0, 0, True), ("leaf", 2, 0, False),
                                     ("all", 5, 0, True), ("no_capability", 0, 0, False),
                                     ("broadcast", 0, 1, False), ("broadcast", 0, 2, False),
                                     ("broadcast", 0, 3, False), ("broadcast", 0, 4, False),
                                     ("broadcast", 1, 0, False), ("other_pgs", 0, 0, False)):
        bit = 12 * fence + 2 * slot
        deadlines = snapshots[name][4]
        root_edges = [old_access <= dsb, root <= dsb] if deadlines >> bit & 1 else []
        event_edges = [old_access <= dsb, event <= sync] if deadlines >> (bit + 1) & 1 else []
        expected = z3.unsat if needed else z3.sat
        assert solver.check(dsb < root, *root_edges) == expected, (name, slot, fence, "root")
        assert solver.check(sync < event, *event_edges) == expected, (name, slot, fence, "event")
        if needed:
            assert solver.check(dsb < event, *event_edges) == z3.sat
            obligations += 1
        obligations += 2
    return obligations


def check_qemu(path, rows):
    words = (0, 0xd50e879f, 0xd50e819f, 0xd50e8460, 0xd50e84e0, 0xd50e8460)
    extra_evictions = 0
    for mode, word in enumerate(words):
        path_to_log = path / f"tlbi-gpt-qemu-{mode}.txt"
        data = dict((key, int(value, 16)) for key, value in
                    (line.split("=", 1) for line in path_to_log.read_text().splitlines() if "=" in line))
        assert data["config"] == mode
        for page, before in enumerate((0x55, 0x77)):
            assert data[f"warm{page}"] == data[f"peer.warm{page}"] == before
            assert data[f"warm{page}.esr"] == 0
            for who, topology in (("issuer", 0), ("peer", 3)):
                mode_sets = ((False, False), (True, False), (True, True),
                             (True, True), (True, True), (True, True))
                traps = mode_sets[mode][int(who == "peer")]
                assert (data[f"{who}{page}"], data[f"{who}{page}.esr"]) == (
                    (0, 0x96000028) if traps else (before, 0))
                required = bool(word and rows[word, 1, 0, 16 if mode == 5 else 0, 0, topology, 3][1] >> page & 1)
                assert not required or traps
                extra_evictions += int(traps and not required)
    print(f"QEMU matched all required PE effects across six runs and evicted {extra_evictions} additional translations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_xml")
    parser.add_argument("sysreg_xml")
    parser.add_argument("rme_pdf")
    parser.add_argument("smmu_pdf")
    parser.add_argument("compiled", type=argparse.FileType("r", encoding="utf-8-sig"))
    parser.add_argument("--qemu", type=pathlib.Path)
    args = parser.parse_args()
    rules = read_rules(args.isa_xml, args.sysreg_xml, args.rme_pdf, args.smmu_pdf)
    rows = {}
    for word, base, sender, size, receiver, topology, root_id, pe, cache, smmu, device, reports in csv.reader(args.compiled):
        key = (int(word, 16), *map(int, (base, sender, size, receiver, topology, root_id)))
        result = int(pe), int(cache, 16), int(smmu), int(device, 16), int(reports, 16)
        assert key not in rows and result == required_effect(key, rules), (key, result, required_effect(key, rules))
        rows[key] = result
    assert set(rows) == set(product(rules[0], range(2), range(4), range(32), range(5), range(4), range(8)))
    print(f"Verified {len(rows)} compiled combinations of GPT operands, PE/SMMU receipt, cache effects, and deadlines")
    print(f"Z3 verified {check_ordering(rows)} ordering and stale-access obligations")
    if args.qemu:
        check_qemu(args.qemu, rows)


if __name__ == "__main__":
    main()
