#!/usr/bin/env python3
"""Verify A64 translation-cache mutations and nXS completion witnesses."""

import argparse
import csv
import pathlib
import re
import tarfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from itertools import product

import z3

from arm64_tlbi_contracts import PAIR, archive_member, read_selectors


CASES = {
    "all": "All", "asid": "Asid",
    "va": "Va", "va_nxs": "Va", "va_fnxs": "Va", "va_unbanked": "Va",
    "va_level": "Va", "va_last": "Va", "va_reserved_ttl": "Va", "va_lpa2_ttl": "Va",
    "vaa": "VaAllAsids", "pair_va": "Va", "pair_va_d64": "Va",
    "range_va": "RangeVa", "range_va_last": "RangeVa", "range_vaa": "RangeVaAllAsids",
    "range_va_zero_tg": "RangeVa", "range_va_no_effect": "RangeVa", "range_pair_va": "RangeVa",
    "ipa": "Ipa", "ipa_high": "Ipa", "ipa_last": "Ipa", "ipa_ns_secure": "Ipa",
    "range_ipa": "RangeIpa", "range_ipa_last": "RangeIpa",
    "vmall": "VmAll", "vmalls12": "VmAllStages", "vmalls12_fallback": "VmAllStages",
    "dirty": "VmDirtyStage2", "gpt_all": "GptAll", "gpt_range": "GptRange", "gpt_last": "GptRange",
}


def xml_text(node):
    return " ".join(" ".join(node.itertext()).split())


def hint_rule(document, word):
    field = document.find(".//field[field_name='TTL']")
    if field is None:
        return None
    bounds = int(field.findtext("field_msb")), int(field.findtext("field_lsb"))
    assert bounds in ((38, 37), (47, 44)), hex(word)
    if bounds == (47, 44):
        assert field.findtext("fields_condition") == "When FEAT_TTL is implemented"
        assert any(n.findtext("field_lsb") == "44" and
                   n.findtext("fields_condition") == "Otherwise" and "RES0" in xml_text(n)
                   for n in document.iter("field"))
    p = xml_text(field)
    paired = bool(word & PAIR)
    assert ("If FEAT_LPA2 is" in p) == (not paired)
    ranged = bounds == (38, 37)
    reserved, requires_lpa2 = set(), set()
    for row in field.iter("field_value_instance"):
        encoded = row.findtext("field_value")[2:]
        description = xml_text(row.find("field_value_description"))
        if ranged:
            if "using any level" in description:
                reserved.add(int(encoded, 2))
            elif "FEAT_LPA2" in description:
                assert "16KB" in description and "treat this field as 0b00" in description
                requires_lpa2.add(int(encoded, 2))
        elif "No information supplied" in description:
            reserved.update(range(4))
        else:
            granule = int(encoded[:2], 2)
            for level, note in re.findall(r"0b([01]{2})\s*:\s*(.*?)(?=0b[01]{2}\s*:|$)", description):
                hint = (granule << 2) | int(level, 2)
                if "Otherwise, treat" in note:
                    assert "If FEAT_LPA2 is implemented" in note
                    requires_lpa2.add(hint)
                elif note.startswith("Reserved."):
                    reserved.add(hint)
    assert reserved
    assert (not paired) == bool(requires_lpa2)
    if paired:
        width_rule = "TTL" if ranged else "TTL[3:2]"
        text = xml_text(document)
        assert all(f"TTL64 is {bit} and {width_rule} is 0b00 or treated as 0b00" in text
                   for bit in (0, 1))
    else:
        width_rule = "TTL" if ranged else "TTL[3:2]"
        assert f"if {width_rule} is 0b00" in xml_text(document)
    if ranged:
        assert "Non-leaf-level entries in the range up to but not including" in p
        assert "Leaf-level entries in the range that match" in p
    return ranged, paired, frozenset(reserved), frozenset(requires_lpa2)


def documented_rules(sysreg_path, selectors):
    seen = {}
    qualifiers, hints = {}, {}
    with tarfile.open(sysreg_path) as archive:
        for word, (mnemonic, token, _) in selectors.items():
            path = f"/AArch64-{mnemonic.lower()}-{token.removesuffix('NXS').lower()}.xml"
            if path not in seen:
                root = ET.parse(archive_member(archive, path)).getroot()
                text = "\n".join("".join(node.itertext()) for node in root.findall(".//pstext"))
                seen[path] = "TLBILevel_Last" in text, hint_rule(root, word)
            qualifiers[word], rule = seen[path]
            if rule is not None:
                hints[word] = rule
    return qualifiers, hints


def read_cache_effects(rows):
    qualifiers, forms, entries, hints = {}, {}, {}, {}
    for tag, *row in csv.reader(rows):
        if tag == "qualifier":
            word = int(row[0], 16)
            assert word not in qualifiers
            qualifiers[word] = bool(int(row[1]))
        elif tag == "form":
            label, word, operand, operation, completion = row
            assert label not in forms
            forms[label] = (int(word, 16), int(operand, 16), operation, completion)
        elif tag == "entry":
            label, *values = row
            *arguments, effect = map(int, values)
            key = (label, *arguments)
            assert key not in entries
            entries[key] = effect
        elif tag == "hint":
            word, profile, hint, mask = row
            key = int(word, 16), int(profile), int(hint)
            assert key not in hints
            hints[key] = int(mask, 16)
        else:
            raise ValueError(f"Unknown observation {tag}")
    return qualifiers, forms, entries, hints


HINT_SHAPES = tuple(product(range(1, 4), (64, 128), range(-1, 4), (False, True)))


@lru_cache(maxsize=None)
def reference_hint_mask(rule, last, profile, hint):
    ranged, paired, reserved, lpa2_needed = rule
    ttl_implemented, lpa2, tlbid, ttl64 = [bool(profile & (1 << bit)) for bit in range(4)]
    if ranged:
        tg, bits = divmod(hint, 4)
        if tg == 0:
            return 0
        unqualified = bits in reserved or (tg == 2 and not lpa2 and bits in lpa2_needed)
        raw_width = bits != 0
    else:
        bits = hint if ttl_implemented else 0
        tg = bits >> 2
        unqualified = bits in reserved or (not lpa2 and bits in lpa2_needed)
        raw_width = tg != 0
    width = 128 if paired and not (ttl64 and tlbid) else 64
    both_widths = unqualified if paired else not raw_width
    accepted_widths = {64, 128} if both_widths else {width}
    mask = 0
    for index, (granule, descriptor, level, table) in enumerate(HINT_SHAPES):
        if (table and last) or descriptor not in accepted_widths:
            continue
        if (ranged or not unqualified) and tg != granule:
            continue
        target = bits & 3
        if unqualified or (level < target if ranged and table else target == level):
            mask |= 1 << index
    return mask


def reference_effect(label, stage, tags, location, shape, owner, flags):
    operation = CASES[label]
    table = shape in (4, 5)
    if operation == "GptAll":
        return 5
    if operation == "GptRange":
        return 5 if location != 4 and shape != 2 and (label != "gpt_last" or not table) else 0
    if label in ("va_nxs", "va_fnxs") and flags == 1:
        return 0
    if operation == "All":
        return int(owner in (2, 3))
    expected_owner = {"va_unbanked": 2, "ipa_ns_secure": 4}.get(label, 0)
    if owner != expected_owner:
        return 0
    if operation == "VmDirtyStage2":
        return 2 if stage in (1, 2) and tags != 3 else 0
    if label == "vmalls12":
        return int(tags != 3)
    if label == "vmalls12_fallback":
        return int(stage != 1 and tags == 4)
    if operation in ("Ipa", "RangeIpa"):
        if stage != 1 or tags == 3:
            return 0
    elif stage == 1 or (tags != 4 if label == "va_unbanked" else tags not in (0, 1, 2)):
        return 0
    if operation == "Asid":
        return int(tags == 1)
    if label == "vmall":
        return 1
    if operation in ("Va", "RangeVa") and label != "va_unbanked" and tags == 2:
        return 0
    if label.endswith("_last") and table:
        return 0
    if label in ("range_va_zero_tg", "range_va_no_effect"):
        return 0
    if operation.startswith("Range"):
        allowed_shapes = (1,) if label == "range_pair_va" else (0, 4)
        return int(location in (0, 1, 3) and shape in allowed_shapes)
    if location not in ((4,) if label == "ipa_high" else (0, 3)):
        return 0
    allowed_shapes = {
        "va_level": (0, 5),
        "va_reserved_ttl": (0, 2, 3, 4, 5, 6),
        "va_lpa2_ttl": (6,),
        "pair_va": (1,),
        "pair_va_d64": (0, 5),
    }
    return int(shape in allowed_shapes.get(label, range(7)))


def check_ordering(entries, forms):
    publish, acquire, invalidate, lookup, inflight = z3.Ints(
        "tlbi_publish tlbi_acquire tlbi_invalidate tlbi_lookup tlbi_inflight")
    solver = z3.Solver()
    solver.add(publish < acquire, acquire < lookup)
    # PE1 held the initial translation before PE0 performed TLBI. The
    # publication is released after DSB and acquired before PE1's next
    # lookup. This model has no speculative page walks.
    for form, flags, stale, late in [
        ("va", 1, False, False),
        ("va_nxs", 1, True, True),
        ("va_nxs", 3, False, True),
        ("va_nxs", 0, False, False),
        ("va_fnxs", 1, True, True),
        ("va_fnxs", 3, False, True),
        ("va_fnxs", 0, False, False),
    ]:
        evicted = entries[form, 0, 1, 0, 0, 0, flags] == 1
        if evicted:
            stale_access = [invalidate < publish, lookup < invalidate]
        else:
            stale_access = []
        assert solver.check(*stale_access) == (z3.sat if stale else z3.unsat), (form, flags)
        requires_drain = forms[form][-1] == "All" or not (flags & 1)
        completion = [inflight <= publish] if requires_drain else []
        assert solver.check(*completion, publish < inflight) == (
            z3.sat if late else z3.unsat), (form, flags)
    print("Z3 verified 14 lookup and completion obligations for ordinary, nXS and FnXS")


def hint_evicts(hints, word, profile, hint, shape):
    return bool(hints[word, profile, hint] & (1 << HINT_SHAPES.index(shape)))


def check_hint_ordering(hints):
    scalar = 0xd5088320
    paired = scalar | PAIR
    leaf = (1, 64, 3, False)
    invalidate, dsb_complete, publish, acquire, lookup = z3.Ints(
        "hint_invalidate hint_dsb hint_publish hint_acquire hint_lookup")
    solver = z3.Solver()
    solver.add(invalidate <= dsb_complete, dsb_complete < publish, publish < acquire, acquire < lookup)
    cases = (
        (scalar, 0, 6, leaf, False),         # Field is RES0.
        (scalar, 1, 7, leaf, False),         # 4 KiB level 3, matching.
        (scalar, 1, 6, leaf, True),          # 4 KiB level 2, mismatching.
        (scalar, 1, 8, leaf, False),         # Reserved 16 KiB level 0.
        (paired, 5, 8, leaf, False),         # Reserved hint affects both widths.
        (paired, 13, 8, (1, 128, 3, False), False),
        (paired, 1, 4, (1, 128, 0, False), False),  # Level 0 works without LPA2.
        (paired, 1, 4, (1, 128, 1, False), True),
        (0xd5488220, 1, 9, (2, 128, 1, False), False),
        (0xd5488220, 1, 9, (2, 128, 2, False), True),
    )
    for word, profile, hint, shape, stale in cases:
        # If evicted, a consumer can only use the pre-existing translation
        # before the invalidation. An unmatched entry survives the DSB.
        constraints = [lookup < invalidate] if hint_evicts(hints, word, profile, hint, shape) else []
        assert solver.check(*constraints) == (z3.sat if stale else z3.unsat)
    print(f"Z3 verified {len(cases)} level-hint ordering obligations")


def check_qemu_hints(path, hints):
    files = sorted(path.glob("tlbi-ttl-qemu-*.txt"))
    assert files, path
    expected_cases = unsupported = broader = 0
    scalar = 0xd5088320
    leaf = (1, 64, 3, False)
    for file in files:
        values = {key: int(value, 16) for key, value in
                  (line.split("=", 1) for line in file.read_text().splitlines() if line.startswith("ttl."))}
        profile = values["ttl.feature"]
        assert profile in (0, 1)
        unsupported += not profile
        for label, hint in (("none", 0), ("level3", 7), ("level2", 6), ("reserved", 8)):
            evicts = hint_evicts(hints, scalar, profile, hint, leaf)
            observed = values[f"ttl.{label}"]
            if evicts:
                assert observed == 0x26, (file, label, observed)
                expected_cases += 1
            else:
                # The mismatching hint is not required to evict the entry
                # by Arm. QEMU TCG can invalidate it by address anyway.
                assert observed in (0, 0x26), (file, label, observed)
                broader += observed == 0x26
    print(f"QEMU matched {expected_cases} compiled address invalidations on {len(files)} CPUs "
          f"({unsupported} without FEAT_TTL) and observed {broader} broader evictions")


def check_qemu(path):
    files = sorted(path.glob("tlbi-entry-qemu-*.txt"))
    assert files, path
    ranges = 0
    for file in files:
        values = {key: int(value, 16) for key, value in
                  (line.split("=", 1) for line in file.read_text().splitlines() if "=" in line)}
        assert values["tlbi.neighbor_before"] == 0x78, file
        assert values["tlbi.single_selected_trap"] == 0x26, file
        assert values["tlbi.single_neighbor_trap"] in (0, 0x26), file
        if values["tlbi.single_neighbor_trap"] == 0:
            assert values["tlbi.single_neighbor"] == 0x78, file
        if values["isar0"] >> 52 & 15 >= 2:
            assert values["tlbi.range_instruction_trap"] == 0, file
            assert values["tlbi.range_first_trap"] == values["tlbi.range_second_trap"] == 0x26, file
            ranges += 1
        else:
            assert "tlbi.range_instruction_trap" not in values, file
    print(f"QEMU observed selected-address invalidation on {len(files)} CPUs and range invalidation on {ranges}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aarchmrs")
    parser.add_argument("sysreg_xml")
    parser.add_argument("compiled", type=argparse.FileType("r", encoding="utf-8-sig"))
    parser.add_argument("--qemu", type=pathlib.Path)
    args = parser.parse_args()
    selectors = read_selectors(args.aarchmrs)
    qualifiers, forms, entries, hints = read_cache_effects(args.compiled)
    registered, hint_rules = documented_rules(args.sysreg_xml, selectors)
    assert qualifiers == registered
    assert set(forms) == set(CASES)
    for name, (word, _, operation, completion) in forms.items():
        assert operation == CASES[name] and word & ~31 in selectors, name
        assert qualifiers[word & ~31] == name.endswith("_last"), name
        assert completion == ("XsZero" if name in ("va_nxs", "va_fnxs") else "All"), name
    expected_keys = set(product(CASES, range(3), range(5), range(5), range(7), range(6), range(4)))
    assert set(entries) == expected_keys
    for key, effect in entries.items():
        assert effect == reference_effect(*key), (key, effect, reference_effect(*key))
    print(f"Verified {len(qualifiers)} level qualifiers and {len(entries)} cache mutation cases")
    assert hints.keys() == set(product(hint_rules, range(16), range(16)))
    for (word, profile, hint), mask in hints.items():
        expected = reference_hint_mask(hint_rules[word], qualifiers[word], profile, hint)
        assert mask == expected, (hex(word), profile, hint, hex(mask), hex(expected))
    print(f"Verified {len(hint_rules)} level-hint forms and {len(hints) * len(HINT_SHAPES)} cache shapes")
    check_ordering(entries, forms)
    check_hint_ordering(hints)
    if args.qemu:
        check_qemu(args.qemu)
        check_qemu_hints(args.qemu, hints)


if __name__ == "__main__":
    main()
