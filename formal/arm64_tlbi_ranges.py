#!/usr/bin/env python3
"""Verify compiled AArch64 TLBI operand ranges against the Arm ASL layout."""

import argparse
import csv
import pathlib
import re
import tarfile
import xml.etree.ElementTree as ET
from itertools import product

import z3

from arm64_tlbi_contracts import archive_member


PAIR = 1 << 22
RVA = 0xd5088220
RIPA = 0xd50c8040
MASK56 = (1 << 56) - 1
BASES = (1, 0x201, 0x20000, (1 << 35) - 1, (1 << 36) - 1, 1 << 36,
         (1 << 43) - 2, (1 << 44) - 1)
GPT_BASES = (0, 1, 3, 0x200, 0x210, 1 << 20, 1 << 39, 1 << 40, (1 << 44) - 1,
             0x30000000000)


def spec_range_facts(isa, registers):
    with tarfile.open(isa) as archive:
        shared = ET.parse(archive_member(archive, "/shared_pseudocode.xml"))
    helpers = {node.attrib["name"].rsplit("/", 1)[-1]: "".join(node.itertext())
               for node in shared.iter("ps") if "name" in node.attrib}
    scalar = helpers["TLBIRange"]
    paired = helpers["TLBIPRange"]
    assert "start_address[55:tg_bits] = Xt[107:64+(tg_bits-12)]" in paired
    fields = {}
    for name in ("tg", "scale", "num"):
        pattern = rf"\blet {name}\s*:[^=]+=\s*(?:UInt\()?Xt\[(\d+):(\d+)\]"
        high, low = map(int, re.search(pattern, scalar).groups())
        assert re.search(pattern, paired).groups() == (str(high), str(low))
        fields[name] = (high, low)
    step = re.search(r"\(num\+1\) << \((\d+)\*scale \+ (\d+) \+ tg_bits\)", scalar)
    shift_factors = tuple(map(int, step.groups()))
    assert step[0] in paired
    granules = {int(option, 2): int(bits) for option, bits in re.findall(
        r"when '([01]{2})' => return (\d+)", helpers["TGBits"])}
    assert set(granules) == {1, 2, 3}
    asl_sizes = {int(option, 2): int(bits) for option, bits in re.findall(
        r"when '([01]{4})' => range_bits = (\d+)", helpers["AArch64_TLBI_RPA"])}
    constants = next("".join(node.itertext()) for node in shared.iter("ps")
                     if node.find(".//anchor[@link='global_FINAL_LEVEL']") is not None)
    final_level = int(re.search(r"FINAL_LEVEL : integer = (\d+)", constants)[1])
    assert "if d128 == '1' then 4 else 3" in helpers["TranslationSize"]

    with tarfile.open(registers) as archive:
        sysreg = ET.parse(archive_member(archive, "/AArch64-tlbi-rvae1is.xml")).getroot()
        pair_reg = ET.parse(archive_member(archive, "/AArch64-tlbip-rvae1is.xml")).getroot()
        gpt_layouts = []
        for operation in ("rpaos", "rpalos"):
            register = ET.parse(archive_member(archive, f"/AArch64-tlbi-{operation}.xml"))
            size_field = register.find(".//field[field_name='SIZE']")
            bounds = tuple(int(size_field.findtext(f"field_{end}sb")) for end in ("m", "l"))
            sizes = {}
            for entry in size_field.iter("field_value_instance"):
                value = int(entry.findtext("field_value"), 2)
                length, unit = re.fullmatch(r"(\d+)([KMG])B\.",
                                            entry.findtext("field_value_description/para")).groups()
                sizes[value] = (int(length) << {"K": 10, "M": 20, "G": 30}[unit]).bit_length() - 1
            gpt_layouts.append((bounds, sizes))
        assert gpt_layouts[0] == gpt_layouts[1]
        size_bounds, sizes = gpt_layouts[0]
        assert size_bounds == (48, 44) and sizes == asl_sizes
    paired_hint = pair_reg.find(".//field[field_name='TTL']")
    assert "The TTL hint indicates level 1." in "".join(paired_hint.itertext())
    assert "FEAT_LPA2" not in "".join(paired_hint.itertext())
    assert any("For 128-bit translation table entry, the range of addresses invalidated is UNPREDICTABLE"
               in "".join(p.itertext()) for p in pair_reg.iter("para"))
    parents = {child: parent for parent in sysreg.iter() for child in parent}
    (paragraph,) = [p for p in sysreg.iter("para") if
                    "range of addresses invalidated is UNPREDICTABLE" in "".join(p.itertext())]
    text = " ".join(" ".join(parents[parents[paragraph]].itertext()).split())
    clauses = re.findall(r"For the (4|16|64)K translation granule:(.*?)(?=For the|If FEAT_XS)", text)
    alignment = {}
    for granule, conditions in clauses:
        for ttl, high in re.findall(r"TTL==([01]{2}) and BaseADDR\[(\d+):\d+\]", conditions):
            alignment[int(granule) * 1024, int(ttl, 2)] = int(high) + 1
    assert len(alignment) == 5
    return fields, shift_factors, granules, alignment, sizes, final_level, size_bounds


def field(operand, bounds):
    high, low = bounds
    return operand >> low & ((1 << (high - low + 1)) - 1)


def reference_address(word, flags, operand, facts):
    fields, (scale_factor, bias), granules, alignment, _, final_level, _ = facts
    tg, scale, num = (field(operand, fields[name]) for name in ("tg", "scale", "num"))
    if tg == 0:
        return "none", 0, 0
    bits = granules[tg]
    count = (num + 1) * 2 ** (scale_factor * scale + bias)
    granule_size = 2 ** bits
    ttl = field(operand, (38, 37))
    lpa2, large, lva3, tlbid = (bool(flags >> bit & 1) for bit in range(4))
    if word & PAIR:
        start = field(operand, (107, 64 + bits - 12)) * granule_size
        hint_selects_128 = not (tlbid and field(operand, (32, 32)))
        align = bits + (final_level - ttl) * (bits - 4) if hint_selects_128 and ttl else bits
        barriers = (55,)
    else:
        signed = int.from_bytes((field(operand, (36, 0)) << 3).to_bytes(5, "big"),
                                "big", signed=True) // 8
        start = signed * (2 ** (16 if lpa2 and large else bits))
        align = alignment.get((granule_size, ttl), bits)
        barriers = (56, 52) if lva3 else (52,)
    if start % (2 ** align):
        return "alignment", start & MASK56, align
    end = start + count * granule_size
    for boundary in barriers:
        if (start // 2 ** boundary) % 2 != (end // 2 ** boundary) % 2:
            end = (start // 2 ** boundary + 1) * 2 ** boundary - 1
            break
    start, end = start & MASK56, end & MASK56
    return ("range", start, end) if start < end else ("none", 0, 0)


def reference_gpt(pa_bits, pgs, d128, operand, facts):
    sizes = facts[4]
    size = field(operand, facts[6])
    granule_page_bits = {0: 12, 1: 16, 2: 14}
    if size not in sizes or pgs not in granule_page_bits:
        return "none", 0, 0
    page_bits = granule_page_bits[pgs]
    base = field(operand, (39, page_bits - 12)) * 2 ** page_bits
    if d128 and pa_bits == 56:
        base += field(operand, (43, 40)) * 2 ** 52
    length = 2 ** max(page_bits, sizes[size])
    if base >= 2 ** pa_bits or base % length:
        return "none", 0, 0
    return "range", base, min(base + length, 2 ** pa_bits)


def expected_address_keys():
    for word, tg, scale, ttl in product((RVA, RIPA, RVA | PAIR, RIPA | PAIR), range(4), range(4), range(4)):
        base_operand = (tg << 46) | (scale << 44) | (ttl << 37)
        yield from ((word, 0, base_operand | (num << 39)) for num in range(32))
        for flags, base in product(range(32), BASES):
            num = 31 if flags & 1 else 0
            if word & PAIR:
                el2_format_bit = (1 << 32) if flags & 16 else 0
                address_field = (base << 64) | el2_format_bit
            else:
                address_field = base & ((1 << 37) - 1)
            yield word, flags, base_operand | (num << 39) | address_field


def prove_lengths(address, facts):
    fields, (factor, bias), granules, *_ = facts
    num = z3.Int("tlbi_num")
    solver = z3.Solver()
    solver.add(0 <= num, num < 32)
    for tg, scale in product(granules, range(4)):
        values = []
        for n in range(32):
            operand = (tg << fields["tg"][1]) | (scale << fields["scale"][1]) | (n << fields["num"][1])
            kind, start, end = address[RVA, 0, operand]
            assert kind == "range"
            values.append(z3.If(num == n, end - start, 0))
        expected = (num + 1) * 2 ** (factor * scale + bias + granules[tg])
        assert solver.check(z3.Sum(*values) != expected) == z3.unsat, (tg, scale)
    return len(granules) * 4


def check_ordering(boundary):
    kind, start, end = boundary
    assert kind == "range"
    invalidate, publish, acquire, lookup = z3.Ints("range_invalidate range_publish range_acquire range_lookup")
    solver = z3.Solver()
    solver.add(publish < acquire, acquire < lookup)
    for address, stale_possible in [
        (0xc0000000, True), (0xc0001000, False),
        (0xc0002000, False), (0xc0003000, True),
    ]:
        # A PE with an old cached translation observes publication after
        # the maintenance barrier. An in-range entry's invalidation must
        # precede the publication. The lookup is after acquisition and ISB.
        completed = [invalidate < publish] if start <= address < end else []
        assert solver.check(lookup < invalidate, *completed) == (
            z3.sat if stale_possible else z3.unsat), hex(address)
    return 4


def check_qemu(path, boundary):
    files = sorted(path.glob("tlbi-range-boundary-qemu-*.txt"))
    assert files and boundary == ("range", 0xc0001000, 0xc0003000)
    for file in files:
        values = {key: int(value, 16) for key, value in
                  (line.split("=", 1) for line in file.read_text().splitlines() if "=" in line)}
        assert values["range.trap"] == 0, file
        assert [values[f"range.page{i}.trap"] for i in range(4)] == [0, 0x26, 0x26, 0], file
        assert [values[f"range.page{i}.value"] for i in (0, 3)] == [0x34, 0x78], file
    print(f"QEMU matched the compiled half-open range on {len(files)} CPU models")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("isa_xml")
    parser.add_argument("sysreg_xml")
    parser.add_argument("compiled", type=argparse.FileType("r", encoding="utf-8-sig"))
    parser.add_argument("--qemu", type=pathlib.Path)
    args = parser.parse_args()
    facts = spec_range_facts(args.isa_xml, args.sysreg_xml)
    address, gpt = {}, {}
    emulator, boundary = None, None
    for tag, *row in csv.reader(args.compiled):
        *keys, kind, start, end = row
        result = kind, int(start, 16), int(end, 16)
        if tag == "address":
            word, flags, operand = int(keys[0], 16), int(keys[1]), int(keys[2], 16)
            key = word, flags, operand
            assert key not in address
            address[key] = result
            assert result == reference_address(*key, facts), (hex(word), flags, hex(operand), result)
        elif tag == "gpt":
            key = (*map(int, keys[:3]), int(keys[3], 16))
            assert key not in gpt
            gpt[key] = result
            assert result == reference_gpt(*key, facts), (key, result)
        elif tag == "qemu":
            assert emulator is None and int(keys[0], 16) == 0x6000000c0000
            emulator = result
        elif tag == "boundary":
            assert boundary is None and int(keys[0], 16) == 0x4000000c0001
            boundary = result
        else:
            raise ValueError(f"Unknown observation {tag}")
    assert set(address) == set(expected_address_keys())
    assert set(gpt) == {
        (pa_bits, pgs, d128, base | (size << 44))
        for pa_bits, pgs, d128, size, base in product(
            (32, 48, 52, 56), range(4), range(2), range(32), GPT_BASES)
    }
    assert emulator == ("range", 0xc0000000, 0xc0800000)
    assert boundary == ("range", 0xc0001000, 0xc0003000)
    length_proofs = prove_lengths(address, facts)
    order_proofs = check_ordering(boundary)
    print(f"Verified {len(address)} scalar and paired address ranges and {len(gpt)} GPT ranges")
    print(f"Z3 verified {length_proofs} length families and {order_proofs} boundary ordering obligations")
    if args.qemu:
        check_qemu(args.qemu, boundary)


if __name__ == "__main__":
    main()
