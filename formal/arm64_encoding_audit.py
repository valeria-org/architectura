"""Check A64 encoding-index rows against the actual decoder and checked lift."""

import argparse
import collections
import dataclasses
import json
import random
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET


@dataclasses.dataclass
class Encoding:
    key: str
    expected: tuple[str, ...]
    features: str
    selectors: list[tuple[int, int, bool]]
    fields: list[tuple[int, int]]

    def candidates(self, attempts):
        fixed_mask = fixed = 0
        excluded = []
        for mask, value, negative in self.selectors:
            if negative:
                excluded.append((mask, value))
            else:
                if (fixed ^ value) & (fixed_mask & mask):
                    raise ValueError(f"{self.key}: contradictory fixed bits")
                fixed |= value
                fixed_mask |= mask

        free = 0xffffffff ^ fixed_mask
        positions = [bit for bit in range(32) if free & (1 << bit)]
        if len(positions) <= 8:
            guesses = (sum(((ordinal >> index) & 1) << bit
                           for index, bit in enumerate(positions))
                       for ordinal in range(1 << len(positions)))
        else:
            rng = random.Random(self.key)
            # Start with quiet immediates and different general/vector registers,
            # including both even and naturally aligned register groups.
            seeds = [0, 0x00010440, 0x00020880, 0x00041082, 0x000c20c4,
                     0x001f03ff, 0x55555555, 0xaaaaaaaa, 0xffffffff]
            for hi, width in self.fields:
                if width <= 5:
                    low = hi + 1 - width
                    seeds.extend((value << low) | (0x00020880 & ~(((1 << width) - 1) << low))
                                 for value in (1, 2, 4, 8, 16, (1 << width) - 1)
                                 if value < (1 << width))
            guesses = iter(seeds + [rng.getrandbits(32) for _ in range(attempts)])
        candidates = {}
        for guess in guesses:
            word = fixed | (guess & free)
            if all(word & mask != value for mask, value in excluded):
                candidates[word] = None
        return list(candidates)


def selector(text, hi, width):
    """Convert an Arm index bit pattern into a positively or negatively matched mask."""
    text = re.sub(r"[()\s]", "", text).lower()
    if not text:
        return None
    negative = text.startswith("!=")
    bits = text.removeprefix("!=")
    if len(bits) != width or re.fullmatch(r"[01x]+", bits) is None:
        raise ValueError(f"unrecognized {width}-bit selector {text!r}")
    mask = value = 0
    for bit, symbol in zip(range(hi, hi - width, -1), bits):
        if symbol != "x":
            mask |= 1 << bit
            value |= int(symbol) << bit
    return mask, value, negative


def positions(box):
    return int(box.attrib["hibit"]), int(box.get("width", "1"))


def diagram_selectors(diagram):
    result = []
    for box in diagram.findall("box"):
        hi, width = positions(box)
        if constraint := box.get("constraint"):
            result.append(selector(constraint, hi, width))
            continue
        position = hi
        for cell in box.findall("c"):
            span = int(cell.get("colspan", "1"))
            if rule := selector(cell.text or "", position, span):
                result.append(rule)
            position -= span
        if position != hi - width:
            raise ValueError(f"incorrect XML diagram width for {box.attrib}")
    return result


def mnemonics(element, key="mnemonic"):
    return {entry.attrib["value"].upper() for entry in element.findall("docvars/docvar")
            if entry.get("key") == key and entry.get("value")}


def read_index(path, release):
    prefix = f"ISA_A64_xml_A_profile-{release}/"
    with tarfile.open(path) as archive:
        pages = {}
        for member in archive:
            name = member.name.removeprefix(prefix)
            if (member.name.startswith(prefix) and "/" not in name
                    and name.endswith(".xml") and member.isfile()):
                pages[name] = ET.fromstring(archive.extractfile(member).read())
    aliases = collections.defaultdict(set)
    for name, page in pages.items():
        target = page.find("aliasto")
        if target is not None and target.get("refiform"):
            aliases[target.attrib["refiform"]].update(mnemonics(page, "alias_mnemonic"))
    instructions = {}
    for name, page in pages.items():
        if page.get("type") == "instruction":
            for group in page.findall("classes/iclass"):
                base = mnemonics(group) or mnemonics(page)
                for encoding in group.findall("encoding"):
                    instructions[name, encoding.attrib["name"]] = mnemonics(encoding) or base
    duplicates = collections.Counter()
    for section in pages["encodingindex.xml"].findall("iclass_sect"):
        diagram = section.find("regdiagram")
        table = section.find("instructiontable")
        boxes = diagram.findall("box")
        fields = {box.attrib["name"]: positions(box) for box in boxes if box.get("name")}
        headings = table.findall('thead/tr[@id="heading2"]/th[@class="bitfields"]')
        decode_fields = [fields[heading.text.strip()] for heading in headings]
        base = diagram_selectors(diagram)
        for row in table.findall("tbody/tr"):
            if not (name := row.get("iformfile")) or not (encoding := row.get("encname")):
                continue
            name_pair = name, encoding
            duplicates[name_pair] += 1
            key = f"{name}:{encoding}:{duplicates[name_pair]}"
            expected = instructions[name_pair] | aliases[name]
            if name in {"bfmlal_advsimd_vec.xml", "bfmlal_advsimd_elt.xml"}:
                # Arm now describes both Q selectors under BFMLAL.
                # fARM64 prints the older bottom/top names for the same forms.
                expected.update(("BFMLALB", "BFMLALT"))
            # Some base pages group several written forms under a condition
            # field, and have no mnemonic docvar on an encoding.
            if not expected:
                label = row.find('td[@class="iformname"]').text
                expected = {label.split()[0].upper()}
            specific = [rule for cell, (hi, width) in
                        zip(row.findall('td[@class="bitfield"]'), decode_fields, strict=True)
                        if (rule := selector(cell.text or "", hi, width))]
            yield Encoding(key, tuple(sorted(expected)), row.get("arch_version", ""),
                           base + specific, list(fields.values()))


def report_fidelity(results, coverage):
    if coverage["architecture"] != "aarch64":
        raise ValueError("fidelity requires an AArch64 semantic table export")
    table = {entry["mnemonic"]: entry["label"] for entry in coverage["entries"]}
    index = collections.Counter()
    by_feature = collections.defaultdict(collections.Counter)
    for row in results:
        label = table[row["detail"]] if row["status"] == "lifted" else row["status"]
        index[label] += 1
        for feature in set(re.findall(r"FEAT_\w+", row["features"] or "")):
            by_feature[feature][label] += 1
    partial_features = sum(bool(labels["partial"] or labels["opaque"])
                           for labels in by_feature.values())
    print("Index rows by routed table label: "
          + ", ".join(f"{count} {label}" for label, count in sorted(index.items())))
    print(f"Feature tags with partial or opaque routes: {partial_features}/{len(by_feature)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("probe", help="path to the built arm64_semantic_probe executable")
    parser.add_argument("--release", default="2026-09")
    parser.add_argument("--attempts", type=int, default=128,
                        help="additional deterministic candidate words for large encodings")
    parser.add_argument("--filter", help="match encoding row keys with a regular expression")
    parser.add_argument("--decoder-features",
                        help="comma-separated manifest feature names (default: all declared gates)")
    parser.add_argument("--decoder-only", action="store_true",
                        help="report decoded routes without running the checked lift")
    parser.add_argument("--coverage", type=argparse.FileType("r", encoding="utf-8-sig"),
                        help="summarize the checked routes using an AArch64 coverage export")
    parser.add_argument("--report", type=argparse.FileType("w", encoding="utf-8"), required=True)
    args = parser.parse_args()
    if args.coverage and args.decoder_only:
        parser.error("--coverage requires checked lifting")
    rows = list(read_index(args.archive, args.release))
    if args.filter:
        rows = [row for row in rows if re.search(args.filter, row.key)]
    if not rows or args.attempts < 0:
        parser.error("select at least one row and a nonnegative candidate count")
    queries = []
    for row in rows:
        candidates = " ".join(f"{word:08x}" for word in row.candidates(args.attempts))
        if not candidates:
            raise ValueError(f"no encoding candidates for {row.key}")
        queries.append(f"{row.key}\t{','.join(row.expected)}\t{candidates}\n")
    print(f"Checking {len(rows)} encoding-index rows", flush=True)
    command = [args.probe, "--encoding-audit"]
    if args.decoder_only:
        command.append("--decoder-only")
    if args.decoder_features is not None:
        command.append(args.decoder_features)
    response = subprocess.run(command, input="".join(queries),
                              check=True, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    results = []
    statuses = collections.Counter()
    for row, answer in zip(rows, response.stdout.splitlines(), strict=True):
        key, word, status, identity, detail = answer.split("\t", 4)
        if key != row.key:
            raise ValueError(f"probe returned {key!r} for {row.key!r}")
        statuses[status] += 1
        results.append({"row": key, "expected": row.expected, "features": row.features,
                        "witness": word, "status": status, "decoder": identity, "detail": detail})
    print(f"{len(rows)} index rows, {len({row.key.rsplit(':', 1)[0] for row in rows})} encoding IDs")
    for status, count in sorted(statuses.items()):
        print(f"{status:24}{count:5}")
    if args.coverage:
        report_fidelity(results, json.load(args.coverage))
    json.dump(results, args.report, indent=2)
    print(file=args.report)


if __name__ == "__main__":
    main()
