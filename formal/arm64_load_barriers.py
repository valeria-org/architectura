#!/usr/bin/env python3
"""Verify the explicit read effects of A64 atomics and load barriers."""

import argparse
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET
from itertools import product
from pathlib import Path

import z3
from pypdf import PdfReader

from arm64_encoding_audit import read_index
from arm64_tlbi_contracts import archive_member


LSE_RMW = {"ldadd", "ldclr", "ldeor", "ldset", "ldsmax", "ldsmin", "ldumax", "ldumin", "swp"}
LSUI_RMW = {"ldtadd", "ldtclr", "ldtset", "swpt"}
CAS = {"cas", "casb", "cash", "cast"}
CAS_PAIR = {"casp", "caspt"}
RMW = LSE_RMW | {base + size for base in LSE_RMW for size in "bh"} | LSUI_RMW
RMW_PAIR = {"ldclrp", "ldsetp", "swpp"}
RCW_SCALAR = {"rcw" + soft + op for soft, op in product(("", "s"), ("cas", "clr", "set", "swp"))}
RCW_PAIR = {name + "p" for name in RCW_SCALAR}
RCW_CAS = {"rcwcas", "rcwscas"}
RCW = RCW_SCALAR | RCW_PAIR
LOAD = {"ldr_imm_gen", "ldar", "ldarb", "ldarh", "ldapr", "ldaprb", "ldaprh",
        "ldlar", "ldlarb", "ldlarh"}
EXCLUSIVE = {"ldxr", "ldxrb", "ldxrh", "ldaxr", "ldaxrb", "ldaxrh", "ldxp", "ldaxp",
             "ldtxr", "ldatxr"}


def verify_sources(archive, errata, model):
    erratum = " ".join(
        re.sub(r"\s+", " ", page.extract_text())
        for page in PdfReader(errata).pages
    )
    specific = "atomic instruction whose destination register is WZR or XZR"
    assert erratum.count(specific) >= 3
    assert re.search(specific + r".{0,180}DMB LD", erratum)
    assert re.search(specific + r".{0,260}DSB LD", erratum)

    text = Path(model).read_text(encoding="utf-8")
    assert r"[Exp & (R \ NoRet) | Imp & Tag & R]" in text
    assert r"[(Exp & R) \ NoRet | Imp & Tag & R]" in text
    assert r"[(Exp & R) \ NoRet]; po; [dsb.ld]; po; [Imp & TTD & M]" in text
    assert "[Exp & W]; po; [dmb.st]; po; [Exp & W" in text
    assert "[Exp & M | Imp & Tag & R]; po; [dmb.full]; po; [Exp & M" in text
    assert "[Exp & M]; rmw; [Exp & M]" in text

    with tarfile.open(archive) as source:
        for name in sorted(CAS | CAS_PAIR | RMW | RMW_PAIR | RCW):
            page = ET.parse(archive_member(source, f"/{name}.xml"))
            text = " ".join(" ".join("".join(node.itertext()).split()) for node in page.iter("pstext"))
            acquire = re.search(r"let acquire : boolean = ([^;]+);", text).group(1)
            if name in CAS | RCW_CAS:
                assert acquire == "A == '1' && s != 31", (name, acquire)
            elif name in RMW:
                assert acquire in ("A == '1' && Rt != '11111'", "A == '1' && t != 31"), (name, acquire)
            elif name in RCW_SCALAR:
                assert acquire == "A == '1' && t != 31", (name, acquire)
            else:
                assert acquire == "A == '1'", (name, acquire)


def constrained(row, word):
    return all((word & mask == value) != negative for mask, value, negative in row.selectors)


def expected_events(name, word, discarded):
    if name in ("dmb", "dsb"):
        option = word >> 8 & 3
        access, order = {
            1: ("Reads", "Acquire"), 2: ("Writes", "Release"),
        }.get(option, ("ReadsAndWrites", "AcquireRelease"))
        if word & ~0x0C00 == 0xD503323F:  # DSB nXS orders both directions.
            access, order = "ReadsAndWrites", "AcquireRelease"
        return f"fence:{access}:{order}"
    if name in RMW | RMW_PAIR | CAS | CAS_PAIR:
        if name in CAS | CAS_PAIR:
            acquire = bool(word & (1 << 22)) and not discarded
            release = bool(word & (1 << 15))
            failure = "Explicit(Acquire)" if acquire else "Explicit(Relaxed)"
            kind = "CompareExchange"
        else:
            acquire = bool(word & (1 << 23)) and not discarded
            release = bool(word & (1 << 22))
            kind, failure = "ReadModifyWrite", "NotApplicable"
        ordering = ["Relaxed", "Release", "Acquire", "AcquireRelease"][2 * acquire + release]
        return f"{kind}:{ordering}:{str(discarded).lower()}:{failure}"
    if name in EXCLUSIVE:
        order = "Acquire" if name.startswith(("ldax", "ldat")) else "Relaxed"
        return f"LoadExclusive:{order}:false:NotApplicable"
    if name in RCW:
        acquire = bool(word & (1 << 23)) and not discarded
        order = "Acquire" if acquire else "Unordered"
        return f"rcw-read:{order}:{str(discarded).lower()}"
    if name in LOAD:
        return re.compile(r"Read:[A-Za-z]+:false:Unknown")
    return None


def decoder_evidence(archive, probe):
    wanted = CAS | CAS_PAIR | RMW | RMW_PAIR | RCW | LOAD | EXCLUSIVE | {"dmb", "dsb"}
    expected, cases = {}, []
    for row in read_index(archive, "2026-09"):
        name = row.key.split(".", 1)[0]
        if name not in wanted:
            continue
        if name in ("dmb", "dsb"):
            candidates = row.candidates(0)
        elif name in LOAD | EXCLUSIVE:
            candidates = sorted({
                # Keep writeback apart from the destination and preserve
                # fixed fields that share Rs's position in other encodings.
                (base & ~0x3FF) | (5 << 5) | rt
                for base in row.candidates(0)[:12]
                for rt in (0, 4, 30, 31)
            })
        else:
            # Vary Rs and Rt independently so that a zero source or a zero
            # replacement cannot be mistaken for a discarded old value.
            candidates = sorted({
                (base & ~0x001F001F) | (rs << 16) | rt
                for base in row.candidates(0)[:12]
                for rs, rt in product((0, 2, 30, 31), (0, 4, 30, 31))
                if name not in CAS_PAIR | RCW_PAIR
                   or (rs % 2 == 0 and rt % 2 == 0)
            })
        for word in candidates:
            if not constrained(row, word):
                continue
            if name in {"ldapr", "ldaprb", "ldaprh"} and word & (1 << 21):
                # The LRCPC memory encoding prints Rs as (11111) in the
                # instruction diagram. Use its architecturally preferred form.
                if word >> 16 & 31 != 31:
                    continue
            if name in RMW_PAIR:
                # The XML index includes words the pair's Decode pseudocode
                # rejects, and equal destinations use a separate opaque path.
                rs, rt = word >> 16 & 31, word & 31
                if 31 in (rs, rt) or rs == rt:
                    continue
            if name in RCW_PAIR and "cas" not in name:
                if word >> 16 & 31 == word & 31:
                    continue
            # SSBB and PSSBB have their own barriers and are outside DMB/DSB.
            if word in (0xD503309F, 0xD503349F):
                continue
            discarded = (
                name in CAS | RCW_CAS
                and word >> 16 & 31 == 31
                or name in RMW | (RCW_SCALAR - RCW_CAS)
                and word & 31 == 31
            )
            key = f"{row.key}/{word:08x}"
            expected[key] = (name, word, bool(discarded), expected_events(name, word, discarded))
            names = set(row.expected)
            if name in RMW - LSUI_RMW - {"swp", "swpb", "swph"}:
                # Arm publishes the ST<OP> aliases separately. Some index
                # rows omit them from their docvars.
                names.update("ST" + mnemonic[2:] for mnemonic in row.expected
                             if mnemonic.startswith("LD"))
            cases.append(f"{key}\t{','.join(sorted(names))}\t{word:08x}")

    result = subprocess.run([probe, "--encoding-audit", "--load-barriers"],
                            input="\n".join(cases) + "\n", text=True, capture_output=True, check=True)
    witnesses, mismatches = {}, []
    for record in result.stdout.splitlines():
        key, actual_word, status, identity, raw = record.split("\t")
        name, word, discard, event = expected[key]
        if status != "lifted" or int(actual_word, 16) != word:
            mismatches.append((key, status, identity, raw))
            continue
        decoded, *events = raw.split(";")
        if decoded != "decoded:" + str(discard).lower():
            mismatches.append((key, discard, raw))
        if isinstance(event, re.Pattern):
            if not any(event.fullmatch(item) for item in events):
                mismatches.append((key, event, raw))
        elif event and event not in events:
            mismatches.append((key, event, raw))
        if name in {"swp", "ldxr", "ldr_imm_gen", "dmb", "dsb", "cas"} and events:
            witnesses[name, discard, events[-1]] = events[-1]
    assert len(result.stdout.splitlines()) == len(expected)
    if mismatches:
        first_by_instruction = {key.split(":")[0]: (key, *details)
                                for key, *details in reversed(mismatches)}
        raise AssertionError(f"{len(mismatches)} mismatches: {list(first_by_instruction.values())}")
    return len(expected), witnesses


def prove_ordering(witnesses):
    def orders(access, prior, following, excluded):
        if access == "ReadsAndWrites":
            return True
        if access == "Reads":
            return prior == "tag-read" or prior == "explicit-read" and not excluded
        return prior == following == "explicit-write"

    def graph(edges, wanted):
        labels = sorted({end for edge in edges for end in edge})
        ranks = {label: z3.Int(label) for label in labels}
        solver = z3.Solver()
        solver.add(*(ranks[before] < ranks[after] for before, after in edges))
        assert solver.check() == wanted, edges

    # Message passing with one candidate execution: P0 publishes x then y.
    # P1 observes y and still reads initial x. RMW atomicity means that the
    # RMW observing y has no intervening write to y, as in Arm's atomic rule.
    # The explicit read and write parts of the RMW are separate effects here.
    base = [("wx", "wy"), ("wy", "read-y"), ("read-y", "write-y"), ("read-x", "wx")]
    checks = 0
    for name in ("swp", "ldr_imm_gen", "ldxr", "cas"):
        for discarded in ((False, True) if name in {"swp", "cas"} else (False,)):
            candidates = [event for (operation, no_ret, event) in witnesses
                          if operation == name and no_ret == discarded
                          and event.split(":")[1] in {"Relaxed", "Release", "Unordered"}]
            assert candidates
            _, _, excluded, _ = candidates[0].split(":")
            assert excluded == str(discarded).lower()
            for fence in ("dmb", "dsb"):
                for variant in ("Reads", "ReadsAndWrites"):
                    assert any(op == fence and event.startswith(f"fence:{variant}:")
                               for op, _, event in witnesses)
                    for succeeded in (False, True) if name == "cas" else (False,):
                        writes = name == "swp" or succeeded
                        edges = base if writes else [edge for edge in base if "write-y" not in edge]
                        if orders(variant, "explicit-read", "explicit-read", excluded == "true"):
                            edges = edges + [("read-y", "read-x")]
                        permitted = variant == "Reads" and discarded
                        graph(edges, z3.sat if permitted else z3.unsat)
                        checks += 1

    # A store-only barrier orders the atomic write before a later explicit
    # write, even when the atomic result register discarded the old value.
    # The implicit tag read likewise keeps its edge under a load barrier.
    for fence in ("dmb", "dsb"):
        assert any(op == fence and event.startswith("fence:Writes:") for op, _, event in witnesses)
        witness = next(event for op, excluded, event in witnesses if op == "swp" and excluded)
        excluded = witness.split(":")[2] == "true"
        for variant, prior, following, ordered in (
            ("Writes", "explicit-write", "explicit-write", True),
            ("Writes", "explicit-write", "explicit-read", False),
            ("Reads", "tag-read", "explicit-read", True),
            ("Reads", "tag-read", "explicit-write", True),
            ("Reads", "explicit-write", "explicit-write", False),
        ):
            edges = [("following", "prior")]
            if orders(variant, prior, following, excluded):
                edges.append(("prior", "following"))
            graph(edges, z3.unsat if ordered else z3.sat)
            checks += 1
    return checks


def emulator_observations(directory):
    results = {}
    for path in directory.glob("load-barrier-qemu-*.txt"):
        cpu, expected_case = path.stem.removeprefix("load-barrier-qemu-").rsplit("-", 1)
        case, rounds, candidates, weak, mismatch = map(
            lambda text: int(text, 16), filter(str.strip, path.read_text().splitlines())
        )
        assert case == int(expected_case) and 0 < candidates <= rounds
        assert mismatch == 0 and weak <= candidates
        if case in (1, 2, 4, 5):
            assert weak == 0, (cpu, case, weak)
        results[cpu, case] = (rounds, candidates, weak)
    cpus = {cpu for cpu, _ in results}
    assert cpus and len(results) == 6 * len(cpus)
    rounds, candidates, weak = map(sum, zip(*results.values()))
    print(f"{rounds:,} QEMU rounds on {', '.join(sorted(cpus))}, "
          f"{candidates:,} observed read-from candidates, {weak} weak outcomes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("errata")
    parser.add_argument("model")
    parser.add_argument("probe")
    parser.add_argument("--qemu", type=Path)
    args = parser.parse_args()
    verify_sources(args.archive, args.errata, args.model)
    count, evidence = decoder_evidence(args.archive, args.probe)
    checks = prove_ordering(evidence)
    print(f"{count:,} decoded/lifted forms, {checks} SMT ordering checks")
    if args.qemu:
        emulator_observations(args.qemu)


if __name__ == "__main__":
    main()
