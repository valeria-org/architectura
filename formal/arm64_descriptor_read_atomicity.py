#!/usr/bin/env python3
"""Verify that byte observations preserve an atomic VMSAv8-64 fetch."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

from pypdf import PdfReader
import z3

from arm64_observation import CAT_SHA256, WRITE, candidate, event


TTD_READ = 3
BASE = 0x1000
WIDTH = 8


def verify_arm(manual, cat):
    pdf = PdfReader(manual)

    def page(number):
        return "".join(pdf.pages[number - 1].extract_text().split()).lower()

    assert "wheretranslationtablewalksgenerateareadofatranslationtableentry," +           "thisreadissingle-copyatomic." in page(250)
    assert "ifoneoftheoverlappingreadsgeneratedbyl1reads-from" in page(252)
    assert "thennoneoftheoverlappingwritesgeneratedbys2arecoherence-after" in page(252)
    assert "forthevmsav8-64translationsystem,an8-bytesingle-copyatomicaccess." in page(7697)
    assert "gathersexplicitmemoryeffectsgeneratedbythesameinstruction" in page(265)
    content = cat.read_bytes()
    assert hashlib.sha256(content).hexdigest() == CAT_SHA256
    observed_by = content.decode().split("let obs =", 1)[1].split("let rec ob", 1)[0]
    assert "Exp-obs; sca-class?" in observed_by and "Tag-obs; sca-class?" in observed_by
    assert "| TTD-obs\n" in observed_by


def prove_no_direct_tearing():
    observed = [z3.Int(f"observed_{i}") for i in range(WIDTH)]
    store = [z3.Int(f"store_{i}") for i in range(WIDTH)]
    in_store = [z3.Bool(f"store_covers_{i}") for i in range(WIDTH)]
    rf_hit = [z3.And(member, read == write)
              for member, read, write in zip(in_store, observed, store)]
    missed = [z3.And(member, read < write)
              for member, read, write in zip(in_store, observed, store)]
    rule = z3.Implies(z3.Or(*rf_hit), z3.Not(z3.Or(*missed)))
    checks = [
        (z3.unsat, rule, rf_hit[0], missed[-1]),
        (z3.unsat, rule, rf_hit[-1], missed[0]),
        (z3.sat, rule, rf_hit[0], in_store[1], observed[1] > store[1]),
        (z3.sat, rule, rf_hit[0], z3.Not(in_store[-1]), observed[-1] < store[-1]),
        (z3.sat, rule, z3.And(*[z3.Not(hit) for hit in rf_hit]), missed[0]),
    ]
    for expected, *constraints in checks:
        solver = z3.Solver()
        solver.add(*constraints)
        assert solver.check() == expected
    return len(checks)


def snapshot(selected, *, groups=True, partial_stores=False, later_byte=None, equal_first=False):
    old = [event(None, 0, WRITE, BASE + offset, 0) for offset in range(WIDTH)]
    new = [
        event(0, 0 if not partial_stores else offset // 4, WRITE, BASE + offset,
              int(offset != 0 or not equal_first), sca=0)
        for offset in range(WIDTH)
    ]
    if later_byte is not None:
        new.append(event(1, 0, WRITE, BASE + later_byte, 2))
    writes = old + new
    reads = [
        event(2, 0, TTD_READ, BASE + offset, writes[source][5])
        for offset, source in enumerate(selected)
    ]
    first = len(writes)
    return candidate(
        writes + reads,
        list(range(first)),
        [(source, first + offset) for offset, source in enumerate(selected)],
        translation={"descriptor_read_groups": [first] if groups else []},
    )


def run_probe(probe, mode, cases):
    result = subprocess.run(
        [probe, mode],
        input="".join(json.dumps(case) + "\n" for case in cases),
        capture_output=True,
        text=True,
        check=True,
    )
    outputs = [json.loads(row) for row in result.stdout.splitlines()]
    assert len(outputs) == len(cases)
    return outputs


def verify_compiled(probe):
    cases, expected = [], []
    for choose in itertools.product((0, WIDTH), repeat=WIDTH):
        cases.append(snapshot([offset + source for offset, source in enumerate(choose)]))
        expected.append(len(set(choose)) == 1)

    # Independent four-byte stores may contribute different descriptor halves.
    cases.append(snapshot([8, 9, 10, 11, 4, 5, 6, 7], partial_stores=True))
    expected.append(True)
    # A later single-byte store may supply one byte after the whole SCA store.
    cases.append(snapshot([16, 9, 10, 11, 12, 13, 14, 15], later_byte=0))
    expected.append(True)
    # The same torn byte choices continue to be syntactically valid without
    # a resolved descriptor-read group. Grouping adds no memory-ordering edge.
    torn = [8, 1, 2, 3, 4, 5, 6, 7]
    cases.append(snapshot(torn, groups=False))
    expected.append(True)
    malformed = snapshot(torn)
    malformed["translation"]["descriptor_read_groups"] = [17]
    result = run_probe(probe, "--observation", cases + [malformed])
    assert result[-1].get("error", "").startswith("InvalidDescriptorReadGroup"), result[-1]
    for allowed, output in zip(expected, result):
        assert "error" not in output, output
        if allowed:
            assert output["violation"] is None, output
        else:
            assert output["violation"].startswith("TornDescriptorRead"), output
    assert result[128]["edges"] == result[-2]["edges"]

    # The old and new first byte have equal values. Search considers the
    # mixed provenance candidate before accepting the next reads-from choice.
    searchable = snapshot([8, 9, 10, 11, 12, 13, 14, 15], equal_first=True)
    searchable["max_candidates"] = 2
    witness, = run_probe(probe, "--observation-search", [searchable])
    assert witness.get("checked") == 2, witness
    assert witness["rf"] == [list(edge) for edge in searchable["rf"]], witness
    return len(cases) + 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manual", type=Path)
    parser.add_argument("cat", type=Path)
    parser.add_argument("probe")
    args = parser.parse_args()
    verify_arm(args.manual, args.cat)
    proofs = prove_no_direct_tearing()
    checks = verify_compiled(args.probe)
    print(f"Arm M.d descriptor SCA, {proofs} SMT obligations and {checks} compiled candidates")
