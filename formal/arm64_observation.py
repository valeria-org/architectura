#!/usr/bin/env python3
"""Arm M.d communication, hazards, and resolved candidate validation."""

import argparse
import hashlib
import itertools
import json
import re
import subprocess
from pathlib import Path

import z3

from arm64_release_acquire import run_qemu_litmus


CAT_SHA256 = "3241335b5105f40a23f4f4d58d6a274d2769387d932e508060933dbf063d5ce9"
CAT_INCLUDES = {
    "aarch64hwreqs.cat": ("02daccd4d3d00062743de932df2043f3d244e99c7768bba4927be599fcda9330", "lmws; sca-class"),
    "aarch64deps.cat": ("00763b0ada8bd9979af8859e4372da832d32c4c7ad96470fe77bc2d55af5e9cd", "[Exp & M | Imp & Tag & R]; (po & same-loc); [Exp & W]"),
    "aarch64util.cat": ("e915eef2a63c36adbe0fa7ffc44f389d705acb7df837a519a8d000eca11af1d7", "let sca-class = [M & Exp]; sm; [M & Exp]"),
}
READ, WRITE, TAG_READ = range(3)
LDRB, STRB, LDARB, STLRB, LDAPRB = 0x39400020, 0x39000020, 0x08DFFC20, 0x089FFC20, 0x38BFC020
DMB_SY, DMB_ST, DSB_ST = 0xD5033FBF, 0xD5033EBF, 0xD5033E9F


def event(pe, po, kind, loc, value, *, tag=False, sca=None, word=None):
    return [pe, po, kind, tag, loc, value, sca, word]


def candidate(events, co, rf, *, rmw=(), hardware=(), barriers=(), **kwargs):
    return dict(events=events, co=co, rf=rf, rmw=rmw, hardware=hardware, barriers=barriers, **kwargs)


def relation(left, right):
    return {(a, d) for a, b in left for c, d in right if b == c}


def closure(edges):
    previous = set()
    while previous != edges:
        previous = edges
        edges = edges | relation(edges, edges)
    return edges


def hardware_for(c):
    events = c["events"]
    # These words exercise a small checked-lift projection, with their roles
    # fixed independently by the Arm LDAR/LDAPR/STLR and DMB/DSB descriptions.
    hardware = set(map(tuple, c["hardware"]))
    for kind, read, write in c.get("provenance", []):
        # The relay scenarios supply a resolved data dependency from the
        # ordinary load to the store which publishes its result.
        assert kind == 1 and events[read][2] == READ and events[write][2] == WRITE
        hardware.add((read, write))
    for (i, a), (j, b) in itertools.product(enumerate(events), repeat=2):
        if a[0] is None or a[0] != b[0] or a[1] >= b[1] or a[7] is None or b[7] is None:
            continue
        if a[7] in (LDARB, LDAPRB) or b[7] == STLRB or a[7] == STLRB and b[7] == LDARB:
            hardware.add((i, j))
        for pe, position, word in c["barriers"]:
            if a[0] != pe or not a[1] < position < b[1]:
                continue
            if word == DMB_SY or word == DMB_ST and a[2] == b[2] == WRITE or word == DSB_ST and a[2] == WRITE:
                hardware.add((i, j))
    return hardware


def oracle(c):
    events = c["events"]
    ids = set(range(len(events)))
    reads = {i for i in ids if events[i][2] == READ}
    tags = {i for i in ids if events[i][2] == TAG_READ}
    writes = {i for i in ids if events[i][2] == WRITE}
    ext = {(i, j) for i in ids for j in ids if events[i][0] != events[j][0]}
    internal = {(i, j) for i in ids for j in ids} - ext
    po_loc = {(i, j) for i, j in internal if events[i][0] is not None
              and events[i][1] < events[j][1] and events[i][3:5] == events[j][3:5]}
    sca = {(i, j) for i in reads | writes for j in reads | writes if events[i][6] is not None
           and events[i][:2] == events[j][:2] and events[i][6] == events[j][6]}
    optional_sca = sca | {(i, i) for i in ids}
    co = {(a, b) for a, b in itertools.combinations(c["co"], 2) if events[a][3:5] == events[b][3:5]}
    rf = set(map(tuple, c["rf"]))
    fr = relation({(b, a) for a, b in rf}, co)
    ca = co | fr
    rmw = set(map(tuple, c["rmw"]))

    expected = {}
    for name, edges in (
        ("ExternalReadsFrom", rf & ext & set(itertools.product(writes, reads))),
        ("ExternalTagReadsFrom", rf & ext & set(itertools.product(writes, tags))),
        ("ExternalCoherence", co & ext),
        ("ExternalFromRead", fr & ext & set(itertools.product(reads, writes))),
        ("ExternalTagFromRead", fr & ext & set(itertools.product(tags, writes))),
    ):
        expected[name] = relation(edges, optional_sca)
    read_order = {(a, b) for a, b in po_loc if a in reads and b in reads}
    after_read = {(a, b) for a, b in optional_sca if a in reads and b in reads}
    after_write = {(a, b) for a, b in optional_sca if a in writes and b in writes}
    expected["ExplicitHazard"] = relation(relation(relation(read_order, after_read), fr & ext), after_write)
    expected["LocalMemoryWriteSuccessor"] = relation(
        {(a, b) for a, b in po_loc if b in writes}, optional_sca)
    expected["HardwareRequired"] = hardware_for(c)
    expected["AtomicPair"] = rmw

    violations = set()
    for read_set, direct in ((reads, True), (tags, False)):
        writes_after_reads = (po_loc | (rmw if direct else set())) & set(itertools.product(read_set, writes))
        if any(a == b for a, b in relation(writes_after_reads, rf & internal)):
            violations.add("ReadFromFutureWrite" if direct else "TagReadFromFutureWrite")
        reads_after_writes = po_loc & set(itertools.product(writes, read_set))
        if any(a == b for a, b in relation(reads_after_writes, ca & internal)):
            violations.add("ReadBeforeLocalWrite" if direct else "TagReadBeforeLocalWrite")
    if any((b, a) in po_loc for a, b in co):
        violations.add("CoherenceReversesWrites")
    if rmw & (relation(fr, co) - relation(fr & internal, co & internal)):
        violations.add("InterveningAtomicWrite")
    ob = closure(set().union(*expected.values()))
    if any(a == b for a, b in ob):
        violations.add("OrderedBeforeCycle")
    return {(a, b, name) for name, edges in expected.items() for a, b in edges}, ob, violations


def verify_cat(path):
    # Use the exact release identified by DDI 0487 M.d. These queries are to
    # its complete file, since other versions use different hazard clauses.
    assert hashlib.sha256(path.read_bytes()).hexdigest() == CAT_SHA256
    for name, (digest, clause) in CAT_INCLUDES.items():
        included = path.with_name(name).read_bytes()
        assert hashlib.sha256(included).hexdigest() == digest, name
        assert clause in included.decode(), name
    cat = " ".join(path.read_text().split())
    for formula in (
        "let Exp-obs = [Exp & M]; rf & ext; [Exp & M] | [Exp & M]; ca & ext; [Exp & M]",
        "let Tag-obs = [Exp & W]; rf & ext; [Imp & Tag & R] | [Imp & Tag & R]; ca & ext; [Exp & W]",
        "let Exp-haz-ob = [Exp & R]; (po & same-loc); [Exp & R]; sca-class?; [Exp & R]; (ca & ext); [Exp & W | HU]; sca-class?; [Exp & W | HU]",
        "let obs = Exp-obs; sca-class? | Tag-obs; sca-class?",
        "let rec ob = hw-reqs | obs | ob; ob", "irreflexive ob as external",
        "as coRW1-Exp", "as coRW1-MTE", "as coWW-Exp", "as coWR-Exp", "as coWR-MTE",
        "empty (rmw & (fr; co)) \\ (([Exp]; rmw; [Exp]) & (fri ; [Exp & W]; coi)) as atomic",
    ):
        assert formula in cat, formula


def store_buffer(load, store, barrier=None):
    position = 2 if barrier else 1
    events = [event(None, 0, WRITE, x, 0) for x in range(2)]
    for pe in range(2):
        events += [event(pe, 0, WRITE, pe, 1, word=store),
                   event(pe, position, READ, 1 - pe, 0, word=load)]
    barriers = [(pe, 1, barrier) for pe in range(2)] if barrier else []
    return candidate(events, [], [], barriers=barriers)


def message_passing(ordered):
    return candidate([
        event(None, 0, WRITE, 0, 0), event(None, 0, WRITE, 1, 0),
        event(0, 0, WRITE, 0, 1, word=STRB),
        event(0, 1, WRITE, 1, 1, word=STLRB if ordered else STRB),
        event(1, 0, READ, 1, 0, word=LDARB if ordered else LDRB),
        event(1, 1, READ, 0, 0, word=LDRB),
    ], [], [])


def coherence():
    return candidate([
        event(None, 0, WRITE, 0, 0),
        event(0, 0, WRITE, 0, 1, word=STRB), event(0, 1, WRITE, 0, 2, word=STRB),
        event(1, 0, READ, 0, 0, word=LDRB), event(1, 1, READ, 0, 0, word=LDRB),
    ], [], [])


def both_swap():
    return candidate([
        event(None, 0, WRITE, 0, 0),
        event(0, 0, READ, 0, 0), event(0, 0, WRITE, 0, 1),
        event(1, 0, READ, 0, 0), event(1, 0, WRITE, 0, 2),
    ], [], [], rmw=[(1, 2), (3, 4)])


def supplemental():
    for name in ("dependency_relay", "plain_relay"):
        yield name, candidate([
            event(None, 0, WRITE, 0, 0), event(None, 0, WRITE, 1, 0), event(None, 0, WRITE, 2, 0),
            event(0, 0, WRITE, 0, 1, word=STRB), event(0, 1, WRITE, 1, 1, word=STLRB),
            event(1, 0, READ, 1, 0, word=LDRB), event(1, 1, WRITE, 2, 1, word=STRB),
            event(2, 0, READ, 2, 0, word=LDARB), event(2, 1, READ, 0, 0, word=LDRB),
        ], [], [], provenance=[(1, 5, 6)] if name == "dependency_relay" else [])
    yield "local_future", candidate([
        event(None, 0, WRITE, 0, 0), event(0, 0, READ, 0, 0), event(0, 1, WRITE, 0, 1),
    ], [], [])
    yield "local_stale", candidate([
        event(None, 0, WRITE, 0, 0), event(0, 0, WRITE, 0, 1), event(0, 1, READ, 0, 0),
    ], [], [])
    yield "tag_future", candidate([
        event(None, 0, WRITE, 0, 0, tag=True), event(0, 0, TAG_READ, 0, 0, tag=True),
        event(0, 1, WRITE, 0, 1, tag=True),
    ], [], [])
    yield "tag_stale", candidate([
        event(None, 0, WRITE, 0, 0, tag=True), event(0, 0, WRITE, 0, 1, tag=True),
        event(0, 1, TAG_READ, 0, 0, tag=True), event(1, 0, WRITE, 0, 2, tag=True),
    ], [], [])
    yield "local_atomic_intervening", candidate([
        event(None, 0, WRITE, 0, 0), event(0, 0, READ, 0, 0),
        event(0, 1, WRITE, 0, 1), event(0, 2, WRITE, 0, 2), event(1, 0, WRITE, 0, 3),
    ], [], [], rmw=[(1, 3)])
    yield "mixed_hazard", candidate([
        event(None, 0, WRITE, 0, 0), event(None, 0, WRITE, 1, 0), event(None, 0, WRITE, 2, 0),
        event(0, 0, READ, 0, 0), event(0, 1, READ, 0, 0, sca=7),
        event(0, 1, READ, 1, 0, sca=7), event(1, 0, WRITE, 1, 1, sca=7),
        event(1, 0, WRITE, 2, 1, sca=7),
    ], [], [])
    yield "mixed_observation", candidate([
        event(None, 0, WRITE, 0, 0), event(None, 0, WRITE, 1, 0),
        event(0, 0, WRITE, 0, 1, sca=3), event(0, 0, WRITE, 1, 1, sca=3),
        event(1, 0, READ, 0, 0, sca=3), event(1, 0, READ, 1, 0, sca=3),
    ], [], [])


def instantiate(c):
    events = c["events"]
    writes_by_location = {}
    for i, e in enumerate(events):
        if e[2] == WRITE:
            writes_by_location.setdefault(tuple(e[3:5]), []).append(i)
    reads = [i for i, e in enumerate(events) if e[2] != WRITE]
    sources = [writes_by_location[tuple(events[read][3:5])] for read in reads]
    lists = [list(itertools.permutations(writes)) for writes in writes_by_location.values()]
    for groups in itertools.product(*lists):
        if any(any(events[write][0] is None for write in group[1:]) for group in groups):
            continue
        co = [write for group in groups for write in group]
        for selected in itertools.product(*sources):
            valuation = [e.copy() for e in events]
            rf = list(zip(selected, reads))
            for write, read in rf:
                valuation[read][5] = valuation[write][5]
            yield dict(c, events=valuation, co=co, rf=rf)


def verify_compiled(probe, prototypes):
    matrix = [(name, resolved) for name, prototype in prototypes for resolved in instantiate(prototype)]
    reference = [oracle(c) for _, c in matrix]
    malformed = [
        (candidate([event(None, 0, WRITE, 0, 0), event(0, 0, READ, 0, 0)], [0], []), "ReadWithoutSource"),
        (candidate([event(None, 0, WRITE, 0, 0), event(0, 0, READ, 0, 1)], [0], [(0, 1)]), "InvalidReadsFrom"),
        (candidate([event(None, 0, WRITE, 0, 0), event(0, 0, WRITE, 0, 1)], [1, 0], []), "InvalidCoherence"),
        (candidate([event(None, 0, WRITE, 0, 0), event(0, 0, READ, 0, 0), event(1, 0, WRITE, 0, 1)],
                   [0, 2], [(0, 1)], rmw=[(1, 2)]), "InvalidAtomicPair"),
        (candidate([event(None, 0, WRITE, 0, 0)], [0], [], hardware=[(0, 2)]), "InvalidHardwareEdge"),
        (candidate([event(None, 0, WRITE, 0, 0, tag=True), event(0, 0, TAG_READ, 0, 0, tag=True, sca=1)],
                   [0], [(0, 1)]), "InvalidEvent"),
        (candidate([event(None, 0, WRITE, 0, 0), event(0, 0, READ, 0, 0)],
                   [0], [(0, 1)], expansion_limit=0), "Limit"),
    ]
    inputs = [c for _, c in matrix] + [c for c, _ in malformed]
    run = subprocess.run([probe, "--observation"], input="".join(json.dumps(c) + "\n" for c in inputs),
                         capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(run.stderr)
    results = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(results) == len(inputs)
    outcome_sets = {name: set() for name, _ in prototypes}
    for (name, c), actual, (edges, ob, violations) in zip(matrix, results[:len(matrix)], reference, strict=True):
        assert "error" not in actual, (name, c, actual)
        assert set(map(tuple, actual["edges"])) == edges, (name, c, actual, edges)
        assert set(map(tuple, actual["ob"])) == ob, (name, c, actual, ob)
        if violations:
            assert actual["violation"].split("(")[0].split(" {")[0] in violations, (name, c, actual, violations)
        else:
            assert actual["violation"] is None, (name, c, actual)
            outcome_sets[name].add(tuple(e[5] for e in c["events"] if e[2] != WRITE))
    for (_, expected), actual in zip(malformed, results[len(matrix):], strict=True):
        assert actual["error"].startswith(expected), (expected, actual)
    return outcome_sets, len(matrix), len(malformed)


def symbolic_outcomes(c):
    events = c["events"]
    ids = range(len(events))
    writes = [i for i in ids if events[i][2] == WRITE]
    reads = [i for i in ids if events[i][2] != WRITE]
    explicit_reads = [i for i in reads if events[i][2] == READ]
    rmw = set(map(tuple, c["rmw"]))
    ranks = {w: z3.Int(f"co_{w}") for w in writes}
    before = [z3.Int(f"ob_{i}") for i in ids]
    source = {r: z3.Int(f"rf_{r}") for r in reads}
    solver = z3.Solver()

    def loc(i, j):
        return events[i][3:5] == events[j][3:5]

    def internal(i, j):
        return events[i][0] == events[j][0]

    def po(i, j):
        return internal(i, j) and events[i][0] is not None and events[i][1] < events[j][1]

    def sca(i):
        return [j for j in ids if i == j or events[i][2] != TAG_READ and events[j][2] != TAG_READ
                and events[i][6] is not None and events[i][:2] == events[j][:2] and events[i][6] == events[j][6]]

    def order(i, j, predicate=True):
        solver.add(z3.Implies(predicate, before[i] < before[j]))

    def observe(i, j, predicate=True):
        for target in sca(j):
            order(i, target, predicate)

    def fr(r, w):
        if not loc(r, w):
            return z3.BoolVal(False)
        return z3.Or(*(z3.And(source[r] == previous, ranks[previous] < ranks[w])
                       for previous in writes if loc(r, previous)))

    for r in reads:
        solver.add(z3.Or(*(source[r] == w for w in writes if loc(r, w))))
    for i, j in itertools.combinations(writes, 2):
        if not loc(i, j):
            continue
        solver.add(ranks[i] != ranks[j])
        if events[i][0] is None or po(i, j):
            solver.add(ranks[i] < ranks[j])
        elif events[j][0] is None or po(j, i):
            solver.add(ranks[j] < ranks[i])
        if not internal(i, j):
            observe(i, j, ranks[i] < ranks[j])
            observe(j, i, ranks[j] < ranks[i])
    for r, w in itertools.product(reads, writes):
        if not loc(r, w):
            continue
        if internal(r, w):
            if po(r, w) or (r, w) in rmw:
                solver.add(source[r] != w)
            if po(w, r):
                solver.add(z3.Not(fr(r, w)))
        else:
            observe(w, r, source[r] == w)
            observe(r, w, fr(r, w))
    for i, j in itertools.product(ids, writes):
        if loc(i, j) and po(i, j):
            observe(i, j)
    for first, later in itertools.product(explicit_reads, repeat=2):
        if not loc(first, later) or not po(first, later):
            continue
        for read in sca(later):
            if read not in explicit_reads:
                continue
            for write in writes:
                if loc(read, write) and not internal(read, write):
                    for target in sca(write):
                        if target in writes:
                            order(first, target, fr(read, write))
    for r, w in rmw:
        intervening = [(i, z3.And(fr(r, i), ranks[i] < ranks[w])) for i in writes if loc(r, i)]
        solver.add(z3.Implies(z3.Or(*(term for _, term in intervening)),
                              z3.Or(*(term for i, term in intervening if internal(r, i)))))
    for a, b in rmw | hardware_for(c):
        order(a, b)

    read_values = [z3.Sum(*(z3.If(source[r] == w, events[w][5], 0) for w in writes if loc(r, w)))
                   for r in reads]
    outcomes = set()
    while True:
        result = solver.check()
        if result == z3.unsat:
            return outcomes
        assert result == z3.sat
        model = solver.model()
        outcome = tuple(model.eval(value).as_long() for value in read_values)
        outcomes.add(outcome)
        solver.add(z3.Or(*(value != selected for value, selected in zip(read_values, outcome))))


def verify_native(logs, outcomes, qemu=None):
    modes = {7: "mp_release_acquire", 8: "coherence", 9: "atomic"}
    native_rounds = 0
    observed = {mode: set() for mode in modes}
    cases = [(path, path.read_text()) for path in logs]
    if qemu:
        cases.extend((f"{cpu} mode {mode}", run_qemu_litmus(*qemu, cpu, mode))
                     for cpu in ("max", "neoverse-n2") for mode in modes)
    for label, output in cases:
        values = [int(value, 16) for value in re.findall(r"(?m)^([a-f0-9]{16})\r?$", output)]
        assert len(values) == 12, label
        mode, rounds, invalid, *counts = values
        assert rounds == sum(counts) and rounds > 0 and invalid == 0, label
        observed[mode].update(divmod(index, 3) for index, count in enumerate(counts) if count)
        assert observed[mode] <= outcomes[modes[mode]], (label, observed[mode], outcomes[modes[mode]])
        native_rounds += rounds
    if cases:
        print(f"{native_rounds:,} QEMU rounds in {len(cases)} cases match the bounded candidate outcomes")
        for mode, name in modes.items():
            print(f"{name}: {sorted(observed[mode])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cat", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("native", nargs="*", type=Path)
    parser.add_argument("--qemu", type=Path, nargs=2, metavar=("BINARY", "ELF"))
    args = parser.parse_args()
    verify_cat(args.cat)
    prototypes = [
        ("sb_plain", store_buffer(LDRB, STRB)),
        ("sb_rcsc", store_buffer(LDARB, STLRB)),
        ("sb_rcpc", store_buffer(LDAPRB, STLRB)),
        ("sb_dmb_st", store_buffer(LDRB, STRB, DMB_ST)),
        ("sb_dsb_st", store_buffer(LDRB, STRB, DSB_ST)),
        ("sb_dmb_sy", store_buffer(LDRB, STRB, DMB_SY)),
        ("mp_plain", message_passing(False)), ("mp_release_acquire", message_passing(True)),
        ("coherence", coherence()), ("atomic", both_swap()), *supplemental(),
    ]
    outcomes, cases, malformed = verify_compiled(args.probe, prototypes)
    for name, prototype in prototypes:
        symbolic = symbolic_outcomes(prototype)
        assert outcomes[name] == symbolic, (name, outcomes[name], symbolic)
    for name in ("sb_plain", "sb_rcpc", "sb_dmb_st"):
        assert (0, 0) in outcomes[name], name
    for name in ("sb_rcsc", "sb_dsb_st", "sb_dmb_sy"):
        assert (0, 0) not in outcomes[name], name
    assert (1, 0) in outcomes["mp_plain"] and (1, 0) not in outcomes["mp_release_acquire"]
    assert outcomes["coherence"] == {(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)}
    assert outcomes["atomic"] == {(0, 1), (2, 0)}
    assert outcomes["mixed_observation"] == {(0, 0), (1, 1)}
    assert (1, 1, 0) in outcomes["plain_relay"] and (1, 1, 0) not in outcomes["dependency_relay"]
    print(f"{cases} compiled communication candidates and {malformed} input rejections")
    print(f"{len(prototypes)} bounded SMT outcome sets agree with compiled projection")
    verify_native(args.native, outcomes, args.qemu)


if __name__ == "__main__":
    main()
