"""Check bounded A64 candidate inference with a CAT oracle and Z3."""

import argparse
from collections import defaultdict
from itertools import permutations, product
import json
from pathlib import Path
import re
import subprocess

from arm64_observation import (
    DMB_ST, DMB_SY, DSB_ST, LDAPRB, LDARB, LDRB, READ, STLRB, STRB, WRITE,
    both_swap, candidate, coherence, event, message_passing, oracle,
    run_qemu_litmus, store_buffer, supplemental, symbolic_outcomes, verify_cat,
)


def resolutions(trace):
    """Independent finite enumeration with known observed values held fixed."""
    events = trace["events"]
    by_location = defaultdict(list)
    compatible = defaultdict(list)
    for i, effect in enumerate(events):
        if effect[2] == WRITE:
            by_location[tuple(effect[3:5])].append(i)
            compatible[tuple(effect[3:6])].append(i)
    reads = [r for r, effect in enumerate(events) if effect[2] != WRITE]
    sources = [compatible[tuple(events[read][3:6])] for read in reads]
    for groups in product(*(permutations(writes) for writes in by_location.values())):
        if any(events[i][0] is None for group in groups for i in group[1:]):
            continue
        co = [i for group in groups for i in group]
        for selected in product(*sources):
            yield dict(trace, co=co, rf=list(zip(selected, reads)))


def prototypes():
    yield "empty", candidate([], [], [])
    yield "sb_plain", store_buffer(LDRB, STRB)
    yield "sb_rcsc", store_buffer(LDARB, STLRB)
    yield "sb_rcpc", store_buffer(LDAPRB, STLRB)
    yield "sb_dmb_st", store_buffer(LDRB, STRB, DMB_ST)
    yield "sb_dsb_st", store_buffer(LDRB, STRB, DSB_ST)
    yield "sb_dmb_sy", store_buffer(LDRB, STRB, DMB_SY)
    yield "mp_plain", message_passing(False)
    yield "mp_release_acquire", message_passing(True)
    yield "coherence", coherence()
    yield "atomic", both_swap()
    yield from supplemental()
    yield "duplicate_values", candidate([
        event(None, 0, WRITE, 0, 0), event(0, 1, WRITE, 0, 1), event(1, 0, WRITE, 0, 1),
        event(2, 0, READ, 0, 1),
    ], [], [], hardware=[(3, 1)])
    yield "same_valued_initial", candidate([
        event(0, 0, WRITE, 0, 1), event(None, 0, WRITE, 0, 1), event(0, 1, READ, 0, 1),
    ], [], [])
    yield "atomic_mixed_intervening", candidate([
        event(None, 0, WRITE, 0, 0), event(0, 0, READ, 0, 0), event(0, 1, WRITE, 0, 1),
        event(0, 2, WRITE, 0, 2), event(1, 0, WRITE, 0, 3),
    ], [], [], rmw=[(1, 3)], hardware=[(4, 3)])
    yield "no_writes", candidate([event(0, 1, READ, 0, 0)], [], [])


def with_values(trace):
    events = trace["events"]
    reads = [i for i, effect in enumerate(events) if effect[2] != WRITE]
    domains = []
    for read in reads:
        present = {effect[5] for effect in events
                   if effect[2] == WRITE and effect[3:5] == events[read][3:5]}
        absent = next(value for value in range(16) if value not in present)
        domains.append(sorted(present | {absent}))
    for values in product(*domains):
        yield values, fix_values(trace, values)


def fix_values(trace, values):
    observed = [effect.copy() for effect in trace["events"]]
    reads = [effect for effect in observed if effect[2] != WRITE]
    assert len(reads) == len(values)
    for read, value in zip(reads, values):
        read[5] = value
    return dict(trace, events=observed)


def rows(probe, inputs):
    request = "".join(json.dumps(trace) + "\n" for trace in inputs)
    output = subprocess.check_output([probe, "--observation-search"], input=request, text=True)
    results = [json.loads(row) for row in output.splitlines()]
    assert len(results) == len(inputs)
    return results


def verify_search(probe):
    matrix = []
    for name, prototype in prototypes():
        symbolic = symbolic_outcomes(prototype)
        for values, trace in with_values(prototype):
            resolved = list(resolutions(trace))
            possible = [candidate for candidate in resolved if not oracle(candidate)[2]]
            assert bool(possible) == (values in symbolic), (name, values)
            matrix.append((name, values, trace, len(resolved), bool(possible)))
    requests = [dict(trace, max_candidates=count) for _, _, trace, count, _ in matrix]
    for row, result in zip(matrix, rows(probe, requests)):
        name, values, trace, count, possible = row
        if possible:
            assert "rf" in result and 0 < result["checked"] <= count, (name, values, result)
            resolved = dict(trace, co=result["co"], rf=[tuple(pair) for pair in result["rf"]])
            assert any(coherence_by_location(resolved) == coherence_by_location(candidate)
                       and resolved["rf"] == candidate["rf"]
                       for candidate in resolutions(trace)), (name, values, resolved)
            assert not oracle(resolved)[2], (name, values, resolved)
        else:
            assert result == {"impossible": True, "checked": count}, (name, values, result)
    return len(matrix)


def coherence_by_location(resolved):
    by_location = defaultdict(list)
    for write in resolved["co"]:
        by_location[tuple(resolved["events"][write][3:5])].append(write)
    return dict(by_location)


def verify_bounds(probe):
    fixed = dict(prototypes())
    duplicate = fixed["duplicate_values"]
    no_source = fixed["no_writes"]
    rcsc = fixed["sb_rcsc"]
    malformed_atomic = dict(no_source, rmw=[(0, 2)])
    malformed_hardware = dict(no_source, hardware=[(0, 2)])
    malformed_event = candidate([event(0, 0, READ, 1, 0, tag=True)], [], [])
    large_product = candidate(
        [event(i, 0, WRITE, 0, 1) for i in range(16)]
        + [event(16, i, READ, 0, 1) for i in range(24)],
        [], [], hardware=[(0, 1), (1, 0)],
    )
    cases = [
        (duplicate, 0, "CandidateLimit { checked_candidates: 0, limit: 0 }"),
        (duplicate, 3, "CandidateLimit { checked_candidates: 3, limit: 3 }"),
        (duplicate, 4, {"checked": 4, "co": [0, 2, 1], "rf": [[2, 3]]}),
        (fixed["same_valued_initial"], 2, {"checked": 1, "co": [1, 0], "rf": [[0, 2]]}),
        (rcsc, 1, {"impossible": True, "checked": 1}),
        (dict(rcsc, projected=False), 1, {"checked": 1, "co": [0, 2, 1, 4], "rf": [[1, 3], [0, 5]]}),
        (no_source, 0, {"impossible": True, "checked": 0}),
        (malformed_atomic, 0, "Analysis(InvalidAtomicPair"),
        (malformed_hardware, 0, "Analysis(InvalidHardwareEdge"),
        (malformed_event, 0, "Analysis(InvalidEvent"),
        (dict(duplicate, expansion_limit=0), 4, "Analysis(Limit"),
        (large_product, 1, "CandidateLimit { checked_candidates: 1, limit: 1 }"),
    ]
    requests = [dict(trace, max_candidates=limit) for trace, limit, _ in cases]
    for result, (_, _, expected) in zip(rows(probe, requests), cases):
        if isinstance(expected, str):
            assert result.get("error", "").startswith(expected), (expected, result)
        else:
            assert result == expected, (expected, result)
    return len(cases)


def verify_qemu(probe, binary, elf):
    shapes = {7: message_passing(True), 8: coherence(), 9: both_swap()}
    observations = set()
    total_rounds = 0
    for cpu, mode in product(("max", "neoverse-n2"), shapes):
        text = run_qemu_litmus(binary, elf, cpu, mode)
        fields = [int(value, 16) for value in re.findall(r"(?m)^([a-f0-9]{16})\r?$", text)]
        assert len(fields) == 12, (cpu, mode, text)
        reported_mode, rounds, invalid, *counts = fields
        assert reported_mode == mode and rounds == sum(counts) and not invalid
        total_rounds += rounds
        observations.update((mode, divmod(index, 3)) for index, count in enumerate(counts) if count)
    inputs = [dict(fix_values(shapes[mode], values), max_candidates=64)
              for mode, values in sorted(observations)]
    for trace, result in zip(inputs, rows(probe, inputs)):
        assert "rf" in result and not oracle(dict(trace, co=result["co"], rf=result["rf"]))[2], result
    print(f"{total_rounds:,} QEMU rounds supplied {len(observations)} observed values with inferred witnesses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cat", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--qemu", type=Path, nargs=2, metavar=("BINARY", "ELF"))
    args = parser.parse_args()
    verify_cat(args.cat)
    traces = verify_search(args.probe)
    bounds = verify_bounds(args.probe)
    print(f"{traces} fixed-value searches agree with exhaustive Arm CAT and Z3 outcomes")
    print(f"{bounds} deterministic witness, malformed input, and resource boundaries")
    if args.qemu:
        verify_qemu(args.probe, *args.qemu)


if __name__ == "__main__":
    main()
