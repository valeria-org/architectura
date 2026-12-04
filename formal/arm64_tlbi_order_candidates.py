#!/usr/bin/env python3
"""Verify bounded TLBI-after orientation search against Arm M.d enumeration."""

import argparse
from hashlib import sha256
import itertools
import json
import subprocess
from pathlib import Path

from z3 import Bool, Implies, Not, Solver, sat

from arm64_translation_observation import CAT_SHA256, DSB, TTD, TLBI, WRITE, event


def scenario(constraints, remote=False):
    events, hardware, eligible, coherence, reads_from, barriers = [], [], [], [], [], []
    for index, (before, after) in enumerate(constraints):
        begin = len(events)
        read = begin + 8
        tlbi = begin + 16
        va = 0x1000 * (index + 1)
        for offset in range(8):
            events.append(event(None, None, WRITE, va + offset, offset))
            coherence.append(begin + offset)
            reads_from.append([begin + offset, read + offset])
        pe = index + 1 if remote else 0
        # All descriptor effects can be distinguished from the maintenance
        # instruction and the completing DSB by their dynamic identities.
        for offset in range(8):
            events.append(event(pe, 1 + index, TTD, va + offset, offset))
        events.append(event(0, 10 + index, TLBI))
        if before:
            hardware.append([read + 2, tlbi])
        if after:
            hardware.append([tlbi, read + 6])
        eligible.append([tlbi, read])
    barriers.append([0, 20, DSB["full"]])
    return {
        "events": events,
        "co": coherence,
        "rf": reads_from,
        "rmw": [],
        "hardware": hardware,
        "barriers": barriers,
        "max_candidates": 1 << len(constraints),
        "translation": {"eligible": eligible},
    }


def model(constraints, remote=False):
    # Arm takes local-hw-reqs when it already orders an eligible pair.
    # Otherwise its two orientations appear in the candidate enumeration.
    solver = Solver()
    forward = [Bool(f"pair_{index}_forward") for index in range(len(constraints))]
    for orientation, (before, after) in zip(forward, constraints):
        solver.add(Implies(before and not remote, Not(orientation)))
        solver.add(Implies(after and not remote, orientation))
    for checked, choices in enumerate(itertools.product((True, False), repeat=len(forward)), 1):
        if solver.check(*[node if selected else Not(node)
                          for node, selected in zip(forward, choices)]) == sat:
            return checked, choices
    return 1 << len(forward), None


def run(probe, command, cases):
    result = subprocess.run(
        [probe, command],
        input="".join(json.dumps(case) + "\n" for case in cases),
        text=True,
        capture_output=True,
        check=True,
    )
    return [json.loads(row) for row in result.stdout.splitlines()]


def verify_scope(probe):
    # PE, page relative to the operand, ASID, and XS for the exported leaves.
    leaves = [
        (0, 0, 0x5A, False), (1, 0, 0x5A, False), (1, 0, 0x5A, True),
        (0, 0, 0x5A, True), (1, 1, 0x5A, False), (1, 2, 0x5A, False),
        (1, 0, 0x5B, False), (1, 0, None, False), (1, 0, None, False),
        (1, 1, None, False),
    ]
    forms = {
        "vae_is", "vae_is_nxs", "vae_local", "vae_os", "vaa_is",
        "vale_is_level3", "vale_is_level2", "aside_is", "vmall_is",
        "range_is", "range_noeffect", "ipa_is",
    }

    def matches(form, page, asid):
        if form == "vmall_is":
            return True
        if form == "aside_is":
            return asid == 0x5A
        if form in {"ipa_is", "range_noeffect", "vale_is_level2"}:
            return False
        if form == "vaa_is":
            return page == 0
        return page < (2 if form == "range_is" else 1) and asid in (None, 0x5A)

    output = subprocess.run(
        [probe, "--ordering-scope"], text=True, capture_output=True, check=True,
    )
    seen = set()
    boundaries = 0
    for line in output.stdout.splitlines():
        if line.startswith("scope-boundaries,"):
            boundaries += int(line.split(",")[1])
            continue
        label, form, flag_bits, barrier, mask, completion = line.split(",")
        flags, barrier, mask, completion = map(int, (flag_bits, barrier, mask, completion))
        assert label == "scope" and form in forms and 0 <= barrier < 8 and 0 <= flags < 128
        key = (form, flags, barrier)
        assert key not in seen, key
        seen.add(key)
        fb, fnb, fnxs, inner, cnp, domain, vmid = [bool(flags & (1 << bit)) for bit in range(7)]
        encoded_is = form not in {"vae_local", "vae_os"}
        nxs = form == "vae_is_nxs"
        # In Arm's enumeration only the final barrier choice completes the
        # TLBI. The encoded nXS predicate is distinct from FnXS completion.
        completed = barrier == 7
        delivered = encoded_is and (fb and cnp if fnb else inner)
        domain_matches = form != "aside_is" or fnb or domain
        expected = 0
        for index, (pe, page, asid, xs) in enumerate(leaves):
            in_scope = completed and not vmid and matches(form, page, asid)
            if in_scope and (pe == 0 or delivered and domain_matches) and not (nxs and xs):
                expected |= 1 << index
        assert mask == expected, (key, hex(mask), hex(expected))
        assert completion == (nxs or fnxs and form != "ipa_is"), (key, completion)
    assert len(seen) == len(forms) * 128 * 8 and boundaries == 5
    print(f"{len(seen):,} compiled TLBI scope projections and {boundaries} input boundaries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cat_directory", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--scope-probe", type=Path)
    args = parser.parse_args()
    name = "enumerations.cat"
    source = (args.cat_directory / name).read_bytes().replace(b"\r\n", b"\n")
    assert sha256(source).hexdigest() == CAT_SHA256[name]

    inputs = []
    for count in (1, 2, 3):
        for constraints in itertools.product(itertools.product((False, True), repeat=2), repeat=count):
            for remote in (False, True):
                inputs.append((scenario(constraints, remote), model(constraints, remote)))
    results = run(args.probe, "--observation-search", [case for case, _ in inputs])
    assert len(inputs) == len(results)
    for (case, (count, choices)), result in zip(inputs, results):
        if choices is None:
            assert result == {"checked": count, "impossible": True}, (case, result)
            continue
        assert result["checked"] == count, (case, result)
        expected = []
        for (tlbi, start), forward in zip(case["translation"]["eligible"], choices):
            expected.extend([[tlbi, read] if forward else [read, tlbi] for read in range(start, start + 8)])
        assert result["tlbi_after"] == expected, (case, result)

    early = scenario([(False, False)])
    early["barriers"].insert(0, [0, 5, DSB["full"]])
    bounded = dict(early, max_candidates=1)
    duplicate = scenario([(False, False)])
    duplicate["translation"]["eligible"] *= 2
    malformed = scenario([(False, False)])
    malformed["translation"]["eligible"] = [[16, 9]]
    result, limit, repeated, wrong_start = run(
        args.probe, "--observation-search", [early, bounded, duplicate, malformed]
    )
    assert result["checked"] == 2 and result["tlbi_after"] == [[i, 16] for i in range(8, 16)]
    assert limit["error"].startswith("CandidateLimit { checked_candidates: 1, limit: 1 }")
    assert repeated["error"].startswith("Analysis(InvalidTranslationInvalidation")
    assert wrong_start["error"].startswith("Analysis(InvalidTranslationInvalidation")

    partial = scenario([(False, False)])
    partial["translation"]["descriptor_read_groups"] = [8]
    partial["translation"]["tlbi_after"] = [[16, 8]]
    opposing = scenario([(False, False)])
    opposing["translation"]["descriptor_read_groups"] = [8]
    opposing["translation"]["tlbi_after"] = [[16, 8]] + [[i, 16] for i in range(9, 16)]
    for result in run(args.probe, "--observation", [partial, opposing]):
        assert result["error"].startswith("InvalidTranslationInvalidation")
    print(f"{len(inputs)} compiled searches match the Z3 orientation oracle, "
          "with six completion, grouping, and budget boundaries")
    if args.scope_probe:
        verify_scope(args.scope_probe)


if __name__ == "__main__":
    main()
