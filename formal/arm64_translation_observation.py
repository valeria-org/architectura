#!/usr/bin/env python3
"""Compare compiled A64 translation edges with the Arm M.d CAT relations."""

import argparse
from hashlib import sha256
import itertools
import json
import subprocess
from pathlib import Path

from z3 import And, Bool, Not, Or, Solver, Xor, unsat


READ, WRITE, TAG, TTD, UPDATE, UNCACHEABLE, FAULT, TLBI = range(8)
LDR = 0xF9400020
DSB = {"full": 0xD5033F9F, "ld": 0xD5033D9F, "st": 0xD5033E9F}
DMB = {"full": 0xD5033FBF, "ld": 0xD5033DBF, "st": 0xD5033EBF}
CAT_SHA256 = {
    "aarch64.cat": "3241335b5105f40a23f4f4d58d6a274d2769387d932e508060933dbf063d5ce9",
    "aarch64hwreqs.cat": "02daccd4d3d00062743de932df2043f3d244e99c7768bba4927be599fcda9330",
    "enumerations.cat": "1bd204d83ce0cd1a7be1af56c0ee8eb870821455f76ef1518303033179f74af1",
    "aarch64loc.cat": "13938109b2ee8afbaa827f6d557da432bff7b8cb8c234f4228421ea1ead3e698",
    "cos.cat": "0c0efa30bae59a171bc676fe8002108dee7294a17ede5d9c26ce7ae4c370fbb9",
    "aarch64bbm.cat": "f0026e08c5b3923fb7ac9d3fbbd57e06226b22381a4263d3402d02508b724915",
}


def event(pe, index, kind, address=None, value=0, word=None):
    return [pe, index, kind, False, address, value, None, word]


def sequence(*relations):
    result = relations[0]
    for relation in relations[1:]:
        targets = {}
        for before, after in relation:
            targets.setdefault(before, set()).add(after)
        result = {(x, z) for x, y in result for z in targets.get(y, ())}
    return result


def reverse(relation):
    return {(y, x) for x, y in relation}


def identity(events):
    return {(x, x) for x in events}


def expected(case):
    rows = case["events"]
    t = case["translation"]
    events = set(range(len(rows)))
    exp_r, exp_w, ttd, hu, faults, uncacheable, tlbi = (
        {i for i in events if rows[i][2] in kinds}
        for kinds in ({READ}, {WRITE}, {TTD}, {UPDATE}, {FAULT, UNCACHEABLE}, {UNCACHEABLE}, {TLBI})
    )
    exp_m = exp_r | exp_w
    tag = {i for i in events if rows[i][2] == TAG}
    returning = {i for i in exp_r if rows[i][-1] == LDR}
    writes = exp_w | hu
    ext = {(i, j) for i in events for j in events if rows[i][0] != rows[j][0]}
    same_loc = {(i, j) for i in events for j in events if rows[i][4] == rows[j][4] is not None}
    tr_ib, order, aliases, contexts, rf = (
        {tuple(edge) for edge in edges}
        for edges in (t["tr_ib"], t["tlbi_after"], t["aliases"], t["contexts"], case["rf"])
    )
    contexts |= reverse(contexts)
    co = {
        (i, j)
        for rank, i in enumerate(case["co"])
        for j in case["co"][rank + 1 :]
    } & same_loc
    ca = co | sequence(reverse(rf), co)
    positions = [tuple(row[:2]) for row in rows] + [
        tuple(row[:2]) for row in case["barriers"]
    ] + [tuple(point) for point in t.get("ifb", [])]
    po = {
        (i, j)
        for i, (pe, first) in enumerate(positions)
        for j, (other, second) in enumerate(positions)
        if pe is not None and pe == other and first < second
    }
    ifb = set(range(len(rows) + len(case["barriers"]), len(positions)))
    fence = {
        word: identity(len(rows) + i for i, row in enumerate(case["barriers"]) if row[2] == word)
        for word in (*DSB.values(), *DMB.values())
    }
    dsb = set()
    dmb = set()
    for kind, sources, targets in (
        ("full", exp_m | ttd | hu | tag | tlbi, (events - ttd - hu) | ifb),
        ("ld", returning | tag, (events - ttd - hu) | ifb),
        ("st", exp_w, (events - ttd - hu) | ifb),
    ):
        dsb |= sequence(identity(sources), po, fence[DSB[kind]], po, identity(targets))
    if t["ets2"] or t["ets3"]:
        for kind, sources in (
            ("full", exp_m | ttd | hu | tag | tlbi), ("ld", returning), ("st", exp_w)
        ):
            dsb |= sequence(identity(sources), po, fence[DSB[kind]], po, identity(ttd | hu))
    for kind, sources in (("full", exp_m | tag), ("ld", returning | tag), ("st", exp_w)):
        dmb |= sequence(identity(sources), po, fence[DMB[kind]], po, identity(faults))

    ttd_before = sequence(order, identity(tlbi), dsb | sequence(dsb, identity(ifb), po))
    alias_reads = sequence(tr_ib, aliases & po, reverse(tr_ib)) & contexts
    trans_fault = faults if t["ets3"] else uncacheable if t["ets2"] else set()
    system = events - exp_m - tag
    relations = {
        "TranslationReadsFrom": sequence(identity(hu | ttd), rf) | sequence(rf, identity(hu | ttd)),
        "HardwareUpdateCoherenceAfter": (
            sequence(identity(exp_r), ca, identity(hu))
            | sequence(identity(hu), ca, identity(writes))
            | sequence(identity(writes), ca, identity(hu))
        ),
        "UncacheableTranslationFromRead": sequence(
            identity(x for x, y in tr_ib if y in uncacheable), ca, identity(writes)
        ),
        "TranslationInvalidationCoherenceAfter": sequence(
            identity(tlbi), order, identity(ttd), ca, identity(writes)
        ),
        "TranslationIntrinsic": tr_ib,
        "TranslationLocalSuccessor": sequence(tr_ib, identity(exp_m), po, identity(writes)),
        "EnhancedTranslationFault": sequence(identity(exp_m), po, identity(trans_fault), reverse(tr_ib)),
        "TranslationInvalidationHazard": (
            ttd_before | (sequence(reverse(tr_ib), ttd_before) & ext)
            | (sequence(alias_reads, ttd_before) & ext)
        ),
        "TranslationThroughDsb": {
            (i, j) for i, j in dsb if i in events and j in events and (i in system or j in system)
        },
        "TranslationThroughDmb": dmb,
        "TranslationThroughIfb": (
            {(i, j) for i, j in sequence(dsb, identity(ifb), po)
             if i in system or j in system}
            | sequence(tr_ib, identity(exp_m), po, identity(ifb), po)
        ),
    }
    return {(i, j, cause) for cause, edges in relations.items() for i, j in edges if j in events}


def candidate(direction, fault, barrier, alias, context, ifb, ets, update, conflict):
    observed_fault = [None, UNCACHEABLE, FAULT][fault]
    second_access = (
        event(1, 20, observed_fault)
        if observed_fault is not None
        else event(1, 20, READ, 0x80, word=LDR)
    )
    rows = [
        event(None, None, WRITE, 0, 1),
        event(1, 10, TTD, 0, 1),
        event(1, 10, READ, 0x80, word=LDR),
        event(1, 20, TTD, 0, 1),
        second_access,
        event(0, 10, TLBI),
        event(0, 60, WRITE, 0, 3),
        event(0, 50, TTD, 0, 1),
        event(0, 25, READ, 0, 1, LDR),
        event(0, 50, UPDATE, 0, 2) if update else event(0, 50, WRITE, 0x90, 2),
        event(0, 50, WRITE, 0x81, 3),
        event(0, 70, FAULT),
        event(None, None, WRITE, 0x80),
        event(0, 70, TTD, 0, 2 if update else 1),
        event(2, 5, WRITE, 0, 4),
    ]
    barriers = []
    if direction or barrier == "dsb-full":
        barriers.append([0, 20, DSB["full"]])
    if barrier != "none":
        family, kind = barrier.split("-")
        words = DSB if family == "dsb" else DMB
        barriers.append([0, 30, words[kind]])
    writes = [0, 12, 9, 14, 6, 10] if not conflict else [0, 12, 14, 9, 6, 10]
    reads = [[0, 1], [12, 2], [0, 3], [0, 7], [0, 8], [9 if update else 0, 13]]
    if observed_fault is None:
        reads.append([12, 4])
    return {
        "events": rows,
        "co": writes,
        "rf": reads,
        "rmw": [[7, 9]] if update else [],
        "hardware": [],
        "barriers": barriers,
        "translation": {
            "tr_ib": [[1, 2], [3, 4], [7, 10], [13, 11]],
            "tlbi_after": [([3, 5] if direction == 1 else [5, 3])] if direction else [],
            "aliases": [[2, 4]] if alias and observed_fault is None else [],
            "contexts": [[1, 3]] if context else [],
            "ifb": [[0, 40]] if ifb else [],
            "ets2": ets == 2,
            "ets3": ets == 3,
        },
    }


def break_before_make_trace():
    # Project the two descriptor bytes that encode validity and the page
    # address distinction in the native fixture.
    data_first, data_second = 0x40A00000, 0x40A01000
    return {
        "events": [
            event(None, None, WRITE, 1, 0x07),
            event(1, 10, TTD, 1, 0x07),
            event(1, 10, READ, data_first, 0x11, LDR),
            event(0, 10, WRITE, 1, 0),
            event(0, 30, TLBI),
            event(1, 20, TTD, 1, 0),
            event(1, 20, UNCACHEABLE),
            event(0, 50, WRITE, 1, 0x17),
            event(1, 30, TTD, 1, 0x17),
            event(1, 30, READ, data_second, 0x22, LDR),
            event(None, None, WRITE, data_first, 0x11),
            event(None, None, WRITE, data_second, 0x22),
            event(None, None, WRITE, 0, 3),
            event(1, 10, TTD, 0, 3),
            event(0, 10, WRITE, 0, 0),
            event(1, 20, TTD, 0, 0),
            event(0, 50, WRITE, 0, 3),
            event(1, 30, TTD, 0, 3),
        ],
        "co": [0, 3, 7, 10, 11, 12, 14, 16],
        "rf": [[0, 1], [10, 2], [3, 5], [7, 8], [11, 9], [12, 13], [14, 15], [16, 17]],
        "rmw": [],
        "hardware": [],
        "barriers": [[0, 20, DSB["st"]], [0, 40, DSB["full"]], [0, 60, DSB["st"]]],
        "translation": {
            "tr_ib": [[1, 2], [5, 6], [8, 9], [13, 2], [15, 6], [17, 9]],
            "tlbi_after": [[1, 4], [4, 5], [4, 8], [13, 4], [4, 15], [4, 17]],
            "aliases": [[2, 9]],
            "contexts": [[1, 8]],
            "ifb": [[0, 41]],
            "ets2": False,
            "ets3": False,
            "bbm": {"changes": [[0, 7]], "uncacheable": [3, 14], "scope": [[4, 7], [4, 16]]},
        },
    }


def break_before_make_cases():
    for break_classified, scope_matches, early_fence, late_fence in itertools.product(range(2), repeat=4):
        case = break_before_make_trace()
        bbm = case["translation"]["bbm"]
        if not break_classified:
            bbm["uncacheable"] = [14]
        if not scope_matches:
            bbm["scope"] = [[4, 16]]
        if not early_fence:
            case["barriers"].pop(0)
        if not late_fence:
            # A full DSB still completes the TLBI, after the new descriptor write.
            next(barrier for barrier in case["barriers"] if barrier[2] == DSB["full"])[1] = 55
            case["translation"]["tlbi_after"] = [[reader, 4] for reader in (1, 5, 8, 13, 15, 17)]
        yield case
    for in_scope in (False, True):
        case = break_before_make_trace()
        bbm = case["translation"]["bbm"]
        bbm["changes"] = [[1, 7]]
        if not in_scope:
            bbm["scope"] = []
        yield case


def expected_break_before_make(case, graph):
    fields = case["translation"].get("bbm")
    if not fields:
        return None
    events = case["events"]
    co = {
        (i, j)
        for rank, i in enumerate(case["co"])
        for j in case["co"][rank + 1 :]
        if events[i][4] == events[j][4]
    }
    ca = co | sequence(reverse({tuple(edge) for edge in case["rf"]}), co)
    ob = {tuple(edge) for edge in graph["ob"]}
    scope = {tuple(edge) for edge in fields["scope"]}
    tlbi = {i for i, row in enumerate(events) if row[2] == TLBI}
    uncacheable = set(fields["uncacheable"])
    cacheable = {i for i, row in enumerate(events) if row[4] is not None} - uncacheable
    change = sequence(identity(cacheable), {tuple(edge) for edge in fields["changes"]} & ca,
                      identity(cacheable))
    bbm = sequence(identity(cacheable), ca, identity(uncacheable), ob,
                   identity(tlbi), ob & scope, identity(cacheable))
    return [list(edge) for edge in sorted(change - bbm)]


def prove_boolean_compositions():
    (
        read_before, read_after, full, synchronized, ets, target_ttd, source_tr,
        alias, same_context, remote, later_write, fault, uncacheable, ets2, ets3,
    ) = [Bool(name) for name in (
        "read_before read_after full synchronized ets target_ttd source_tr alias same_context "
        "remote later_write fault uncacheable ets2 ets3"
    ).split()]
    via_dsb = And(full, Or(Not(target_ttd), ets))
    via_ifb = And(full, synchronized)
    ttd_before = Or(And(read_before, via_dsb), And(read_before, via_ifb))
    witness = And(read_before, full, Or(Not(target_ttd), ets, synchronized))
    obligations = [
        (ttd_before, witness),
        (And(source_tr, ttd_before, remote), And(witness, remote, source_tr)),
        (And(source_tr, alias, same_context, ttd_before, remote),
         And(witness, remote, source_tr, alias, same_context)),
        (And(read_after, later_write), And(later_write, read_after)),
        (Or(And(ets2, fault, uncacheable), And(ets3, fault)),
         And(fault, Or(ets3, And(ets2, uncacheable)))),
        (And(Not(read_after), read_before, via_dsb, later_write),
         And(witness, Not(read_after), later_write, Or(Not(target_ttd), ets))),
    ]
    for cat, reduced in obligations:
        solver = Solver()
        solver.add(Xor(cat, reduced))
        assert solver.check() == unsat
    return len(obligations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cat_directory", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--native-report", type=Path)
    args = parser.parse_args()
    for name, digest in CAT_SHA256.items():
        source = (args.cat_directory / name).read_bytes().replace(b"\r\n", b"\n")
        assert sha256(source).hexdigest() == digest, f"unexpected ArmARM-M.d source for {name}"
    cases = [
        candidate(*fields)
        for fields in itertools.product(
            range(3), range(3), ("none", "dsb-full", "dsb-ld", "dsb-st", "dmb-full", "dmb-ld", "dmb-st"),
            range(2), range(2), range(2), (0, 2, 3), range(2), range(2),
        )
    ]
    bbm_start = len(cases)
    cases.extend(break_before_make_cases())
    cases.append(break_before_make_trace())
    rejects = [
        ("InvalidTranslationInvalidation", "tlbi_after", [[2, 5]]),
        ("InvalidTranslationInvalidation", "tlbi_after", [[3, 5], [5, 3]]),
        ("InvalidTranslationIntrinsic", "tr_ib", [[3, 2]]),
        ("InvalidTranslationAlias", "aliases", [[4, 2]]),
        ("InvalidTranslationContext", "contexts", [[4, 3]]),
    ]
    invalid = []
    for _, key, value in rejects:
        extra = candidate(1, 0, "none", 0, 0, 0, 0, 0, 0)
        extra["translation"][key] = value
        invalid.append(extra)
    no_complete = candidate(1, 0, "none", 0, 0, 0, 0, 0, 0)
    no_complete["barriers"] = [[0, 20, DSB["ld"]]]
    rejects.append(("InvalidTranslationInvalidation", None, None))
    invalid.append(no_complete)
    for field, value, error in (
        ("uncacheable", [4], "InvalidDescriptorEffect"),
        ("scope", [[3, 7]], "InvalidBreakBeforeMakeScope"),
    ):
        extra = break_before_make_trace()
        extra["translation"]["bbm"][field] = value
        rejects.append((error, None, None))
        invalid.append(extra)
    budget = break_before_make_trace()
    budget.update(events=[event(None, None, WRITE, 0)], co=[0], rf=[], barriers=[],
                  expansion_limit=1)
    budget["translation"] = {
        "bbm": {"changes": [], "scope": [], "uncacheable": [0, 0]},
    }
    rejects.append(("Limit", None, None))
    invalid.append(budget)
    run = subprocess.run(
        [args.probe, "--observation"],
        input="".join(json.dumps(case) + "\n" for case in cases + invalid),
        text=True,
        capture_output=True,
        check=True,
    )
    results = [json.loads(row) for row in run.stdout.splitlines()]
    assert len(results) == len(cases) + len(invalid)
    for index, (case, result) in enumerate(zip(cases, results)):
        assert "error" not in result, (index, result)
        reference = expected(case)
        actual = {
            tuple(edge) for edge in result["edges"]
            if edge[2].startswith(("Translation", "EnhancedTranslation", "HardwareUpdate", "Uncacheable"))
        }
        assert actual == reference, (index, actual - reference, reference - actual)
        assert result["bbm"] == expected_break_before_make(case, result), (index, result)
        conflict = case["rmw"] and case["co"].index(14) < case["co"].index(9)
        if conflict:
            assert result["violation"].startswith("InterveningAtomicWrite"), (index, result)
    for (message, _, _), result in zip(rejects, results[len(cases) :]):
        assert result["error"].startswith(message), result
    native_shape = results[len(cases) - 1]
    assert native_shape["violation"] is None, native_shape
    assert not native_shape["bbm"], native_shape
    assert sum(result["bbm"] == [[0, 7]] for result in results[bbm_start:bbm_start + 16]) == 15
    assert results[bbm_start + 16]["bbm"] == [[1, 7]]
    assert results[bbm_start + 17]["bbm"] == []
    assert [4, 7, "TranslationInvalidationCoherenceAfter"] in native_shape["edges"]
    assert [2, 7, "TranslationInvalidationHazard"] in native_shape["edges"]
    search = subprocess.run(
        [args.probe, "--observation-search"],
        input=json.dumps(dict(break_before_make_trace(), max_candidates=30)) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    witness = json.loads(search.stdout)
    assert 0 < witness["checked"] <= 30
    assert [3, 5] in witness["rf"] and [7, 8] in witness["rf"]
    print(f"{len(cases):,} compiled candidate graphs, {len(rejects)} invalid projections, "
          f"and {prove_boolean_compositions()} SMT obligations")
    if args.native_report:
        native = json.loads(args.native_report.read_text(encoding="utf-8"))
        assert native["writer_cpu"] != native["reader_cpu"]
        assert native["break_far_el1"] == native["target_va"] == 0x100000
        assert native["break_esr_el1"] == 0x96000007
        assert native["reader_values"] == {
            "first_backing": 0x111, "second_backing": 0x222, "neighbor": 0x333,
        }
        counts = [
            row["break_faults"]
            for row in native["profiles"]
            if row["break_faults"] == row["old_mapping_reads"]
            == row["new_mapping_reads"] == row["unaffected_neighbor_reads"] > 0
        ]
        assert counts and len(counts) == len(native["profiles"])
        print(f"Compiled break-before-make projection covers the phases observed in "
              f"{sum(counts):,} QEMU remaps across {len(counts)} CPU profiles")


if __name__ == "__main__":
    main()
