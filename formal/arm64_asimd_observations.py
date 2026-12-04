"""Check concrete AdvSIMD tag observations and their Arm ordering causes."""

import argparse
import csv
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import z3

from arm64_ordering_projection import decode_probe, verify_sources


LOAD, STORE, SP_LOAD = 0x0D404040, 0x0D004040, 0x0D4043E0
BASE = 0x4000
SYNC_FAULT = "aarch64.asimd.tag_check"
PERMISSION = "aarch64.asimd.permission"


def verify_asl(shared_xml):
    functions = {}
    for section in ET.parse(shared_xml).iter("ps"):
        code = section.find("pstext")
        if code is not None:
            functions[section.get("name", "").rsplit("/", 1)[-1]] = " ".join(
                "".join(code.itertext()).split())
    lookup = functions["AArch64_AllocationTagCheck"]
    assert "MemTag_AllocationTagged" in lookup and "Fault_TagCheck" in lookup
    assert "if ltag != readtag" in lookup
    admission = functions["AArch64_CheckTag"]
    assert "AArch64_AllocationTagCheck" in admission and "AArch64_ReportTagCheckFault" in admission


def tag(offset, backing, logical, result):
    valid = result not in ("Unavailable", "Invalid(16)")
    return "tag", offset, backing, backing & ~15, logical, result, valid, valid


def data(offset, backing, width):
    return "data", offset, backing, width


def expected_cases():
    cases = {}
    for word in (LOAD, STORE):
        effects = [data(0, BASE, 16)]
        cases[word, 4] = "ok", [tag(0, BASE, 2, "Match(2)"), *effects]
        cases[word, 0] = SYNC_FAULT, [tag(0, BASE, 1, "SynchronousMismatch(2)")]
        cases[word, 64] = "ok", [tag(0, BASE, 1, "AsynchronousMismatch(2)"), *effects]
        cases[word, 192] = "ok", effects
        cases[word, 3] = "ok", effects
        cases[word, 16] = PERMISSION, []
        cases[word, 16384] = "unsupported", [tag(0, BASE, 1, "Unavailable")]
        cases[word, 32768] = "unsupported", [tag(0, BASE, 1, "Invalid(16)")]
        first = tag(0, BASE + 15, 1, "Match(1)")
        unsplit_sync = tag(0, BASE + 15, 1, "SynchronousMismatch(0)")
        unsplit_async = tag(0, BASE + 15, 1, "AsynchronousMismatch(0)")
        unsplit_sync = (*unsplit_sync[:3], BASE + 16, *unsplit_sync[4:])
        unsplit_async = (*unsplit_async[:3], BASE + 16, *unsplit_async[4:])
        cases[word, 40] = SYNC_FAULT, [first, unsplit_sync]
        cases[word, 104] = "ok", [first, unsplit_async, data(0, BASE + 15, 16)]
        prefix = data(0, BASE + 15, 8)
        sync = tag(1, BASE + 16, 1, "SynchronousMismatch(0)")
        asynchronous = tag(1, BASE + 16, 1, "AsynchronousMismatch(0)")
        tail = data(1, BASE + 16, 8)
        if word == LOAD:
            cases[word, 4096 | 40] = SYNC_FAULT, [first, prefix, sync]
            cases[word, 4096 | 104] = "ok", [first, prefix, asynchronous, tail]
        else:
            cases[word, 4096 | 40] = SYNC_FAULT, [first, sync, prefix]
            cases[word, 4096 | 104] = "ok", [first, asynchronous, prefix, tail]
    cases[SP_LOAD, 0] = "ok", [data(0, BASE, 16)]
    return cases


def check_compiled(probe):
    expected = expected_cases()
    request = "".join(f"{word:08x} {flags}\n" for word, flags in expected)
    rows = subprocess.check_output([probe, "--observations"], input=request, text=True).splitlines()
    actual, reached = {}, set()
    for kind, *fields in csv.reader(rows):
        if kind == "result":
            word, flags, status = fields
            case = int(word, 16), int(flags)
            assert case not in actual
            actual[case] = status, []
        elif kind == "attempt":
            index, prior, direction, width, address, error = fields
            assert case not in reached and int(index) == 0 and int(prior) > 0 and int(width) == 16
            assert direction == ("Store" if case[0] == STORE else "Load")
            assert error == ("false" if status == "ok" else "true")
            reached.add(case)
            origin = int(address, 16)
        elif kind == "tag":
            offset, logical_address, backing, granule, logical, result, dmb, dsb = fields
            assert int(logical_address, 16) == origin + int(offset)
            actual[case][1].append((kind, int(offset), int(backing, 16), int(granule, 16),
                                    int(logical), result, dmb == "true", dsb == "true"))
        else:
            assert kind == "data"
            offset, logical_address, backing, width = fields
            assert int(logical_address, 16) == origin + int(offset)
            actual[case][1].append((kind, int(offset), int(backing, 16), int(width)))
    assert reached == set(expected)
    for case, (status, observations) in expected.items():
        assert actual.get(case) == (status, observations), (case, actual.get(case), expected[case])
    assert set(actual) == set(expected)
    return actual


def prove_tag_order(observations, ordering_probe):
    matrix, _ = decode_probe(ordering_probe)
    for variant, kind, column in (("DMB-ld", "dmb@4", -2), ("DSB-ld", "dsb@4", -1)):
        atomic, tag_read, subsequent = z3.Ints("atomic tag_read subsequent")
        concrete = observations[LOAD, 0][1][0]
        assert concrete[0] == "tag" and concrete[column]
        assert kind not in matrix["SWP-XZR-read", "LDR", variant]
        solver = z3.Solver()
        solver.add(tag_read < subsequent)
        solver.push()
        solver.add(subsequent < atomic)
        assert solver.check() == z3.sat
        solver.pop()
        solver.add(subsequent < tag_read)
        assert solver.check() == z3.unsat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_pseudocode", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("dependencies", type=Path)
    parser.add_argument("semantics", type=Path)
    parser.add_argument("asimd_probe", type=Path)
    parser.add_argument("ordering_probe", type=Path)
    args = parser.parse_args()
    verify_asl(args.archive_pseudocode)
    verify_sources(args.model, args.dependencies, args.semantics)
    observations = check_compiled(args.asimd_probe)
    prove_tag_order(observations, args.ordering_probe)
    print(f"{len(observations)} compiled attempts and four SMT tag/NoRet obligations")


if __name__ == "__main__":
    main()
