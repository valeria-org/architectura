"""Validate the MOPS trace, bounded ordering relation and native byte values."""

import argparse
import collections
import csv
import json
from pathlib import Path
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import z3


CASES = (
    (48, 16, 13, "cpyf"),
    (16, 19, 13, "cpyf"),
    (19, 16, 13, "cpy"),
    (16, 19, 13, "cpy"),
    (16, 16, 13, "cpy"),
    (48, 16, 0, "cpyf"),
    (17, 0, 13, "set"),
)


def verify_xml(archive, audit):
    stages = {"cpyfp", "cpyp", "setp", "setgp"}
    with tarfile.open(archive) as source:
        names = source.getnames()
        for stem in stages:
            entries = [name for name in names if name.endswith(f"/{stem}.xml")]
            current = [name for name in entries if "2026-09/" in name]
            document = ET.parse(source.extractfile((current or entries)[0]))
            desc = document.find(".//desc")
            text = " ".join("".join(desc.itertext()).split())
            assert "expected to be run in succession and to appear consecutively in memory" in text
            assert "IMPLEMENTATION DEFINED" in text
    rows = [r for r in json.loads(audit.read_text()) if "FEAT_MOPS" in r["features"]]
    assert all(r["status"] == "lifted" for r in rows)
    pages = collections.Counter(r["row"].split(".xml", 1)[0].split("_")[0][:3] for r in rows)
    counts = collections.Counter(r["detail"][:3] for r in rows)
    assert sum(counts.values()) == 120 and counts == {"CPY": 96, "SET": 24}, (pages, counts)
    return len(rows)


def verify_native(log):
    output = log.read_text(errors="replace")
    if "FVP_BEGIN" in output:
        assert "FVP_DONE=0" in output, log
        output = output.split("FVP_BEGIN", 1)[1].split("FVP_DONE=0", 1)[0]
    values = tuple(int(line, 16) for line in output.splitlines()
                   if re.fullmatch(r"[a-f0-9]{16}", line.strip()))
    if values == (0,):
        return 0
    assert values[0] == 1 and len(values) == 1 + 14 * len(CASES)
    for i, (dst, src, count, kind) in enumerate(CASES):
        nzcv, xd, xs, xn, *bytes_as_words = values[1 + i * 14:1 + (i + 1) * 14]
        got = b"".join(word.to_bytes(8, "little") for word in bytes_as_words)
        before = bytes(range(80))
        expected = bytearray(before)
        expected[dst:dst + count] = b"\x5a" * count if kind == "set" else before[src:src + count]
        assert got == expected and xn == 0 and nzcv == 0, (i, got)
        backward = kind == "cpy" and src < dst < src + count
        assert xd == dst + (0 if backward else count)
        if kind != "set":
            assert xs == src + (0 if backward else count)
    return len(CASES)


def verify_order():
    src, dst, size, read_index, write_index = z3.Ints("src dst size read_i write_i")
    pa_r, pa_w, read_instance, write_instance = z3.Ints("pa_r pa_w read_instance write_instance")
    read_time, write_time = z3.Ints("read_time write_time")
    backward, completed, other_cause = z3.Bools("backward completed other_cause")
    read_offset = z3.If(backward, size - 1 - read_index, read_index)
    write_offset = z3.If(backward, size - 1 - write_index, write_index)
    read_va, write_va = src + read_offset, dst + write_offset
    within_instruction = read_instance == write_instance
    same_va = read_va == write_va
    intrinsic = z3.And(within_instruction, completed, same_va)
    data_source = z3.And(within_instruction, completed, read_index == write_index)
    ordered = z3.Or(intrinsic, other_cause)
    schedule = z3.Implies(ordered, read_time < write_time)
    bounds = [size > 0, read_index >= 0, read_index < size, write_index >= 0, write_index < size]
    cases = (
        ("same VA inside a copy requires read before write", z3.unsat,
         [within_instruction, completed, same_va, write_time <= read_time]),
        ("distinct VAs to same PA do not contribute intrinsic order", z3.sat,
         [within_instruction, completed, z3.Not(same_va), pa_r == pa_w, read_index != write_index,
          z3.Not(other_cause), write_time < read_time]),
        ("new dynamic stage or restart leaves ordinary rules in charge", z3.unsat,
         [z3.Not(within_instruction), completed, same_va, intrinsic]),
        ("independent ordering cause survives missing intrinsic edge", z3.unsat,
         [z3.Not(within_instruction), other_cause, write_time <= read_time]),
        ("a faulted write cannot add an edge to a completed write", z3.unsat,
         [z3.Not(completed), intrinsic]),
        ("matching byte offsets alone give provenance, distinct from same VA", z3.sat,
         [within_instruction, completed, src != dst, data_source, z3.Not(intrinsic)]),
        ("shifted same-VA overlap uses differing offsets", z3.sat,
         [within_instruction, completed, src != dst, intrinsic, z3.Not(data_source)]),
        ("backward overlap reads a shared VA at an earlier offset", z3.unsat,
         [backward, src < dst, same_va, read_index >= write_index]),
        ("forward overlap reads a shared VA at an earlier offset", z3.unsat,
         [z3.Not(backward), dst < src, same_va, read_index >= write_index]),
    )
    for label, expected, query in cases:
        solver = z3.Solver()
        solver.add(*bounds, schedule, *query)
        assert solver.check() == expected, label
    return len(cases)


def verify_compiled(probe):
    output = subprocess.check_output([probe, "--ordering-edges"], text=True)
    stages, accesses, edges = {}, {}, set()
    for kind, *fields in csv.reader(output.splitlines()):
        if kind == "stage":
            instruction, copy, opaque_id, count = fields
            instruction = int(instruction)
            assert instruction not in stages
            stages[instruction] = copy == "true", int(opaque_id), int(count)
        elif kind == "access":
            instruction, index, direction, occurred, space, va, logical, offset = fields
            key = int(instruction), int(index)
            assert key not in accesses
            assert direction in ("Load", "Store") and occurred in ("true", "false")
            accesses[key] = (direction == "Load", occurred == "true", space,
                             int(va, 16), int(logical, 16), int(offset))
        elif kind == "edge":
            edge = tuple(map(int, fields))
            assert edge not in edges
            edges.add(edge)
    assert len(stages) == 25
    assert accesses.keys() == {(instruction, i) for instruction, (_, _, n) in stages.items()
                              for i in range(n)}
    assert all((instruction, before) in accesses and (instruction, after) in accesses
               for instruction, before, after in edges)
    assert any(load and not done for load, done, *_ in accesses.values())
    assert any(not load and not done for load, done, *_ in accesses.values())
    assert any(accesses[i, r][4] != accesses[i, w][4] for i, r, w in edges)
    assert any(accesses[i, r][5] != accesses[i, w][5] for i, r, w in edges)

    instruction, before, after = z3.Ints("instruction before after")
    copy = z3.Function("copy", z3.IntSort(), z3.BoolSort())
    is_read = z3.Function("is_read", z3.IntSort(), z3.IntSort(), z3.BoolSort())
    did_access = z3.Function("did_access", z3.IntSort(), z3.IntSort(), z3.BoolSort())
    location = z3.Function("location", z3.IntSort(), z3.IntSort(), z3.IntSort())
    locations = {key: i for i, key in enumerate({(v[2], v[3]) for v in accesses.values()})}
    solver = z3.Solver()
    solver.add(z3.Or(*(z3.And(instruction == instance, before >= 0, before < count,
                             after >= 0, after < count)
                      for instance, (_, _, count) in stages.items())))
    for instance, (copies, _, _) in stages.items():
        solver.add(copy(instance) == copies)
    for (instance, index), (reads, done, space, va, _, _) in accesses.items():
        solver.add(is_read(instance, index) == reads, did_access(instance, index) == done,
                   location(instance, index) == locations[space, va])
    # C25582 compares completed read/write effects within one dynamic copy
    # using VA and address space independently of capture indices.
    arm = z3.And(copy(instruction), is_read(instruction, before),
                 z3.Not(is_read(instruction, after)), did_access(instruction, before),
                 did_access(instruction, after),
                 location(instruction, before) == location(instruction, after))
    projected = z3.Or(*(z3.And(instruction == i, before == r, after == w) for i, r, w in edges))
    solver.add(arm != projected)
    assert solver.check() == z3.unsat
    return len(stages), len(accesses), len(edges)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("logs", nargs="*", type=Path)
    args = parser.parse_args()
    print(f"Official XML and checked lift census: {verify_xml(args.archive, args.audit)} MOPS rows")
    print(f"{verify_order()} bounded intrinsic-order and data-source obligations")
    stages, accesses, edges = verify_compiled(args.probe)
    print(f"{stages} compiled stages, {accesses} attempted accesses, {edges} projected edges")
    for log in args.logs:
        print(f"{log.stem}: {verify_native(log)} executed MOPS byte-value sequences")
