"""Verify resolved A64 dependency causes against ArmARM-M.d-concurrency."""

import argparse
import csv
from itertools import product
from pathlib import Path
import subprocess

import z3


def verify_sources(dependencies, requirements, utilities):
    deps = dependencies.read_text(encoding="utf-8")
    hw = requirements.read_text(encoding="utf-8")
    util = utilities.read_text(encoding="utf-8")
    assert "let intervening(S,r) = r; [S]; r" in util
    assert "[Exp & M | Imp & Tag & R]; (po & same-loc); [Exp & W]" in deps
    assert "let lmrs = [W]; ((po & same-loc) & ~(intervening(W,(po & same-loc)))); [R]" in deps
    assert "let data = [Exp & R]; dtrm & po; [Rreg]; iico_data & ii_data; [Exp & W]" in deps
    assert "let addr = [Exp & R]; dtrm & po; [Rreg]; iico_data & ii_addr; [Exp & M | Imp & Tag & R" in deps
    assert "let ctrl = [Exp & R]; dtrm & po; [Rreg]; iico_data; [BCC]; po" in deps
    assert "ctrl; [Exp & W | HU | TLBI | DC.CVAU | IC]" in hw
    assert "addr; [Exp & M]; po; [Exp & W | HU]" in hw
    assert "addr; [Exp & M]; lmrs; [Exp & R | Imp & Tag & R]" in hw
    assert "data; [Exp & M]; lmrs; [Exp & R | Imp & Tag & R]" in hw


def observed(probe):
    text = subprocess.check_output([probe], text=True)
    events, locations, provenance, outputs = {}, set(), [], set()
    for kind, *fields in csv.reader(text.splitlines()):
        if kind == "effect":
            name, pe, instruction, local, effect_kind = fields
            assert name not in events
            events[name] = (int(pe), int(instruction), int(local), effect_kind)
        elif kind == "loc":
            locations.add(tuple(fields))
        elif kind == "provenance":
            provenance.append(tuple(fields))
        elif kind == "lmrs":
            profile, before, after = fields
            row = ("lmrs", profile, before, after)
            assert row not in outputs
            outputs.add(row)
        else:
            assert kind == "edge"
            profile, before, after, cause, *witness = fields
            row = (cause, profile, before, after, *witness)
            assert row not in outputs
            outputs.add(row)
    assert len(events) == 21
    assert len({point[:3] for point in events.values()}) == len(events)
    return events, locations, provenance, outputs


def specialize_cat(events, locations, provenance):
    explicit_reads = {name for name, effect in events.items() if effect[-1] == "read"}
    explicit_writes = {name for name, effect in events.items() if effect[-1] == "write"}
    tags = {name for name, effect in events.items() if effect[-1] == "tag"}
    reads = explicit_reads | tags
    explicit = explicit_reads | explicit_writes
    po = {(before, after) for before, after in product(events, repeat=2)
          if events[before][0] == events[after][0] and events[before][1] < events[after][1]}
    poloc = po & locations
    intervening = {(before, after) for before, via in poloc for source, after in poloc
                   if via == source and via in explicit_writes}
    lmrs = {pair for pair in poloc - intervening if pair[0] in explicit_writes and pair[1] in reads}
    lmws = {pair for pair in poloc if pair[0] in explicit | tags and pair[1] in explicit_writes}
    addr = {(before, after) for kind, before, after, *extra in provenance
            if kind == "addr" and before in explicit_reads and (before, after) in po}
    data = {(before, after) for kind, before, after, *extra in provenance
            if kind == "data" and before in explicit_reads and after in explicit_writes
            and (before, after) in po}
    control = {(before, after, pe, branch)
               for kind, before, pe, *branch_field in provenance if kind == "ctrl"
               for branch in branch_field for after in explicit_writes
               if before in explicit_reads and events[after][0] == int(pe) == events[before][0]
               and events[before][1] < int(branch) < events[after][1]}
    addr_w = {(before, after, via) for before, via in addr for source, after in po
              if source == via and via in explicit and after in explicit_writes}
    addr_lmrs = {(before, after, via) for before, via in addr for previous, after in lmrs
                 if previous == via and via in explicit}
    data_lmrs = {(before, after, via) for before, via in data for previous, after in lmrs
                 if previous == via}
    expected = set()
    for profile in ("cat", "reference"):
        direct_addr = addr if profile == "cat" else {pair for pair in addr if pair[1] != "ldnp"}
        for cause, relation in (("addr", direct_addr), ("data", data), ("ctrl", control),
                                ("addr-w", addr_w), ("addr-lmrs", addr_lmrs),
                                ("data-lmrs", data_lmrs), ("lmrs", lmrs), ("lmws", lmws)):
            expected.update((cause, profile, *tuple_) for tuple_ in relation)
    return expected


def prove_projection(expected, actual):
    relation_kinds = {row[0] for row in expected | actual}
    for kind in sorted(relation_kinds):
        expected_edges = {row[1:] for row in expected if row[0] == kind}
        actual_edges = {row[1:] for row in actual if row[0] == kind}
        domain = {edge: index for index, edge in enumerate(sorted(expected_edges | actual_edges))}
        edge = z3.Int("edge")
        solver = z3.Solver()
        solver.add(z3.Or(*(edge == domain[e] for e in expected_edges)) !=
                   z3.Or(*(edge == domain[e] for e in actual_edges)))
        assert solver.check() == z3.unsat, (kind, expected_edges ^ actual_edges)
    return len(relation_kinds)


def check_witnesses(edges):
    assert ("addr", "cat", "source", "ldnp") in edges
    assert ("addr", "reference", "source", "ldnp") not in edges
    assert ("addr-w", "reference", "source", "later-write", "ldnp") in edges
    assert ("addr-w", "cat", "source", "later-write", "addr-tag") not in edges
    assert ("ctrl", "cat", "source", "later-write", "0", "5") in edges
    assert ("lmrs", "cat", "data-write", "data-read") in edges
    assert ("lmrs", "cat", "data-write", "overridden-read") not in edges
    assert ("lmrs", "cat", "wide-write", "narrow-read") in edges
    assert ("addr-lmrs", "cat", "source", "tag-read", "tag-before") in edges
    assert ("data-lmrs", "cat", "source", "data-read", "data-write") in edges
    assert ("lmws", "cat", "data-write", "later-write") in edges
    assert ("lmws", "cat", "prior-tag", "tag-write") in edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dependencies", type=Path)
    parser.add_argument("requirements", type=Path)
    parser.add_argument("utilities", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--qemu", type=Path, nargs=2, metavar=("BINARY", "ELF"))
    args = parser.parse_args()
    verify_sources(args.dependencies, args.requirements, args.utilities)
    events, locations, provenance, actual = observed(args.probe)
    expected = specialize_cat(events, locations, provenance)
    proof_count = prove_projection(expected, actual)
    check_witnesses(actual)
    print(f"{len(events)} effects, {2 * len(events)**2} compiled pairs, {proof_count} SMT equivalence obligations")
    if args.qemu:
        binary, elf = args.qemu
        for cpu in ("max", "cortex-a53", "cortex-a710", "a64fx", "neoverse-n2"):
            subprocess.run([
                binary, "-M", "virt,secure=on,virtualization=on", "-accel", "tcg", "-cpu", cpu,
                "-nographic", "-monitor", "none", "-serial", "none",
                "-semihosting-config", "enable=on,target=native", "-device", f"loader,file={elf},cpu-num=0",
            ], check=True, timeout=30)
            print(f"QEMU {cpu}: dependent loads, conditional store, and same-location result matched")


if __name__ == "__main__":
    main()
