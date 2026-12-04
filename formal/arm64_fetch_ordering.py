#!/usr/bin/env python3
"""Verify the resolved instruction-fetch projection against Arm ARM M.d CAT."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from pathlib import Path
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import z3

from arm64_tlbi_contracts import archive_member


POLICIES = ("CleanAndInvalidate", "Invalidate", "Coherent")
DEPENDENCIES = ("Control", "PickControl", "Address", "PickAddress")
CPUS = ("max", "cortex-a53", "cortex-a710", "a64fx", "neoverse-n1", "neoverse-n2")
BOUNDARIES = {
    "Isb": lambda exs, eis, eos: (True, True),
    "SupervisorCallEntry": lambda exs, eis, eos: (not exs or eis, not exs or eis),
    "OtherExceptionEntry": lambda exs, eis, eos: (not exs or eis, True),
    "ExceptionReturn": lambda exs, eis, eos: (not exs or eos, not exs or eos),
}


def verify_sources(cat, sysregs):
    models = {
        "aarch64hwreqs.cat": (
            "[Imp & Instr & R]; iico_data; [B]; (iico_ctrl | iico_ctrl; iico_data)",
            "[Imp & Instr & R]; po; [~(Imp & Instr & R)]",
            r'if not "ExS" || "EIS" then EXC-ENTRY else EXC-ENTRY \ SVC',
            'if not "ExS" || "EOS" then EXC-RET else {}',
            "let IFB = ISB | EXC-ENTRY-IFB | EXC-RET-IFB",
            "[Exp & R]; ctrl; [IFB]; po",
            "[Exp & R]; pick-ctrl-dep; [IFB]; po",
            "[Exp & R]; addr; [Exp & M]; po; [IFB]; po",
            "[Exp & R]; pick-addr-dep; [Exp & M]; po; [IFB]; po",
            "DSB-ob; [IFB]; po",
        ),
        "aarch64deps.cat": (
            "let ctrl = [Exp & R]; dtrm & po; [Rreg]; iico_data; [BCC]; po",
            "let pick-ctrl-dep = [Exp & R]; pick-dtrm & po; [Rreg]; iico_data; [BCC]; po",
        ),
        "aarch64.cat": (
            "IC-after; [IC]; DSB-ob | IC-after; [IC]; IFB-ob",
            'if "DIC" then ca else 0',
            "[Imp & Instr & R]; po; [Imp & Instr & R]; Instr-read-ordered-before",
            '[IC]; IC-after; [Imp & Instr & R]; ca; [W]; DC-after; [DC.CVAU]',
            'if not "DIC" && "IDC" then [IC]; IC-after; [Imp & Instr & R]; ca; [W]',
            'if "DIC" && "IDC" then [Imp & Instr & R]; ca; [W]',
            "rf; [Imp & Instr & R] | IC-after | [DC.CVAU]; DC-after; [W] | [W]; DC-after; [DC.CVAU]",
        ),
        "enumerations.cat": (
            r"unordered-pairs \ (no-choice | no-choice^-1)",
            "all-IC-Imp_Instr_R-enums rel = enumerate-ordered-pairs ( scl & (C_IC * (Imp & Instr & R))",
            "all-DC-Exp_W-enums rel = enumerate-ordered-pairs ( scl & (DC.CVAU * (Exp & W))",
        ),
    }
    for file, snippets in models.items():
        source = " ".join((cat / file).read_text(encoding="utf-8").split())
        for snippet in snippets:
            assert snippet in source, (file, snippet)
    registers = {
        "ctr_el0": {"IDC": (28, 28), "DIC": (29, 29)},
        "clidr_el1": {"LoC": (26, 24), "LoUIS": (23, 21), "LoUU": (29, 27)},
        "sctlr_el1": {"EIS": (22, 22), "EOS": (11, 11)},
        "id_aa64mmfr0_el1": {"ExS": (47, 44)},
    }
    definitions = {}
    with tarfile.open(sysregs) as archive:
        for register, fields in registers.items():
            tree = ET.parse(archive_member(archive, f"/AArch64-{register}.xml"))
            candidates = {field.findtext("field_name"): field for field in tree.findall(".//field")}
            for name, bits in fields.items():
                field = candidates[name]
                assert bits == tuple(int(field.findtext(f"field_{end}")) for end in ("msb", "lsb"))
                definitions[name] = " ".join(" ".join(field.itertext()).split())
    assert "If CTR_EL0.DIC is 1 then the value reported in this field must also be 1" in definitions["IDC"]
    assert "CLIDR_EL1.LoC == 0b000" in definitions["IDC"]
    assert "CLIDR_EL1.LoUIS == 0b000 and CLIDR_EL1.LoUU == 0b000" in definitions["IDC"]
    assert "All exception entries and exits are context synchronization events" in definitions["ExS"]
    assert "The memory model requirement for exception entry to generate an Instruction Fetch Barrier Effect" in definitions["EIS"]
    assert "An exception return from EL1 is not a context synchronization event" in definitions["EOS"]


def read_probe(probe):
    events, relations, contexts, edges = {}, defaultdict(set), {}, defaultdict(set)
    cache_rows = {}
    output = subprocess.check_output([probe], text=True)
    for group, *fields in csv.reader(output.splitlines(), skipinitialspace=True):
        match group:
            case "effect":
                name, pe, instruction, effect, kind = fields
                assert name not in events
                events[name] = (int(pe), int(instruction), int(effect), kind)
            case "relation":
                kind, before, after = fields
                assert (before, after) not in relations[kind]
                relations[kind].add((before, after))
            case "context":
                bits, name, sync, ifb = fields
                assert (int(bits), name) not in contexts
                contexts[int(bits), name] = (sync == "true", ifb == "true")
            case "cache":
                name, ctr, clidr, result = fields
                assert name not in cache_rows
                cache_rows[name] = (int(ctr), int(clidr), result)
            case "edge":
                bits, policy, before, after, *cause = fields
                key = (int(bits), policy)
                edge = (before, after, *cause)
                assert edge not in edges[key]
                edges[key].add(edge)
            case _:
                raise ValueError(f"Unknown probe row {group}")
    assert len(set(events.values())) == len(events)
    assert set(edges) == set(product(range(8), POLICIES))
    return events, relations, contexts, cache_rows, edges


def context_flags(bits):
    return tuple(bool(bits & mask) for mask in (4, 2, 1))


def cache_policy(ctr, clidr):
    idc = bool(ctr & (1 << 28))
    if ctr & (1 << 29):
        return "Some(Coherent)" if idc else "None"
    loc, louis, louu = ((clidr >> bit) & 7 for bit in (24, 21, 27))
    if idc or loc == 0 or louis == louu == 0:
        return "Some(Invalidate)"
    return "Some(CleanAndInvalidate)"


def compose(first, second):
    return {(start, end) for start, middle in first for pivot, end in second if middle == pivot}


def expected_graph(bits, policy, events, relations):
    classes = defaultdict(set)
    for event, (*_, kind) in events.items():
        classes[kind].add(event)
    fetches, decisions = classes["InstructionRead"], classes["Decision"]
    reads, explicit_writes = classes["ExplicitRead"], classes["ExplicitWrite"]
    writes = explicit_writes | classes["HardwareUpdate"]
    invalidates, cleans = classes["InvalidateInstructionCache"], classes["CleanDataToPou"]
    ifbs = set().union(*(classes[kind] for kind, flags in BOUNDARIES.items()
                         if flags(*context_flags(bits))[1]))
    same = {(a, b) for a, b in product(events, repeat=2) if events[a][:2] == events[b][:2]}
    po = {(a, b) for a, b in product(events, repeat=2)
          if events[a][0] == events[b][0] and events[a][1] < events[b][1]}
    edges = {(a, b, "f-ob") for a, b in po if a in fetches and b not in fetches}

    data = relations["data"] & same
    control = relations["control"] & same
    for fetch, decision in data & set(product(fetches, decisions)):
        for pivot, selected in control:
            if pivot == decision:
                edges.add((fetch, selected, "f-ib", decision, "-"))
                edges.update((fetch, value, "f-ib", decision, selected)
                             for source, value in data if source == selected)

    dsb = relations["dsb"] & po
    dsb_ifb = {(before, barrier) for before, barrier in dsb if barrier in ifbs}
    for before, barrier in dsb_ifb:
        edges.update((before, after, "ifb", barrier, "DSB", "-")
                     for start, after in po if start == barrier)
    for kind in DEPENDENCIES:
        pivots = classes["ConditionalBranch"] if "Control" in kind else reads | explicit_writes
        prefix = relations[kind] & po & set(product(reads, pivots))
        for before, witness in prefix:
            for barrier, after in compose(
                {(point, point) for point in ifbs if (witness, point) in po}, po
            ):
                edges.add((before, after, "ifb", barrier, kind, witness))

    fetch_ic = relations["ic"] & set(product(fetches, invalidates))
    ic_fetch = relations["ic"] & set(product(invalidates, fetches))
    write_dc = relations["dc"] & set(product(explicit_writes, cleans))
    dc_write = relations["dc"] & set(product(cleans, explicit_writes))
    ca = relations["ca"] & set(product(fetches, writes))
    edges.update((a, b, "ic-after") for a, b in fetch_ic | ic_fetch)
    edges.update((a, b, "dc-after") for a, b in write_dc | dc_write)
    for original, later in po & set(product(fetches, repeat=2)):
        if policy == "Coherent":
            edges.update((original, write, "ic-ob", later, "CA") for fetch, write in ca if fetch == later)
        for fetch, invalidate in fetch_ic:
            if fetch != later:
                continue
            edges.update((original, end, "ic-ob", later, "DSB", invalidate)
                         for ic, end in dsb if ic == invalidate and end not in fetches)
            for ic, barrier in dsb_ifb:
                if ic == invalidate:
                    edges.update((original, end, "ic-ob", later, "IFB", invalidate, barrier)
                                 for start, end in po if start == barrier)
    for fetch, write in ca:
        if policy == "Coherent":
            edges.add((fetch, write, "ic-ca", fetch, write))
            continue
        for invalidate, following in ic_fetch:
            if following != fetch:
                continue
            if policy == "Invalidate":
                edges.add((invalidate, write, "ic-ca", fetch, write))
            else:
                edges.update((invalidate, dc, "ic-ca", fetch, write)
                             for source, dc in write_dc if source == write)
    return edges


def prove_hazards():
    """Check critical enable and exclusion implications for symbolic witnesses."""
    exs, eis, eos, isb, svc, other, eret = z3.Bools("exs eis eos isb svc other eret")
    fetch_to_ic, ic_to_fetch, fetch_ca_write, write_to_dc = z3.Bools("f_ic ic_f f_ca_w w_dc")
    dic, idc, load_dependency, dsb_after_ic = z3.Bools("dic idc load_dep dsb_after_ic")
    boundary = z3.Or(isb, other, z3.And(svc, z3.Or(z3.Not(exs), eis)),
                     z3.And(eret, z3.Or(z3.Not(exs), eos)))
    ifb_ob = z3.And(load_dependency, boundary)
    ic_ob = z3.Or(z3.And(fetch_to_ic, dsb_after_ic), z3.And(dic, fetch_ca_write))
    ic_ca_dc = z3.And(z3.Not(dic), z3.Not(idc), ic_to_fetch, fetch_ca_write, write_to_dc)
    ic_ca_write = z3.And(z3.Not(dic), idc, ic_to_fetch, fetch_ca_write)
    dic_ca_write = z3.And(dic, idc, fetch_ca_write)

    obligations = (
        (z3.And(exs, z3.Not(eis), svc), z3.Not(ifb_ob)),
        (z3.And(exs, z3.Not(eos), eret), z3.Not(ifb_ob)),
        (z3.And(other, load_dependency), ifb_ob),
        (z3.And(eret, load_dependency, z3.Not(exs)), ifb_ob),
        (z3.And(fetch_to_ic, ic_ob), z3.Not(ic_ca_dc)),
        (z3.And(fetch_to_ic, ic_ob), z3.Not(ic_ca_write)),
        (z3.And(ic_to_fetch, z3.Not(dic)), z3.Not(ic_ob)),
        (z3.And(dic, fetch_ca_write), z3.And(ic_ob, dic_ca_write)),
        (z3.And(z3.Not(write_to_dc), z3.Not(dic), z3.Not(idc)), z3.Not(ic_ca_dc)),
    )
    for hypothesis, conclusion in obligations:
        solver = z3.Solver()
        solver.add(z3.PbEq([(kind, 1) for kind in (isb, svc, other, eret)], 1))
        solver.add(z3.Xor(fetch_to_ic, ic_to_fetch), z3.Implies(dic, idc))
        solver.add(hypothesis, z3.Not(conclusion))
        assert solver.check() == z3.unsat, (hypothesis, conclusion, solver.model())
    return len(obligations)


def check_native(qemu, elf, cpu):
    output = subprocess.check_output([
        qemu, "-M", "virt,secure=on,virtualization=on", "-cpu", cpu, "-accel", "tcg",
        "-nographic", "-monitor", "none", "-serial", "none",
        "-semihosting-config", "enable=on,target=native", "-device", f"loader,file={elf},cpu-num=0",
    ], text=True, stderr=subprocess.STDOUT, timeout=30)
    mmfr0, ctr, clidr, supervisor_calls, old, new = (
        int(value, 16) for value in output.strip().splitlines()
    )
    assert (supervisor_calls, old, new) == (4, 1, 2), (cpu, output)
    assert mmfr0 >> 44 & 15 in (0, 1)
    policy = cache_policy(ctr, clidr)
    assert policy != "None", (cpu, ctr, clidr)
    return f"{cpu}: ExS={mmfr0 >> 44 & 15}, cache={policy}, 4 SVC/ERET, code 1→2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cat", type=Path, required=True, help="Pinned ArmARM-M.d CAT directory")
    parser.add_argument("--sysregs", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--qemu", type=Path)
    parser.add_argument("--elf", type=Path)
    args = parser.parse_args()
    if bool(args.qemu) != bool(args.elf):
        parser.error("--qemu and --elf must be provided together")
    verify_sources(args.cat, args.sysregs)
    events, relations, contexts, cache_rows, observed = read_probe(args.probe)
    expected_contexts = {(bits, name): BOUNDARIES[kind](*context_flags(bits))
                         for bits in range(8) for name, (*_, kind) in events.items()
                         if kind in BOUNDARIES}
    assert contexts == expected_contexts
    assert {label: row[2] for label, row in cache_rows.items()} == {
        label: cache_policy(*row[:2]) for label, row in cache_rows.items()
    }
    for (bits, policy), actual in observed.items():
        expected = expected_graph(bits, policy, events, relations)
        assert actual == expected, (bits, policy, "missing", expected - actual, "extra", actual - expected)
    obligations = prove_hazards()
    print(f"{len(observed) * len(events)**2} exact compiled pair comparisons, "
          f"{sum(map(len, observed.values()))} direct causes, {len(contexts)} boundary decisions, "
          f"{len(cache_rows)} cache register configurations, {obligations} UNSAT obligations")
    if args.qemu:
        with ThreadPoolExecutor(max_workers=len(CPUS)) as pool:
            for result in pool.map(lambda cpu: check_native(args.qemu, args.elf, cpu), CPUS):
                print(result)


if __name__ == "__main__":
    main()
