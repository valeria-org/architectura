"""Check explicit A64 release/acquire edges from the checked lift probe."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import z3


OPERATIONS = ("LDR", "STR", "LDAR", "LDAPR", "STLR", "LDLAR", "STLLR")
PLACEMENTS = ("po", "reverse", "same", "cross", "out-of-scope", "in-scope")
CAUSES = ("FollowingAcquire", "PriorToRelease", "ReleaseBeforeRcscAcquire")


def verify_sources(model, archive):
    text = model.read_text(encoding="utf-8")
    assert "[Exp & W & L]; po; [Exp & R & A]" in text
    assert "[(Exp & R & A) | (Exp & R & Q)]; po; [Exp & M | Imp & Tag & R | MMU & FAULT]" in text
    assert "[Exp & M | Imp & Tag & R]; po; [Exp & W & L]" in text
    with tarfile.open(archive) as source:
        for mnemonic, descriptor in {
            "ldar": "CreateAccDescAcqRel(MemOp_LOAD, tagchecked, acquire, t)",
            "ldapr": "CreateAccDescLDAcqPC(tagchecked, acquirepc, t)",
            "stlr": "CreateAccDescAcqRel(MemOp_STORE, tagchecked, acquire, t)",
            "ldlar": "CreateAccDescLOR(MemOp_LOAD, tagchecked, acquire, t)",
            "stllr": "CreateAccDescLOR(MemOp_STORE, tagchecked, acquire, t)",
        }.items():
            member = source.getmember(f"ISA_A64_xml_A_profile-2026-09/{mnemonic}.xml")
            page = ET.parse(source.extractfile(member))
            assert descriptor in "\n".join("".join(node.itertext()) for node in page.iter("pstext"))


def load_edges(probe):
    rows = subprocess.check_output([probe, "--release-acquire"], text=True).splitlines()
    results = {}
    for location, source, target, *causes in csv.reader(rows):
        key = (location, source, target)
        assert key not in results and len(set(causes)) == len(causes)
        results[key] = set(causes)
    expected = {
        (location, source, target)
        for location in PLACEMENTS for source in OPERATIONS for target in OPERATIONS
        if location not in ("out-of-scope", "in-scope") or target == "STLR"
    }
    assert set(results) == expected
    for (_, source, target), causes in results.items():
        if {source, target} & {"LDLAR", "STLLR"}:
            assert causes == {"out-of-model"}
        else:
            assert causes <= set(CAUSES)
    return results


def check_relation(edges):
    codes = {name: index for index, name in enumerate(OPERATIONS)}
    placements = {name: index for index, name in enumerate(PLACEMENTS)}
    position, source, target = z3.Ints("position source target")
    models = [(placement, before, after) for placement, before, after in edges
              if "out-of-model" not in edges[placement, before, after]]

    def at(placement, before, after):
        return z3.And(position == placements[placement], source == codes[before], target == codes[after])

    # Specialize the three CAT clauses to explicit reads/writes. The domain
    # carries validated program positions and the two exercised RLCS cases.
    po = z3.Or(position == placements["po"], position == placements["in-scope"],
               position == placements["out-of-scope"])
    cat = (
        z3.And(po, z3.Or(source == codes["LDAR"], source == codes["LDAPR"])),
        z3.And(po, target == codes["STLR"], position != placements["out-of-scope"]),
        z3.And(po, source == codes["STLR"], target == codes["LDAR"]),
    )
    for cause, specified in zip(CAUSES, cat):
        lifted = z3.Or(*(at(*key) for key in models if cause in edges[key]))
        solver = z3.Solver()
        solver.add(z3.Or(*(at(*key) for key in models)), lifted != specified)
        result = solver.check()
        assert result == z3.unsat, (cause, result)
    return len(models)


def check_litmus(edges):
    def ordered(first, second):
        return bool(edges["po", first, second])

    for load in ("LDAR", "LDAPR"):
        left_write, left_read, right_write, right_read = z3.Ints("wl rl wr rr")
        solver = z3.Solver()
        solver.add(left_read < right_write, right_read < left_write)
        if ordered("STLR", load):
            solver.add(left_write < left_read, right_write < right_read)
        result = solver.check()
        assert result == (z3.unsat if load == "LDAR" else z3.sat), (load, result)
        print(f"STLR; {load} store buffering with two initial reads = {result}")

    for load in ("LDAR", "LDAPR", "LDR"):
        payload_write, publish, observe, payload_read = z3.Ints("payload publish observe read")
        solver = z3.Solver()
        solver.add(publish < observe, payload_read < payload_write)
        if ordered("STR", "STLR"):
            solver.add(payload_write < publish)
        if ordered(load, "LDR"):
            solver.add(observe < payload_read)
        result = solver.check()
        assert result == (z3.sat if load == "LDR" else z3.unsat), (load, result)
        print(f"{load} message passing with stale payload = {result}")


def run_qemu_litmus(binary, elf, cpu, kind):
    entry = int.from_bytes(elf.read_bytes()[24:32], "little")
    command = [
        binary, "-M", "virt,secure=on,virtualization=on", "-accel", "tcg,thread=multi",
        "-cpu", cpu, "-smp", "2", "-nographic", "-monitor", "none", "-serial", "none",
        "-semihosting-config", "enable=on,target=native",
        "-device", f"loader,file={elf},cpu-num=0", "-device", f"loader,addr={entry:#x},cpu-num=1",
        "-device", f"loader,addr=0x40100000,data={kind},data-len=8",
    ]
    return subprocess.check_output(command, stderr=subprocess.STDOUT, text=True, timeout=30)


def observe_store_buffering(binary, elf, cpu, kind):
    output = run_qemu_litmus(binary, elf, cpu, kind)
    actual, rounds, both_zero, left_one, right_one, invalid = map(
        lambda value: int(value, 16), output.splitlines())
    assert actual == kind and rounds == 16_384 and invalid == 0, (cpu, kind, output)
    both_one = left_one + right_one + both_zero - rounds
    assert 0 <= both_one <= min(left_one, right_one), (cpu, kind, output)
    return rounds, both_zero


def check_qemu(binary, elf, expect_rcsc):
    print(subprocess.check_output([binary, "--version"], text=True).splitlines()[0])
    rcpc_cpus = {"max", "neoverse-n2", "cortex-a710"}
    cases = [(cpu, kind) for cpu in sorted(rcpc_cpus | {"a64fx", "cortex-a53"})
             for kind in range(4) if kind != 2 or cpu in rcpc_cpus]

    def run(case):
        cpu, kind = case
        rounds, both_zero = observe_store_buffering(binary, elf, cpu, kind)
        if kind == 3 or (kind == 1 and expect_rcsc):
            assert both_zero == 0, (case, both_zero)
        return cpu, ("ordinary", "RCsc", "RCpc", "RCsc+DMB")[kind], rounds, both_zero

    with ThreadPoolExecutor(max_workers=4) as executor:
        for cpu, variant, rounds, both_zero in executor.map(run, cases):
            print(f"{cpu} {variant}: {both_zero:,} both-zero outcomes in {rounds:,} rounds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--qemu", type=Path, nargs=2, metavar=("BINARY", "ELF"))
    parser.add_argument("--expect-rcsc", action="store_true", help="require the QEMU RCsc fix")
    args = parser.parse_args()
    verify_sources(args.model, args.archive)
    edges = load_edges(args.probe)
    bound = check_relation(edges)
    print(f"{len(edges)} checked-lift pairs, {bound} in the explicit data-access relation")
    check_litmus(edges)
    if args.qemu:
        check_qemu(*args.qemu, args.expect_rcsc)


if __name__ == "__main__":
    main()
