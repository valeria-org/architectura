"""Check direct A64 ordering across explicit data and implicit tag accesses."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from pathlib import Path
import re
import subprocess

import z3

from arm64_release_acquire import observe_store_buffering


EVENTS = ("tag", "LDR", "LDR-XZR", "LDAR", "LDAPR", "LDNP", "STR", "STLR",
          "SWP-XZR-read", "SWP-XZR-write", "SWP-X2-read")
BARRIERS = ("none", "DMB-full", "DMB-ld", "DMB-st", "DSB-full", "DSB-ld", "DSB-st", "DSB-nXS")


def verify_sources(model, dependencies, semantics):
    text = model.read_text(encoding="utf-8")
    assert r"[Exp & (R \ NoRet) | Imp & Tag & R]; po; [dmb.ld]" in text
    assert r"[(Exp & R) \ NoRet | Imp & Tag & R]; po; [dsb.ld]" in text
    assert r"[Exp & W]; po; [dmb.st]; po; [Exp & W | MMU & FAULT]" in text
    assert r"[Exp & W]; po; [dsb.st]; po; [~(Imp & TTD & M | Imp & Instr & R)]" in text
    assert r"[Exp & M | Imp & Tag & R]; po; [dmb.full]; po; [Exp & M | Imp & Tag & R | MMU & FAULT]" in text
    assert r"[M | DC.CVAU | IC | TLBI]; po; [dsb.full]; po; [~(Imp & TTD & M | Imp & Instr & R)]" in text
    assert r"[Exp & W & L]; po; [Exp & R & A]" in text
    assert r"[(Exp & R & A) | (Exp & R & Q)]; po; [Exp & M | Imp & Tag & R | MMU & FAULT]" in text
    assert r"[Exp & M | Imp & Tag & R]; po; [Exp & W & L]" in text
    deps = dependencies.read_text(encoding="utf-8")
    assert re.search(r"^let addr = \[Exp & R\].*\[Exp & M \| Imp & Tag & R", deps, re.M)
    source = " ".join(semantics.read_text(encoding="utf-8").split())
    assert "access_anexp AArch64.nexp_annot Dir.R loc v Access.TAG" in source
    assert re.search(r"let read_tag_mem .*?do_read_tag_nexp", source)
    assert re.search(r"let delayed_check_tags .*?read_tag_mem", source)


def decode_probe(probe):
    rows = subprocess.check_output([probe, "--ordering-projection"], text=True).splitlines()
    matrix, composition = {}, {}
    for group, *fields in csv.reader(rows):
        if group == "matrix":
            key, causes = tuple(fields[:3]), fields[3:]
            assert key not in matrix and len(causes) == len(set(causes))
            matrix[key] = set(causes)
        else:
            assert group == "composition"
            key, causes = tuple(fields[:2]), fields[2:]
            assert key not in composition and len(causes) == len(set(causes))
            composition[key] = set(causes)
    assert set(matrix) == set(product(EVENTS, EVENTS, BARRIERS))
    return matrix, composition


def prove_matrix(matrix):
    source, target, barrier = z3.Ints("source target barrier")
    event_codes = {name: index for index, name in enumerate(EVENTS)}
    barrier_codes = {name: index for index, name in enumerate(BARRIERS)}

    def src(*names):
        return z3.Or(*(source == event_codes[name] for name in names))

    def dst(*names):
        return z3.Or(*(target == event_codes[name] for name in names))

    def fence(*names):
        return z3.Or(*(barrier == barrier_codes[name] for name in names))

    reads = src("LDR", "LDR-XZR", "LDAR", "LDAPR", "LDNP", "SWP-X2-read", "tag")
    writes = src("STR", "STLR", "SWP-XZR-write")
    direct = {
        "FollowingAcquire": src("LDAR", "LDAPR"),
        "PriorToRelease": dst("STLR"),
        "ReleaseBeforeRcscAcquire": z3.And(src("STLR"), dst("LDAR")),
        "dmb@4": z3.Or(fence("DMB-full"), z3.And(fence("DMB-ld"), reads),
                       z3.And(fence("DMB-st"), writes, dst("STR", "STLR", "SWP-XZR-write"))),
        "dsb@4": z3.Or(fence("DSB-full", "DSB-nXS"), z3.And(fence("DSB-ld"), reads),
                       z3.And(fence("DSB-st"), writes)),
    }
    assert all(causes <= direct.keys() for causes in matrix.values())
    for cause, expected in direct.items():
        table = z3.Or(*(z3.And(src(before), dst(after), fence(kind))
                        for (before, after, kind), causes in matrix.items() if cause in causes))
        solver = z3.Solver()
        solver.add(src(*EVENTS), dst(*EVENTS), fence(*BARRIERS), table != expected)
        result = solver.check()
        assert result == z3.unsat, (cause, result)


def check_composition(composition):
    common = {
        "dependency": set(),
        "rcpc": {"FollowingAcquire"},
        "rcsc": {"FollowingAcquire"},
        "barriers": {"dmb@4", "dsb@5"},
        "scope-exclude": {"dsb@5"},
        "scope-include": {"dmb@4", "dsb@5"},
        "write": {"addr"},
        "tag": {"addr"},
        "reverse": set(),
        "cross": set(),
        "same": set(),
        "outside": set(),
    }
    expected = {(profile, case): causes for profile in ("cat", "reference")
                for case, causes in common.items()}
    for case in ("dependency", "rcpc", "rcsc", "barriers", "scope-exclude", "scope-include", "outside"):
        expected["cat", case] = expected["cat", case] | {"addr"}
    assert composition == expected, (composition, expected)


def prove_litmus(matrix):
    for fence in ("DMB-st", "DSB-st", "DSB-full"):
        w0, r0, w1, r1 = z3.Ints("w0 r0 w1 r1")
        solver = z3.Solver()
        solver.add(r0 < w1, r1 < w0)
        if matrix["STR", "LDR", fence]:
            solver.add(w0 < r0, w1 < r1)
        result = solver.check()
        assert result == (z3.sat if fence == "DMB-st" else z3.unsat), (fence, result)
        print(f"{fence} store buffering with two initial reads = {result}")
    for fence, event in product(("DMB-ld", "DSB-ld"), ("SWP-XZR-read", "tag", "LDR-XZR")):
        before, after = z3.Ints("before after")
        solver = z3.Solver()
        solver.add(after < before)
        if matrix[event, "LDR", fence]:
            solver.add(before < after)
        result = solver.check()
        assert result == (z3.sat if event == "SWP-XZR-read" else z3.unsat), (fence, event, result)


def check_qemu(binary, elf):
    print(subprocess.check_output([binary, "--version"], text=True).splitlines()[0])
    cpus = ("a64fx", "cortex-a53", "cortex-a710", "max", "neoverse-n2")
    variants = {4: "DMB-st", 5: "DSB-st", 6: "DSB-full"}

    def run(case):
        cpu, kind = case
        rounds, both_zero = observe_store_buffering(binary, elf, cpu, kind)
        if kind == 6:
            assert both_zero == 0, (case, both_zero)
        return cpu, variants[kind], rounds, both_zero

    with ThreadPoolExecutor(max_workers=4) as executor:
        for cpu, variant, rounds, both_zero in executor.map(run, product(cpus, variants)):
            print(f"{cpu} {variant}: {both_zero:,} both-zero outcomes in {rounds:,} rounds")


def check_qemu_tag(binary, elf):
    output = subprocess.check_output([
        binary, "-M", "virt,secure=on,virtualization=on,mte=on", "-cpu", "max", "-accel", "tcg",
        "-nographic", "-monitor", "none", "-serial", "none",
        "-semihosting-config", "enable=on,target=native", "-device", f"loader,file={elf},cpu-num=0",
    ], stderr=subprocess.STDOUT, text=True, timeout=30)
    mismatch, unchanged, match, stored = (int(value, 16) for value in output.splitlines())
    assert mismatch & 0x3F == 0x11 and unchanged == 0x33, output
    assert match == 0 and stored == 0x77, output
    print("QEMU SWP XZR: tag mismatch faults without a write; matching tag stores 0x77")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("dependencies", type=Path)
    parser.add_argument("semantics", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--qemu", type=Path, nargs=2, metavar=("BINARY", "ELF"))
    parser.add_argument("--qemu-tag-fixture", type=Path, metavar="ELF")
    args = parser.parse_args()
    if args.qemu_tag_fixture and not args.qemu:
        parser.error("--qemu-tag-fixture requires --qemu")
    verify_sources(args.model, args.dependencies, args.semantics)
    matrix, composition = decode_probe(args.probe)
    prove_matrix(matrix)
    check_composition(composition)
    print(f"{len(matrix)} checked-lift pairs and {len(composition)} composition cases")
    prove_litmus(matrix)
    if args.qemu:
        check_qemu(*args.qemu)
        if args.qemu_tag_fixture:
            check_qemu_tag(args.qemu[0], args.qemu_tag_fixture)


if __name__ == "__main__":
    main()
