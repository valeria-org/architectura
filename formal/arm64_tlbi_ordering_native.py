#!/usr/bin/env python3
"""Verify the Arm DDI0487 M.d D8.17.1 remap sequence on two QEMU PEs."""

import argparse
import json
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "architectura/tests/reference/fixtures/arm64_tlbi_ordering_qemu_probe.S"
)
CPUS = ("max", "cortex-a53", "cortex-a710", "neoverse-n1", "neoverse-n2", "a64fx")
ROUNDS = 64


def verify(qemu, cpu, image, scratch):
    log = scratch / f"{cpu}.log"
    native = subprocess.run(
        [
            qemu, "-M", "virt", "-accel", "tcg,thread=multi", "-cpu", cpu, "-smp", "2",
            "-nographic", "-monitor", "none", "-serial", "none",
            "-semihosting-config", "enable=on,target=native", "-d", "int", "-D", str(log),
            "-kernel", str(image),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    expected = f"tlbi-break-before-make: old={ROUNDS} break={ROUNDS} neighbor={ROUNDS} new={ROUNDS}"
    assert native.returncode == 0 and expected in native.stderr.splitlines(), (
        cpu, native.returncode, native.stdout, native.stderr
    )
    trace = log.read_text()
    aborts = re.findall(r"^Taking exception \d+ \[Data Abort\] on CPU (\d+)", trace, re.M)
    assert aborts == ["1"] * ROUNDS, (cpu, aborts)
    assert trace.count("...with ESR 0x25/0x96000007") == ROUNDS, cpu
    assert trace.count("...with FAR 0x100000\n") == ROUNDS, cpu
    return {
        "cpu": cpu,
        "old_mapping_reads": ROUNDS,
        "break_faults": len(aborts),
        "unaffected_neighbor_reads": ROUNDS,
        "new_mapping_reads": ROUNDS,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    parser.add_argument("--assembler", default="llvm-mc")
    parser.add_argument("--linker", default="ld.lld.exe" if os.name == "nt" else "ld.lld")
    parser.add_argument("--cpu", action="append", help="Repeat to select CPU profiles")
    parser.add_argument("--json", type=Path, help="Write structured observation counts")
    args = parser.parse_args()
    cpus = tuple(dict.fromkeys(args.cpu or CPUS))
    for cpu in cpus:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", cpu):
            parser.error(f"invalid CPU profile {cpu!r}")

    qemu_version = subprocess.check_output([args.qemu, "--version"], text=True).splitlines()[0]
    with tempfile.TemporaryDirectory(prefix="arm64-tlbi-ordering-") as directory:
        scratch = Path(directory)
        obj, image = scratch / "probe.o", scratch / "probe.elf"
        subprocess.run(
            [args.assembler, "-triple=aarch64-none-elf", "-filetype=obj", str(FIXTURE), "-o", str(obj)],
            check=True,
        )
        subprocess.run([args.linker, "-Ttext=0x40200000", str(obj), "-o", str(image)], check=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda cpu: verify(args.qemu, cpu, image, scratch), cpus))
    for row in results:
        print(
            f"{row['cpu']}: old={row['old_mapping_reads']} break={row['break_faults']} "
            f"neighbor={row['unaffected_neighbor_reads']} new={row['new_mapping_reads']}"
        )
    if args.json:
        report = {
            "qemu": qemu_version,
            "writer_cpu": 0,
            "reader_cpu": 1,
            "target_va": 0x100000,
            "neighbor_va": 0x101000,
            "break_esr_el1": 0x96000007,
            "break_far_el1": 0x100000,
            "reader_values": {"first_backing": 0x111, "second_backing": 0x222, "neighbor": 0x333},
            "profiles": results,
        }
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{ROUNDS * len(cpus):,} two-PE remaps across {len(cpus)} QEMU CPU profiles")


if __name__ == "__main__":
    main()
