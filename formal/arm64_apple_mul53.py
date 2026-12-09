#!/usr/bin/env python3
"""Verify the compiled Apple MUL53 dataflow and its standard A64 lowering."""

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

import z3

from arm64_sve_division import prove_unsat
from arm64_wide_registers import lower, named_outputs


LANE_MASK = (1 << 53) - 1
# H10 hardware observations from TrungNguyen1909's MUL53 publication.
H10_INPUTS = ((0x2020202020202, 1), (0x6050403020100, 0x2020202020202))
H10_OUTPUTS = ((0xA1E140C060200, 0x2020202020202), (0x60B0F1214151, 0))


def vector(lanes, bits):
    return z3.BitVecVal(lanes[0] | lanes[1] << 64, bits)


def verify_compiled(probe):
    output = subprocess.run([str(probe.resolve())], check=True, capture_output=True, text=True)
    records = {
        record["mnemonic"]: record["proof"]["payload"]
        for record in map(json.loads, output.stdout.splitlines())
    }
    rng = random.Random(53)
    samples = [
        H10_INPUTS,
        ((0, LANE_MASK), (LANE_MASK, LANE_MASK)),
        ((1 << 53, 1 << 63), (2, 3)),
        ((1 << 52, (1 << 64) - 1), (1 << 52, 1)),
        *(tuple((rng.getrandbits(64), rng.getrandbits(64)) for _ in range(2))
          for _ in range(24)),
    ]
    results = []
    for mode, shift in (("MUL53LO", 0), ("MUL53HI", 53)):
        proof = records[mode]
        assert not proof["faults"]
        assert not proof["events"]
        terms, guards = lower(proof)
        roots = named_outputs(proof, terms)
        dest, src, result = (roots[name] for name in ("destination_before", "source", "result"))
        result_name = next(root["term"] for root in proof["roots"]
                           if root["kind"] == {"output": {"named": "result"}})
        prove_unsat(z3.Not(guards[result_name]), (mode, "definedness"))
        for offset in (0, 64):
            operands = [z3.ZeroExt(75, z3.Extract(offset + 52, offset, reg))
                        for reg in (dest, src)]
            product = operands[0] * operands[1]
            expected = z3.ZeroExt(11, z3.Extract(shift + 52, shift, product))
            lane = z3.Extract(offset + 63, offset, result)
            prove_unsat(z3.simplify(lane != expected), (mode, "lane", offset // 64))

        observed = []
        for inputs in samples:
            result_value = z3.simplify(z3.substitute(
                result, (dest, vector(inputs[0], dest.size())), (src, vector(inputs[1], src.size()))
            )).as_long()
            observed.append(tuple(result_value >> (64 * lane) & LANE_MASK for lane in range(2)))
        assert observed[0] == H10_OUTPUTS[shift != 0], (mode, observed[0])
        results.append(observed)
    print("Z3 verified both compiled MUL53 operations and reproduced the published H10 sample")
    return [(*input_lane, lo_lane, hi_lane)
            for (dest, src), lo, hi in zip(samples, *results)
            for input_lane, lo_lane, hi_lane in zip(zip(dest, src), lo, hi)]


# MUL and UMULH give both halves of a 128-bit product from masked input
# lanes. EXTR selects bits 116:53 before the result is truncated to 53 bits.
A64_LOWERING = """
.text
.global _start
_start:
    adr x2, samples
    adr x3, samples_end
1:
    ldp x4, x5, [x2], #16
    ldp x6, x7, [x2], #16
    and x4, x4, #0x001fffffffffffff
    and x5, x5, #0x001fffffffffffff
    mul x8, x4, x5
    umulh x9, x4, x5
    extr x9, x9, x8, #53
    and x8, x8, #0x001fffffffffffff
    and x9, x9, #0x001fffffffffffff
    cmp x8, x6
    b.ne 2f
    cmp x9, x7
    b.ne 2f
    cmp x2, x3
    b.ne 1b
    adr x1, passed
    b 3f
2:
    adr x1, failed
3:
    mov x0, #0x20
    hlt #0xf000
.section .rodata
.balign 8
passed: .quad 0x20026, 0
failed: .quad 0x20026, 1
samples:
"""


def verify_qemu(args, lanes):
    with tempfile.TemporaryDirectory(prefix="arm64-mul53-") as directory:
        scratch = Path(directory)
        asm, obj, image = (scratch / f"mul53.{suffix}" for suffix in ("S", "o", "elf"))
        asm.write_text(A64_LOWERING + "\n".join(
            "    .quad " + ", ".join(hex(value) for value in lane) for lane in lanes
        ) + "\nsamples_end:\n")
        subprocess.run(
            [args.assembler, "-triple=aarch64-none-elf", "-filetype=obj", str(asm), "-o", str(obj)],
            check=True,
        )
        subprocess.run([args.linker, "-Ttext=0x40200000", str(obj), "-o", str(image)], check=True)
        subprocess.run([
            args.qemu, "-M", "virt", "-cpu", "max", "-accel", "tcg", "-nographic",
            "-monitor", "none", "-serial", "none", "-semihosting-config", "enable=on,target=native",
            "-kernel", str(image),
        ], check=True, timeout=30)
    print(f"QEMU matched both standard A64 lowering results on {len(lanes)} lanes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    parser.add_argument("--assembler", default="llvm-mc")
    parser.add_argument("--linker", default="ld.lld.exe" if os.name == "nt" else "ld.lld")
    args = parser.parse_args()
    verify_qemu(args, verify_compiled(args.probe))


if __name__ == "__main__":
    main()
