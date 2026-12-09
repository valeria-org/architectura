#!/usr/bin/env python3
"""Check Apple private routes and standard QEMU's unsupported-ISA boundary."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile


# Include the ends of the published ranges, each SDSB domain, and XNU's exact INCPA4K word.
WORDS = (
    0x00200800, 0x00200BFF, 0x00200C00, 0x00200FFF, 0x00201440, 0x0020145F,
    0x00201460, 0x00201461, 0x00201462, 0x00201463, 0x00201308,
)


def assembly(words=WORDS):
    instructions = "".join(f"    .inst 0x{word:08x}\n" for word in words)
    return f"""
.text
.global _start
_start:
    adr x0, vectors
    msr vbar_el1, x0
    isb
    mov x10, #0
probes:
{instructions}done:
    cmp x10, #{len(words)}
    b.ne failed
    adr x1, passed_result
    b exit
failed:
    adr x1, failed_result
exit:
    mov x0, #0x20
    hlt #0xf000

.balign 2048
vectors:
.rept 16
    b sync
    .balign 128
.endr

sync:
    mrs x11, esr_el1
    lsr x11, x11, #26
    cbnz x11, failed
    mrs x11, elr_el1
    adr x12, probes
    add x12, x12, x10, lsl #2
    cmp x11, x12
    b.ne failed
    adr x12, done
    cmp x11, x12
    b.hs failed
    add x10, x10, #1
    add x11, x11, #4
    msr elr_el1, x11
    eret

.balign 8
passed_result: .quad 0x20026, 0
failed_result: .quad 0x20026, 1
"""


def verify_qemu(args, words=WORDS):
    with tempfile.TemporaryDirectory(prefix="arm64-apple-system-") as directory:
        scratch = Path(directory)
        source, obj, image = (scratch / f"apple-system.{suffix}" for suffix in ("S", "o", "elf"))
        source.write_text(assembly(words), encoding="utf-8")
        subprocess.run(
            [args.assembler, "-triple=aarch64-none-elf", "-filetype=obj", str(source), "-o", str(obj)],
            check=True,
        )
        subprocess.run([args.linker, "-Ttext=0x40200000", str(obj), "-o", str(image)], check=True)
        subprocess.run([
            args.qemu, "-M", "virt", "-cpu", "max", "-accel", "tcg,thread=single",
            "-smp", "1", "-m", "128", "-display", "none", "-monitor", "none",
            "-serial", "none", "-nic", "none", "-semihosting-config", "enable=on,target=native",
            "-kernel", str(image),
        ], check=True, timeout=30)
    print(f"QEMU max took Undefined Instruction on all {len(words)} sampled Apple private words")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--no-qemu", action="store_true", help="run the native dispatch probe only")
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    parser.add_argument("--assembler", default="llvm-mc")
    parser.add_argument("--linker", default="ld.lld.exe" if os.name == "nt" else "ld.lld")
    args = parser.parse_args()
    subprocess.run([str(args.probe.resolve())], check=True)
    if not args.no_qemu:
        verify_qemu(args)


if __name__ == "__main__":
    main()
