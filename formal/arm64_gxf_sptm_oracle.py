#!/usr/bin/env python3
"""Compare GEXIT stack banks with the pinned QEMU-SPTM C helper projection."""

import argparse
from pathlib import Path
import re
import subprocess
import tempfile
import urllib.request

PIN = "bad6336fb24211f8c4e8e946c259bd5b12417340"
BASE = f"https://raw.githubusercontent.com/jprx/qemu-sptm/{PIN}/target/arm/"
START = r"""
.text
.global _start
_start:
    ldr x0, =0x47f00000
    mov sp, x0
    bl oracle_main
"""

HARNESS = r"""
typedef unsigned long long uint64_t;
typedef _Bool bool;

#define PSTATE_SP 1
#define HELPER(name) name
#define assert(expr) do { if (!(expr)) __builtin_trap(); } while (0)
#define qemu_log_mask(...) ((void)0)

typedef struct CPUARMState {
    uint64_t xregs[32];
    uint64_t sp_el[4], sp_gl[4];
    uint64_t spsr_gl[4], aspsr_gl[4], elr_gl[4];
    uint64_t currentg, pc, pstate;
    bool aarch64;
} CPUARMState;

// The omitted CPU plumbing has no effect on SPsel or the bank transfer.
static int arm_current_el(CPUARMState *e) { return (e->pstate >> 2) & 3; }
static void pstate_write(CPUARMState *e, uint64_t pstate) { e->pstate = pstate; }
static void arm_rebuild_hflags(CPUARMState *e) { (void)e; }

#include "qemu-sptm-gexit.inc"

static void uart(char c)
{
    volatile unsigned *const data = (void *)0x09000000;
    volatile unsigned *const flags = (void *)0x09000018;
    while (*flags & (1u << 5)) {}
    *data = c;
}
static void hexword(uint64_t word)
{
    const char digits[] = "0123456789abcdef";
    uart(' ');
    for (unsigned i = 16; i > 0; --i) uart(digits[(word >> ((i-1)*4)) & 15]);
}

void oracle_main(void)
{
    static CPUARMState env;
    for (unsigned el = 1; el <= 2; ++el) {
        for (unsigned from_sp = 0; from_sp <= 1; ++from_sp) {
            for (unsigned to_sp = 0; to_sp <= 1; ++to_sp) {
                for (unsigned guarded = 0; guarded <= 1; ++guarded) {
                    env.sp_el[0] = 0x11110000;
                    env.sp_el[1] = 0x11110001;
                    env.sp_el[2] = 0x11110002;
                    env.sp_gl[1] = 0x11110003;
                    env.sp_gl[2] = 0x11110004;
                    env.xregs[31] = 0x22220000;
                    env.aarch64 = 1;
                    env.currentg = 1;
                    env.pstate = 4 * el + from_sp;
                    env.spsr_gl[el] = 4 * el + to_sp;
                    env.aspsr_gl[el] = guarded;
                    env.elr_gl[el] = 0x5000;
                    env.pc = el == 1 ? 0x1000 : 0x2000;
                    gexit(&env);
                    uart('0' + el); uart(' ');
                    uart('0' + from_sp); uart(' ');
                    uart('0' + to_sp); uart(' ');
                    uart('0' + guarded);
                    hexword(env.xregs[31]);
                    hexword(env.sp_el[0]);
                    hexword(env.sp_el[1]);
                    hexword(env.sp_el[2]);
                    hexword(env.sp_gl[1]);
                    hexword(env.sp_gl[2]);
                    hexword(env.pc);
                    hexword(env.currentg);
                    uart('\n');
                }
            }
        }
    }
    register uint64_t call __asm__("x0") = 0x84000008;
    __asm__ volatile ("hvc #0" : "+r"(call) : : "memory");
    for (;;) __asm__ volatile ("wfe");
}
"""

def read_source(name):
    with urllib.request.urlopen(BASE + name, timeout=30) as response:
        return response.read().decode()


def extract(source, signature_regex):
    body = re.search(signature_regex + r".*?^}", source, re.S | re.M)
    if body is None:
        raise RuntimeError(f"helper signature absent from source pin: {signature_regex}")
    return body[0]


def verify(probe, qemu, scratch):
    internals = read_source("internals.h")
    blocks = [
        extract(internals, r"^static inline bool arm_apple_is_gl\("),
        extract(internals, r"^static inline void aarch64_save_sp\("),
        extract(internals, r"^static inline void aarch64_restore_sp\("),
        extract(read_source("tcg/translate-gxf.c"), r"^void HELPER\(gexit\)\("),
    ]
    (scratch / "qemu-sptm-gexit.inc").write_text("\n\n".join(blocks), encoding="utf-8")
    (scratch / "oracle.c").write_text(HARNESS, encoding="utf-8")
    (scratch / "start.s").write_text(START, encoding="utf-8")
    elf = scratch / "gexit.elf"
    subprocess.run(
        [
            "clang", "--target=aarch64-none-elf", "-fuse-ld=lld",
            "-ffreestanding", "-fno-builtin", "-mgeneral-regs-only", "-O2",
            "-nostdlib", "-Wl,-Ttext=0x40080000", "-Wl,-e,_start",
            str(scratch / "start.s"), str(scratch / "oracle.c"), "-o", str(elf),
        ],
        check=True,
    )
    guest = subprocess.run(
        [
            qemu, "-M", "virt", "-cpu", "max", "-accel", "tcg,thread=single",
            "-smp", "1", "-m", "128M", "-display", "none", "-serial", "stdio",
            "-monitor", "none", "-nic", "none", "-kernel", str(elf),
        ],
        check=True, capture_output=True, timeout=30,
    )
    native = subprocess.run(
        [str(probe), "--sptm-exit-records"], check=True, capture_output=True, timeout=30,
    )
    qemu_rows = guest.stdout.decode().splitlines()
    native_rows = native.stdout.decode().splitlines()
    if len(qemu_rows) != 16 or len(native_rows) != 16:
        raise RuntimeError(f"expected sixteen rows, got {len(qemu_rows)} C and {len(native_rows)} reference")
    for actual, expected in zip(qemu_rows, native_rows, strict=True):
        if actual != expected:
            raise RuntimeError(f"QEMU-SPTM helper row {actual!r} differs from {expected!r}")
    print("16 QEMU-SPTM GEXIT helper bank rows matched the lifted reference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    args = parser.parse_args()
    probe = args.probe
    if not probe.is_file() and probe.with_suffix(".exe").is_file():
        probe = probe.with_suffix(".exe")
    with tempfile.TemporaryDirectory(prefix="architectura-gexit-oracle-") as directory:
        verify(probe.resolve(strict=True), args.qemu, Path(directory))


if __name__ == "__main__":
    main()
