#!/usr/bin/env python3
"""Compare reference WKDM with the pinned QEMU-T8030 WKDM helper."""
from pathlib import Path
import argparse
import tempfile
import re
import subprocess
import urllib.request

PIN = "fd4b0f790903044d90b8a35fcf03758401252063"
BASE = f"https://raw.githubusercontent.com/TrungNguyen1909/QEMU-T8030/{PIN}/target/arm/"

HARNESS = r"""
#include "qemu/osdep.h"
#include "cpu.h"
#include "WKdm.h"

#define HELPER(name) name
typedef unsigned char CPUARMState;
static const uint64_t base = 0x100000;
static _Alignas(64) uint8_t ram[2 * TARGET_PAGE_SIZE];
#define GETPC() 0
static int cpu_mmu_index(CPUARMState *env, bool ifetch) { return 0; }
static void *get_page_read(CPUARMState *env, uint64_t addr, int mmu)
{
    return (char *)ram + ((addr - base) & TARGET_PAGE_MASK);
}
static void *get_page_write(CPUARMState *env, uint64_t addr, int mmu)
{
    return get_page_read(env, addr, mmu);
}

/* Pin helper bodies from the emulator. Only the valid flat RAM backend is
 * substituted; the original address handling, calls and return values run. */
#include "wkdm-helpers.inc"

void *memcpy(void *restrict dst, const void *restrict src, unsigned long bytes)
{
    uint8_t *d = dst;
    const uint8_t *s = src;
    for (unsigned long i = 0; i < bytes; ++i) d[i] = s[i];
    return dst;
}
void *memset(void *dst, int byte, unsigned long bytes)
{
    uint8_t *d = dst;
    for (unsigned long i = 0; i < bytes; ++i) d[i] = byte;
    return dst;
}

static void uart(char c)
{
    volatile uint32_t *const data = (void *)0x09000000;
    volatile uint32_t *const flags = (void *)0x09000018;
    while (*flags & (1u << 5)) {}
    *data = c;
}
static void hexword(uint64_t n, unsigned count)
{
    const char digits[] = "0123456789abcdef";
    for (unsigned i = count; i > 0; --i) uart(digits[(n >> ((i-1)*4)) & 15]);
}
static uint32_t fixture_word(unsigned sample, unsigned i, unsigned page)
{
    switch (sample) {
    case 0: return 0;
    case 1: return 2;
    case 2: return 0x12345678;
    case 5: case 10: return (i & 1);
    case 6: case 12: case 13: return ((i * 3 + 2) % 7) < 3;
    case 14: case 15: return i < page / 8 - 24;
    case 16: case 17:
        switch (i % 8) {
        case 0: return 0x1234;
        case 1: case 2: return 0x1201;
        case 4: return 0x1700;
        case 5: return 0x1234;
        default: return 0;
        }
    case 18: return i + 1 == page / 4 ? 0 : 2 + i % 2;
    case 19: return (i + 1) << 10;
    case 20: return i == 0 ? 1u << 10 : 1;
    case 25:
        if (i < 13) return (i + 1) << 10;
        return i <= (page / 16 + 60) / 6 ? 2 + i % 2 : 0;
    case 27: case 28: {
        uint32_t high = (i / 8 + 1) << 10;
        switch (i % 8) {
        case 0: return high | 3;
        case 1: case 2: return high | 4;
        case 4: return 1;
        case 5: case 6: return high | 5;
        default: return 0;
        }
    }

    default: return 1;
    }
}
void oracle_main(void)
{
    unsigned page = TARGET_PAGE_SIZE;
    for (unsigned sample = 0; sample < 29; ++sample) {
        memset(ram, 0xa5, sizeof ram);
        uint32_t *words = (uint32_t *)ram;
        for (unsigned i = 0; i < page / 4; ++i) {
            words[i] = fixture_word(sample, i, page);
        }
        unsigned source = 13;
        unsigned destination = page + 147;
        if (sample == 3) source = destination = 147;
        if (sample == 7) destination = page * 2 - 31;
        if (sample == 8) destination = page * 2 - (page / 16 + 64) + 13;
        uint64_t status;
        if (sample == 14 || sample == 15) destination = page * 2 - page / 8 + 13;
        if (sample == 25) destination = page * 2 - (page / 16 + 64) + 13;
        if ((sample >= 21 && sample <= 24) || sample == 26) {
            unsigned packet_start = page + 128;
            if (sample == 23) packet_start = 2 * page - (page / 16 + 64);
            uint8_t *packet = ram + packet_start;
            uint32_t *header = (uint32_t *)packet;
            unsigned tags_end = 12 + page / 16;
            if (sample == 21 || sample == 22) {
                header[0] = 0x4321;
                header[1] = 0x11223344;
                header[2] = 0x56780034;
                header[3] = 0x9abcdef0;
            } else if (sample == 23) {
                header[0] = (2 * page - packet_start) / 4;
            } else {
                memset(packet + 12, 0, tags_end - 12);
                if (sample == 24) {
                    header[0] = tags_end / 4;
                    header[1] = header[0] + 1;
                    header[2] = header[1] + 1;
                    packet[12] = packet[13] = packet[14] = 1;
                    header[header[0]] = 0x040302;
                    header[header[1]] = 0xffc00201;
                } else {
                    header[0] = 3;
                    header[1] = 2;
                    header[2] = 1;
                }
            }
            source = packet_start + 13;
            destination = sample == 22 ? source : 23;
            status = wkdmd(0, base + source, base + destination);
        } else if ((sample >= 9 && sample <= 13) || sample == 15
                   || sample == 17 || sample == 18 || sample == 28) {
            if (sample == 13) destination = page + 339;
            wkdmc(0, base + source, base + destination);
            source = destination;
            destination = 23;
            if (sample == 11) destination = source;
            status = wkdmd(0, base + source, base + destination);
        } else {
            status = wkdmc(0, base + source, base + destination);
        }
        hexword(sample, 2);
        uart(' ');
        hexword(status, 16);
        uart(' ');
        /* Entire two-page image detects wrong overwrite span and any
         * change on capacity failure or same-value status. */
        for (unsigned i = 0; i < 2 * page; ++i) hexword(ram[i], 2);
        uart('\n');
    }
    register uint64_t call __asm__("x0") = 0x84000008;
    __asm__ volatile ("hvc #0" : "+r"(call) : : "memory");
    for (;;) __asm__ volatile ("wfe");
}
"""

OSDEP = r"""
#ifndef WKDM_ORACLE_OSDEP
#define WKDM_ORACLE_OSDEP
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef unsigned long uint64_t;
typedef _Bool bool;
#define true 1
#define false 0
#define assert(expr) do { if (!(expr)) __builtin_trap(); } while (0)
void *memcpy(void *, const void *, unsigned long);
void *memset(void *, int, unsigned long);
#endif
"""

CPU = r"""
#define TARGET_PAGE_SIZE (1u << TARGET_PAGE_BITS)
#define TARGET_PAGE_MASK (~((uint64_t) TARGET_PAGE_SIZE - 1))
"""

START = r"""
.text
.global _start
_start:
    ldr x0, =0x47f00000
    mov sp, x0

    // Keep the host-C scratch in Normal memory. The sparse packer makes
    // unaligned stores that would abort with MMU-off Device attributes.
    adrp x0, l1
    add x0, x0, :lo12:l1
    mov x1, #0x405
    str x1, [x0]                 // Device block containing PL011.
    ldr x1, =0x40000701
    str x1, [x0, #8]             // Identity Normal RAM block.
    msr ttbr0_el1, x0
    mov x0, #0xff
    msr mair_el1, x0
    ldr x0, =0x803520            // 32-bit lower VA, 4 KiB, EPD1.
    msr tcr_el1, x0
    dsb sy
    isb
    tlbi vmalle1
    dsb sy
    isb
    mrs x0, sctlr_el1
    bic x0, x0, #2               // Permit unaligned Normal-memory data stores.
    bic x0, x0, #(1 << 19)      // Executable Normal RAM for the fixture.
    orr x0, x0, #1
    msr sctlr_el1, x0
    isb
    bl oracle_main

.bss
.balign 4096
l1:
    .skip 4096
"""

def source(name):
    with urllib.request.urlopen(BASE + name, timeout=30) as f:
        return f.read().decode()

def run(*argv, **kwargs):
    return subprocess.run(argv, check=True, **kwargs)

def compare(model, qemu, scratch):
    (scratch / "qemu").mkdir(parents=True, exist_ok=True)
    (scratch / "qemu" / "osdep.h").write_text(OSDEP)
    (scratch / "cpu.h").write_text(CPU)
    (scratch / "oracle.c").write_text(HARNESS)
    (scratch / "start.s").write_text(START)
    (scratch / "WKdm.h").write_text(source("WKdm.h"))
    for name in ("WKdmCompress.c", "WKdmDecompress.c", "WKdm_internal.h"):
        (scratch / name).write_text(source(name))
    helpers = source("helper-a64.c")
    bodies = [
        re.search(rf"uint64_t HELPER\({name}\)\(.*?^}}", helpers, re.S | re.M)[0]
        for name in ("wkdmc", "wkdmd")
    ]
    (scratch / "wkdm-helpers.inc").write_text("\n\n".join(bodies))
    matched = 0
    for page_bits in range(10, 15):
        elf = scratch / f"oracle-{page_bits}.elf"
        run("clang", "--target=aarch64-none-elf", "-fuse-ld=lld",
            "-ffreestanding", "-fno-builtin", "-fno-strict-aliasing", "-mgeneral-regs-only", "-O2",
            "-nostdlib", "-Wl,-Ttext=0x40080000", "-Wl,-e,_start",
            f"-DTARGET_PAGE_BITS={page_bits}", "-I", str(scratch),
            str(scratch / "start.s"), str(scratch / "oracle.c"),
            str(scratch / "WKdmCompress.c"), str(scratch / "WKdmDecompress.c"),
            "-o", str(elf))
        try:
            observed = run(qemu, "-M", "virt", "-cpu", "max", "-accel", "tcg,thread=single",
                           "-smp", "1", "-m", "128M", "-display", "none", "-serial", "stdio",
                           "-monitor", "none", "-nic", "none", "-kernel", str(elf),
                           capture_output=True, timeout=30).stdout.decode().splitlines()
        except subprocess.TimeoutExpired as exc:
            rows = (exc.stdout or b"").count(b"\n")
            raise RuntimeError(f"{page_bits}-bit page oracle stopped after {rows} rows") from exc
        expected = run(str(model), str(page_bits), capture_output=True,
                       timeout=30).stdout.decode().splitlines()
        if len(observed) != 29 or len(expected) != 29:
            raise RuntimeError(f"{page_bits}: expected 29 rows, got {len(observed)} C, {len(expected)} Rust")
        for actual, prediction in zip(observed, expected, strict=True):
            if actual != prediction:
                ix = next((i for i, (a, b) in enumerate(zip(actual, prediction)) if a != b),
                          min(len(actual), len(prediction)))
                raise RuntimeError(
                    f"{page_bits}-bit page case {actual[:2]} first differing character {ix}: "
                    f"QEMU {actual[ix:ix+16]}, Rust {prediction[ix:ix+16]}")
            matched += 1
        print(f"page bits {page_bits}: 29 cases with exact status and two-page RAM image")
    print(f"{matched} QEMU-T8030 helper rows under stock QEMU TCG matched")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="built arm64_wkdm_t8030_probe")
    parser.add_argument("--qemu", default="qemu-system-aarch64")
    args = parser.parse_args()
    model = args.reference
    if not model.is_file() and model.with_suffix(".exe").is_file():
        model = model.with_suffix(".exe")
    with tempfile.TemporaryDirectory(prefix="architectura-wkdm-oracle-") as directory:
        compare(model.resolve(strict=True), args.qemu, Path(directory))


if __name__ == "__main__":
    main()
