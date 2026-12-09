// EL1 data loads or AT through a 4 KiB TTBR0 walk with stage 2 disabled.
#ifdef STAGE1_AT
.arch armv8.2-a
#elif defined(STAGE1_PAN)
.arch armv8.1-a
#else
.arch armv8-a
#endif
.text
.global _start

.macro descriptor table, index, address, flags
    ldr x0, =\address
    mov x1, #\flags
    orr x0, x0, x1
#ifdef STAGE1_BIG_ENDIAN
    rev x0, x0
#endif
    adr x1, \table
    str x0, [x1, #(8 * \index)]
.endm

.macro data address, value
    ldr x0, =\address
    mov x1, #\value
#ifdef STAGE1_BIG_ENDIAN
    rev x1, x1
#endif
    str x1, [x0]
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #8
    b.ne start_el1
    mov x0, #(1 << 31)
    msr hcr_el2, x0
    adr x0, start_el1
    msr elr_el2, x0
    mov x0, #0x3c5
    msr spsr_el2, x0
    eret

start_el1:
    adr x0, vectors
    msr vbar_el1, x0
    descriptor l0, 0, l1, 3
    descriptor l1, 0, l2, 3
    descriptor l1, 1, 0x40000000, 0x701  // Identity map for the fixture.
    descriptor l1, 2, 0x40000000, 0x701
    descriptor l2, 0, l3, 3
    descriptor l2, 1, 0x40800000, 0x701
    descriptor l2, 3, 0x10000000000, 3   // Out-of-range next table.
    descriptor l3, 256, 0x40a00000, 0x703
    descriptor l3, 257, 0x40a00000, 0x303
    descriptor l3, 259, 0x40a00000, 0x701
    descriptor l3, 260, 0x10000000000, 0x703
    descriptor l3, 261, 0x40a00000, 0x7c3 // Read-only leaf still permits LDR.

    data 0x40a00128, 0x101
    data 0x40800128, 0x202
    data 0x40000128, 0x303

    adr x0, l0
    msr ttbr0_el1, x0
    mov x0, #0xff
    msr mair_el1, x0
    ldr x0, =0x0000000280903510 // 40-bit PA, 48-bit lower VA, 4 KiB, EPD1.
    msr tcr_el1, x0
    dsb sy
    isb
    tlbi vmalle1
    dsb sy
    isb
    mrs x0, sctlr_el1
    bic x0, x0, #(3 << 24)      // Little endian at EL1 and EL0.
#ifdef STAGE1_BIG_ENDIAN
    orr x0, x0, #(1 << 25)      // Big endian for table fetches and EL1 loads.
#endif
    bic x0, x0, #(1 << 19)      // WXN clear for the identity block.
    orr x0, x0, #1
    msr sctlr_el1, x0
    isb

#ifdef STAGE1_AT
    // Both forms use only bits [31:28], irrespective of the other bits.
    mov x5, #0
check_nzcv:
    lsl x6, x5, #28
    mov x7, #-1
    bic x7, x7, #0xf0000000
    orr x7, x7, x6
    msr nzcv, x7
    mrs x7, nzcv
    cmp x7, x6
    b.ne nzcv_bad
    add x5, x5, #1
    cmp x5, #16
    b.ne check_nzcv
    msr nzcv, xzr
    mrs x7, nzcv
    cbz x7, nzcv_done
nzcv_bad:
    adr x1, failure_block
    mov x0, #0x20
    hlt #0xf000
nzcv_done:
    msr pan, #1
    .macro check_at op, va
        ldr x2, =\va
        at \op, x2
        isb
        mrs x19, par_el1
        bl print_hex
    .endm
    check_at s1e1r, 0x100128
    check_at s1e1r, 0x101128
    check_at s1e1r, 0x102128
    check_at s1e0r, 0x100128
    check_at s1e0r, 0x105128
    check_at s1e0w, 0x105128
    check_at s1e1w, 0x105128
    check_at s1e1rp, 0x105128
    check_at s1e1wp, 0x100128
    // ATS1E1A is a newer extension than this fixture's assembly baseline.
    .macro check_any va
        ldr x2, =\va
        .inst 0xd5087942
        isb
        mrs x19, par_el1
        bl print_hex
    .endm
    check_any 0x105128
    check_any 0x101128
#else
    adr x25, cases
    adr x26, cases_end
next_case:
    ldr x2, [x25], #8
#ifdef STAGE1_BIG_ENDIAN
    rev x2, x2
#endif
    bl measure
    bl print_hex
    cmp x25, x26
    b.ne next_case
#ifdef STAGE1_PAN
    ldr x2, =0x105128
    msr pan, #1
    bl measure
    bl print_hex
    adr x0, l1
    orr x0, x0, #3
    orr x0, x0, #(1 << 61)      // APTable denies EL0, so PAN no longer denies EL1.
    adr x1, l0
    str x0, [x1]
    dsb sy
    tlbi vmalle1
    dsb sy
    isb
    ldr x2, =0x105128
    bl measure
    bl print_hex
#endif
#endif
    mrs x0, sctlr_el1
    bic x0, x0, #(1 << 25)      // The exit block uses the original byte order.
    bic x0, x0, #1
    msr sctlr_el1, x0
    isb
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

measure:
    mov x20, #0
    mov x19, #0
    adr x21, attempted_load
attempted_load:
    ldr x19, [x2]
    cbz x20, 1f
    mov x19, x20
1:
    ret

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    mrs x0, esr_el1
    lsr x1, x0, #26
    cmp x1, #0x25
    b.ne 1f
    mrs x1, far_el1
    cmp x1, x2
    b.ne 1f
    mrs x1, elr_el1
    cmp x1, x21
    b.ne 1f
    and x20, x0, #0x3f
    orr x20, x20, #(1 << 63)
    add x1, x1, #4
    msr elr_el1, x1
    eret
1:
    adr x1, failure_block
    mov x0, #0x20
    hlt #0xf000

print_hex:
    adr x1, output
    adr x2, digits
    mov x3, #60
1:
    lsr x4, x19, x3
    and x4, x4, #0xf
    ldrb w4, [x2, x4]
    strb w4, [x1], #1
    subs x3, x3, #4
    b.pl 1b
    adr x1, output
    mov x0, #4
    hlt #0xf000
    ret

.balign 8
cases:
    .quad 0x100128, 0x200128, 0x80000128, 0x101128
    .quad 0x102128, 0x103128, 0x400128, 0xc0000128
    .quad 0x8000000128, 0x1000000100128, 0x104128, 0x600128, 0x105128
cases_end:
exit_block: .quad 0x20026, 0
failure_block: .quad 0x20026, 1
digits: .ascii "0123456789abcdef"

.data
output: .asciz "0000000000000000\n"

.bss
.balign 4096
l0: .skip 4096
l1: .skip 4096
l2: .skip 4096
l3: .skip 4096
