// EL2 probes with a 4 KiB stage-1 root behind 16 KiB and 64 KiB stage-2 tables.
.arch armv8.4-a
.text
.global _start

.macro descriptor table, index, value, flags
    ldr x0, =\value
    mov x1, #\flags
    orr x0, x0, x1
    ldr x1, =\table + 8 * \index
    str x0, [x1]
.endm

.macro configure_stage2 table, vtcr
    ldr x0, =\table
    msr vttbr_el2, x0
    ldr x0, =\vtcr
    msr vtcr_el2, x0
    dsb sy
    isb
    tlbi vmalls12e1
    dsb sy
    isb
.endm

.macro probe op, va
    ldr x2, =\va
    at \op, x2
    isb
    mrs x19, par_el1
    bl print_hex
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #8
    b.ne failure
    adr x0, vectors
    msr vbar_el2, x0
    mov x0, #(1 << 31)
    orr x0, x0, #1
    msr hcr_el2, x0
    isb

    descriptor s1, 0, 0, 0x741
    descriptor s1, 1, (1 << 36), 0x741
    descriptor s1, 2, (1 << 42), 0x741
    mov x0, #0x10000
    msr ttbr0_el1, x0
    mov x0, #0xff
    msr mair_el1, x0
    ldr x0, =0x0000000580903520
    msr tcr_el1, x0
    mrs x0, sctlr_el1
    bic x0, x0, #(3 << 24)
    orr x0, x0, #4
    orr x0, x0, #1
    msr sctlr_el1, x0

    descriptor s2_16_l2, 0, s2_16_l3, 3
    descriptor s2_16_l2, 1, 0x44000000, 0x7fd
    descriptor s2_16_l2, 2048, 0x46000000, 0x7fd
    descriptor s2_16_l3, 4, s1, 0x7ff
    descriptor s2_16_l3, 5, 0x41440000, 0x77f
    // PS=48, TG0=16 KiB, SL0=01 (L2), 37-bit IPA.
    configure_stage2 s2_16_l2, 0x8005b55b
    probe s12e1r, 0x17128
    probe s12e1w, 0x17128
    probe s12e1r, 0x02345128
    probe s12e1r, 0x04000128
    probe s12e1r, 0x40000128

    descriptor s2_64_l1, 0, s2_64_l2, 3
    descriptor s2_64_l1, 1, 0x10000000c000, 0x7fd
    descriptor s2_64_l2, 0, s2_64_l3, 3
    descriptor s2_64_l2, 1, 0x6000a000, 0x7fd
    descriptor s2_64_l3, 1, s1, 0x7ff
    descriptor s2_64_l3, 2, 0x4180b000, 0x7ff
    // PS=52, TG0=64 KiB, SL0=10 (L1), 52-bit IPA.
    configure_stage2 s2_64_l1, 0x8006758c
    probe s12e1r, 0x2d128
    probe s12e1r, 0x20340128
    probe s12e1r, 0x80000128
    probe s12e1r, 0x3d128

    // PS=48 and 48-bit IPA with the same LPA extended leaf descriptor.
    configure_stage2 s2_64_l1, 0x80057590
    probe s12e1r, 0x2d128
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

print_hex:
    adr x1, output
    adr x2, digits
    mov x3, #60
1:  lsr x4, x19, x3
    and x4, x4, #0xf
    ldrb w4, [x2, x4]
    strb w4, [x1], #1
    subs x3, x3, #4
    b.pl 1b
    adr x1, output
    mov x0, #4
    hlt #0xf000
    ret

.balign 2048
vectors:
.rept 16
    b failure
    .balign 128
.endr

failure:
    adr x1, failure_block
    mov x0, #0x20
    hlt #0xf000

.balign 8
exit_block: .quad 0x20026, 0
failure_block: .quad 0x20026, 1
digits: .ascii "0123456789abcdef"
.data
output: .asciz "0000000000000000\n"

.bss
.balign 65536
s1: .skip 65536
s2_64_l1: .skip 65536
s2_64_l2: .skip 65536
s2_64_l3: .skip 65536
.balign 32768
s2_16_l2: .skip 32768
s2_16_l3: .skip 16384
