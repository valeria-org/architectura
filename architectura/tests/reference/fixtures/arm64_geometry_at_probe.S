// AArch64 EL2 probes Non-secure EL1&0 with live tables of each granule.
.arch armv8.4-a
.text
.global _start

.macro descriptor table, index, address, flags
    ldr x0, =\address
    ldr x1, =\flags
    orr x0, x0, x1
    adr x1, \table
    str x0, [x1, #(8 * \index)]
.endm

.macro configure root, tcr
    adr x0, \root
    msr ttbr0_el1, x0
    ldr x0, =\tcr
    msr tcr_el1, x0
    dsb sy
    isb
    tlbi alle1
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
    msr hcr_el2, x0
    mov x0, #0x44ff
    msr mair_el1, x0
    mrs x0, sctlr_el1
    bic x0, x0, #(3 << 24)
    orr x0, x0, #4
    orr x0, x0, #1
    msr sctlr_el1, x0
    isb

    descriptor low4_l1, 126, low4_l2, 3
    descriptor low4_l2, 258, low4_l3, 3
    descriptor low4_l3, 1, 0x41000000, 0x703
    descriptor high4_l0, 1, high4_l1, 3
    descriptor high4_l1, 1, high4_l2, 3
    descriptor high4_l2, 0, high4_l3, 3
    descriptor high4_l3, 3, 0x41200000, 0x747
    adr x0, high4_l0
    msr ttbr1_el1, x0
    configure low4_l1, 0x62b516351b // 37-bit lower and 42-bit upper VA, TBI on both.
    probe s1e1r, 0xab00001fa0401128
    probe s1e1r, 0xab00002000000128
    probe s1e1r, 0x42fffc8040003128
    msr pan, #1
    probe s1e1rp, 0x42fffc8040003128
    msr pan, #0
    probe s1e1r, 0x42fff88040003128

    descriptor low16_l0, 1, low16_l1, 3
    descriptor low16_l1, 0, low16_l2, 3
    descriptor low16_l1, 1, 0x44000000, 0x701 // With DS=0, L1 blocks are invalid.
    descriptor low16_l2, 0, low16_l3, 3
    descriptor low16_l2, 1, 0x44000000, 0x701
    descriptor low16_l3, 1, 0x41400000, 0x703
    configure low16_l0, 0x20080b510 // 48-bit lower VA, 16 KiB, EPD1.
    probe s1e1r, 0x0000800000004128
    probe s1e1r, 0x0000800002002128
    probe s1e1r, 0x0000801000000128

    descriptor low64_l1, 1023, 0, 0x7701 // L1 block, OA[51:48]=7.
    descriptor low64_l1, 0, low64_l2, 3
    descriptor low64_l2, 32, low64_l3, 3
    descriptor low64_l3, 2, 0x41000000, 0xa703 // Page, OA[51:48]=0xa.
    configure low64_l1, 0x60080750c // 52-bit lower VA and PA, 64 KiB, EPD1.
    probe s1e1r, 0x000ffc0000234128
    probe s1e1r, 0x0000000400023128
    configure low64_l1, 0x50080750c // Same table with effective 48-bit PA.
    probe s1e1r, 0x000ffc0000234128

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
.balign 1024
low4_l1: .skip 1024
.balign 64
high4_l0: .skip 64
.balign 4096
low4_l2: .skip 4096
low4_l3: .skip 4096
high4_l1: .skip 4096
high4_l2: .skip 4096
high4_l3: .skip 4096
.balign 16
low16_l0: .skip 16
.balign 16384
low16_l1: .skip 16384
low16_l2: .skip 16384
low16_l3: .skip 16384
.balign 8192
low64_l1: .skip 8192
.balign 65536
low64_l2: .skip 65536
low64_l3: .skip 65536
