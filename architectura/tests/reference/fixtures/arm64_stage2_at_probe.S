// EL2 AT through independent stage-1 and stage-2 tables. The stage-1
// tables live at IPAs which are deliberately different from their PAs.
.arch armv8.4-a
.text
.global _start

.macro descriptor table, index, address, flags
    ldr x0, =\address
    mov x1, #\flags
    orr x0, x0, x1
    adr x1, \table
    str x0, [x1, #(8 * \index)]
.endm

.macro hcr ptw, fwb
    mov x0, #(1 << 31)
    orr x0, x0, #1
    .if \ptw
    orr x0, x0, #4
    .endif
    .if \fwb
    orr x0, x0, #(1 << 46)
    .endif
    msr hcr_el2, x0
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
    isb
    mrs x0, id_aa64isar1_el1
    ubfx x19, x0, #56, #4 // FEAT_XS enumeration.
    bl print_hex

    descriptor s1_l0, 0, 0x11000, 3
    descriptor s1_l1, 0, 0x12000, 3
    descriptor s1_l2, 0, 0x13000, 3
    descriptor s1_l2, 1, 0x14000, 3
    descriptor s1_l2, 2, 0x15000, 3
    descriptor s1_l3, 0, 0x200000, 0x743
    descriptor s1_l3, 256, 0x200000, 0x743
    descriptor s1_l3, 257, 0x400000, 0x743
    descriptor s1_l3, 258, 0x600000, 0x743
    descriptor s1_l3, 259, 0, 0
    descriptor s1_l3, 260, 0x800000, 0x743
    descriptor s1_l3, 261, 0x8000200000, 0x743
    descriptor s1_l3, 262, 0x200000, 0x703
    descriptor s1_l3, 263, 0xa00000, 0x747

    descriptor s2_l1, 0, s2_l2, 3
    descriptor s2_l1, 512, s2_high_l2, 3
    descriptor s2_l2, 0, s2_l3, 3
    descriptor s2_l2, 1, 0x41000000, 0x67d
    descriptor s2_l2, 2, 0, 0
    descriptor s2_l2, 3, 0x46000000, 0x2fd
    descriptor s2_l2, 4, 0x42000000, 0x4c5
    descriptor s2_l2, 5, 0x44000000, 0x7d9
    descriptor s2_l3, 16, s1_l0, 0x7ff
    descriptor s2_l3, 17, s1_l1, 0x7ff
    descriptor s2_l3, 18, s1_l2, 0x7ff
    descriptor s2_l3, 19, s1_l3, 0x7ff
    descriptor s2_l3, 20, 0, 0
    descriptor s2_l3, 21, s1_l3, 0x4c3
    descriptor s2_high_l2, 1, 0x43000000, 0x7d5

    mov x0, #0x10000
    msr ttbr0_el1, x0
    mov x0, #0x44ff
    msr mair_el1, x0
    ldr x0, =0x0000000280903510 // 48-bit lower VA, 40-bit IPA, EPD1.
    msr tcr_el1, x0
    mrs x0, sctlr_el1
    bic x0, x0, #(3 << 24) // Little-endian descriptors.
    orr x0, x0, #4
    orr x0, x0, #1
    msr sctlr_el1, x0
    adr x0, s2_l1
    msr vttbr_el2, x0
    ldr x0, =0x80023558 // L1 start at 40-bit IPA, requiring two first tables.
    msr vtcr_el2, x0
    dsb sy
    hcr 1, 0

    probe s1e1r, 0x100128
    probe s12e1r, 0x100128
    probe s12e0r, 0x100128
    probe s12e0w, 0x100128
    probe s12e1w, 0x104128
    probe s12e1r, 0x101128
    probe s12e1r, 0x102128
    probe s12e1r, 0x103128
    probe s12e0r, 0x106128
    probe s12e1r, 0x200128
    probe s1e1r, 0x200128
    probe s12e1r, 0x400128
    probe s12e1r, 0x107128
    probe s12e1r, 0x105128
    hcr 0, 0
    probe s12e1r, 0x400128
    hcr 0, 1
    probe s12e1r, 0x107128

    // With VM=0 the same selector uses a single walk of physical tables.
    mov x0, #(1 << 31)
    msr hcr_el2, x0
    isb
    descriptor s1_l0, 0, s1_l1, 3
    descriptor s1_l1, 0, s1_l2, 3
    descriptor s1_l2, 0, s1_l3, 3
    adr x0, s1_l0
    msr ttbr0_el1, x0
    dsb sy
    tlbi alle1
    dsb sy
    isb
    probe s12e1r, 0x100128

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
.balign 8192
s2_l1: .skip 8192
s2_l2: .skip 4096
s2_l3: .skip 4096
s2_high_l2: .skip 4096
s1_l0: .skip 4096
s1_l1: .skip 4096
s1_l2: .skip 4096
s1_l3: .skip 4096
