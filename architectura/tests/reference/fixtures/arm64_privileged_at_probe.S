// Cold Non-secure EL2 and Secure EL3 stage-1 AT from an EL3 caller.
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

.macro probe word, va
    ldr x2, =\va
    .inst \word
    isb
    mrs x19, par_el1
    bl print_hex
.endm

.equ s1e2r, 0xd50c7802
.equ s1e2w, 0xd50c7822
.equ s1e2a, 0xd50c7942
.equ s1e3r, 0xd50e7802
.equ s1e3w, 0xd50e7822
.equ s1e3a, 0xd50e7942

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne failure
    adr x0, vectors
    msr vbar_el3, x0
    mrs x0, scr_el3
    orr x0, x0, #(1 << 10) // AArch64 lower ELs.
    orr x0, x0, #1         // Non-secure lower ELs.
    msr scr_el3, x0
    mov x0, #(1 << 31)     // EL2 outside host mode, stage 2 disabled.
    msr hcr_el2, x0
    isb

    descriptor el2_l0, 0, el2_l1, 3
    descriptor el2_l1, 0, el2_l2, 3
    descriptor el2_l2, 0, el2_l3, 3
    descriptor el2_l3, 256, 0x41000000, 0x703
    descriptor el2_l3, 257, 0x41100000, 0x783
    descriptor el2_l3, 258, 0x41200000, 0x303
    adr x0, el2_l0
    msr ttbr0_el2, x0
    mov x0, #0xff
    msr mair_el2, x0
    ldr x0, =0x80823510 // 48-bit lower VA, 4 KiB, 40-bit PA, software AF.
    msr tcr_el2, x0
    mrs x0, sctlr_el2
    bic x0, x0, #(1 << 25)
    orr x0, x0, #4
    orr x0, x0, #1
    dsb sy
    msr sctlr_el2, x0
    isb

    probe s1e2r, 0x100128
    probe s1e2w, 0x100128
    probe s1e2w, 0x101128
    probe s1e2a, 0x101128
    probe s1e2a, 0x102128
    probe s1e2r, 0xffff800000000128

    descriptor el3_l0, 0, el3_l1, 3
    descriptor el3_l1, 0, el3_l2, 3
    descriptor el3_l1, 1, 0x40000000, 0x701 // Identity mapping for the probe.
    descriptor el3_l2, 0, el3_l3, 3
    descriptor el3_l2, 1, el3_l3_ns, 0x8000000000000003 // NSTable.
    descriptor el3_l2, 2, el3_l3, 0x4000000000000003    // APTable read-only.
    descriptor el3_l3, 0, 0x42100000, 0x703
    descriptor el3_l3, 256, 0x42000000, 0x703
    descriptor el3_l3, 257, 0x42100000, 0x7a3 // Leaf NS, read-only.
    descriptor el3_l3, 258, 0x42200000, 0x303
    descriptor el3_l3_ns, 0, 0x42300000, 0x703

    adr x0, el3_l0
    msr ttbr0_el3, x0
    mov x0, #0xff
    msr mair_el3, x0
    ldr x0, =0x80823510
    msr tcr_el3, x0
    mrs x0, sctlr_el3
    bic x0, x0, #(1 << 25)
    orr x0, x0, #4
    orr x0, x0, #1
    dsb sy
    msr sctlr_el3, x0
    isb

    probe s1e3r, 0x100128
    probe s1e3w, 0x100128
    probe s1e3w, 0x101128
    probe s1e3a, 0x101128
    probe s1e3a, 0x102128
    probe s1e3r, 0x200128
    probe s1e3w, 0x400128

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
.balign 4096
el2_l0: .skip 4096
el2_l1: .skip 4096
el2_l2: .skip 4096
el2_l3: .skip 4096
el3_l0: .skip 4096
el3_l1: .skip 4096
el3_l2: .skip 4096
el3_l3: .skip 4096
el3_l3_ns: .skip 4096
