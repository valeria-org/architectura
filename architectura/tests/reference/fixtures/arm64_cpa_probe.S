// Bare-metal Arm FVP and QEMU observations of CPA register instructions.
.arch armv9.5-a+rcpc3
.text
.global _start

.macro out reg
    mov x10, \reg
    bl print_hex
.endm

.macro memory form, index, base, offset, instruction
    ldr x1, =\base
    movi v0.16b, #0x5a
    mov x19, #0
    mov x21, #0
    \instruction b0, [x1, #\offset]
    mov x12, #\index
    out x12
    out x23
    mov x12, #\form
    out x12
    out x19
    out x21
    out xzr
.endm

.macro gpr form, instruction:vararg
    ldp x1, x2, [x25]
    ldr x3, [x25, #16]
    mov x0, #0x9999
    mov x19, #0
    \instruction
    mov x14, x0
    out x22
    out x23
    mov x12, #\form
    out x12
    out x19
    out x14
    out xzr
.endm

.macro sve form, initial, instruction:vararg
    ldp x1, x2, [x25]
    ldr x3, [x25, #16]
    dup z0.d, \initial
    dup z1.d, x1
    dup z2.d, x2
    dup z3.d, x3
    ptrue p0.d, vl1
    mov x19, #0
    \instruction
    umov x14, v0.d[0]
    umov x15, v0.d[1]
    out x22
    out x23
    mov x12, #\form
    out x12
    out x19
    out x14
    out x15
.endm

_start:
    mrs x20, CurrentEL
    adr x1, vectors
    cmp x20, #12
    b.ne 1f
    msr vbar_el3, x1
    mov x1, #(1 << 8)             // CPTR_EL3.EZ
    msr cptr_el3, x1
    b 3f
1:
    cmp x20, #8
    b.ne 2f
    msr vbar_el2, x1
    msr cptr_el2, xzr
    b 3f
2:
    msr vbar_el1, x1
    mov x1, #0x330000            // CPACR_EL1.ZEN and FPEN
    msr cpacr_el1, x1
3:
    isb
    mrs x24, ID_AA64ISAR3_EL1
    and x24, x24, #15
    out x24
    mrs x28, ID_AA64PFR0_EL1
    ubfx x28, x28, #32, #4
    out x28
    mov x23, #0
controls:
    cmp x24, #2
    b.ne 6f
    lsl x1, x23, #9
    cmp x20, #12
    b.ne 4f
    msr SCTLR2_EL3, x1
    b 6f
4:
    cmp x20, #8
    b.ne 5f
    msr SCTLR2_EL2, x1
    b 6f
5:
    msr SCTLR2_EL1, x1
6:
    isb
    adr x25, inputs
    mov x22, #0
data:
    gpr 0, addpt x0, x1, x2, lsl #3
    gpr 1, subpt x0, x1, x2, lsl #3
    gpr 2, maddpt x0, x1, x2, x3
    gpr 3, msubpt x0, x1, x2, x3
    cbz x28, next_data
    sve 4, x1, addpt z0.d, z1.d, z2.d
    sve 5, x1, subpt z0.d, z1.d, z2.d
    sve 6, x1, addpt z0.d, p0/m, z0.d, z2.d
    sve 7, x1, subpt z0.d, p0/m, z0.d, z2.d
    sve 8, x1, madpt z0.d, z2.d, z3.d
    sve 9, x3, mlapt z0.d, z1.d, z2.d
next_data:
    add x25, x25, #24
    add x22, x22, #1
    cmp x22, #5
    b.ne data
    mrs x1, ID_AA64ISAR1_EL1
    ubfx x1, x1, #20, #4
    cmp x1, #3
    b.lo next_controls
    memory 10, 0, 0x20ffffffffffffff, 1, stlur
    memory 11, 0, 0x20ffffffffffffff, 1, ldapur
    memory 10, 1, 0x2000000000000000, -1, stlur
    memory 11, 1, 0x2000000000000000, -1, ldapur
    memory 10, 2, 0x2040000000004000, 0, stlur
    memory 11, 2, 0x2040000000004000, 0, ldapur
    memory 10, 3, 0x2000000000004000, 8, stlur
    memory 11, 3, 0x2000000000004000, 8, ldapur
next_controls:
    add x23, x23, #1
    bic x1, x23, #2
    cmp x1, x23
    cinc x23, x23, ne
    cinc x23, x23, ne
    cmp x23, #6
    b.lo controls
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000
    .ltorg

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    cmp x20, #12
    b.ne 1f
    mrs x18, elr_el3
    mrs x19, esr_el3
    mrs x21, far_el3
    add x18, x18, #4
    msr elr_el3, x18
    eret
1:
    cmp x20, #8
    b.ne 2f
    mrs x18, elr_el2
    mrs x19, esr_el2
    mrs x21, far_el2
    add x18, x18, #4
    msr elr_el2, x18
    eret
2:
    mrs x18, elr_el1
    mrs x19, esr_el1
    mrs x21, far_el1
    add x18, x18, #4
    msr elr_el1, x18
    eret

print_hex:
    adr x1, hex_buffer
    adr x8, hex_digits
    mov x9, #60
1:
    lsr x11, x10, x9
    and x11, x11, #0xf
    ldrb w11, [x8, x11]
    strb w11, [x1], #1
    subs x9, x9, #4
    b.pl 1b
    adr x1, hex_buffer
    mov x0, #4
    hlt #0xf000
    ret

.section .rodata
.balign 8
inputs:
    .quad 0x20fffffffffffff8, 8, 0x20fffffffffffff8
    .quad 0x2000000000000000, 1, 0x2000000000000000
    .quad 0x8000000000000000, 2, 0x2000000000004000
    .quad 0x2040000000004000, 3, 0x2080000000004000
    .quad 3, -7, 0x2000000000004000
hex_digits:
    .ascii "0123456789abcdef"
.balign 8
exit_block:
    .quad 0x20026, 0
.data
hex_buffer:
    .asciz "0000000000000000\n"
