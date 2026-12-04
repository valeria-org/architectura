// Bare-metal structured post-index observations on QEMU and Arm FVP.
.arch armv9.5-a
.text
.global _start

.macro out reg
    mov x10, \reg
    bl print_hex
.endm

_start:
    mrs x20, CurrentEL
    adr x1, vectors
    cmp x20, #12
    b.ne 1f
    msr vbar_el3, x1
    msr cptr_el3, xzr
    b 3f
1:
    cmp x20, #8
    b.ne 2f
    msr vbar_el2, x1
    msr cptr_el2, xzr
    b 3f
2:
    msr vbar_el1, x1
    mov x1, #0x300000
    msr cpacr_el1, x1
3:
    isb
    mrs x24, ID_AA64ISAR3_EL1
    and x24, x24, #15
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
    adr x25, deltas
    mov x22, #0
next_delta:
    ldr x2, [x25], #8
    adr x14, data_bytes
    mov x21, #0
next_form:
    mov x1, x14
    mov x19, #0
    cbnz x21, 7f
    ld1 {v0.8b}, [x1], x2
    b 9f
7:
    cmp x21, #1
    b.ne 8f
    st1 {v0.8b}, [x1], x2
    b 9f
8:
    mov x16, sp
    mov sp, x1
    ld1 {v0.8b}, [sp], x2
    mov x1, sp
    mov sp, x16
9:
    mov x15, x1
    out x24
    out x23
    out x14
    out x2
    out x21
    out x19
    out x15
    add x21, x21, #1
    cmp x21, #3
    b.lo next_form
    add x22, x22, #1
    cmp x22, #4
    b.lo next_delta
    add x23, x23, #1
    cmp x23, #2
    b.lo controls
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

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
    add x18, x18, #4
    msr elr_el3, x18
    eret
1:
    cmp x20, #8
    b.ne 2f
    mrs x18, elr_el2
    mrs x19, esr_el2
    add x18, x18, #4
    msr elr_el2, x18
    eret
2:
    mrs x18, elr_el1
    mrs x19, esr_el1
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
deltas: .quad 0, 8, 0x0100000000000000, -0x0100000000000000
hex_digits: .ascii "0123456789abcdef"
.balign 8
exit_block: .quad 0x20026, 0
.data
hex_buffer: .asciz "0000000000000000\n"
.balign 16
data_bytes: .quad 0x1122334455667788, 0
