// EL3 semihosting probe for ordinary A64 address calculation and writeback.
.arch armv9.4-a+rcpc3
.text
.global _start

.macro out reg
    mov x10, \reg
    bl print_hex
.endm

.macro observation case
    mov x8, #\case
    out x8
    out x23
    out x19
    out x21
    out x13
    out x14
    out x15
    out x16
.endm

.macro measure case, base, instruction:vararg
    ldr x1, =\base
    mov w2, #-1
    mov x0, #0x9999
    mov x3, #0x3333
    fmov d0, x0
    mov x19, #0
    mov x21, #0
    \instruction
    mov x13, x1
    mov x14, x0
    mov x15, x3
    mov x16, #0
    observation \case
.endm

.macro mapped case, base, instruction:vararg
    ldr x1, =\base
    mov x25, #16
    ldr x14, =0x1122334455667788
    ldr x15, =0x99aabbccddeeff00
    stp x14, x15, [x25]
    mov x0, #0x9999
    mov x3, #0x3333
    mov x19, #0
    mov x21, #0
    \instruction
    mov x13, x1
    mov x14, x0
    mov x15, x3
    ldr x16, [x25]
    observation \case
.endm

.macro stack case, instruction:vararg
    mov x25, #16
    mov x26, #0x17
    str x26, [x25]
    mov x0, #17
    mov sp, x0
    mov x0, #0x9999
    mov x19, #0
    mov x21, #0
    \instruction
    mov x13, sp
    mov x14, x0
    mov x15, xzr
    ldr x16, [x25]
    observation \case
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne finish
    adr x0, vectors
    msr vbar_el3, x0
    msr cptr_el3, xzr
    mov x27, sp

    // Both virtual 0 and the linked image address map to the first
    // physical RAM block, leaving virtual 0x10 available for the test data.
    adr x0, _start
    lsr x1, x0, #30
    lsl x0, x1, #30
    mov x3, #0x701
    orr x0, x0, x3
    adr x2, table
    str x0, [x2]
    str x0, [x2, x1, lsl #3]
    msr ttbr0_el3, x2
    mov x0, #0xff
    msr mair_el3, x0
    ldr x29, =0x80813520       // RES1, WB inner-shareable, 4 KiB, T0SZ=32
    dsb sy
    isb

    mrs x28, sctlr_el3
    bic x28, x28, #1
    bic x28, x28, #2
    bic x28, x28, #8
    mrs x24, ID_AA64ISAR3_EL1
    and x24, x24, #15
    out x24
    mov x23, #0
profile:
    msr sctlr_el3, x28
    isb
    msr tcr_el3, x29
    cmp x24, #2
    b.ne 1f
    lsl x0, x23, #9
    msr SCTLR2_EL3, x0
1:
    isb
.ifdef ORDERED_ADDRESS
    measure 0, 0x20fffffffffffff8, ldapur x0, [x1, #8]
    measure 1, 0x2000000000000000, stlur x0, [x1, #-8]
    measure 2, 0x2000000000000000, ldapursh x0, [x1, #-8]
    measure 3, 0x2000000000000000, stlr x0, [x1, #-8]!
.else
    measure 0, 0x20fffffffffffff8, ldr x0, [x1, #8]
    measure 1, 0x20fffffffffffff8, str x0, [x1, #8]!
    measure 2, 0x2000000000000000, ldur x0, [x1, #-8]
    measure 3, 0x2000000000000000, str x0, [x1, w2, sxtw #3]
    measure 4, 0x20fffffffffffff8, ldp x0, x3, [x1, #8]
    measure 5, 0x20fffffffffffff8, stp x0, x3, [x1, #8]!
    measure 6, 0x20fffffffffffff8, ldr d0, [x1, #8]
    measure 7, 0x2000000000000000, stur d0, [x1, #-8]
    measure 8, 0x2000000000000000, ldpsw x0, x3, [x1, #-8]!
    measure 9, 0x20fffffffffffff8, ldnp x0, x3, [x1, #8]
    measure 10, 0x20fffffffffffff8, stnp x0, x3, [x1, #8]
    measure 17, 0x20fffffffffffff8, ldrb w0, [x1, #8]
    measure 18, 0x20fffffffffffff8, ldrsw x0, [x1, #8]
    measure 19, 0x20fffff800000008, ldr x0, [x1, w2, uxtw #3]
.endif

    orr x0, x29, #(1 << 20)
    msr tcr_el3, x0
    isb
    tlbi alle3
    dsb sy
    isb
    orr x0, x28, #1
    msr sctlr_el3, x0
    isb
.ifdef ORDERED_ADDRESS
    mapped 4, 0x2000000000000010, ldapr x0, [x1], #8
    mapped 5, 0x2000000000000018, stlr x0, [x1, #-8]!
.else
    mapped 11, 0x2000000000000010, ldr x0, [x1], #-32
    mapped 12, 0x2000000000000010, stp x0, x3, [x1], #-32
    mapped 13, 0x2000000000000010, ldp x0, x3, [x1], #-32
    mapped 14, 0x2000000000000010, str x0, [x1], #-32
    mapped 21, 0x2000000000000018, ldr x0, [x1, #-8]!
.endif
    orr x0, x28, #1
    orr x0, x0, #8
    msr sctlr_el3, x0
    isb
.ifdef ORDERED_ADDRESS
    stack 6, ldarb w0, [sp]
    stack 7, stlrb w0, [sp]
.else
    stack 15, ldr x0, [sp, #-1]!
    stack 16, str x0, [sp], #-1
.endif
    mov sp, x27
    add x23, x23, #1
    cmp x23, #2
    b.lo profile
    msr sctlr_el3, x28
    isb
finish:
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
    mrs x18, elr_el3
    mrs x19, esr_el3
    mrs x21, far_el3
    add x18, x18, #4
    msr elr_el3, x18
    eret

print_hex:
    adr x1, hex_buffer
    adr x8, digits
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
digits:
    .ascii "0123456789abcdef"
.balign 8
exit_block:
    .quad 0x20026, 0
.data
hex_buffer:
    .asciz "0000000000000000\n"
.bss
.balign 4096
table:
    .skip 4096
