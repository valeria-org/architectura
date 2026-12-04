// Standalone semihosting probe for the sixteen Arm FEAT_LSUI pair encodings.
.arch armv9.6-a+lsui
.text
.global _start

.macro report reg
    mov x19, \reg
    bl print_hex
.endm

.macro pair_case op, first, second, mode, load, width, index
    adr x23, buffer
    adr x24, pattern
    ldp q4, q5, [x24]
    stp q4, q5, [x23]
    add x2, x23, #\width
    adr x24, source
    .if \width == 8
        ldp x8, x9, [x24]
    .else
        ldp q8, q9, [x24]
    .endif
    mov x22, #0
    .if \mode == 0
        \op \first, \second, [x2, #-\width]
    .elseif \mode == 1
        \op \first, \second, [x2], #-\width
    .elseif \mode == 2
        \op \first, \second, [x2, #-\width]
    .else
        \op \first, \second, [x2, #-\width]!
    .endif
    sub x25, x2, x23
    mov x19, #\index
    bl print_hex
    report x22
    report x25
    .if \load == 0
        .if \width == 8
            ldp x8, x9, [x23]
        .else
            ldp q8, q9, [x23]
        .endif
    .endif
    .if \width == 8
        report x8
        report x9
    .else
        umov x19, v8.d[0]
        bl print_hex
        umov x19, v8.d[1]
        bl print_hex
        umov x19, v9.d[0]
        bl print_hex
        umov x19, v9.d[1]
        bl print_hex
    .endif
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne finish
    adr x0, vectors
    msr vbar_el3, x0
    msr cptr_el3, xzr
    mrs x0, sctlr_el3
    orr x0, x0, #8                  // SA
.ifdef BIG
    orr x0, x0, #(1 << 25)         // EE
.endif
    msr sctlr_el3, x0
    isb
    mrs x8, ID_AA64ISAR3_EL1
    ubfx x8, x8, #24, #4
    report x8
    pair_case ldtnp, x8, x9, 0, 1, 8, 0
    pair_case ldtp,  x8, x9, 1, 1, 8, 1
    pair_case ldtp,  x8, x9, 2, 1, 8, 2
    pair_case ldtp,  x8, x9, 3, 1, 8, 3
    pair_case sttnp, x8, x9, 0, 0, 8, 4
    pair_case sttp,  x8, x9, 1, 0, 8, 5
    pair_case sttp,  x8, x9, 2, 0, 8, 6
    pair_case sttp,  x8, x9, 3, 0, 8, 7
    pair_case ldtnp, q8, q9, 0, 1, 16, 8
    pair_case ldtp,  q8, q9, 1, 1, 16, 9
    pair_case ldtp,  q8, q9, 2, 1, 16, 10
    pair_case ldtp,  q8, q9, 3, 1, 16, 11
    pair_case sttnp, q8, q9, 0, 0, 16, 12
    pair_case sttp,  q8, q9, 1, 0, 16, 13
    pair_case sttp,  q8, q9, 2, 0, 16, 14
    pair_case sttp,  q8, q9, 3, 0, 16, 15
    // The aligned effective address must still fault on the original SP.
    adr x23, buffer
    add x23, x23, #8
    mov sp, x23
    mov x8, #0x789
    mov x22, #0
    ldtp x8, x9, [sp, #-8]!
    report x22
    report x8
    mov x19, sp
    sub x19, x19, x23
    bl print_hex
.ifdef PARTIAL
    bl partial_stores
.endif

finish:
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

.ifdef PARTIAL
partial_stores:
    mov x28, x30
    // Keep instructions and the tables mapped in the same 2 MiB block.
    // In the next block, map just the first 4 KiB page as writable Normal.
    adr x10, table_l1
    adr x11, table_l2
    adr x12, table_l3
    orr x0, x11, #3
    str x0, [x10, #16]
    mov x0, #0x80200000
    add x0, x0, #0x701
    str x0, [x11, #8]
    orr x0, x12, #3
    str x0, [x11, #16]
    mov x0, #0x80400000
    add x0, x0, #0x703
    str x0, [x12]
    msr ttbr0_el3, x10
    mov x0, #0xff
    msr mair_el3, x0
    movz x0, #0x3519
    movk x0, #0x8082, lsl #16
    msr tcr_el3, x0
    dsb sy
    mrs x26, sctlr_el3
    mov x27, #0x80400000
    add x27, x27, #0xff0
    .irp wide, 0, 1
        stp xzr, xzr, [x27]
        stp xzr, xzr, [x27, #16]
        adr x10, source
        mov x22, #0
        orr x0, x26, #1
        msr sctlr_el3, x0
        isb
        .if \wide
            mov x2, x27
            ldp q8, q9, [x10]
            sttp q8, q9, [x2], #32
        .else
            add x2, x27, #8
            ldp x8, x9, [x10]
            sttp x8, x9, [x2], #16
        .endif
        dsb sy
        msr sctlr_el3, x26
        isb
        sub x25, x2, x27
        mrs x24, far_el3
        sub x24, x24, x27
        report x22
        report x24
        report x25
        ldp x8, x9, [x27]
        ldp x10, x11, [x27, #16]
        report x8
        report x9
        report x10
        report x11
    .endr
    ret x28
.endif

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr
exception:
    mrs x22, esr_el3
    mrs x0, elr_el3
    add x0, x0, #4
    msr elr_el3, x0
    eret

print_hex:
    adr x1, hex_buffer
    adr x2, hex_digits
    mov x3, #60
1:
    lsr x4, x19, x3
    and x4, x4, #0xf
    ldrb w4, [x2, x4]
    strb w4, [x1], #1
    subs x3, x3, #4
    b.pl 1b
    adr x1, hex_buffer
    mov x0, #4
    hlt #0xf000
    ret

.rodata
hex_digits: .ascii "0123456789abcdef"
.balign 8
exit_block: .quad 0x20026, 0
.balign 32
pattern: .quad 0x1122334455667788, 0x99aabbccddeeff00, 0x1234567887654321, 0xfedcba9876543210
source:  .quad 0x0102030405060708, 0x1112131415161718, 0x2122232425262728, 0x3132333435363738
.data
hex_buffer: .asciz "0000000000000000\n"
.balign 32
buffer: .zero 48
.ifdef PARTIAL
.balign 4096
table_l1: .zero 4096
table_l2: .zero 4096
table_l3: .zero 4096
.endif
