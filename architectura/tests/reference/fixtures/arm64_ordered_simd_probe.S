// Run on a QEMU virt machine or an Arm Base RevC AEM FVP.
.arch armv8.9-a+rcpc3
.text
.global _start

.macro cell instr, bits, operand, addr
    cmp x22, #\bits
    b.ne .Lskip\@
    \instr \operand, [\addr]
.Lskip\@:
.endm

.macro report reg
    mov x19, \reg
    bl print_hex
.endm

.macro availability word
    mov x20, xzr
    mov x1, x21
    .inst \word
    report x20
.endm

.ifdef RCPC_GUEST
.macro fp_enable enabled
    mov x8, #(\enabled * 3) << 20
    msr cpacr_el1, x8
    isb
.endm

.macro guest_case mode, bits, vt, rn, off, delta, sa, fp
    add x25, x21, #(256 + \delta)
    add x13, x25, #\off
    mov x9, #0
.Lseed\@:
    strb w9, [x13, x9]
    add x9, x9, #1
    cmp x9, #16
    b.ne .Lseed\@
    mrs x8, sctlr_el1
    bic x8, x8, #(1 << 3)
.if \sa
    orr x8, x8, #(1 << 3)
.endif
    msr sctlr_el1, x8
    isb
.ifc \rn,sp
    mov sp, x25
.endif
    movi v0.16b, #0x99
    fp_enable \fp
    mov x20, xzr
    ldapur \vt, [\rn, #\off]
    mov x26, x20
    fp_enable 1
    umov x14, v0.d[0]
    umov x15, v0.d[1]
    fmov d0, x6
    ins v0.d[1], x7
    fp_enable \fp
    mov x20, xzr
    stlur \vt, [\rn, #\off]
    mov x27, x20
    fp_enable 1
    ldrb w16, [x13]
    ldrb w17, [x13, #(\bits / 8 - 1)]
    lsl x9, x24, #16
    orr x9, x9, #(\bits << 8)
    add x9, x9, #\mode
    report x9
    report x26
    report x14
    report x15
    report x27
    report x16
    report x17
.endm

.macro guest_width bits, vt
    guest_case 0, \bits, \vt, x25, -256, 0, 1, 1
    guest_case 1, \bits, \vt, x25, 255, 1, 1, 1
    guest_case 2, \bits, \vt, sp, -1, 0, 1, 1
    guest_case 3, \bits, \vt, sp, -1, 1, 1, 1
    guest_case 4, \bits, \vt, sp, -1, 1, 0, 1
    guest_case 5, \bits, \vt, sp, -1, 1, 1, 0
    guest_case 6, \bits, \vt, x25, -1, 1, 1, 0
    guest_case 7, \bits, \vt, sp, -256, 0, 1, 1
.endm
.endif

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne 1f
    mov x0, #0x501
    msr scr_el3, x0
    msr cptr_el3, xzr
    mov x0, #1 << 31
    msr hcr_el2, x0
    mov x0, #0x3c5
    msr spsr_el3, x0
    adr x0, start_el1
    msr elr_el3, x0
    eret
1:
    cmp x0, #8
    b.ne start_el1
    mov x0, #1 << 31
    msr hcr_el2, x0
    mov x0, #0x3c5
    msr spsr_el2, x0
    adr x0, start_el1
    msr elr_el2, x0
    eret

start_el1:
    adr x8, vectors
    msr vbar_el1, x8
    mov x8, #3 << 20
    msr cpacr_el1, x8
    adr x8, l1
    adr x9, _start
    lsr x9, x9, #30
    lsl x10, x9, #30
    mov x11, #0x701                // Normal write-back, inner-shareable 1 GiB block
    orr x10, x10, x11
    str x10, [x8, x9, lsl #3]
    adr x11, l1_be
    rev x10, x10
    str x10, [x11, x9, lsl #3]
    msr ttbr0_el1, x8
    mov x9, #0xff
    msr mair_el1, x9
    ldr x9, =0x803520              // 32-bit VA, 4 KiB, TTBR1 disabled
    msr tcr_el1, x9
    dsb sy
    isb
    mrs x28, sctlr_el1
    bic x28, x28, #(1 << 1)
    bic x28, x28, #(1 << 6)
    bic x28, x28, #(1 << 25)
    orr x28, x28, #1
    msr sctlr_el1, x28
    isb

    mrs x9, id_aa64isar1_el1
    ubfx x9, x9, #20, #4
    report x9
    mrs x9, id_aa64mmfr2_el1
    ubfx x9, x9, #32, #4           // AT reports LSE2
    report x9
.ifdef ORDERED_GPR_LOR
    mrs x9, id_aa64mmfr1_el1
    ubfx x9, x9, #16, #4           // LO reports FEAT_LOR
    report x9
.endif
    ldr x6, =0x8786858483828180
    ldr x7, =0x8f8e8d8c8b8a8988
    adr x21, buffer
.ifdef RCPC_LANES
    mov x9, xzr
    mrs x9, id_aa64isar3_el1
    ubfx x9, x9, #44, #4          // LSCP is independent of LRCPC
    report x9
    availability 0xc8dffc29        // LDAR X9, [X1]
    availability 0xf8bfc029        // LDAPR X9, [X1]
    availability 0xd9408029        // LDAPUR X9, [X1, #8]
    availability 0xd9008029        // STLUR X9, [X1, #8]
    availability 0xd9c00829        // LDAPR X9, [X1], #8
    availability 0xd9800829        // STLR X9, [X1, #-8]!
    availability 0xd94a1829        // LDIAPP X9, X10, [X1]
    availability 0xd90a1829        // STILP X9, X10, [X1]
    availability 0xd94a5829        // LDAP X9, X10, [X1]
    availability 0xd94a7829        // LDAPP X9, X10, [X1]
    availability 0xd90a5829        // STLP X9, X10, [X1]
.endif
.ifdef RCPC_GUEST
    mov x5, sp
    mov x24, #1                    // Set nAA and exercise both values of EE.
.else
    mov x24, #0                    // Flags: nAA, A, EE
.endif
flags:
    bic x9, x28, #1
    msr sctlr_el1, x9
    isb
    adr x9, l1
    adr x10, l1_be
    tst x24, #4
    csel x9, x9, x10, eq
    msr ttbr0_el1, x9
    tlbi vmalle1
    dsb sy
    isb
    and x9, x24, #1
    orr x9, x28, x9, lsl #6
    ubfx x10, x24, #1, #1
    orr x9, x9, x10, lsl #1
    ubfx x10, x24, #2, #1
    orr x9, x9, x10, lsl #25
    msr sctlr_el1, x9
    isb
.ifdef RCPC_GUEST
    b guest_cases
.else
.ifdef RCPC_LANES
    mov x22, #0
.else
    mov x22, #8
.endif
width:
    mov x23, #0
offset:
    mov x9, #0
1:
    strb w9, [x21, x9]
    add x9, x9, #1
    cmp x9, #48
    b.ne 1b
    add x25, x21, x23
    mov x20, xzr
.ifdef ORDERED_GPR
    mov x14, #0x9999999999999999
    mov x15, xzr
.ifdef ORDERED_GPR_LOR
    cell ldlarb, 8, w14, x25
    cell ldlarh, 16, w14, x25
    cell ldlar, 32, w14, x25
    cell ldlar, 64, x14, x25
.else
.ifdef RCPC_GPR_UNSCALED
    cell ldapurb, 8, w14, x25
    cell ldapurh, 16, w14, x25
    cell ldapur, 32, w14, x25
    cell ldapur, 64, x14, x25
.else
    cell ldarb, 8, w14, x25
    cell ldarh, 16, w14, x25
    cell ldar, 32, w14, x25
    cell ldar, 64, x14, x25
.endif
.endif
    mov x26, x20
    mov x20, xzr
.ifdef ORDERED_GPR_LOR
    cell stllrb, 8, w6, x25
    cell stllrh, 16, w6, x25
    cell stllr, 32, w6, x25
    cell stllr, 64, x6, x25
.else
.ifdef RCPC_GPR_UNSCALED
    cell stlurb, 8, w6, x25
    cell stlurh, 16, w6, x25
    cell stlur, 32, w6, x25
    cell stlur, 64, x6, x25
.else
    cell stlrb, 8, w6, x25
    cell stlrh, 16, w6, x25
    cell stlr, 32, w6, x25
    cell stlr, 64, x6, x25
.endif
.endif
.else
    movi v0.16b, #0x99
.ifdef RCPC_LANES
    cell ldap1, 0, {v0.d}[0], x25
    cell ldap1, 1, {v0.d}[1], x25
.else
    cell ldapur, 8, b0, x25
    cell ldapur, 16, h0, x25
    cell ldapur, 32, s0, x25
    cell ldapur, 64, d0, x25
    cell ldapur, 128, q0, x25
.endif
    mov x26, x20
    umov x14, v0.d[0]
    umov x15, v0.d[1]

    mov x20, xzr
    fmov d0, x6
    ins v0.d[1], x7
.ifdef RCPC_LANES
    cell stl1, 0, {v0.d}[0], x25
    cell stl1, 1, {v0.d}[1], x25
.else
    cell stlur, 8, b0, x25
    cell stlur, 16, h0, x25
    cell stlur, 32, s0, x25
    cell stlur, 64, d0, x25
    cell stlur, 128, q0, x25
.endif
.endif
    mov x27, x20
    ldrb w16, [x25]
.ifdef RCPC_LANES
    mov x17, #7
.else
    lsr x17, x22, #3
    sub x17, x17, #1
.endif
    ldrb w17, [x25, x17]
    lsl x9, x24, #16
    orr x9, x9, x22, lsl #8
    orr x9, x9, x23
    report x9
    report x26
    report x14
    report x15
    report x27
    report x16
    report x17
    add x23, x23, #1
    cmp x23, #17
    b.ne offset
.ifdef RCPC_LANES
    add x22, x22, #1
    cmp x22, #2
.else
    lsl x22, x22, #1
.ifdef ORDERED_GPR
    cmp x22, #128
.else
    cmp x22, #256
.endif
.endif
    b.ne width
    add x24, x24, #1
    cmp x24, #8
    b.ne flags
.endif
finish:
    bic x9, x28, #1              // Return to little-endian flat addressing for semihosting.
    msr sctlr_el1, x9
    isb
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

.ifdef RCPC_GUEST
guest_cases:
    guest_width 8, b0
    guest_width 16, h0
    guest_width 32, s0
    guest_width 64, d0
    guest_width 128, q0
    add x24, x24, #4
    cmp x24, #9
    b.ne flags
    mov sp, x5
    b finish
.endif

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    mrs x18, elr_el1
    mrs x20, esr_el1
    add x18, x18, #4
    msr elr_el1, x18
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

.section .rodata
hex_digits:
    .ascii "0123456789abcdef"
.balign 8
exit_block:
    .quad 0x20026, 0
.data
hex_buffer:
    .asciz "0000000000000000\n"
.bss
.balign 64
buffer:
.ifdef RCPC_GUEST
    .skip 576
.else
    .skip 64
.endif
.balign 4096
l1:
    .skip 4096
l1_be:
    .skip 4096
