// AArch64 Linux SE. Dump exact outer checkpoint observations per abort cause.
.text
.global _start

.macro tstart n
    .inst (0xd5233060 | \n)
.endm
.macro ttest n
    .inst (0xd5233160 | \n)
.endm
.macro tcancel imm
    .inst (0xd4600000 | (\imm << 5))
.endm
.macro prepare
    mov x20, #0x56
    mov x2, #0x31
    mov x3, #0x32
    stp x2, x3, [x19]
    mov x21, #0xa0000000
    msr nzcv, x21
    mrs x22, nzcv
    mov x24, sp
.endm
.macro change_state
    mov x20, #0xff
    mov x9, #0xdd
    mov x2, #0x91
    mov x3, #0x92
    stp x2, x3, [x19]
    sub sp, sp, #16
    msr nzcv, xzr
.endm
.macro print name
    mov x0, #1
    adr x1, \name
    mov x2, #(\name\()_end - \name)
    mov x8, #64
    svc #0
.endm

_start:
    adrp x19, observation
    add x19, x19, :lo12:observation
    prepare
    tstart 9
    cbnz x9, after_cancel
.ifdef RUN_NESTED
    tstart 12
    cbnz x12, nested_error
.endif
    change_state
    tcancel 0x8123
    udf #0

after_cancel:
    mrs x13, nzcv
    mov x14, sp
    ttest 10
    ldp x16, x17, [x19]
    adr x15, cancel_header
    mov x18, #(cancel_header_end - cancel_header)
    bl print_observation

    prepare
    tstart 9
    cbnz x9, after_udf
.ifdef RUN_NESTED
    tstart 12
    cbnz x12, nested_error
.endif
    change_state
    udf #0
    tcancel 0x0123

after_udf:
    mrs x13, nzcv
    mov x14, sp
    ttest 10
    ldp x16, x17, [x19]
    adr x15, fault_header
    mov x18, #(fault_header_end - fault_header)
    bl print_observation
    mov x0, #0
    mov x8, #93
    svc #0

.ifdef RUN_NESTED
nested_error:
    tcancel 0x7fff
    udf #0
.endif

print_observation:
    stp x9, x22, [x19, #16]
    stp x13, x24, [x19, #32]
    stp x14, x20, [x19, #48]
    stp x16, x17, [x19, #64]
    str x10, [x19, #80]
    mov x0, #1
    mov x1, x15
    mov x2, x18
    mov x8, #64
    svc #0
    add x3, x19, #16
    adr x4, hex_digits
    adr x5, result_row
    mov x6, #9
next_word:
    ldr x7, [x3], #8
    mov x12, #60
next_digit:
    lsr x11, x7, x12
    and x11, x11, #0xf
    ldrb w11, [x4, x11]
    strb w11, [x5], #1
    subs x12, x12, #4
    b.pl next_digit
    mov w11, #32
    strb w11, [x5], #1
    subs x6, x6, #1
    b.ne next_word
    mov w11, #10
    sturb w11, [x5, #-1]
    mov x0, #1
    adr x1, result_row
    mov x2, #(9 * 17)
    mov x8, #64
    svc #0
    ret

.section .rodata
cancel_header: .ascii "TME_CANCEL status nzcv-before nzcv-after sp-before sp-after x20 mem0 mem1 depth\n"
cancel_header_end:
fault_header: .ascii "TME_UDF status nzcv-before nzcv-after sp-before sp-after x20 mem0 mem1 depth\n"
fault_header_end:
hex_digits: .ascii "0123456789abcdef"
.data
.p2align 6
observation: .zero 88
result_row: .zero 153
