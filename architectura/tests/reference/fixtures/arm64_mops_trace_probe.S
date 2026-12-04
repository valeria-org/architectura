.arch armv8.8-a+mops
.text
.global _start

.macro report reg
    mov x19, \reg
    bl print_hex
.endm

_start:
    adr x0, vectors
    msr vbar_el3, x0
    adr x0, _start
    lsr x1, x0, #30
    lsl x0, x1, #30
    mov x3, #0x701
    orr x0, x0, x3
    adr x2, table
    str x0, [x2, x1, lsl #3]
    msr ttbr0_el3, x2
    mov x0, #0xff
    msr mair_el3, x0
    ldr x0, =0x80813520
    msr tcr_el3, x0
    dsb sy
    mrs x0, sctlr_el3
    orr x0, x0, #1
    msr sctlr_el3, x0
    isb

    mrs x19, id_aa64isar2_el1
    ubfx x19, x19, #16, #4
    bl print_hex
    cbz x19, finish

    adr x24, pool
    adr x25, cases
    adr x26, cases_end
.Lcase:
    mov x0, #0
.Lseed:
    strb w0, [x24, x0]
    add x0, x0, #1
    cmp x0, #80
    b.ne .Lseed
    ldp x0, x1, [x25]
    add x0, x0, x24
    add x1, x1, x24
    ldp x2, x3, [x25, #16]
    cbz x3, .Lfwd
    cmp x3, #1
    b.eq .Lcomputed
    mov x1, #0x5a
    setp [x0]!, x2!, x1
    setm [x0]!, x2!, x1
    sete [x0]!, x2!, x1
    b .Lobserved
.Lfwd:
    cpyfp [x0]!, [x1]!, x2!
    cpyfm [x0]!, [x1]!, x2!
    cpyfe [x0]!, [x1]!, x2!
    b .Lobserved
.Lcomputed:
    cpyp [x0]!, [x1]!, x2!
    cpym [x0]!, [x1]!, x2!
    cpye [x0]!, [x1]!, x2!
.Lobserved:
    mrs x27, nzcv
    sub x28, x0, x24
    sub x29, x1, x24
    mov x20, x2
    report x27
    report x28
    report x29
    report x20
    mov x20, #0
.Lread:
    ldr x19, [x24, x20]
    bl print_hex
    add x20, x20, #8
    cmp x20, #80
    b.ne .Lread
    add x25, x25, #32
    cmp x25, x26
    b.ne .Lcase
finish:
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

exception:
    mrs x19, esr_el3
    bl print_hex
    b finish

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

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
.balign 8
cases:
.quad 48, 16, 13, 0
.quad 16, 19, 13, 0
.quad 19, 16, 13, 1
.quad 16, 19, 13, 1
.quad 16, 16, 13, 1
.quad 48, 16, 0, 0
.quad 17, 0, 13, 2
cases_end:
hex_digits: .ascii "0123456789abcdef"
.balign 8
exit_block: .quad 0x20026, 0
.data
hex_buffer: .asciz "0000000000000000\n"
.balign 16
pool: .zero 80
.balign 4096
table: .zero 4096
