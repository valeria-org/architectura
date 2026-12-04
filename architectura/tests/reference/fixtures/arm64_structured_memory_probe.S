// AdvSIMD structure accesses ending in an unmapped page. One PE at EL3.
.arch armv8-a
.text
.global _start

.ifdef FVP
    .equ code_mapping, 0x80200701
    .equ data_mapping, 0x80400703
    .equ l1_slot, 16
    .equ guard_page, 0x80401000
.else
    .equ code_mapping, 0x40200701
    .equ data_mapping, 0x40400703
    .equ l1_slot, 8
    .equ guard_page, 0x40401000
.endif

.macro report reg
    mov x19, \reg
    bl print_hex
.endm

_start:
    adr x0, vectors
    msr vbar_el3, x0
    msr cptr_el3, xzr
    adr x10, table_l1
    adr x11, table_l2
    adr x12, table_l3
    orr x0, x11, #3
    str x0, [x10, #l1_slot]
    ldr x0, =code_mapping           // Code, data, and tables.
    str x0, [x11, #8]
    orr x0, x12, #3
    str x0, [x11, #16]
    ldr x0, =data_mapping           // One mapped 4 KiB page.
    str x0, [x12]
    msr ttbr0_el3, x10
    mov x0, #0xff
    msr mair_el3, x0
    ldr x0, =0x80823519
    msr tcr_el3, x0
    dsb sy
    mrs x0, sctlr_el3
    orr x0, x0, #1
    orr x0, x0, #4
    msr sctlr_el3, x0
    isb

    ldr x27, =guard_page            // First address in the unmapped page.
    adr x20, cases
    adr x26, cases_end
next_case:
    adr x21, cuts
next_cut:
    ldrb w23, [x21], #1
    cmp w23, #255
    b.eq advance_case
    sub x22, x27, x23
    sub x9, x27, #64
    mov x10, #0
1:
    add x11, x10, #0x80
    strb w11, [x9, x10]
    add x10, x10, #1
    cmp x10, #64
    b.ne 1b

    adr x9, source
    ldp q0, q1, [x9]
    ldp q2, q3, [x9, #32]
    mov x2, x22
    mov x3, #73
    mov x24, #0                    // ESR, populated on an exception.
    mov x25, #0                    // FAR, populated on an exception.
    blr x20
    sub x28, x2, x22
    ldr w19, [x20]
    bl print_hex
    report x23
    report x24
    report x25
    report x28
    sub x22, x27, #64
1:
    ldr x19, [x22], #8
    bl print_hex
    cmp x22, x27
    b.ne 1b
    adr x10, result
    stp q0, q1, [x10]
    stp q2, q3, [x10, #32]
    adr x22, result
    adr x23, result_end
1:
    ldr x19, [x22], #8
    bl print_hex
    cmp x22, x23
    b.ne 1b
    b next_cut
advance_case:
    add x20, x20, #8
    cmp x20, x26
    b.ne next_case
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

cases:
    st1 {v0.16b}, [x2]
    ret
    st1 {v0.16b, v1.16b}, [x2], #32
    ret
    st1 {v0.8b, v1.8b, v2.8b}, [x2], x3
    ret
    st1 {v0.16b, v1.16b, v2.16b, v3.16b}, [x2], #64
    ret
    st2 {v0.16b, v1.16b}, [x2], #32
    ret
    st3 {v0.8h, v1.8h, v2.8h}, [x2], #48
    ret
    st4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x2], #64
    ret
    st4 {v0.2d, v1.2d, v2.2d, v3.2d}, [x2], x3
    ret
    st1 {v0.b}[14], [x2], #1
    ret
    st2 {v0.h, v1.h}[4], [x2], #4
    ret
    st3 {v0.s, v1.s, v2.s}[2], [x2], #12
    ret
    st4 {v0.d, v1.d, v2.d, v3.d}[1], [x2], #32
    ret
    ld1 {v0.8b, v1.8b, v2.8b}, [x2], x3
    ret
    ld2 {v0.16b, v1.16b}, [x2], #32
    ret
    ld3 {v0.8h, v1.8h, v2.8h}, [x2], #48
    ret
    ld4 {v0.4s, v1.4s, v2.4s, v3.4s}, [x2], #64
    ret
    ld4 {v0.d, v1.d, v2.d, v3.d}[1], [x2], #32
    ret
    ld3r {v0.8b, v1.8b, v2.8b}, [x2], #3
    ret
cases_end:

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr
exception:
    mrs x24, esr_el3
    mrs x25, far_el3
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
.ifdef UNALIGNED_CUTS
cuts: .byte 1, 3, 7, 9, 15, 17, 31, 33, 63, 255
.else
cuts: .byte 0, 8, 16, 24, 32, 48, 64, 255
.endif
hex_digits: .ascii "0123456789abcdef"
.balign 8
exit_block: .quad 0x20026, 0
.balign 16
source:
.set byte, 0
.rept 64
    .byte byte + 1
    .set byte, byte + 1
.endr
.data
hex_buffer: .asciz "0000000000000000\n"
.balign 16
result: .zero 64
result_end:
.balign 4096
table_l1: .zero 4096
table_l2: .zero 4096
table_l3: .zero 4096
