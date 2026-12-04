// Standalone probe for the A64 reservation policy. BASELINE uses LDXR/STXR.
.arch armv9.6-a+lsui
.text
.global _start

.macro report reg
    mov x19, \reg
    bl print_hex
.endm

.macro load dest, address
    .ifdef BASELINE
        ldaxr \dest, [\address]
    .else
        ldatxr \dest, [\address]
    .endif
.endm

.macro store status, value, address
    .ifdef BASELINE
        stlxr \status, \value, [\address]
    .else
        stltxr \status, \value, [\address]
    .endif
.endm

.macro seed number
    mov x19, #\number
    bl print_hex
    mov x9, #0x16
    mov x8, #0x35
    stp x8, x8, [x22]
    mov x12, #0x99
    mov x13, #0x99
    mov x10, #0
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne finish
    adr x0, vectors
    msr vbar_el3, x0
    mrs x0, sctlr_el3
    orr x0, x0, #8
.ifdef BIG
    orr x0, x0, #(1 << 25)
.endif
    msr sctlr_el3, x0
    isb
    bl enable_normal_memory
    mrs x8, ctr_el0
    ubfx x8, x8, #20, #4
    report x8
    adr x22, memory
    add x23, x22, #0x200000        // VA alias of the same PA
    add x24, x22, #0x400000        // VA alias, read-only
    add x27, x22, #8

    seed 0
    load x11, x22
    store w12, x9, x22
    store w13, x9, x22
    report x11
    report x12
    report x13

    seed 1
    load x11, x22
    clrex
    store w12, x9, x22
    report x12

    seed 2
    load x11, x22
    store w12, x9, x27
    store w13, x9, x22
    report x12
    report x13

    seed 3
    load x11, x22
    store w12, x9, x23
    report x12
    ldr x8, [x22]
    report x8

    seed 4
    load x11, x22
    str x8, [x23]                 // write the same bits via a VA alias
    store w12, x9, x22
    report x12

    seed 5
    clrex
    store w12, x9, x24
    report x10
    report x12

    seed 6
    clrex
    add x25, x22, #1
    store w12, x9, x25
    report x10
    report x12

    seed 7
    load x11, x24
    store w12, x9, x24
    report x10
    report x11
    report x12

    seed 8
    load wzr, x22
    store w12, w9, x22
    report x12

    seed 9
    load x11, x22
    // Ws aliases Xt. The raw encoding lets each implementation select
    // an architecturally permitted overlap outcome.
    .ifdef BASELINE
        .inst 0xc809fec9          // stlxr w9, x9, [x22]
    .else
        .inst 0xc909fec9          // stltxr w9, x9, [x22]
    .endif
    report x10
    report x9
    ldr x8, [x22]
    report x8

finish:
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

enable_normal_memory:
    adr x10, table_l1
    adr x11, table_l2
    adr x12, _start
    and x12, x12, #0xffffffffffe00000
    lsr x13, x12, #30
    orr x14, x11, #3
    str x14, [x10, x13, lsl #3]
    ubfx x13, x12, #21, #9
    add x14, x12, #0x701
    str x14, [x11, x13, lsl #3]   // identity
    add x13, x13, #1
    str x14, [x11, x13, lsl #3]   // writable alias
    add x13, x13, #1
    orr x14, x14, #0x80
    str x14, [x11, x13, lsl #3]   // read-only alias
    msr ttbr0_el3, x10
    mov x0, #0xff
    msr mair_el3, x0
    movz x0, #0x3519
    movk x0, #0x8082, lsl #16
    msr tcr_el3, x0
    dsb sy
    mrs x0, sctlr_el3
    orr x0, x0, #1
    orr x0, x0, #4
    msr sctlr_el3, x0
    isb
    ret

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr
exception:
    mrs x10, esr_el3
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
.data
hex_buffer: .asciz "0000000000000000\n"
.balign 16
memory: .zero 16
.balign 4096
table_l1: .zero 4096
table_l2: .zero 4096
