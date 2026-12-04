// Standalone semihosting probe for A64 FEAT_LSUI read-modify-write.
.arch armv9.6-a+lsui
.text
.global _start

.macro report reg
    mov x19, \reg
    bl print_hex
.endm

.macro rmw op, first, second
    adr x22, memory
    mov x8, #0x35
    mov x9, #0x16
    str x8, [x22]
    mov x10, #0
    \op \first, \second, [x22]
    ldr x8, [x22]
    report x10
    report x8
    report x11
.endm

.macro cas op, pair, match
    adr x22, memory
    mov x8, #0x35
    mov x9, #0x79
    stp x8, x9, [x22]
    .if \match
        mov x12, x8
    .else
        mov x12, #0x60
    .endif
    mov x13, x9
    mov x14, #0x16
    mov x15, #0x28
    mov x10, #0
    .if \pair
        \op x12, x13, x14, x15, [x22]
    .else
        \op x12, x14, [x22]
    .endif
    ldp x8, x9, [x22]
    report x10
    report x12
    report x13
    report x8
    report x9
.endm

.macro exclusive load, store, old, updated
    adr x22, memory
    mov x8, #0x35
    mov x9, #0x16
    mov x11, #0x99
    str x8, [x22]
    mov x10, #0
    \load \old, [x22]
    report x10
    report x11
    mov x10, #0
    mov x12, #0x99
    \store w12, \updated, [x22]
    report x10
    report x12
    mov x10, #0
    mov x12, #0x99
    mov x9, #0x28
    \store w12, \updated, [x22]
    report x10
    report x12
    ldr x8, [x22]
    report x8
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
    mrs x8, ID_AA64ISAR3_EL1
    ubfx x8, x8, #24, #4
    mov x25, x8
    report x8
    cbz x8, 1f
    bl enable_normal_memory
1:
    .irp op, ldtadd, ldtaddl, ldtadda, ldtaddal, ldtclr, ldtclrl, ldtclra, ldtclral, ldtset, ldtsetl, ldtseta, ldtsetal, swpt, swptl, swpta, swptal
        mov x11, #0x99
        rmw \op, w9, w11
        mov x11, #0x99
        rmw \op, x9, x11
    .endr
    .irp op, cast, caslt, casat, casalt
        cas \op, 0, 0
        cas \op, 0, 1
    .endr
    .irp op, caspt, casplt, caspat, caspalt
        cas \op, 1, 0
        cas \op, 1, 1
    .endr
    .irp load, ldtxr, ldatxr
        .irp store, sttxr, stltxr
            exclusive \load, \store, w11, w9
            exclusive \load, \store, x11, x9
        .endr
    .endr
    cbz x25, finish
    bl permission_faults

finish:
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

enable_normal_memory:
    // Map the executable, vectors, and data as WB shareable Normal memory.
    // At EL3 with the MMU off, FVP can abort atomics to the reset attributes.
    adr x10, table_l1
    adr x11, table_l2
    adr x12, _start
    and x12, x12, #0xffffffffffe00000
    lsr x13, x12, #30
    orr x14, x11, #3
    str x14, [x10, x13, lsl #3]
    ubfx x13, x12, #21, #9
    add x14, x12, #0x701
    str x14, [x11, x13, lsl #3]
    // The following level-2 block has the same attributes and AP[2]=1.
    add x26, x12, #0x200000
    mov x27, #0x35
    str x27, [x26]
    add x13, x13, #1
    add x14, x26, #0x781
    str x14, [x11, x13, lsl #3]
    msr ttbr0_el3, x10
    mov x0, #0xff
    msr mair_el3, x0
    movz x0, #0x3519
    movk x0, #0x8082, lsl #16
    msr tcr_el3, x0
    dsb sy
    mrs x0, sctlr_el3
    orr x0, x0, #1
    orr x0, x0, #4                // enable data caching for the WB mapping
    msr sctlr_el3, x0
    isb
    ret

permission_faults:
    mov x28, x30
    mov x12, #0x60
    mov x14, #0x16
    mov x10, #0
    casat x12, x14, [x26]          // mismatch still needs write permission
    report x10
    report x12
    mov x11, #0x99
    mov x10, #0
    ldtadd x14, x11, [x26]
    report x10
    report x11
    mov x10, #0
    ldatxr x11, [x26]
    report x10
    report x11
    mov x12, #0x99
    mov x10, #0
    stltxr w12, x14, [x26]         // live local reservation, denied write
    report x10
    report x12
    ldr x8, [x26]
    report x8
    ret x28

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
