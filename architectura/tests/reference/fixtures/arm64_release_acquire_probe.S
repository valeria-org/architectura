// Standalone A64 store buffering observation on two PEs under QEMU.
.arch armv8.3-a
.text
.global _start

_start:
    mrs x0, mpidr_el1
    and x27, x0, #0xff
    adr x20, state
    mov x0, #0x40100000
    ldr x25, [x0]                    // 0–3 acquire cases, 4–6 barrier cases.
    cbnz x27, wait_tables
    adr x0, translation_l1
    ldr x1, =0x40000f01              // WB, inner-shareable 1 GiB identity block.
    str x1, [x0, #8]
    add x0, x20, #160
    mov x1, #1
    stlr x1, [x0]

wait_tables:
    add x0, x20, #160
1:
    ldar x1, [x0]
    cbz x1, 1b
    adr x0, translation_l1
    msr ttbr0_el3, x0
    mov x0, #0xff
    msr mair_el3, x0
    ldr x0, =0x80803520
    msr tcr_el3, x0
    dsb sy
    isb
    mrs x0, sctlr_el3
    orr x0, x0, #1
    orr x0, x0, #4
    msr sctlr_el3, x0
    isb

    add x21, x20, #64                // Other location on a separate line.
    add x22, x20, #128               // Epoch.
    add x23, x20, #136               // Ready.
    add x24, x20, #144               // Done.
    mov x26, #16384                  // Number of rounds.
    mov x28, #1                      // Current round.
    mov x18, #1                      // Store value.
    cbnz x27, secondary

    mov x10, #0                      // Both reads returned the initial zero.
    mov x11, #0                      // Left read returned one.
    mov x12, #0                      // Right read returned one.
    mov x13, #0                      // Invalid returned values.

primary:
    str xzr, [x20]
    str xzr, [x21]
    stlr x28, [x22]
1:
    ldar x1, [x23]
    cmp x1, x28
    b.ne 1b
    bl store_buffer
1:
    ldar x1, [x24]
    cmp x1, x28
    b.ne 1b
    ldr x3, [x24, #8]
    orr x4, x2, x3
    cmp x4, #0
    cinc x10, x10, eq
    cmp x2, #1
    cinc x11, x11, eq
    cmp x3, #1
    cinc x12, x12, eq
    cmp x4, #1
    cinc x13, x13, hi
    add x28, x28, #1
    cmp x28, x26
    b.ls primary

    mov x19, x25
    bl print_hex
    mov x19, x26
    bl print_hex
    mov x19, x10
    bl print_hex
    mov x19, x11
    bl print_hex
    mov x19, x12
    bl print_hex
    mov x19, x13
    bl print_hex
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

secondary:
    mov x0, x20
    mov x20, x21
    mov x21, x0
1:
    ldar x1, [x22]
    cmp x1, x28
    b.ne 1b
    stlr x28, [x23]
    bl store_buffer
    str x2, [x24, #8]
    stlr x28, [x24]
    add x28, x28, #1
    cmp x28, x26
    b.ls 1b
2:
    wfe
    b 2b

store_buffer:
    cbz x25, ordinary
    cmp x25, #1
    b.eq rcsc
    cmp x25, #2
    b.eq rcpc
    cmp x25, #3
    b.ne barrier_case
    stlr x18, [x20]
    dmb ish
    ldar x2, [x21]
    ret
rcsc:
    stlr x18, [x20]
    ldar x2, [x21]
    ret
rcpc:
    stlr x18, [x20]
    ldapr x2, [x21]
    ret
ordinary:
    str x18, [x20]
    ldr x2, [x21]
    ret
barrier_case:
    cmp x25, #4
    b.eq dmb_store
    cmp x25, #5
    b.eq dsb_store
    str x18, [x20]
    dsb sy
    ldr x2, [x21]
    ret
dmb_store:
    str x18, [x20]
    dmb st
    ldr x2, [x21]
    ret
dsb_store:
    str x18, [x20]
    dsb st
    ldr x2, [x21]
    ret

print_hex:
    adr x1, hex_buffer
    adr x2, hex_digits
    mov x3, #60
1:
    lsr x4, x19, x3
    and x4, x4, #15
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
hex_buffer: .ascii "0000000000000000\n\0"
.bss
.balign 64
state: .zero 192
.balign 4096
translation_l1: .zero 4096
