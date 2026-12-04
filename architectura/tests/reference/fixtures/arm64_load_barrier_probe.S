// Standalone two-PE observation of the Arm load-barrier message-passing case.
.arch armv8.1-a+lse
.text
.global _start

_start:
    mrs x0, mpidr_el1
    and x27, x0, #0xff
    adr x20, state
    mov x0, #0x40100000
    ldr x25, [x0]                    // Case supplied by the QEMU loader.
    cbnz x27, wait_tables
    adr x0, translation_l1
    ldr x1, =0x40000f01              // WB, inner-shareable 1 GiB identity block.
    str x1, [x0, #8]
    mov x1, #1
    add x0, x20, #40
    stlr x1, [x0]

wait_tables:
    add x0, x20, #40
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

    add x21, x20, #64                // y on a separate cache line
    add x22, x20, #8                 // epoch
    add x23, x20, #16                // acknowledgement
    mov x24, #1
    mov x26, #16384                  // Number of rounds
    cbnz x27, receiver
    mov x10, #0                      // Candidate count: RMW reads publisher's y.
    mov x11, #0                      // Candidate count with initial x.
    mov x12, #0                      // Contradictions in returned old value.

publisher:
    str xzr, [x20]
    str xzr, [x21]
    stlr x24, [x22]
    mov x1, #1
    str x1, [x20]
    dmb ish
    str x1, [x21]
1:
    ldar x1, [x23]
    cmp x1, x24
    b.ne 1b
    ldr x1, [x21]
    cmp x1, #2
    cset x2, eq
    add x10, x10, x2
    ldr x3, [x20, #24]
    cmp x3, #0
    csel x3, x2, xzr, eq
    add x11, x11, x3
    cmp x25, #1
    b.eq check_old
    cmp x25, #4
    b.ne advance
check_old:
    ldr x3, [x20, #32]
    cmp x3, x2
    cinc x12, x12, ne
advance:
    add x24, x24, #1
    cmp x24, x26
    b.ls publisher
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
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

receiver:
    ldar x1, [x22]
    cmp x1, x24
    b.ne receiver
    mov x2, #2
    mov x4, #0
    cmp x25, #1
    b.eq return_dmb
    cmp x25, #4
    b.eq return_dsb
    swp x2, xzr, [x21]
    cmp x25, #2
    b.eq full_dmb
    cmp x25, #3
    b.eq load_dsb
    cmp x25, #5
    b.eq full_dsb
    b load_dmb
return_dmb:
    swp x2, x4, [x21]
load_dmb:
    dmb ishld
    b observe
return_dsb:
    swp x2, x4, [x21]
load_dsb:
    dsb ishld
    b observe
full_dmb:
    dmb ish
    b observe
full_dsb:
    dsb ish
observe:
    ldr x3, [x20]
    stp x3, x4, [x20, #24]
    stlr x24, [x23]
    add x24, x24, #1
    cmp x24, x26
    b.ls receiver
1:
    wfe
    b 1b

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
.balign 64
state: .zero 128
.balign 4096
translation_l1: .zero 4096
