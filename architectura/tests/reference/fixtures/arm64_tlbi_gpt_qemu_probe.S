// QEMU RME probe for cached granule protection and PA maintenance.
.arch armv9-a+rme
.text
.global _start

.macro report name, value
    mov x19, \value
    .pushsection .rodata
.Lname\@:
    .asciz "\name="
    .popsection
    adr x1, .Lname\@
    mov x0, #4
    hlt #0xf000
    bl print_hex
.endm

_start:
    mrs x0, mpidr_el1
    and x27, x0, #0xff
    adr x26, sync
    adr x0, vectors
    msr vbar_el3, x0
    mov x0, #0x40100000
    ldr x25, [x0]                    // Maintenance variant supplied by the loader
    mov x21, #0x40400000
    cbnz x27, wait_tables

    adr x8, gpt_l0
    mov x9, #0xf1                    // Level-0 block, all PASes
    stp x9, x9, [x8]
    stp x9, x9, [x8, #16]
    adr x10, gpt_l1
    orr x9, x10, #3
    str x9, [x8, #8]
    mov x11, #0x4000                 // 128 KiB level-1 table
    mov x12, #-1                     // 16 accessible 4 KiB granules per word
1:
    str x12, [x10], #8
    subs x11, x11, #1
    b.ne 1b

    adr x8, translation_l1
    ldr x9, =0x40000f01              // 1 GiB normal identity block in Root PAS
    str x9, [x8, #8]
    mov x9, #0x55
    str x9, [x21]
    mov x9, #0x77
    str x9, [x21, #4096]
    dsb sy
    mov w9, #1
    stlr w9, [x26]

wait_tables:
    ldar w9, [x26]
    cbz w9, wait_tables
    adr x8, gpt_l0
    lsr x8, x8, #12
    msr gptbr_el3, x8
    ldr x8, =0x12500                 // GPC, 4 KiB PGS, 32-bit PPS, WB, outer shareable
    msr gpccr_el3, x8
    adr x8, translation_l1
    msr ttbr0_el3, x8
    mov x8, #0xff
    msr mair_el3, x8
    ldr x8, =0x80803520              // 4 KiB translation, 32-bit VA
    msr tcr_el3, x8
    dsb sy
    isb
    mrs x8, sctlr_el3
    orr x8, x8, #1
    msr sctlr_el3, x8
    isb

    bl loads
    cbnz x27, receiver
    report "config", x25
    report "warm0", x9
    report "warm1", x10
    report "warm0.esr", x22
    report "warm1.esr", x23
1:
    ldar w8, [x26]
    cmp w8, #2
    b.ne 1b
    adr x8, gpt_l1
    mov x9, #-256                   // Deny the first two adjacent granules
    str x9, [x8, #512]              // PA 0x40400000, descriptor index 64
    dsb oshst
    lsr x12, x21, #12               // SIZE=0, address of the first granule
    cmp x25, #1
    b.eq local
    cmp x25, #2
    b.eq all_outer
    cmp x25, #3
    b.eq range_outer
    cmp x25, #4
    b.eq range_leaf
    cmp x25, #5
    b.ne after_tlbi
    orr x12, x12, #1 << 48          // Reserved SIZE in the current Arm register description
range_outer:
    tlbi rpaos, x12
    b after_tlbi
local:
    tlbi paall
    b after_tlbi
all_outer:
    tlbi paallos
    b after_tlbi
range_leaf:
    tlbi rpalos, x12
after_tlbi:
    dsb osh
    isb
    mov w8, #3
    stlr w8, [x26]
    bl loads
    report "issuer0", x9
    report "issuer1", x10
    report "issuer0.esr", x22
    report "issuer1.esr", x23
1:
    ldar w8, [x26]
    cmp w8, #4
    b.ne 1b
    ldp x9, x10, [x26, #8]
    ldp x22, x23, [x26, #24]
    ldp x24, x25, [x26, #40]
    report "peer0", x9
    report "peer1", x10
    report "peer0.esr", x22
    report "peer1.esr", x23
    report "peer.warm0", x24
    report "peer.warm1", x25
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

receiver:
    stp x9, x10, [x26, #40]
    mov w8, #2
    stlr w8, [x26]
1:
    ldar w8, [x26]
    cmp w8, #3
    b.ne 1b
    isb
    bl loads
    stp x9, x10, [x26, #8]
    stp x22, x23, [x26, #24]
    mov w8, #4
    stlr w8, [x26]
1:
    wfe
    b 1b

loads:
    mov x9, xzr
    mov x10, xzr
    mov x20, xzr
    ldr x9, [x21]
    mov x22, x20
    mov x20, xzr
    ldr x10, [x21, #4096]
    mov x23, x20
    ret

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    mrs x18, elr_el3
    mrs x20, esr_el3
    add x18, x18, #4
    msr elr_el3, x18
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
sync:
    .skip 64
.balign 4096
translation_l1:
    .skip 4096
gpt_l0:
    .skip 4096
.balign 131072
gpt_l1:
    .skip 131072
