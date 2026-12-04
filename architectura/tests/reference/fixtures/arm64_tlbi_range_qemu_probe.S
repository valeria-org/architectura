// QEMU virt stage-1 level-hint and range probe with 4 KiB mappings.
.arch armv8.4-a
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

.macro observe page, value, trap
    mov x20, xzr
    ldr \value, [x21, #(\page * 4096)]
    mov \trap, x20
.endm

_start:
    adr x8, vectors
    msr vbar_el1, x8
    adr x8, l1
    adr x9, code_l2
    orr x9, x9, #3
    str x9, [x8, #8]
    adr x9, probe_l2
    orr x9, x9, #3
    str x9, [x8, #24]

    adr x9, code_l2
    adr x10, code_l3
    orr x11, x10, #3
    str x11, [x9, #8]
    ldr x11, =0x40200703
    mov x12, #512
1:
    str x11, [x10], #8
    add x11, x11, #4096
    subs x12, x12, #1
    b.ne 1b

    adr x9, probe_l2
    adr x22, probe_l3
    orr x10, x22, #3
    str x10, [x9]
    mov x10, #0x40400000
    mov x11, #0x34
    str x11, [x10]
    mov x11, #0x56
    str x11, [x10, #4096]
    mov x11, #0x67
    str x11, [x10, #8192]
    mov x11, #0x78
    str x11, [x10, #12288]
    ldr x11, =0x40400703
    mov x12, #4
    mov x13, x22
1:
    str x11, [x13], #8
    add x11, x11, #4096
    subs x12, x12, #1
    b.ne 1b

    msr ttbr0_el1, x8
    mov x9, #0xff
    msr mair_el1, x9
    ldr x9, =0x803520                  // 32-bit VA, 4 KiB, TTBR1 disabled
    msr tcr_el1, x9
    dsb sy
    isb
    mrs x9, sctlr_el1
    orr x9, x9, #1
    msr sctlr_el1, x9
    isb

    // Populate the TCG TLB before the explicit flush so it grows past
    // the small-cache fallback that flushes all entries for an 8 KiB range.
    mov x9, #0x40200000
    mov x10, #512
1:
    ldr x11, [x9]
    add x9, x9, #4096
    subs x10, x10, #1
    b.ne 1b
    tlbi vmalle1is
    dsb ish
    isb

    mov x21, #0xc0000000
    mrs x0, id_aa64mmfr2_el1
    ubfx x0, x0, #48, #4              // FEAT_TTL
    report "ttl.feature", x0
    mov x12, #0
    bl check_ttl
    report "ttl.none", x20
    mov x12, #7                       // 4 KiB, level 3
    bl check_ttl
    report "ttl.level3", x20
    mov x12, #6                       // 4 KiB, level 2
    bl check_ttl
    report "ttl.level2", x20
    mov x12, #8                       // Reserved 16 KiB, level 0
    bl check_ttl
    report "ttl.reserved", x20
    ldr x9, =0x40400703
    str x9, [x22]
    dsb ishst
    tlbi vmalle1is
    dsb ish
    isb

    ldr x9, [x21]
    ldr x9, [x21, #4096]
    ldr x9, [x21, #8192]
    ldr x9, [x21, #12288]
    stp xzr, xzr, [x22]
    stp xzr, xzr, [x22, #16]
    dsb ishst
    ldr x12, =0x00004000000c0001      // 4 KiB, SCALE=0, NUM=0, VA=0xc0001000
    mov x20, xzr
    .inst 0xd508822c                  // TLBI RVAE1IS, X12
    mov x23, x20
    dsb ish
    isb
    observe 0, x9, x24
    observe 1, x10, x25
    observe 2, x11, x26
    observe 3, x12, x27
    report "range.trap", x23
    report "range.page0.trap", x24
    report "range.page1.trap", x25
    report "range.page2.trap", x26
    report "range.page3.trap", x27
    report "range.page0.value", x9
    report "range.page3.value", x12
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

check_ttl:
    ldr x9, =0x40400703
    str x9, [x22]
    dsb ishst
    tlbi vmalle1is
    dsb ish
    isb
    ldr x9, [x21]
    str xzr, [x22]
    dsb ishst
    lsr x9, x21, #12
    orr x12, x9, x12, lsl #44
    tlbi vae1is, x12
    dsb ish
    isb
    mov x20, xzr
    ldr x9, [x21]
    ret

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

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    mrs x18, elr_el1
    mrs x20, esr_el1
    lsr x20, x20, #26
    add x20, x20, #1
    add x18, x18, #4
    msr elr_el1, x18
    eret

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
.balign 4096
l1:
    .skip 4096
code_l2:
    .skip 4096
code_l3:
    .skip 4096
probe_l2:
    .skip 4096
probe_l3:
    .skip 4096
