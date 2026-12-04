// Eight-byte AdvSIMD lane accesses straddling a change of virtual-address tag.
.arch armv9.5-a
.text
.global _start

.macro report reg
    mov x10, \reg
    bl print_hex
.endm

.macro table_pointer parent, child, index
    adr x0, \child
    orr x0, x0, #3
    adr x1, \parent
    str x0, [x1, #(8 * \index)]
.endm

.macro map_page table, backing, index
    adr x0, \backing
    mov x1, #0x703               // Valid page, Normal memory, inner-shareable, AF.
    orr x0, x0, x1
    adr x1, \table
    str x0, [x1, #(8 * \index)]
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne 1f
    adr x0, vectors_el3
    msr vbar_el3, x0
    msr cptr_el3, xzr
    mov x0, #0x501               // SCR_EL3.NS, HCE, RW.
    orr x0, x0, #(1 << 44)       // SCR_EL3.SCTLR2En.
    orr x0, x0, #(1 << 38)       // SCR_EL3.HXEn.
    msr scr_el3, x0
    mrs x0, id_aa64pfr0_el1
    ubfx x0, x0, #8, #4          // EL2.
    cbz x0, 0f
    adr x0, start_el2
    msr elr_el3, x0
    mov x0, #0x3c9               // EL2h with interrupts masked.
    msr spsr_el3, x0
    eret
0:
    adr x0, start_el1
    msr elr_el3, x0
    mov x0, #0x3c5               // EL1h with interrupts masked.
    msr spsr_el3, x0
    eret
1:
    cmp x0, #8
    b.ne start_el1

start_el2:
    adr x0, vectors_el2
    msr vbar_el2, x0
    mov x0, #(1 << 31)           // AArch64 EL1, no stage-2 translation.
    msr hcr_el2, x0
    msr cptr_el2, xzr
    mrs x0, id_aa64mmfr1_el1
    ubfx x0, x0, #40, #4         // HCX.
    cbz x0, 2f
    mov x0, #(1 << 15)           // HCRX_EL2.SCTLR2En.
    msr hcrx_el2, x0
2:
    isb
    adr x0, start_el1
    msr elr_el2, x0
    mov x0, #0x3c5
    msr spsr_el2, x0
    eret

start_el1:
    adr x0, vectors_el1
    msr vbar_el1, x0
    mov x17, #0                   // Enable recovery only around the two data instructions.
    mov x0, #0x300000            // CPACR_EL1.FPEN.
    msr cpacr_el1, x0
    table_pointer lower_l0, lower_l1, 0
    table_pointer lower_l1, lower_l2, 0
    table_pointer lower_l2, lower_l3, 0
    map_page lower_l3, lower_backing, 0
    table_pointer upper_l0, upper_l1, 511
    table_pointer upper_l1, upper_l2, 511
    table_pointer upper_l2, upper_l3, 511
    map_page upper_l3, upper_backing, 511

    // The executing image and both physical backing pages have identity aliases.
    adr x0, _start
    lsr x0, x0, #30
    lsl x1, x0, #30
    mov x2, #0x701               // Normal memory block.
    orr x1, x1, x2
    adr x2, lower_l1
    str x1, [x2, x0, lsl #3]

    adr x0, lower_l0
    msr ttbr0_el1, x0
    adr x0, upper_l0
    msr ttbr1_el1, x0
    mov x0, #0xff
    msr mair_el1, x0
    ldr x0, =0x60b5103510       // 48-bit lower/upper VA, 4 KiB, TBI in both ranges.
    msr tcr_el1, x0
    dsb sy
    isb
    tlbi vmalle1
    dsb sy
    isb
    mrs x0, sctlr_el1
    bic x0, x0, #2               // Permit unaligned Normal memory accesses.
    bic x0, x0, #(3 << 24)       // Little-endian access.
    bic x0, x0, #(1 << 19)       // Let the identity block execute.
    orr x0, x0, #1               // Enable the MMU.
    orr x0, x0, #4               // Enable the data cache.
    msr sctlr_el1, x0
    isb

    mrs x27, ID_AA64ISAR3_EL1
    and x27, x27, #15
    mov x26, #0                  // Requested CPTA.
    adr x24, upper_backing
    add x24, x24, #4088
    adr x25, lower_backing
controls:
    map_page lower_l3, lower_backing, 0
    bl invalidate_data_translations
    cmp x27, #2
    b.ne 3f
    lsl x0, x26, #9
    msr SCTLR2_EL1, x0
    isb
3:
    // 0/1 = crossing load/store, 2 = upper-page control, 3/4 = poison load/store,
    // 5/6 = crossing load/store with the lower page unmapped.
    mov x28, #0
next_case:
    ldr x9, =0x44332211a4a3a2a1
    str x9, [x24]
    ldr w9, =0x88776655
    str w9, [x25]
    dsb sy
    ldr x2, =0x21fffffffffffffc
    mov x3, #8
    cmp x28, #5
    b.lo 4f
    adr x0, lower_l3
    str xzr, [x0]
    bl invalidate_data_translations
    b choose_transfer
4:
    cmp x28, #2
    b.lo choose_transfer
    b.hi poison_control
    sub x2, x2, #4
    lsl x3, x3, #53              // The post-index sum crosses the tag boundary.
    b choose_transfer
poison_control:
    ldr x2, =0x2180000000000000  // CPA's possible result for the first trailing byte.
choose_transfer:
    movi v0.16b, #0x7d
    cmp x28, #1
    b.eq store_operand
    cmp x28, #4
    b.eq store_operand
    cmp x28, #6
    b.ne 5f
store_operand:
    ldr x9, =0xe8e7e6e5e4e3e2e1
    ins v0.d[1], x9
5:
    mov x15, #0                  // ESR_EL1.
    mov x16, #0                  // FAR_EL1.
    mov x17, #1
    b.eq 6f
    ld1 {v0.d}[1], [x2], x3
    b 7f
6:
    st1 {v0.d}[1], [x2], x3
7:
    mov x17, #0
    dsb sy
    umov x20, v0.d[0]
    umov x21, v0.d[1]
    ldr w22, [x24, #4]           // Upper page's last four bytes, through its identity alias.
    ldr w23, [x25]               // Lower page's first four bytes, through its distinct alias.
    report x27
    report x26
    report x28
    report x15
    report x16
    report x2
    report x20
    report x21
    report x22
    report x23
    add x28, x28, #1
    cmp x28, #7
    b.lo next_case
    add x26, x26, #1
    cmp x26, #2
    b.lo controls
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

invalidate_data_translations:
    dsb sy
    tlbi vmalle1
    dsb sy
    isb
    ret

.balign 2048
vectors_el1:
.rept 16
    b exception_el1
    .balign 128
.endr

.balign 2048
vectors_el2:
.rept 16
    b exception_el2
    .balign 128
.endr

.balign 2048
vectors_el3:
.rept 16
    b exception_el3
    .balign 128
.endr

exception_el1:
    mrs x15, esr_el1
    mrs x16, far_el1
    cbz x17, fatal
    mrs x0, elr_el1
    add x0, x0, #4
    msr elr_el1, x0
    eret
exception_el2:
    mrs x15, esr_el2
    mrs x16, far_el2
    b fatal
exception_el3:
    mrs x15, esr_el3
    mrs x16, far_el3
fatal:
    report x15
    report x16
    adr x1, error_block
    mov x0, #0x20
    hlt #0xf000

print_hex:
    adr x1, hex_buffer
    adr x8, hex_digits
    mov x9, #60
1:
    lsr x11, x10, x9
    and x11, x11, #0xf
    ldrb w11, [x8, x11]
    strb w11, [x1], #1
    subs x9, x9, #4
    b.pl 1b
    adr x1, hex_buffer
    mov x0, #4
    hlt #0xf000
    ret

.section .rodata
hex_digits: .ascii "0123456789abcdef"
.balign 8
exit_block: .quad 0x20026, 0
error_block: .quad 0x20026, 1
.data
hex_buffer: .asciz "0000000000000000\n"
.balign 4096
lower_l0: .zero 4096
lower_l1: .zero 4096
lower_l2: .zero 4096
lower_l3: .zero 4096
upper_l0: .zero 4096
upper_l1: .zero 4096
upper_l2: .zero 4096
upper_l3: .zero 4096
lower_backing: .zero 4096
upper_backing: .zero 4096
