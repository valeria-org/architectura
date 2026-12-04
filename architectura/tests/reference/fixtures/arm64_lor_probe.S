// Read the available LORegion resources and exercise descriptor selection.
.arch armv8.4-a
.text
.global _start

.macro report reg
    mov x19, \reg
    bl print_hex
.endm

.macro read_reg reg
    mrs x19, \reg
    bl print_hex
.endm

_start:
    mrs x8, CurrentEL
    cmp x8, #12
    b.ne 1f
    mov x8, #0x501
    msr scr_el3, x8
1:
    mrs x8, ID_AA64MMFR1_EL1
    ubfx x8, x8, #16, #4
    report x8
    cbz x8, finish

    mrs x8, LORID_EL1
    report x8
    ubfx x20, x8, #16, #8
    read_reg LORC_EL1
    read_reg LORSA_EL1
    read_reg LOREA_EL1
    read_reg LORN_EL1

    mov x8, #1
    msr LORC_EL1, x8
    isb
    ldr x8, =0x0000300040010003
    msr LORSA_EL1, x8
    ldr x8, =0x000030004003ffff
    msr LOREA_EL1, x8
    mov x8, #3
    msr LORN_EL1, x8
    isb
    read_reg LORC_EL1
    read_reg LORSA_EL1
    read_reg LOREA_EL1
    read_reg LORN_EL1

    // Select the first out-of-range slot. Arm requires RAZ/WI for its data.
    lsl x8, x20, #2
    orr x8, x8, #1
    msr LORC_EL1, x8
    isb
    read_reg LORC_EL1
    read_reg LORSA_EL1
    read_reg LOREA_EL1
    read_reg LORN_EL1
.ifdef EL2_TRAPS
    mrs x8, CurrentEL
    cmp x8, #8
    b.ne finish
    adr x8, el2_vectors
    msr vbar_el2, x8
    mov x21, #1 << 31              // HCR_EL2.RW
    msr hcr_el2, x21
    adr x13, lor_read
    bl run_el1
    report x22
    orr x8, x21, #1 << 35          // HCR_EL2.TLOR
    msr hcr_el2, x8
    adr x13, lor_read
    bl run_el1
    report x22
    adr x13, lor_write
    bl run_el1
    report x22
    adr x13, lor_id
    bl run_el1
    report x22
.ifdef EL2_FINE_TRAPS
    msr hcr_el2, x21
    mrs x8, ID_AA64MMFR0_EL1
    ubfx x8, x8, #56, #4          // FGT
    report x8
    cbz x8, finish
    mov x8, #1 << 23
    msr S3_4_C1_C1_4, x8         // HFGRTR_EL2.LORSA_EL1
    mov x8, #1 << 19
    msr S3_4_C1_C1_5, x8         // HFGWTR_EL2.LORC_EL1
    adr x13, lor_read
    bl run_el1
    report x22
    adr x13, lor_write
    bl run_el1
    report x22
    adr x13, lor_number
    bl run_el1
    report x22
.endif
.endif
finish:
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

.ifdef EL2_TRAPS
run_el1:
    msr elr_el2, x13
    mov x0, #0x3c5
    msr spsr_el2, x0
    eret
lor_read:
    mrs x7, LORSA_EL1
    hvc #0
lor_write:
    msr LORC_EL1, xzr
    hvc #0
lor_id:
    mrs x10, LORID_EL1
    hvc #0
lor_number:
    mrs x7, LORN_EL1
    hvc #0

.balign 2048
el2_vectors:
.rept 16
    b el2_exception
    .balign 128
.endr
el2_exception:
    mrs x22, esr_el2
    lsr x0, x22, #26
    cmp x0, #0x16
    csel x22, xzr, x22, eq
    mov x0, #0x3c9
    msr spsr_el2, x0
    msr elr_el2, x30
    eret
.endif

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
