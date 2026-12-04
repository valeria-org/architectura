// AdvSIMD structure checks under controlled EL3 FP, SME and alignment controls.
.arch armv9-a+sme
.text
.global _start

.macro report reg
    mov x19, \reg
    bl print_hex
.endm

_start:
    adr x0, vectors
    msr vbar_el3, x0
    mov x20, sp
    mrs x21, sctlr_el3
    bic x21, x21, #2              // Data alignment check off.
    bic x21, x21, #8              // SA off.
    adr x0, _start
    lsr x1, x0, #30
    lsl x0, x1, #30
    mov x3, #0x701                // Identity-mapped Normal memory, AF=1.
    orr x0, x0, x3
    adr x2, table
    str x0, [x2, x1, lsl #3]
    msr ttbr0_el3, x2
    mov x0, #0xff
    msr mair_el3, x0
    ldr x0, =0x80813520
    msr tcr_el3, x0
    dsb sy
    orr x21, x21, #1
    msr sctlr_el3, x21
    isb
    mov x28, #0
    mrs x0, id_aa64pfr1_el1
    ubfx x0, x0, #24, #4          // SME
    cbz x0, 1f
    mov x28, #0x1000              // CPTR_EL3.ESM
    msr cptr_el3, x28
    isb
    mrs x0, id_aa64smfr0_el1
    lsr x0, x0, #63              // FA64
1:
    mov x29, x0
    adr x26, cases
    adr x27, cases_end

next_case:
    mov x23, #0
next_flags:
    tbz x23, #3, 1f
    cbz x28, advance_flags
1:
    tbz x23, #4, 2f
    cbz x29, advance_flags
2:
    msr cptr_el3, x28
    isb
    cbz x28, non_streaming
    ubfx x0, x23, #4, #1
    lsl x0, x0, #31
    msr smcr_el3, x0
    isb
    tbz x23, #3, non_streaming
    smstart sm
non_streaming:
    ubfx x0, x23, #1, #1
    orr x0, x21, x0, lsl #3
    msr sctlr_el3, x0
    ubfx x0, x23, #0, #1
    orr x0, x28, x0, lsl #10
    msr cptr_el3, x0
    isb

    adr x22, data
    ubfx x0, x23, #2, #1
    add x22, x22, x0
    mov x2, x22
    mov sp, x22
    mov x24, #0
    blr x26

    ldr w25, [x26]
    ubfx x0, x25, #5, #5
    cmp x0, #31
    mov x0, sp
    csel x0, x0, x2, eq
    sub x22, x0, x22
    mov sp, x20
    msr cptr_el3, x28
    isb
    tbz x23, #3, 3f
    smstop sm
3:
    report x25
    report x23
    report x24
    report x22
advance_flags:
    add x23, x23, #1
    cmp x23, #32
    b.ne next_flags
    add x26, x26, #8
    cmp x26, x27
    b.ne next_case
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

cases:
    ld2 {v0.8b, v1.8b}, [sp], #16
    ret
    ld2 {v0.8b, v1.8b}, [x2], #16
    ret
    st3 {v0.8h, v1.8h, v2.8h}, [sp], #48
    ret
    ld3r {v0.8b, v1.8b, v2.8b}, [sp], #3
    ret
    ld4 {v0.d, v1.d, v2.d, v3.d}[1], [sp], #32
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
data: .zero 64
.balign 4096
table: .zero 4096
