// Observe EL1 context boundaries and the architectural code-publish sequence.
.text
.global _start

_start:
    mrs x0, scr_el3
    orr x0, x0, #(1 << 10)        // Enter AArch64 EL1h.
    msr scr_el3, x0
    mov x0, #0x3c5
    msr spsr_el3, x0
    adr x0, el1_main
    msr elr_el3, x0
    eret

el1_main:
    adr x0, vectors
    msr vbar_el1, x0
    isb
    mrs x24, id_aa64mmfr0_el1
    mov x19, x24
    bl print_hex
    mrs x19, ctr_el0
    bl print_hex
    mrs x19, clidr_el1
    bl print_hex

    mov x25, #0
    mov x26, #0
context_case:
    ubfx x0, x24, #44, #4
    cbz x0, no_context_controls
    mrs x0, sctlr_el1
    bfi x0, x25, #11, #1          // SCTLR_EL1.EOS
    lsr x1, x25, #1
    bfi x0, x1, #22, #1           // SCTLR_EL1.EIS
    msr sctlr_el1, x0
    isb
no_context_controls:
    svc #0x1234
    add x25, x25, #1
    cmp x25, #4
    b.lo context_case
    mov x19, x26
    bl print_hex

    adr x20, mutable_function
    blr x20
    mov x19, x0
    bl print_hex
    mov w0, #0x0040
    movk w0, #0xd280, lsl #16     // MOVZ X0, #2
    str w0, [x20]
    dc cvau, x20
    dsb sy
    ic ivau, x20
    dsb sy
    isb
    blr x20
    mov x19, x0
    bl print_hex
    adr x1, exit_success
    b exit

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    mrs x0, esr_el1
    lsr x1, x0, #26
    cmp x1, #0x15
    b.ne fail
    mov x1, #0x1234
    uxth w0, w0
    cmp w0, w1
    b.ne fail
    add x26, x26, #1
    eret

fail:
    adr x1, exit_fail
exit:
    mov x0, #0x20
    hlt #0xf000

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
exit_success: .quad 0x20026, 0
exit_fail: .quad 0x20026, 1

.data
hex_buffer: .ascii "0000000000000000\n\0"
.balign 16
mutable_function:
    mov x0, #1
    ret
