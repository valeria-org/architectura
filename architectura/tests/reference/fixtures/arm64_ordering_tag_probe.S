// Observe tag checking on an atomic whose old value is discarded.
.arch armv8.5-a+lse+memtag
.text
.global _start

_start:
    adr x0, vectors
    msr vbar_el3, x0
    adr x0, _start
    lsr x1, x0, #30
    lsl x0, x1, #30
    mov x3, #0x705                 // Normal Tagged, AF=1, AttrIndx=1.
    orr x0, x0, x3
    adr x2, table
    str x0, [x2, x1, lsl #3]
    msr ttbr0_el3, x2
    mov x0, #0xf0ff
    msr mair_el3, x0
    ldr x0, =0x80913520            // TBI enabled.
    msr tcr_el3, x0
    dsb sy
    mrs x0, scr_el3
    orr x0, x0, #(1 << 26)         // SCR_EL3.ATA.
    msr scr_el3, x0
    mrs x0, sctlr_el3
    orr x0, x0, #(1 << 43)         // SCTLR_EL3.ATA.
    orr x0, x0, #(1 << 40)         // SCTLR_EL3.TCF: synchronous.
    orr x0, x0, #1
    msr sctlr_el3, x0
    isb

    adr x22, data
    orr x21, x22, #(2 << 56)
    stg x21, [x21]
    mov x1, #0x33
    str x1, [x21]
    dsb sy
    msr tco, #0
    orr x22, x22, #(1 << 56)
    mov x24, #0
    mov x1, #0x55
    swp x1, xzr, [x22]             // Mismatching tag with no returned old value.
    dmb ld
    ldr x25, [x21]
    mov x19, x24
    bl print_hex
    mov x19, x25
    bl print_hex

    mov x24, #0
    mov x1, #0x77
    swp x1, xzr, [x21]             // Matching tag, same zero-destination form.
    dsb ld
    ldr x25, [x21]
    mov x19, x24
    bl print_hex
    mov x19, x25
    bl print_hex
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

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
.balign 16
data: .zero 16
.bss
.balign 4096
table: .zero 4096
