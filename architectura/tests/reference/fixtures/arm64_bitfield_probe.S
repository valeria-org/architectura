// Execute every valid r/s immediate combination of the three base bitfield moves.
.arch armv8-a
.text
.global _start

_start:
    adr x21, encodings
    adr x22, encodings_end
    ldr x23, =0xfedcba9876543210
    ldr x24, =0x8123476589abcdef
1:
    mov x0, x23
    mov x1, x24
    blr x21
    mov x19, x0
    bl print_hex
    mvn x0, x23
    mvn x1, x24
    blr x21
    mov x19, x0
    bl print_hex
    add x21, x21, #8
    cmp x21, x22
    b.lo 1b
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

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

.macro bitfields opcode, width
    .set r, 0
    .rept \width
        .set s, 0
        .rept \width
            .inst \opcode | (r << 16) | (s << 10) | (1 << 5)
            ret
            .set s, s + 1
        .endr
        .set r, r + 1
    .endr
.endm

encodings:
    bitfields 0x53000000, 32         // UBFM
    bitfields 0x13000000, 32         // SBFM
    bitfields 0x33000000, 32         // BFM
    bitfields 0xd3400000, 64
    bitfields 0x93400000, 64
    bitfields 0xb3400000, 64
encodings_end:

.rodata
hex_digits: .ascii "0123456789abcdef"
.balign 8
exit_block: .quad 0x20026, 0
.data
hex_buffer: .asciz "0000000000000000\n"
