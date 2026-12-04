// Two-PE A64 communication observations on Normal, inner-shareable memory.
// Set the mode at 0x40100000. Mode 7 is release/acquire message passing,
// mode 8 is read coherence, and mode 9 is two atomic byte exchanges.
.arch armv8.1-a+lse
.text
.global _start

_start:
    mrs x0, mpidr_el1
    and x27, x0, #0xff
    mov x0, #0x40100000
    ldr x25, [x0]
    cmp x25, #7
    b.lo invalid_mode
    cmp x25, #9
    b.hi invalid_mode
    adr x21, payload
    adr x22, epoch
    adr x23, ready
    adr x24, done
    adr x1, tables_ready
    cbnz x27, wait_tables
    adr x0, translation_l1
    ldr x2, =0x40000f01               // WB, inner-shareable 1 GiB identity block.
    str x2, [x0, #8]
    mov x2, #1
    stlr x2, [x1]

wait_tables:
    ldar x0, [x1]
    cbz x0, wait_tables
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

    adr x20, signal
    mov x26, #16384                   // Number of rounds.
    mov x28, #1                       // Current round.
    mov w17, #2
    mov w18, #1
    cbnz x27, secondary

    adr x15, histogram
    mov x16, #0                       // Invalid values or exchange final states.
primary:
    strb wzr, [x20]
    strb wzr, [x21]
    stlr x28, [x22]
1:
    ldar x1, [x23]
    cmp x1, x28
    b.ne 1b
    cmp x25, #8
    b.eq coherence_writer
    b.hi exchange_primary
    strb w18, [x21]
    stlrb w18, [x20]
    b collect

coherence_writer:
    strb w18, [x20]
    strb w17, [x20]
    b collect

exchange_primary:
    swpb w18, w2, [x20]

collect:
    ldar x1, [x24]
    cmp x1, x28
    b.ne collect
    adr x0, secondary_values
    cmp x25, #9
    b.eq collect_exchange
    ldp x2, x3, [x0]
    cmp x25, #7
    csel x5, x18, x17, eq
    b record_pair

collect_exchange:
    ldr x3, [x0]
    ldrb w4, [x20]
    cmp x2, #0
    csel x5, x17, x18, eq             // A zero return identifies the first exchange.
    cmp x4, x5
    cinc x16, x16, ne
    mov x5, x17

record_pair:
    cmp x2, x5
    b.hi invalid_value
    cmp x3, x5
    b.hi invalid_value
    add x4, x2, x2, lsl #1
    add x4, x4, x3                   // Histogram index is first * 3 + second.
    ldr x5, [x15, x4, lsl #3]
    add x5, x5, #1
    str x5, [x15, x4, lsl #3]
    b advance

invalid_value:
    add x16, x16, #1

advance:
    add x28, x28, #1
    cmp x28, x26
    b.ls primary

    mov x19, x25
    bl print_hex
    mov x19, x26
    bl print_hex
    mov x19, x16
    bl print_hex
    mov x14, #9
1:
    ldr x19, [x15], #8
    bl print_hex
    subs x14, x14, #1
    b.ne 1b
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

secondary:
    ldar x1, [x22]
    cmp x1, x28
    b.ne secondary
    stlr x28, [x23]
    cmp x25, #8
    b.eq coherence_reader
    b.hi exchange_secondary
    ldarb w2, [x20]
    ldrb w3, [x21]
    b publish

coherence_reader:
    ldrb w2, [x20]
    ldrb w3, [x20]
    b publish

exchange_secondary:
    swpb w17, w2, [x20]
    mov x3, #0

publish:
    adr x0, secondary_values
    stp x2, x3, [x0]
    stlr x28, [x24]
    add x28, x28, #1
    cmp x28, x26
    b.ls secondary
1:
    wfe
    b 1b

invalid_mode:
    adr x1, invalid_mode_exit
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
exit_block: .quad 0x20026, 0
invalid_mode_exit: .quad 0x20026, 1
.data
hex_buffer: .asciz "0000000000000000\n\0"
.bss
.balign 64
signal: .zero 64
payload: .zero 64
epoch: .zero 64
ready: .zero 64
done: .zero 64
secondary_values: .zero 64
tables_ready: .zero 64
histogram: .zero 72
.balign 4096
translation_l1: .zero 4096
