// Structured ASIMD accesses to Allocation Tagged memory at EL3.
// Flags select Streaming SVE mode (bit 0) and a matching logical tag (bit 2).
// ASIMD_ASYNC_TAG_PROBE selects TCF with flags[4:3] + 1 and reports TF0 and data.
.arch armv9-a+sme+memtag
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
    mov x3, #0x705                // Normal Tagged, AF=1, AttrIndx=1.
    orr x0, x0, x3
    adr x2, table
    str x0, [x2, x1, lsl #3]
    msr ttbr0_el3, x2
    mov x0, #0xf0ff
    msr mair_el3, x0
    ldr x0, =0x80913520           // TBI enabled.
    msr tcr_el3, x0
    dsb sy
    mrs x0, scr_el3
    orr x0, x0, #(1 << 26)        // SCR_EL3.ATA
    msr scr_el3, x0
    orr x21, x21, #(1 << 43)      // SCTLR_EL3.ATA
    orr x21, x21, #(1 << 40)      // SCTLR_EL3.TCF=0b01, synchronous.
    orr x21, x21, #1
    msr sctlr_el3, x21
    isb
    adr x0, data
    orr x0, x0, #(2 << 56)
    st2g x0, [x0]
    st2g x0, [x0, #32]
    dsb sy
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
#ifdef ASIMD_ASYNC_TAG_PROBE
    mov x23, #8
#else
    mov x23, #0
#endif
next_flags:
    tbnz x23, #1, advance_flags
#ifdef ASIMD_ASYNC_TAG_PROBE
    // Both TCF=0b10 and TCF=0b11 require the corresponding feature in PFR1.
    mrs x0, id_aa64pfr1_el1
    ubfx x1, x0, #8, #4           // MTE
    cmp x1, #2
    b.lo advance_flags
    ubfx x0, x0, #40, #4          // MTE_frac
    cbnz x0, advance_flags
    tbz x23, #4, 4f
    cmp x1, #3
    b.lo advance_flags
4:
    lsr x0, x23, #3
    add x0, x0, #1
    bic x1, x21, #(3 << 40)
    orr x1, x1, x0, lsl #40
    msr sctlr_el3, x1
    isb
    msr tfsr_el3, xzr
#endif
    msr cptr_el3, x28
    isb
    tbz x23, #0, non_streaming
    cbz x29, advance_flags
    mov x0, #1
    lsl x0, x0, #31
    msr smcr_el3, x0
    isb
    smstart sm
non_streaming:
#ifdef ASIMD_ASYNC_TAG_PROBE
    msr tco, #1
    adr x0, data
    mov w1, #0x7f
    strb w1, [x0]
    movi v0.16b, #0xa5
#endif
    msr tco, #0                   // Enable tag checks in PSTATE.
    adr x22, data
    mov x0, #1
    tbz x23, #2, 2f
    mov x0, #2
2:
    orr x22, x22, x0, lsl #56
    mov x2, x22
    mov sp, x22
    mov x24, #0
    blr x26
#ifdef ASIMD_ASYNC_TAG_PROBE
    dsb ld
    mrs x18, tfsr_el3
#endif

    ldr w25, [x26]
#ifdef ASIMD_ASYNC_TAG_PROBE
    tbz w25, #22, 4f
    umov w17, v0.b[0]
4:
#endif
    ubfx x0, x25, #5, #5
    cmp x0, #31
    mov x0, sp
    csel x0, x0, x2, eq
    sub x22, x0, x22
    mov sp, x20
    msr cptr_el3, x28
    isb
    tbz x23, #0, 3f
    smstop sm
3:
#ifdef ASIMD_ASYNC_TAG_PROBE
    tbnz w25, #22, 4f
    msr tco, #1
    adr x8, data
    ldrb w17, [x8]
4:
#endif
    report x25
    report x23
    report x24
    report x22
#ifdef ASIMD_ASYNC_TAG_PROBE
    report x18
    report x17
#endif
advance_flags:
    add x23, x23, #1
#ifdef ASIMD_ASYNC_TAG_PROBE
    cmp x23, #24
#else
    cmp x23, #6
#endif
    b.ne next_flags
    add x26, x26, #8
    cmp x26, x27
    b.ne next_case
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

cases:
    ld1 {v0.16b}, [x2]
    ret
    ld1 {v0.16b}, [sp]
    ret
    ld1 {v0.16b}, [sp], #16
    ret
    st1 {v0.16b}, [x2]
    ret
    st1 {v0.16b}, [sp]
    ret
    st1 {v0.16b}, [sp], #16
    ret
    ld1r {v0.16b}, [x2]
    ret
    ld1 {v0.b}[0], [x2]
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
