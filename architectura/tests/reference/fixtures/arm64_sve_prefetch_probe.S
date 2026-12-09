// Observe retirement of the SVE prefetch forms with active and inactive
// predicate lanes and no data mapping for the operand addresses.
.arch armv8.2-a+sve
.text
.global _start

.macro sve_prefetch_forms
    // Rn=SP for the contiguous hints and X0 for gather. Offset vector Z0,
    // predicate P0, and PSTL2STRM are shared by all forms.
    .irp word, 0x8400c3e0,0x84600000,0x84200000,0xc4608000,0xc4600000,0xc4200000,0x8400e000,0xc400e000,0x85ff03e0
        .inst \word | 11
    .endr
    .irp word, 0x8480c3e0,0x84602000,0x84202000,0xc460a000,0xc4602000,0xc4202000,0x8480e000,0xc480e000,0x85ff23e0
        .inst \word | 11
    .endr
    .irp word, 0x8500c3e0,0x84604000,0x84204000,0xc460c000,0xc4604000,0xc4204000,0x8500e000,0xc500e000,0x85ff43e0
        .inst \word | 11
    .endr
    .irp word, 0x8580c3e0,0x84606000,0x84206000,0xc460e000,0xc4606000,0xc4206000,0x8580e000,0xc580e000,0x85ff63e0
        .inst \word | 11
    .endr
.endm

_start:
    mov x0, #0x100
    msr cptr_el3, x0
    isb
    mov x0, #-3
    mov sp, x0
    dup z0.d, x0
    ptrue p0.b
    sve_prefetch_forms
    pfalse p0.b
    sve_prefetch_forms
    mov w0, #4
    adr x1, success
    hlt #0xf000
    mov w0, #0x20
    adr x1, exit_block
    hlt #0xf000
1:  b 1b

success:
    .asciz "72 SVE prefetch forms retired\n"
.balign 8
exit_block:
    .quad 0x20026, 0
