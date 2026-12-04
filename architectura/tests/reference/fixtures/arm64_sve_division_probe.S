// Compare all lanes of the four SVE divide forms with scalar AArch64 at EL3.
.arch armv8.2-a+sve
.text
.global _start

.macro verify opcode, scalar, lane_bits, reverse
    adr x1, lhs\lane_bits
    adr x2, rhs\lane_bits
    adr x3, pred\lane_bits
    adr x4, result
    .if \lane_bits == 32
        ptrue p7.s
        ld1w {z0.s}, p7/z, [x1]
        ld1w {z1.s}, p7/z, [x2]
        ld1w {z2.s}, p7/z, [x3]
        cmpne p0.s, p7/z, z2.s, #0
        \opcode z0.s, p0/m, z0.s, z1.s
        st1w {z0.s}, p7, [x4]
        mov x5, #64
    .else
        ptrue p7.d
        ld1d {z0.d}, p7/z, [x1]
        ld1d {z1.d}, p7/z, [x2]
        ld1d {z2.d}, p7/z, [x3]
        cmpne p0.d, p7/z, z2.d, #0
        \opcode z0.d, p0/m, z0.d, z1.d
        st1d {z0.d}, p7, [x4]
        mov x5, #32
    .endif
    .Llane\@:
    .if \lane_bits == 32
        ldr w6, [x1], #4
        ldr w7, [x2], #4
        ldr w8, [x3], #4
        ldr w9, [x4], #4
        cbz w8, .Lcompare\@
        .if \reverse
            \scalar w6, w7, w6
        .else
            \scalar w6, w6, w7
        .endif
        .Lcompare\@:
        cmp w9, w6
    .else
        ldr x6, [x1], #8
        ldr x7, [x2], #8
        ldr x8, [x3], #8
        ldr x9, [x4], #8
        cbz x8, .Lcompare\@
        .if \reverse
            \scalar x6, x7, x6
        .else
            \scalar x6, x6, x7
        .endif
        .Lcompare\@:
        cmp x9, x6
    .endif
    b.ne fail_result
    subs x5, x5, #1
    b.ne .Llane\@
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne fail_configuration
    mov x0, #(1 << 8)
    msr cptr_el3, x0
    mov x0, #15
    msr zcr_el3, x0
    isb
    rdvl x0, #1
    cmp x0, #256
    b.ne fail_configuration

    verify sdiv, sdiv, 32, 0
    verify sdivr, sdiv, 32, 1
    verify udiv, udiv, 32, 0
    verify udivr, udiv, 32, 1
    verify sdiv, sdiv, 64, 0
    verify sdivr, sdiv, 64, 1
    verify udiv, udiv, 64, 0
    verify udivr, udiv, 64, 1

    adr x1, success
    adr x5, exit_success
    b finish
fail_configuration:
    adr x1, configuration
    b failed
fail_result:
    adr x1, mismatch
failed:
    adr x5, exit_failure
finish:
    mov x0, #4
    hlt #0xf000
    mov x1, x5
    mov x0, #0x20
    hlt #0xf000

.rodata
success: .asciz "SVE predicated division verified 384 lanes at VL=2048\n"
configuration: .asciz "Expected EL3 with a 2048-bit SVE vector length\n"
mismatch: .asciz "SVE lane result differed from scalar division or predicate merge\n"
.balign 8
exit_success: .quad 0x20026, 0
exit_failure: .quad 0x20026, 1

.balign 32
lhs32:
    .rept 8
        .word 0x80000000, -7, 9, 42, 0, -1, 2, 17
    .endr
rhs32:
    .rept 8
        .word -1, 3, 0, 2, 9, 0x80000000, -3, 0
    .endr
pred32:
    .rept 8
        .word 1, 1, 1, 0, 1, 1, 1, 0
    .endr
lhs64:
    .rept 4
        .quad 0x8000000000000000, -7, 9, 42, 0, -1, 2, 17
    .endr
rhs64:
    .rept 4
        .quad -1, 3, 0, 2, 9, 0x8000000000000000, -3, 0
    .endr
pred64:
    .rept 4
        .quad 1, 1, 1, 0, 1, 1, 1, 0
    .endr

.bss
.balign 256
result: .space 256
