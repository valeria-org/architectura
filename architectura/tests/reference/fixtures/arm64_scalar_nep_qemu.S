// QEMU virt starts at EL1. Link at 0x40200000.
// arm64_scalar_nep.py emits the include of verified instruction words.
.arch armv8-a
.text
.global _start

.macro seed
    ldp q0, q1, [x19]
    ldp q2, q3, [x19, #32]
.endm

.macro probe word, width, parent
    .if \width == 64
        adr x19, seed_d
    .elseif \width == 32
        adr x19, seed_s
    .else
        adr x19, seed_h
    .endif

    msr fpcr, xzr
    isb
    seed
    .inst \word
    umov x4, v0.d[0]
    umov x5, v0.d[1]
    cbnz x5, fail
    .if \width != 64
        lsr x5, x4, #\width
        cbnz x5, fail
    .endif

    mov x0, #4
    msr fpcr, x0
    isb
    seed
    .inst \word
    umov x5, v0.d[1]
    ldr x6, [x19, #(16 * \parent + 8)]
    cmp x5, x6
    b.ne fail
    umov x5, v0.d[0]
    .if \width != 64
        lsr x7, x5, #\width
        lsr x6, x6, #\width
        cmp x7, x6
        b.ne fail
        ubfx x5, x5, #0, #\width
    .endif
    cmp x4, x5
    b.ne fail
.endm

_start:
    mov x0, #(3 << 20)
    msr cpacr_el1, x0
    isb
    mov x0, #4
    msr fpcr, x0
    isb
    mrs x1, fpcr
    tbz x1, #2, fail

    .include "arm64_scalar_nep_cases.inc"
    adr x1, pass_message
    mov x0, #4
    hlt #0xf000
    adr x1, pass_status
    b exit
fail:
    adr x1, fail_message
    mov x0, #4
    hlt #0xf000
    adr x1, fail_status
exit:
    mov x0, #0x20
    hlt #0xf000
    b .

.balign 16
seed_h:
    .quad 0x1111111111113c00, 0x1111111111111111
    .quad 0x2222222222224000, 0x2222222222222222
    .quad 0x3333333333334200, 0x3333333333333333
    .quad 0x4444444444444400, 0x4444444444444444
seed_s:
    .quad 0x111111113f800000, 0x1111111111111111
    .quad 0x2222222240000000, 0x2222222222222222
    .quad 0x3333333340400000, 0x3333333333333333
    .quad 0x4444444440800000, 0x4444444444444444
seed_d:
    .quad 0x3ff0000000000000, 0x1111111111111111
    .quad 0x4000000000000000, 0x2222222222222222
    .quad 0x4008000000000000, 0x3333333333333333
    .quad 0x4010000000000000, 0x4444444444444444
pass_status: .quad 0x20026, 0
fail_status: .quad 0x20026, 1
pass_message: .asciz "QEMU verified standard scalar NEP for all 39 words\n"
fail_message: .asciz "QEMU standard scalar NEP mismatch\n"
