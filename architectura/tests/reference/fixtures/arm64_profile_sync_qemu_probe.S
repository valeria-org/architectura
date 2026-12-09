// Check the Arm feature-absent PSB and TSB behavior at AArch64 EL1.
// QEMU TCG v11.1.0 routes both opcodes through its general HINT/NOP decoder.
.arch armv8-a
.text
.global _start

.equ psb_word, 0xd503223f
.equ tsb_word, 0xd503225f

_start:
    mrs x0, CurrentEL
    cmp x0, #4
    b.ne unexpected
    adr x0, vectors
    msr vbar_el1, x0
    isb

    mrs x0, id_aa64dfr0_el1
    ubfx x1, x0, #32, #4    // PMSVer, FEAT_SPE.
    cbnz x1, unexpected
    ubfx x1, x0, #40, #4    // TraceFilt, FEAT_TRF.
    cbnz x1, unexpected
    mov x20, #0x5a5
    cmp x20, x20
    .inst psb_word
    b.ne unexpected
    .inst tsb_word
    b.ne unexpected
    cmp x20, #0x5a5
    b.ne unexpected

    adr x1, success_message
    mov x0, #4
    hlt #0xf000
    adr x1, success_exit
    b exit

.balign 2048
vectors:
.rept 16
    b unexpected
    .balign 128
.endr

unexpected:
    adr x1, failure_message
    mov x0, #4
    hlt #0xf000
    adr x1, failure_exit
exit:
    mov x0, #0x20
    hlt #0xf000
    b .

.balign 8
success_exit: .quad 0x20026, 0
failure_exit: .quad 0x20026, 1
success_message: .asciz "profile sync: feature-absent PSB and TSB retired\n"
failure_message: .asciz "profile sync: unexpected feature state, result or exception\n"
