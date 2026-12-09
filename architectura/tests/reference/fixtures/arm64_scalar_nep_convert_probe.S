// Replay standard scalar FPCR.NEP upper-register behavior at EL3 with FEAT_AFP.
.text
.global _start

.macro vector_case instruction, source, parent
    ldr q0, [x9]
    ldr q1, [x9, #16]
    ldr q2, [x9, #32]
    ldr x0, [x9, #\source]
    ins v1.d[0], x0
    .inst \instruction
    umov x0, v0.d[1]
    ldr x1, [x9, #\parent]
    cmp x19, #0
    csel x1, xzr, x1, eq
    cmp x0, x1
    b.ne mismatch
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne mismatch
    adr x0, vectors
    msr vbar_el3, x0
    msr cptr_el3, xzr
    isb
    mrs x0, ID_AA64MMFR1_EL1
    ubfx x0, x0, #44, #4
    cbz x0, unsupported
    mov x19, #0
    bl check
    mov x19, #4
    bl check
    adr x1, passed
    adr x5, exit_success
    b finish

check:
    msr fpcr, x19
    isb
    mrs x0, fpcr
    and x0, x0, #4
    cmp x0, x19
    b.ne mismatch
    adr x9, data
    mov w1, #2
    vector_case 0x1e624020, 48, 8  // FCVT S0, D1
    vector_case 0x1e23c020, 56, 8  // FCVT H0, S1
    vector_case 0x1e220020, 64, 8  // SCVTF S0, W1
    vector_case 0x1e03fc20, 64, 8  // UCVTF S0, W1, #1
    vector_case 0x5e21d820, 64, 8  // SCVTF S0, S1
    vector_case 0x7f3fe420, 64, 8  // UCVTF S0, S1, #1
    vector_case 0x5e21c820, 72, 8  // FCVTAS S0, S1
    vector_case 0x5ea1b820, 72, 8  // FCVTZS S0, S1
    vector_case 0x7f3ffc20, 72, 8  // FCVTZU S0, S1, #1
    vector_case 0x7e616820, 48, 8  // FCVTXN S0, D1
    vector_case 0x1e228820, 56, 24 // FNMUL S0, S1, S2
    vector_case 0x5ea1f820, 56, 8  // FRECPX S0, S1
    vector_case 0x5ea1d820, 56, 8  // FRECPE S0, S1
    vector_case 0x7ea1d820, 56, 8  // FRSQRTE S0, S1
    vector_case 0x5e22fc20, 56, 24 // FRECPS S0, S1, S2
    vector_case 0x5ea2fc20, 56, 24 // FRSQRTS S0, S1, S2
    vector_case 0x1e634020, 56, 8  // BFCVT H0, S1
    vector_case 0x5f821020, 56, 8  // FMLA S0, S1, V2.S[0]
    vector_case 0x5f825020, 56, 8  // FMLS S0, S1, V2.S[0]

    ldr q0, [x9]
    ldr q1, [x9, #16]
    ldr x0, [x9, #72]
    ins v1.d[0], x0
    mov x0, #-1
    .inst 0x1e380020 // FCVTZS W0, S1
    cmp x0, #1
    b.ne mismatch
    umov x0, v0.d[1]
    ldr x1, [x9, #8]
    cmp x0, x1
    b.ne mismatch
    ret

unsupported:
    adr x1, missing
    adr x5, exit_skip
    b finish
mismatch:
    adr x1, failed
    adr x5, exit_failure
finish:
    mov x0, #4
    hlt #0xf000
    mov x1, x5
    mov x0, #0x20
    hlt #0xf000

.balign 2048
vectors:
    .rept 16
        b mismatch
        .balign 128
    .endr

.rodata
.balign 16
data:
    .quad 0x112233443f800000, 0x0123456789abcdef
    .quad 0x556677883f800000, 0xfedcba9876543210
    .quad 0x3f800000, 0
    .quad 0x3ff0000000000000, 0x3f800000, 2, 0x3fc00000
passed: .asciz "Standard scalar NEP matched 19 QEMU forms and the GPR boundary\n"
failed: .asciz "Unexpected standard scalar NEP result or controls\n"
missing: .asciz "FEAT_AFP is required by this fixture\n"
.balign 8
exit_success: .quad 0x20026, 0
exit_failure: .quad 0x20026, 1
exit_skip: .quad 0x20026, 77
