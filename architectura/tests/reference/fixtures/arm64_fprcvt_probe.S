// Verify guest FPCR.NEP handling for two FEAT_FPRCVT instructions at EL3.
.text
.global _start

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne mismatch
    adr x0, vectors
    msr vbar_el3, x0
    msr cptr_el3, xzr
    isb
    mrs x0, ID_AA64ISAR3_EL1
    ubfx x0, x0, #28, #4
    cbz x0, unsupported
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
    mov x10, #1 << 27
    ldr q0, [x9]
    ldr d1, [x9, #16]
    msr fpsr, x10
    .inst 0x1e6a0020 // FCVTNS S0, D1. 2.5 -> 2, ties to even.
    umov x0, v0.d[0]
    umov x1, v0.d[1]
    cbz x19, fcvt_plain
    ldr x2, [x9, #24]
    ldr x3, [x9, #8]
    b fcvt_compare
fcvt_plain:
    mov x2, #2
    mov x3, #0
fcvt_compare:
    cmp x0, x2
    ccmp x1, x3, #0, eq
    b.ne mismatch
    mrs x0, fpsr
    orr x2, x10, #16
    cmp x0, x2
    b.ne mismatch
    ldr q0, [x9]
    mov w0, #3
    fmov s1, w0
    msr fpsr, x10
    .inst 0x1e7c0020 // SCVTF D0, S1. 3 -> 3.0 exactly.
    umov x0, v0.d[0]
    umov x1, v0.d[1]
    ldr x2, [x9, #32]
    ldr x3, [x9, #8]
    cmp x19, #0
    csel x3, xzr, x3, eq
    cmp x0, x2
    ccmp x1, x3, #0, eq
    b.ne mismatch
    mrs x0, fpsr
    cmp x0, x10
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
    .quad 0x0123456789abcdef, 0xfedcba9876543210
    .quad 0x4004000000000000, 0x0123456700000002, 0x4008000000000000
passed: .asciz "FPRCVT matched both FPCR.NEP modes and FPSR outcomes\n"
failed: .asciz "Unexpected FPRCVT result or controls\n"
missing: .asciz "FPRCVT and AFP are both required by this fixture\n"
.balign 8
exit_success: .quad 0x20026, 0
exit_failure: .quad 0x20026, 1
exit_skip: .quad 0x20026, 77
