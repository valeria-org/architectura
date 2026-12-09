// Both QEMU virt secure=on and Arm AEM FVP can enter this fixture at EL3.
.arch armv9-a+sme
.text
.global _start

.macro value32 reg, value
    movz \reg, #((\value) & 0xffff)
    movk \reg, #(((\value) >> 16) & 0xffff), lsl #16
.endm

// IDF/IXF/UFF/OFF/DZF/IOF are valid for these scalar FP instructions.
.macro fp_case op, src1, src2, controls, result, sticky, exception
    value32 w0, \src1
    fmov s1, w0
    value32 w0, \src2
    fmov s2, w0
    mov w1, #1
    mov x20, #0
    mov x21, #\exception
    adr x22, 1f
    value32 w0, \controls
    msr fpcr, x0
    mov x0, #(1 << 27)
    msr fpsr, x0
    isb
1:
    .inst \op
    cmp x20, x19
    b.ne mismatch
    cbnz x19, 2f
    fmov w0, s0
    value32 w1, \result
    cmp w0, w1
    b.ne mismatch
    mrs x0, fpsr
    value32 w1, ((1 << 27) | \sticky)
    cmp x0, x1
    b.ne mismatch
2:
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne mismatch
    adr x0, vectors
    msr vbar_el3, x0
    mrs x0, ID_AA64PFR1_EL1
    ubfx x0, x0, #24, #4
    cbz x0, no_sme
    mov x0, #0x1000
    msr cptr_el3, x0
    msr smcr_el3, xzr
    isb

    mov x0, #0x9f00
    msr fpcr, x0
    isb
    mrs x25, fpcr
    and x25, x25, x0
    cmp x25, x0
    cset x25, eq
    msr fpcr, xzr

    smstart sm
    mrs x0, svcr
    tbz x0, #0, mismatch
    mov x19, #0
    bl cases
    smstop sm
    cbz x25, no_trapfpe

    mov x19, #1
    bl cases
    adr x1, trapped
    adr x5, success
    b finish

cases:
    fp_case 0x1e221820, 0,          0,          0x00000100, 0x7fc00000, 1,   1
    fp_case 0x1e221820, 0x3f800000, 0,          0x00000200, 0x7f800000, 2,   2
    fp_case 0x1e220820, 0x7f7fffff, 0x40000000, 0x00000400, 0x7f800000, 20,  4
    fp_case 0x1e220820, 0x00800000, 0x3eaaaaab, 0x00000800, 0x002aaaab, 24,  8
    fp_case 0x1e221820, 0x3f800000, 0x40400000, 0x00001000, 0x3eaaaaab, 16, 16
    fp_case 0x1e220820, 1,          0x3f800000, 0x01008000, 0,          128, 128
    fp_case 0x1e220820, 0x00800000, 0x3f000000, 0x00000800, 0x00400000, 0,   8
    fp_case 0x1ec3a020, 0,          0,          0x00000800, 1,          0,   8
    ret

handler:
    cbz x19, mismatch
    mrs x0, elr_el3
    cmp x0, x22
    b.ne mismatch
    mrs x1, esr_el3
    lsr x2, x1, #26
    cmp x2, #0x2c
    b.ne mismatch
    tbz x1, #25, mismatch
    tbz x1, #23, mismatch
    and x1, x1, #0xff
    cmp x1, x21
    b.ne mismatch
    mov x20, #1
    add x0, x0, #4
    msr elr_el3, x0
    eret

no_trapfpe:
    adr x1, flags_only
    adr x5, success
    b finish
no_sme:
    adr x1, missing
    adr x5, skip
    b finish
mismatch:
    adr x1, failed
    adr x5, failure
finish:
    mov x0, #4
    hlt #0xf000
    mov x1, x5
    mov x0, #0x20
    hlt #0xf000
    b .

.balign 2048
vectors:
    .rept 16
        b handler
        .balign 128
    .endr

.rodata
trapped: .asciz "Streaming FP cumulative flags and all six nonstreaming FP traps matched\n"
flags_only: .asciz "Streaming FP cumulative flags matched, emulator trap enables read as zero or partial\n"
missing: .asciz "Streaming FP oracle unavailable without FEAT_SME\n"
failed: .asciz "Unexpected streaming FP control, result, status, or exception\n"
.balign 8
success: .quad 0x20026, 0
failure: .quad 0x20026, 1
skip: .quad 0x20026, 77
