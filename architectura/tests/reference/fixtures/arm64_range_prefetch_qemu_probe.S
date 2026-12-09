// All six-bit range prefetch operations, including the absent-feature no-op.
.text
.global _start
_start:
    mrs x0, CurrentEL
    cmp x0, #4
    b.ne failed
    adr x0, vectors
    msr vbar_el1, x0
    mrs x0, sctlr_el1
    orr x0, x0, #8
    msr sctlr_el1, x0
    isb

    ldr x1, =0xff00000000000003
    mov sp, x1
    ldr x2, =0x1ffffffffff00000
    .set op, 0
    .rept 64
        .inst 0xf8a24818 | ((op & 32) << 10) | ((op & 24) << 9) | ((op & 7)) | (31 << 5)
        .set op, op + 1
    .endr
    mov x0, sp
    cmp x0, x1
    b.ne failed
    mrs x0, id_aa64isar1_el1
    ubfx x0, x0, #48, #4
    adr x1, passed_with
    cbnz x0, passed
    adr x1, passed_without
passed:
    mov x0, #4
    hlt #0xf000
    adr x1, success_exit
    b exit
failed:
    adr x1, failure
    mov x0, #4
    hlt #0xf000
    adr x1, failed_exit
exit:
    mov x0, #0x20
    hlt #0xf000
.ltorg

.balign 2048
vectors:
.rept 16
    b failed
    .balign 128
.endr

.section .rodata
passed_with: .asciz "RPRFM: 64 encodings retired with FEAT_RPRFM\n"
passed_without: .asciz "RPRFM: 64 encodings retired without FEAT_RPRFM\n"
failure: .asciz "RPRFM: unexpected exception or state change\n"
.balign 8
success_exit: .quad 0x20026, 0
failed_exit: .quad 0x20026, 1
