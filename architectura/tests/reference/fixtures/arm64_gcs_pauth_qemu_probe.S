// Authenticate with QEMU's PAC algorithm and exercise EL1 guarded transfers.
.arch armv8.3-a
.text
.global _start

.equ gcsstr, 0xd91f0c00
.equ guarded_page, 0x100000

.macro attempt operation
    adr x16, .Linstruction\@
    mov x19, #-1
.Linstruction\@:
    .inst \operation
    mov x16, #0
.endm

.macro faulted syndrome
    ldr x10, =\syndrome
    cmp x19, x10
    b.ne unexpected
.endm

.macro pointer expected
    mrs x11, S3_0_C2_C5_1
    cmp x11, \expected
    b.ne unexpected
.endm

.macro check_call signing, calling, returning
    adr x17, .Lcallee\@
    mov x30, x17
    \signing x30, x9
    \calling x30, x9
.Lresume\@:
    pointer x21
    b .Ldone\@
.Lcallee\@:
    pointer x20
    adr x17, .Lresume\@
    cmp x30, x17
    b.ne unexpected
    ldr x10, [x20]
    cmp x30, x10
    b.ne unexpected
    b \returning
.Ldone\@:
.endm

.macro check_call_zero signing, calling, returning
    adr x30, .Lcallee\@
    \signing x30
    \calling x30
.Lresume\@:
    pointer x21
    b .Ldone\@
.Lcallee\@:
    pointer x20
    adr x17, .Lresume\@
    cmp x30, x17
    b.ne unexpected
    ldr x10, [x20]
    cmp x30, x10
    b.ne unexpected
    b \returning
.Ldone\@:
.endm

_start:
    adr x0, vectors
    msr vbar_el1, x0
    adr x0, stack_top
    mov sp, x0
    mrs x0, id_aa64pfr1_el1
    ubfx x0, x0, #44, #4
    cbz x0, unexpected
    isb

configure:
    adr x0, l1
    adr x1, l2
    orr x1, x1, #3
    str x1, [x0]
    ldr x1, =0x40000701           // Identity block, permissions index 0.
    str x1, [x0, #8]
    adr x1, l2
    adr x2, l3
    orr x3, x2, #3
    str x3, [x1]
    ldr x3, =0x40a00743           // PTE[6] gives index 1, privileged GCS.
    str x3, [x2, #2048]
    msr ttbr0_el1, x0
    mov x0, #0xff
    msr mair_el1, x0
    ldr x0, =0x803520             // 32-bit VA, 4 KiB, EPD1.
    msr tcr_el1, x0
    mov x0, #0x97                // PIR idx0=RWX, idx1=GCS.
    msr S3_0_C10_C2_3, x0
    mov x0, #2
    msr S3_0_C2_C0_3, x0         // TCR2_EL1.PIE.
    msr S3_0_C2_C5_0, xzr        // GCSCR_EL1, all controls off.
    dsb sy
    isb
    mrs x0, sctlr_el1
    bic x0, x0, #(3 << 24)
    orr x0, x0, #1
    orr x0, x0, #(3 << 30)      // SCTLR_EL1.EnIA and EnIB.
    msr sctlr_el1, x0
    isb

    // Use fixed initialized keys and an EL1 guarded record page.
    mov x0, #0x91
    msr APIAKeyLo_EL1, x0
    msr APIAKeyHi_EL1, x0
    mov x0, #0x53
    msr APIBKeyLo_EL1, x0
    msr APIBKeyHi_EL1, x0
    mov x0, #0x221             // STREn, RVCHKEN, PCRSEL.
    msr S3_0_C2_C5_0, x0
    isb
    mov x20, #guarded_page
    add x21, x20, #8
    msr S3_0_C2_C5_1, x21
    mov x9, #0x432
    check_call pacia, blraa, .Lreturn_a
    check_call pacib, blrab, .Lreturn_b
    check_call_zero paciza, blraaz, .Lreturn_a
    check_call_zero pacizb, blrabz, .Lreturn_b

    // Faulting guarded store precedes the BLRA link assignment.
    add x22, x21, #1, lsl #12
    msr S3_0_C2_C5_1, x22
    adr x30, unexpected
    pacia x30, x9
    mov x12, x30
    mov x17, #0
    attempt 0xd73f0bc9        // BLRAA X30, X9.
    faulted 0x10096000047
    pointer x22
    cmp x12, x30
    b.ne unexpected

    // Authenticate valid but different return addresses with each key.
    adr x9, .Loverride
    .inst (gcsstr | (20 << 5) | 9)
    msr S3_0_C2_C5_1, x20
    adr x30, unexpected
    paciasp
    attempt 0xd65f0bff
    faulted 0xb60003c2
    pointer x20
    adr x30, unexpected
    pacibsp
    attempt 0xd65f0fff
    faulted 0xb60003c3
    pointer x20

    // Clear RVCHKEN. The same record replaces a different authenticated target.
    mov x0, #0x201
    msr S3_0_C2_C5_0, x0
    isb
    retab
.Loverride:
    pointer x21
    adr x1, passed
    mov x0, #4
    hlt #0xf000
    adr x1, success_exit
    b exit

.Lreturn_a:
    paciasp
    retaa
.Lreturn_b:
    pacibsp
    retab

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    mrs x11, elr_el1
    cmp x11, x16
    b.ne unexpected
    mrs x19, esr_el1
    add x11, x11, #4
    cmp x17, #0
    csel x11, x17, x11, ne
    msr elr_el1, x11
    eret

unexpected:
    adr x1, failed
    mov x0, #4
    hlt #0xf000
    adr x1, failed_exit
exit:
    mov x0, #0x20
    hlt #0xf000

.section .rodata
passed: .asciz "gcs-pauth: six supported call/return forms and ordered guard effects passed\n"
failed: .asciz "gcs-pauth: unexpected outcome\n"
.balign 8
success_exit: .quad 0x20026, 0
failed_exit: .quad 0x20026, 1

.bss
.balign 4096
l1: .skip 4096
l2: .skip 4096
l3: .skip 4096
.skip 4096
stack_top:
