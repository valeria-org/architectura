// EL1 GCSSTR/GCSSTTR on a PIE translation regime with no stage 2.
.arch armv8.2-a
.text
.global _start

.equ gcsstr, 0xd91f0c00
.equ gcssttr, 0xd91f1c00
.equ privileged_page, 0x100000
.equ user_page, 0x101000
.equ ordinary_page, 0x102000

.macro attempt operation, rn, rt
    adr x16, .Linstruction\@
    mov x19, #-1
.Linstruction\@:
    .inst (\operation | (\rn << 5) | \rt)
    mov x16, #0
.endm

.macro expect_fault ec, dfsc
    and x10, x19, #0x3f
    cmp x10, #\dfsc
    b.ne unexpected
    ubfx x10, x19, #26, #6
    cmp x10, #\ec
    b.ne unexpected
.endm

.macro expect_store address, value
    cmn x19, #1
    b.ne unexpected
    ldr x10, [\address]
    cmp x10, #\value
    b.ne unexpected
.endm

_start:
    adr x0, vectors
    msr vbar_el1, x0
    isb
    mov x16, #0
    mrs x0, id_aa64pfr1_el1
    ubfx x0, x0, #44, #4          // FEAT_GCS.
    cbnz x0, configure
    attempt gcsstr, 22, 9
    expect_fault 0, 0
    attempt gcssttr, 22, 9
    expect_fault 0, 0
    adr x1, absent
    b print_and_exit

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
    ldr x3, =0x0008000040a01703  // PTE[51] gives index 2, user GCS.
    str x3, [x2, #2056]
    ldr x3, =0x40a02703           // Index 0, ordinary memory permissions.
    str x3, [x2, #2064]

    msr ttbr0_el1, x0
    mov x0, #0xff
    msr mair_el1, x0
    ldr x0, =0x803520              // 32-bit VA, 4 KiB, EPD1.
    msr tcr_el1, x0
    mov x0, #0x197                // PIR idx0=RWX, idx1=GCS, idx2=read.
    msr S3_0_C10_C2_3, x0
    mov x0, #0x900                // PIRE0 idx2=GCS.
    msr S3_0_C10_C2_2, x0
    mov x0, #2
    msr S3_0_C2_C0_3, x0          // TCR2_EL1.PIE.
    msr S3_0_C2_C5_0, xzr         // GCSCR_EL1.STREn off.
    dsb sy
    isb
    mrs x0, sctlr_el1
    bic x0, x0, #(3 << 24)        // Little-endian data.
    bic x0, x0, #2                // SCTLR.A off.
    orr x0, x0, #1
    orr x0, x0, #8                // SCTLR.SA on.
    msr sctlr_el1, x0
    isb
    mrs x0, sctlr_el1
    tbz x0, #3, unexpected

    // The disabled store traps before either memory fault or SP alignment.
    mov x22, #privileged_page
    add x22, x22, #1
    mov sp, x22
    attempt gcsstr, 31, 9
    ldr x10, =(0xb6200000 | (31 << 10) | (9 << 5))
    cmp x19, x10
    b.ne unexpected

    mov x0, #(1 << 9)             // GCSCR_EL1.STREn on.
    msr S3_0_C2_C5_0, x0
    isb
    mov x22, #privileged_page
    mov x9, #0x357
    attempt gcsstr, 22, 9
    expect_store x22, 0x357
    attempt gcsstr, 22, 31
    expect_store x22, 0

    add x10, x22, #8
    mov sp, x10
    attempt gcsstr, 31, 9
    cmn x19, #1
    b.eq accepted_sp
    expect_fault 0x26, 0
    adr x24, sp_faulted
    b after_sp
accepted_sp:
    add x10, x22, #8
    ldr x10, [x10]
    cmp x10, #0x357
    b.ne unexpected
    adr x24, sp_accepted
after_sp:
    // Same misaligned SP and same GCS page using an ordinary STR. A page
    // permission result confirms the emulator reached translation without
    // taking the earlier CheckSPAlignment exception.
    attempt 0xf9000000, 31, 9
    ubfx x10, x19, #26, #6
    cmp x10, #0x26
    b.eq ordinary_sp_fault
    expect_fault 0x25, 0x0f
    adr x25, ordinary_permission
    b after_ordinary
ordinary_sp_fault:
    adr x25, ordinary_sp
after_ordinary:

    ldr x22, =(ordinary_page + 4097) // Unmapped and misaligned.
    attempt gcsstr, 22, 9
    expect_fault 0x25, 0x21
    ldr x22, =ordinary_page
    attempt gcsstr, 22, 9
    expect_fault 0x25, 0x0f

    // GCSSTTR uses EL0 permissions here and skips the disabled EL1 STREn.
    msr S3_0_C2_C5_0, xzr
    isb
    ldr x22, =user_page
    mov x9, #0x168
    attempt gcssttr, 22, 9
    expect_store x22, 0x168
    msr uao, #1
    isb
    attempt gcssttr, 22, 9
    ldr x10, =(0xb6200000 | (22 << 10) | (9 << 5))
    cmp x19, x10
    b.ne unexpected

    mov x1, x24
    mov x0, #4
    hlt #0xf000
    mov x1, x25
    mov x0, #4
    hlt #0xf000
    adr x1, passed
print_and_exit:
    mov x0, #4
    hlt #0xf000
    adr x1, success_exit
    b exit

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
passed: .asciz "gcs-store: 7 common guarded cases passed\n"
sp_faulted: .asciz "gcs-store: misaligned SP faulted\n"
sp_accepted: .asciz "gcs-store: misaligned SP accepted\n"
ordinary_sp: .asciz "gcs-store: ordinary STR reached SP alignment fault\n"
ordinary_permission: .asciz "gcs-store: ordinary STR reached page permission fault\n"
absent: .asciz "gcs-store: both forms undefined\n"
failed: .asciz "gcs-store: unexpected outcome\n"
.balign 8
success_exit: .quad 0x20026, 0
failed_exit: .quad 0x20026, 1

.bss
.balign 4096
l1: .skip 4096
l2: .skip 4096
l3: .skip 4096
