// EL1 guarded procedure and exception records under a PIE translation regime.
.arch armv8.2-a
.text
.global _start

.equ pushm, 0xd50b7700
.equ popm, 0xd52b7720
.equ popx, 0xd50877df
.equ pushx, 0xd508779f
.equ popcx, 0xd50877bf
.equ switch1, 0xd50b7740
.equ switch2, 0xd52b7760
.equ gcsstr, 0xd91f0c00
.equ guarded_page, 0x100000

.macro attempt operation
    adr x16, .Linstruction\@
    mov x19, #-1
.Linstruction\@:
    .inst \operation
    mov x16, #0
.endm

.macro succeeded
    cmn x19, #1
    b.ne unexpected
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

_start:
    mov x17, #0
    adr x0, vectors
    msr vbar_el1, x0
    isb
    mrs x0, id_aa64pfr1_el1
    ubfx x0, x0, #44, #4
    cbnz x0, configure
    attempt (pushm | 9)
    faulted 0x02000000
    attempt (popm | 9)
    faulted 0x02000000
    attempt popx
    faulted 0x02000000
    attempt pushx
    faulted 0x02000000
    attempt popcx
    faulted 0x02000000
    attempt (switch2 | 9)
    faulted 0x02000000
    attempt (switch1 | 9)
    faulted 0x02000000
    bl .Lwithout_gcs
    adr x1, absent
    b print_and_exit
.Lwithout_gcs:
    ret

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
    msr sctlr_el1, x0
    isb

    mov x20, #guarded_page
    add x21, x20, #8
    add x22, x21, #7
    msr S3_0_C2_C5_1, x22
    pointer x21
    mov x9, #0x234
    attempt (pushm | 9)
    faulted 0x6210dd2e
    pointer x21
    attempt (popm | 9)
    succeeded
    cmp x9, #0x234
    b.ne unexpected
    pointer x21
    attempt (switch2 | 9)
    succeeded
    cmp x9, #0x234
    b.ne unexpected
    pointer x21
    attempt (switch1 | 9)
    succeeded
    pointer x21
    attempt popx
    succeeded
    pointer x21
    attempt ((popx & ~31) | 9)    // Constrained-unpredictable choice: UNDEF.
    faulted 0x02000000
    pointer x21

    mov x0, #0x100              // PUSHMEn set, PCRSEL clear.
    msr S3_0_C2_C5_0, x0
    isb
    attempt (pushm | 9)
    succeeded
    pointer x21

    mov x0, #0x301              // STREn, PUSHMEn and PCRSEL set.
    msr S3_0_C2_C5_0, x0
    isb
    attempt (pushm | 9)
    succeeded
    pointer x20
    ldr x10, [x20]
    cmp x10, x9
    b.ne unexpected
    mov x9, #0
    attempt (popm | 9)
    succeeded
    cmp x9, #0x234
    b.ne unexpected
    pointer x21
    attempt (pushm | 31)
    succeeded
    ldr x10, [x20]
    cbnz x10, unexpected
    attempt (popm | 31)
    succeeded
    pointer x21

    mov x9, #9                   // PUSHM accepts arbitrary data.
    attempt (pushm | 9)
    succeeded
    pointer x20
    mov x9, #11
    attempt (popm | 9)
    faulted 0xb6000121
    cmp x9, #11
    b.ne unexpected
    pointer x20
    attempt popx                 // Marker 9 admits three further loads.
    succeeded
    add x22, x20, #32
    pointer x22

    mov x9, #0x19                // Low nibble 9 is insufficient for POPX.
    .inst (gcsstr | (20 << 5) | 9)
    msr S3_0_C2_C5_1, x20
    attempt popx
    faulted 0xb60003e9
    pointer x20

    // Put the exception record marker just before the unmapped next page.
    // The failed fourth access must leave GCSPR at the marker.
    mov x9, #9
    add x22, x20, #1, lsl #12
    sub x22, x22, #24
    .inst (gcsstr | (22 << 5) | 9)
    msr S3_0_C2_C5_1, x22
    attempt popx
    faulted 0x10096000007        // ISS2.GCS, stage-1 level-3 translation fault.
    pointer x22
    mrs x10, far_el1
    add x11, x20, #1, lsl #12
    cmp x10, x11
    b.ne unexpected

    // Push and compare a full exception record with EXLOCKEN clear.
    add x21, x20, #32
    msr S3_0_C2_C5_1, x21
    mov x14, #0x450
    msr elr_el1, x14
    mov x15, #0x3c5
    msr spsr_el1, x15
    mrs x15, spsr_el1
    mov x30, #0x966
    attempt pushx
    succeeded
    pointer x20
    ldr x10, [x20]
    cmp x10, #9
    b.ne unexpected
    ldr x10, [x20, #8]
    cmp x10, x14
    b.ne unexpected
    ldr x10, [x20, #16]
    cmp x10, x15
    b.ne unexpected
    ldr x10, [x20, #24]
    cmp x10, x30
    b.ne unexpected
    attempt popcx
    succeeded
    pointer x21

    // The marker matches. The following ELR comparison must fault.
    eor x9, x14, #4
    add x22, x20, #8
    .inst (gcsstr | (22 << 5) | 9)
    msr S3_0_C2_C5_1, x20
    attempt popcx
    faulted 0xb60003e8
    pointer x20

    // The first two stores hit the guarded page. The third store crosses
    // into the preceding unmapped page. GCSPR remains at the old top.
    add x21, x20, #16
    msr S3_0_C2_C5_1, x21
    msr elr_el1, x14
    msr spsr_el1, x15
    attempt pushx
    faulted 0x10096000047
    pointer x21
    ldr x10, [x20, #8]
    cmp x10, x30
    b.ne unexpected
    ldr x10, [x20]
    cmp x10, x15
    b.ne unexpected
    mrs x10, far_el1
    sub x11, x20, #8
    cmp x10, x11
    b.ne unexpected

    // Complete a switch and return the address of the resealed outgoing cap.
    add x21, x20, #8
    add x22, x20, #16
    add x23, x22, #8
    add x9, x23, #5
    .inst (gcsstr | (20 << 5) | 9)
    msr S3_0_C2_C5_1, x20
    attempt (switch2 | 9)
    succeeded
    pointer x21
    cmp x9, x22
    b.ne unexpected
    ldr x10, [x22]
    orr x11, x20, #1
    cmp x10, x11
    b.ne unexpected

    // A bad in-progress token must fault before the store and writeback.
    mov x9, #4
    .inst (gcsstr | (20 << 5) | 9)
    msr S3_0_C2_C5_1, x20
    attempt (switch2 | 9)
    faulted 0xb6000125
    pointer x20
    cmp x9, #4
    b.ne unexpected

    // A valid token with an unmapped outgoing page faults on the reseal.
    add x23, x20, #1, lsl #12
    add x23, x23, #8
    add x9, x23, #5
    .inst (gcsstr | (20 << 5) | 9)
    mov x9, #4
    attempt (switch2 | 9)
    faulted 0x10096000047
    pointer x20
    cmp x9, #4
    b.ne unexpected
    mrs x10, far_el1
    add x11, x20, #1, lsl #12
    cmp x10, x11
    b.ne unexpected

    // Even the XZR form must reseal the cap and advance GCSPR.
    add x23, x22, #8
    add x9, x23, #5
    .inst (gcsstr | (20 << 5) | 9)
    attempt (switch2 | 31)
    succeeded
    pointer x21

    // Switch to a stack with a valid cap, replacing it with the old GCSPR.
    orr x9, x20, #1
    .inst (gcsstr | (22 << 5) | 9)
    msr S3_0_C2_C5_1, x21
    mov x9, x22
    attempt (switch1 | 9)
    succeeded
    pointer x22
    ldr x10, [x22]
    add x11, x21, #5
    cmp x10, x11
    b.ne unexpected

    // Mismatch preserves GCSPR and the observed data.
    .inst (gcsstr | (22 << 5) | 31)
    msr S3_0_C2_C5_1, x21
    attempt (switch1 | 9)
    faulted 0xb6000124
    pointer x21
    ldr x10, [x22]
    cbnz x10, unexpected

    // Even when a translation would succeed, an unaligned target faults.
    add x9, x22, #1
    attempt (switch1 | 9)
    ubfx x10, x19, #26, #6
    cmp x10, #0x25
    b.ne unexpected
    and x10, x19, #0x3f
    cmp x10, #0x21
    b.ne unexpected
    pointer x21

    // Ordinary calls push the return address. BLR X30 must retain its old
    // target even though it also writes that register.
    mov x0, #0x321              // RVCHKEN, STREn, PUSHMEn and PCRSEL set.
    msr S3_0_C2_C5_0, x0
    isb
    add x21, x20, #8
    msr S3_0_C2_C5_1, x21
    bl .Lguarded_call
.Ldirect_resume:
    pointer x21
    adr x30, .Lguarded_indirect
    blr x30
.Lindirect_resume:
    pointer x21

    // A guarded store abort precedes both the link write and the transfer.
    add x22, x20, #1, lsl #12
    add x22, x22, #8
    msr S3_0_C2_C5_1, x22
    mov x30, #0x334
    adr x16, .Lfaulted_call
    mov x19, #-1
.Lfaulted_call:
    bl unexpected
    faulted 0x10096000047
    pointer x22
    cmp x30, #0x334
    b.ne unexpected

    // Compare the entire recorded value. An explicit RET X13 must report Rn.
    adr x9, .Lreturn_override
    .inst (gcsstr | (20 << 5) | 9)
    msr S3_0_C2_C5_1, x20
    adr x13, unexpected
    attempt (0xd65f0000 | (13 << 5))
    faulted 0xb60001a0
    pointer x20

    // Without RVCHKEN, the loaded record selects the target.
    mov x0, #0x301
    msr S3_0_C2_C5_0, x0
    isb
    ret x13
.Lreturn_override:
    pointer x21

    // A PC-alignment fault belongs to the target after GCSPR advances.
    adr x17, .Lafter_bad_target
    add x16, x17, #1
    mov x9, x16
    .inst (gcsstr | (20 << 5) | 9)
    msr S3_0_C2_C5_1, x20
    ret x13
.Lafter_bad_target:
    mov x17, #0
    pointer x21
    ubfx x10, x19, #26, #6
    cmp x10, #0x22
    b.ne unexpected

    adr x1, passed
print_and_exit:
    mov x0, #4
    hlt #0xf000
    adr x1, success_exit
    b exit

.Lguarded_call:
    pointer x20
    adr x9, .Ldirect_resume
    cmp x30, x9
    b.ne unexpected
    ldr x10, [x20]
    cmp x10, x9
    b.ne unexpected
    ret

.Lguarded_indirect:
    pointer x20
    adr x9, .Lindirect_resume
    cmp x30, x9
    b.ne unexpected
    ldr x10, [x20]
    cmp x10, x9
    b.ne unexpected
    ret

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
passed: .asciz "gcs-stack: explicit forms and guarded call/return cases passed\n"
absent: .asciz "gcs-stack: all seven explicit forms undefined, ordinary call/return passed\n"
failed: .asciz "gcs-stack: unexpected outcome\n"
.balign 8
success_exit: .quad 0x20026, 0
failed_exit: .quad 0x20026, 1

.bss
.balign 4096
l1: .skip 4096
l2: .skip 4096
l3: .skip 4096
