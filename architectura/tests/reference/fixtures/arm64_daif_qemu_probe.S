// DAIF register and immediate accesses on an AArch64 virt guest starting at EL2.
// Run with -M virt,virtualization=on -cpu max and semihosting enabled.
.arch armv8.2-a
.text
.global _start

.equ hcr_rw, (1 << 31)
.equ hcr_tge, (1 << 27)
.equ hcr_e2h, (1 << 34)
.equ uma, (1 << 9)
.equ initial_daif, 0x80
.equ mask_daif, 0x3c0
.equ guest_return, 0x5d1
.equ svc_esr, (0x56000000 | guest_return)
.equ hvc_esr, (0x5a000000 | guest_return)

.macro start_el0 entry
    adr x27, .Lreturned\@
    adr x0, \entry
    msr elr_el2, x0
    mov x0, #initial_daif
    msr spsr_el2, x0
    eret
.Lreturned\@:
.endm

.macro expect_esr word, esr, alternate=0
    ldr x20, =(\esr)
    ldr x22, =(\alternate)
    adr x21, .Ltrapped\@
.Ltrapped\@:
    .inst \word
    // The trap restores x20 to zero in the handler before returning.
    cbnz x20, unexpected
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #8
    b.ne unexpected
    mrs x0, id_aa64mmfr1_el1
    ubfx x0, x0, #8, #4    // VH.
    cbz x0, unexpected
    mov x0, #hcr_rw
    msr hcr_el2, x0
    adr x0, vectors_el1
    msr vbar_el1, x0
    adr x0, vectors_el2
    msr vbar_el2, x0
    isb
    bl check_masks

    // EL0 guest with UMA clear, then set, under the same EL1 regime.
    mrs x0, sctlr_el1
    bic x0, x0, #uma
    msr sctlr_el1, x0
    isb
    mov x24, #1
    start_el0 el0_traps
    mrs x0, sctlr_el1
    orr x0, x0, #uma
    msr sctlr_el1, x0
    isb
    start_el0 el0_allowed

    // Non-host EL0 is denied by UMA and routed to EL2 with TGE.
    mrs x0, sctlr_el1
    bic x0, x0, #uma
    msr sctlr_el1, x0
    ldr x0, =(hcr_rw | hcr_tge)
    msr hcr_el2, x0
    isb
    mov x24, #2
    start_el0 el0_traps

    cbz x26, .Lreport_success
    adr x1, immediate_syndrome_message
    mov x0, #4
    hlt #0xf000
.Lreport_success:
    // Host EL0 also traps to EL2. Set the guest UMA bit before entering
    // the host regime so this arm exercises effective host admission.
    mov x0, #hcr_rw
    msr hcr_el2, x0
    isb
    mrs x0, sctlr_el1
    orr x0, x0, #uma
    msr sctlr_el1, x0
    ldr x0, =(hcr_rw | hcr_e2h | hcr_tge)
    msr hcr_el2, x0
    isb
    start_el0 el0_traps

    adr x1, success_message
    mov x0, #4
    hlt #0xf000
    adr x1, success_exit
    b finish

el0_allowed:
    bl check_masks
    mov x20, #0
    svc #guest_return
    b unexpected

el0_traps:
    expect_esr 0xd53b4220, 0x6232d005  // MRS X0, DAIF.
    expect_esr 0xd51b4223, 0x6232d064  // MSR DAIF, X3.
    expect_esr 0xd53b423f, 0x6232d3e5  // MRS XZR, DAIF.
    expect_esr 0xd51b423f, 0x6232d3e4  // MSR DAIF, XZR.
    // QEMU's daif_check interchanges Op1 and Op2 for these immediate traps.
    expect_esr 0xd50340df, 0x620cd3e0, 0x620793e0  // DAIFSet #0 still traps.
    expect_esr 0xd5034fdf, 0x620cd3fe, 0x620793fe  // DAIFSet #15 carries CRm.
    expect_esr 0xd50340ff, 0x620ed3e0, 0x6207d3e0  // DAIFClr #0 still traps.
    expect_esr 0xd5034aff, 0x620ed3f4, 0x6207d3f4  // DAIFClr #10 carries CRm.
    svc #guest_return
    b unexpected

check_masks:
    // The named register uses only bits [9:6], including on reads.
    ldr x3, =0xfffffffffffffd7f      // DAIF value 0x140.
    msr daif, x3
    mrs x0, daif
    cmp x0, #0x140
    b.ne unexpected
    msr daifset, #0
    mrs x0, daif
    cmp x0, #0x140
    b.ne unexpected
    msr daifset, #10
    mrs x0, daif
    cmp x0, #mask_daif
    b.ne unexpected
    msr daifclr, #6
    mrs x0, daif
    cmp x0, #0x240
    b.ne unexpected
    msr daif, xzr
    mrs x0, daif
    cbnz x0, unexpected
    mrs xzr, daif
    ret

.balign 2048
vectors_el1:
.rept 8
    b unexpected
    .balign 128
.endr
    b synchronous_el1
    .balign 128
.rept 7
    b unexpected
    .balign 128
.endr

.balign 2048
vectors_el2:
.rept 8
    b unexpected
    .balign 128
.endr
    b synchronous_el2
    .balign 128
.rept 7
    b unexpected
    .balign 128
.endr

.macro check_trap level
    cmp x0, x20
    b.eq .Lsyndrome_ok\@
    cbz x22, unexpected
    cmp x0, x22
    b.ne unexpected
    mov x26, #1
.Lsyndrome_ok\@:
    mrs x0, elr_el\level
    cmp x0, x21
    b.ne unexpected
    mrs x1, spsr_el\level
    and x1, x1, #mask_daif
    cmp x1, #initial_daif
    b.ne unexpected
    add x0, x0, #4
    msr elr_el\level, x0
    mov x20, #0
    eret
.endm

synchronous_el1:
    cmp x24, #1
    b.ne unexpected
    mrs x0, esr_el1
    ldr x1, =svc_esr
    cmp x0, x1
    b.eq return_from_el1
    check_trap 1

return_from_el1:
    cbnz x20, unexpected
    hvc #guest_return
    b unexpected

synchronous_el2:
    mrs x0, esr_el2
    ldr x1, =hvc_esr
    cmp x0, x1
    b.eq return_to_el2
    cmp x24, #2
    b.ne unexpected
    ldr x1, =svc_esr
    cmp x0, x1
    b.eq return_to_el2
    check_trap 2

return_to_el2:
    cbnz x20, unexpected
    br x27

unexpected:
    adr x1, failure_message
    mov x0, #4
    hlt #0xf000
    adr x1, failure_exit

finish:
    mov x0, #0x20
    hlt #0xf000
    b .

.balign 8
success_exit: .quad 0x20026, 0
failure_exit: .quad 0x20026, 1
success_message: .asciz "DAIF QEMU: EL2 and EL0 updates, EL1 and EL2 traps, ESR and ELR passed\n"
immediate_syndrome_message: .asciz "DAIF QEMU: immediate traps interchanged Op1 and Op2\n"
failure_message: .asciz "DAIF QEMU: unexpected state, exception level, or syndrome\n"
