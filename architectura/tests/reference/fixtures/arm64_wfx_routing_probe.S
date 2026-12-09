// NS AArch64 lower-EL WFx trap routing with EL3 as the supervisor.
// QEMU virt requires secure=on,virtualization=on.
.arch armv8.7-a
.text
.global _start

.equ hcr_rw, (1 << 31)
.equ hcr_tge, (1 << 27)
.equ hcr_wfx, ((1 << 14) | (1 << 13))
.equ scr_wfx_ns, 0x3401
.equ smc_resume, 0x6a
.equ smc_esr, (0x5e000000 | smc_resume)
.equ esr_wfi, 0x07e00000
.equ esr_wfe, 0x07e00001
.equ esr_wfit_x7, 0x07e000e6
.equ esr_wfet_x7, 0x07e000e7

.macro run_case entry, fault, mode, target, syndrome, hcr
    ldr x0, =(hcr_rw | \hcr)
    msr hcr_el2, x0
    isb
    adr x21, \fault
    adr x22, .Lreturned\@
    ldr x23, =\syndrome
    mov x24, #0
    mov x25, #\target
    adr x0, \entry
    msr elr_el3, x0
    mov x0, #(0x3c0 | \mode)
    msr spsr_el3, x0
    eret
.Lreturned\@:
    cmp x24, #1
    b.ne unexpected
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne unexpected
    adr x0, vectors_el3
    msr vbar_el3, x0
    mov x0, #scr_wfx_ns
    msr scr_el3, x0
    isb
    adr x0, vectors_el1
    msr vbar_el1, x0
    adr x0, vectors_el2
    msr vbar_el2, x0
    mrs x0, sctlr_el1
    bic x0, x0, #(1 << 16)      // SCTLR_EL1.nTWI = 0.
    bic x0, x0, #(1 << 18)      // SCTLR_EL1.nTWE = 0.
    msr sctlr_el1, x0
    msr cntvoff_el2, xzr
    isb

    // Both higher levels are eligible. The OS trap takes priority at EL0.
    run_case at_wfe, wfe_trap, 0, 1, esr_wfe, hcr_wfx
    // With no HCR.TWE/TWI, the selected EL1 trap is still routed to EL2 by TGE.
    run_case at_wfi, wfi_trap, 0, 2, esr_wfi, hcr_tge
    run_case at_wfi, wfi_trap, 5, 2, esr_wfi, hcr_wfx
    run_case at_wfe, wfe_trap, 5, 3, esr_wfe, 0
    adr x1, untimed_message
    mov x0, #4
    hlt #0xf000

    mrs x0, id_aa64isar2_el1
    and x0, x0, #15           // WFxT.
    cbz x0, pass
    run_case at_wfit, wfit_trap, 5, 2, esr_wfit_x7, hcr_wfx
    run_case at_wfet, wfet_trap, 0, 1, esr_wfet_x7, hcr_wfx
    run_case at_wfit, wfit_trap, 5, 3, esr_wfit_x7, 0
    adr x1, timed_message
    mov x0, #4
    hlt #0xf000
    b pass

at_wfe:
    sevl
    wfe                      // Consume the latch and leave the trap armed.
wfe_trap:
    wfe
    b unexpected

at_wfi:
wfi_trap:
    wfi
    b unexpected

at_wfit:
    wfit xzr                 // Expired deadline skips trap admission.
    mov x7, #-1
wfit_trap:
    wfit x7
    b unexpected

at_wfet:
    mov x7, #-1
    sevl
    wfet x7
wfet_trap:
    wfet x7
    b unexpected

.macro vectors handler
    .balign 2048
    .rept 16
        b \handler
        .balign 128
    .endr
.endm

.balign 2048
vectors_el1:
    vectors trap_el1
.balign 2048
vectors_el2:
    vectors trap_el2
.balign 2048
vectors_el3:
    vectors trap_el3

.macro check level
    cmp x25, #\level
    b.ne unexpected
    cmp x0, x23
    b.ne unexpected
    mrs x0, elr_el\level
    cmp x0, x21
    b.ne unexpected
    mov x24, #1
.endm

trap_el1:
    mrs x0, esr_el1
    check 1
    smc #smc_resume
    b unexpected

trap_el2:
    mrs x0, esr_el2
    check 2
    smc #smc_resume
    b unexpected

trap_el3:
    mrs x0, esr_el3
    ldr x1, =smc_esr
    cmp x0, x1
    b.eq resume
    check 3
resume:
    cmp x24, #1
    b.ne unexpected
    br x22

pass:
    adr x1, success_exit
    b finish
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
untimed_message: .asciz "WFx QEMU: WFE/WFI EL1, EL2 and EL3 routing passed\n"
timed_message: .asciz "WFx QEMU: WFET/WFIT ESR, source register and ELR passed\n"
failure_message: .asciz "WFx QEMU: unexpected trap route, ESR or ELR\n"
