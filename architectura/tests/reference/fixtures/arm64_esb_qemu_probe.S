// Masked virtual SError deferral by EL1 ESB, with EL2 checking the final state.
// QEMU virt must enable virtualization and boot this fixture at Non-secure EL2.
.arch armv8-a
.text
.global _start

.equ esb_word, 0xd503221f
.equ hcr_rw, (1 << 31)
.equ hcr_amo, (1 << 5)
.equ hcr_vse, (1 << 8)
.equ seeded_vsesr, 0x01012345
.equ seeded_vdisr, 0x40
.equ deferred_vdisr, 0x81012345
.equ hypercall, 0xe5b

.macro setup hcr
    ldr x0, =\hcr
    msr hcr_el2, x0
    ldr x0, =seeded_vsesr
    msr S3_4_C5_C2_3, x0   // VSESR_EL2
    mov x0, #seeded_vdisr
    msr S3_4_C12_C1_1, x0  // VDISR_EL2
    isb
.endm

.macro check vse, vdisr
    mrs x0, hcr_el2
    and x0, x0, #hcr_vse
    mov x1, #\vse
    cmp x0, x1
    b.ne unexpected
    mrs x0, S3_4_C12_C1_1
    ldr x1, =\vdisr
    cmp x0, x1
    b.ne unexpected
.endm

.macro run_at_el1 hcr, expected_vse, expected_vdisr
    setup \hcr
    adr x20, .Lreturned\@
    adr x0, at_el1
    msr elr_el2, x0
    mov x0, #0x3c5            // AArch64 EL1h with the SError mask set.
    msr spsr_el2, x0
    eret
.Lreturned\@:
    check \expected_vse, \expected_vdisr
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #8
    b.ne unexpected
    adr x0, vectors_el2
    msr vbar_el2, x0
    isb
    mrs x0, id_aa64pfr0_el1
    ubfx x0, x0, #28, #4    // RAS version.
    cbnz x0, has_ras

    // RAS-absent processors retire the raw opcode as a hint without trapping.
    .inst esb_word
    adr x1, absent_message
    b pass

has_ras:
    run_at_el1 (hcr_rw | hcr_amo | hcr_vse), 0, deferred_vdisr
    run_at_el1 (hcr_rw | hcr_amo), 0, seeded_vdisr
    run_at_el1 (hcr_rw | hcr_vse), hcr_vse, seeded_vdisr

    // Even with a pending virtual SError, execution at EL2 cannot defer it.
    setup (hcr_rw | hcr_amo | hcr_vse)
    .inst esb_word
    check hcr_vse, seeded_vdisr
    adr x1, present_message
    b pass

at_el1:
    .inst esb_word
    hvc #hypercall
    b unexpected

.balign 2048
vectors_el2:
.rept 8
    b unexpected
    .balign 128
.endr
    b return_from_el1
    .balign 128
.rept 7
    b unexpected
    .balign 128
.endr

return_from_el1:
    mrs x0, esr_el2
    ldr x1, =(0x5a000000 | hypercall)
    cmp x0, x1
    b.ne unexpected
    br x20

pass:
    mov x0, #4
    hlt #0xf000
    adr x1, success_exit
    b exit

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
present_message: .asciz "esb: four masked virtual SError cases passed\n"
absent_message: .asciz "esb: RAS-absent hint retired\n"
failure_message: .asciz "esb: unexpected result or exception\n"
