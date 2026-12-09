// Positive AEM FVP oracle for PSB CSYNC and TSB CSYNC fine-grained traps.
// Run with Non-secure EL2 enabled; an EL3 reset is handled below.
.arch armv8-a
.text
.global _start

.equ psb_word, 0xd503223f
.equ tsb_word, 0xd503225f
.equ return_hvc, 0x47
.equ hvc_esr, 0x5a000047

.macro message label
    adr x1, \label
    mov x0, #4
    hlt #0xf000
.endm

.macro hex value
    adr x1, hex_output
    adr x2, hex_digits
    mov x3, #60
.Lhex_loop\@:
    lsr x4, \value, x3
    and x4, x4, #0xf
    ldrb w5, [x2, x4]
    strb w5, [x1], #1
    subs x3, x3, #4
    b.pl .Lhex_loop\@
    message hex_output
.endm

.macro enter_el1 entry, preferred_return, syndrome, stage
    adr x22, .Lreturn\@
    adr x23, \preferred_return
    ldr x24, =\syndrome
    mov x25, #\stage
    adr x0, \entry
    msr elr_el2, x0
    mov x0, #0x3c5
    msr spsr_el2, x0
    isb
    eret
.Lreturn\@:
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.eq setup_el3
    cmp x0, #8
    b.eq start_el2
    b bad_start

setup_el3:
    adr x0, vectors_el3
    msr vbar_el3, x0
    isb
    mrs x0, scr_el3
    orr x0, x0, #(1 << 0)    // NS
    orr x0, x0, #(1 << 8)    // HCE
    orr x0, x0, #(1 << 10)   // RW
    mrs x1, id_aa64mmfr0_el1
    ubfx x1, x1, #56, #4     // FGT
    cbz x1, 1f
    orr x0, x0, #(1 << 27)   // FGTEn
    cmp x1, #2
    b.lo 1f
    orr x0, x0, #(1 << 59)   // FGTEn2
1:
    msr scr_el3, x0
    adr x0, start_el2
    msr elr_el3, x0
    mov x0, #0x3c9
    msr spsr_el3, x0
    isb
    eret

start_el2:
    adr x0, vectors_el2
    msr vbar_el2, x0
    mov x0, #(1 << 31)       // HCR_EL2.RW, TGE clear
    msr hcr_el2, x0
    isb
    mov x21, #0             // Count failures independently of the trap outcome.
    mov x25, #0
    mrs x19, id_aa64dfr0_el1
    mrs x20, id_aa64mmfr0_el1
    message dfr_message
    hex x19
    message mmfr_message
    hex x20

    ubfx x0, x19, #32, #4    // PMSVer=6: SPEv1p5
    cmp x0, #6
    b.ne psb_missing
    ubfx x0, x20, #56, #4    // FGT>=1
    cbz x0, psb_missing
    mov x28, x21
    mrs x0, S3_4_C1_C1_6
    orr x0, x0, #(1 << 63)   // HFGITR_EL2.PSBCSYNC
    msr S3_4_C1_C1_6, x0
    enter_el1 psb_block, psb_block, 0x2a000003, 1
    mrs x0, S3_4_C1_C1_6
    bic x0, x0, #(1 << 63)
    msr S3_4_C1_C1_6, x0
    enter_el1 psb_block, psb_after_hvc, hvc_esr, 2
    cmp x21, x28
    b.ne tsb_start
    message psb_passed
    b tsb_start
psb_missing:
    add x21, x21, #1
    message psb_unavailable

tsb_start:
    ubfx x0, x19, #40, #4   // TraceFilt=1: TRF
    cmp x0, #1
    b.ne tsb_missing
    ubfx x0, x19, #44, #4   // TraceBuffer=2: TRBEv1p1
    cmp x0, #2
    b.ne tsb_missing
    ubfx x0, x20, #56, #4   // FGT=2
    cmp x0, #2
    b.ne tsb_missing
    mov x28, x21
    mrs x0, S3_4_C3_C1_7
    orr x0, x0, #1          // HFGITR2_EL2.TSBCSYNC
    msr S3_4_C3_C1_7, x0
    enter_el1 tsb_block, tsb_block, 0x2a000004, 3
    mrs x0, S3_4_C3_C1_7
    bic x0, x0, #1
    msr S3_4_C3_C1_7, x0
    enter_el1 tsb_block, tsb_after_hvc, hvc_esr, 4
    cmp x21, x28
    b.ne finish
    message tsb_passed
    b finish
tsb_missing:
    add x21, x21, #1
    message tsb_unavailable

finish:
    cbnz x21, fail
    adr x1, success_exit
    b exit

psb_block:
    .inst psb_word
    hvc #return_hvc
psb_after_hvc:
    b .
tsb_block:
    .inst tsb_word
    hvc #return_hvc
tsb_after_hvc:
    b .

.balign 2048
vectors_el3:
.rept 16
    b bad_el3
    .balign 128
.endr

.balign 2048
vectors_el2:
.rept 8
    b bad_el2
    .balign 128
.endr
    b sync_from_el1
    .balign 128
.rept 7
    b bad_el2
    .balign 128
.endr

sync_from_el1:
    mrs x26, esr_el2
    mrs x27, elr_el2
    cmp x26, x24
    b.ne sync_mismatch
    cmp x27, x23
    b.ne sync_mismatch
    message observed_message
    hex x25
    hex x26
    hex x27
    br x22
sync_mismatch:
    add x21, x21, #1
    message mismatch_message
    hex x25
    hex x26
    hex x27
    hex x24
    hex x23
    br x22

bad_el2:
    mrs x26, esr_el2
    mrs x27, elr_el2
    message el2_fault_message
    hex x25
    hex x26
    hex x27
    b fail
bad_el3:
    mrs x26, esr_el3
    mrs x27, elr_el3
    message el3_fault_message
    hex x26
    hex x27
    b fail
bad_start:
    message entry_message
fail:
    adr x1, failure_exit
exit:
    mov x0, #0x20
    hlt #0xf000
    b .

.balign 8
success_exit: .quad 0x20026, 0
failure_exit: .quad 0x20026, 1
hex_digits: .ascii "0123456789abcdef"
dfr_message: .asciz "profile FVP ID_AA64DFR0_EL1\n"
mmfr_message: .asciz "profile FVP ID_AA64MMFR0_EL1\n"
psb_passed: .asciz "PSB: EL2 trap ESR/ELR and trap-bit-cleared retirement passed\n"
tsb_passed: .asciz "TSB: EL2 trap ESR/ELR and trap-bit-cleared retirement passed\n"
psb_unavailable: .asciz "PSB: required ID fields absent\n"
tsb_unavailable: .asciz "TSB: required ID fields absent\n"
observed_message: .asciz "profile FVP matched: stage, ESR, ELR\n"
mismatch_message: .asciz "profile FVP mismatch: stage, actual ESR/ELR, expected ESR/ELR\n"
el2_fault_message: .asciz "profile FVP unexpected EL2 exception: stage, ESR, ELR\n"
el3_fault_message: .asciz "profile FVP unexpected EL3 exception: ESR, ELR\n"
entry_message: .asciz "profile FVP expected reset at EL3 or EL2\n"

.data
hex_output: .asciz "0000000000000000\n"
