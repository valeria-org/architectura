// QEMU virt with secure and virtualization enabled. Enter at EL3.
.arch armv8-a
.text
.global _start

.equ el0t, 0x3c0
.equ el1h, 0x3c5
.equ el2h, 0x3c9
.equ svc_word, 0xd4000001
.equ hvc_word, 0xd4000002
.equ smc_word, 0xd4000003
.equ brk_word, 0xd4200000
.equ hlt_word, 0xd4400000
.equ uncategorized, 0x02000000
.equ svc_esr, 0x56000000
.equ hvc_esr, 0x5a000000
.equ smc_esr, 0x5e000000
.equ brk_esr, 0xf2000000

.macro probe name, word, target, mode, offset, syndrome, advance, action=0
    adr x18, .Lname\@
    ldr x19, =\syndrome
    adr x20, .Linsn\@
    add x20, x20, #\advance
    adr x21, .Lreturn\@
    mov x22, #(\target * 4)
    mov x23, #\offset
    mov x25, #0
    mov x26, #\mode
    mov x28, #\action
    mov x0, xzr
.Linsn\@:
    .inst \word
.Lreturn\@:
    cmp x25, #1
    b.ne mismatch
    .pushsection .rodata
.Lname\@:
    .asciz "\name\n"
    .popsection
.endm

.macro vectors level
    .balign 2048
vectors_el\level:
    .set offset\@, 0
    .rept 16
        mov x24, #offset\@
        b handle_el\level
        .balign 128
        .set offset\@, offset\@ + 128
    .endr
.endm

.macro handler level
handle_el\level:
    mrs x8, CurrentEL
    cmp x8, x22
    b.ne mismatch
    cmp x24, x23
    b.ne mismatch
    mrs x8, esr_el\level
    cmp x8, x19
    b.ne mismatch
    mrs x8, spsr_el\level
    and x8, x8, #0x1f
    cmp x8, x26
    b.ne mismatch
    mrs x8, elr_el\level
    cmp x8, x20
    b.ne mismatch
    cbnz x25, mismatch
    mov x25, #1

    .if \level == 3
        cmp x28, #1
        b.ne .Lreturn_handler\@
        mrs x8, scr_el3
        orr x8, x8, #(1 << 7)     // SCR_EL3.SMD.
        msr scr_el3, x8
        isb
    .elseif \level == 2
        cmp x28, #4
        b.ne .Lcheck_enable\@
        adr x21, passed
        mov x8, #el2h
        msr spsr_el2, x8
        b .Lreturn_handler\@
.Lcheck_enable\@:
        cmp x28, #2
        b.ne .Lreturn_handler\@
        mrs x8, hcr_el2
        orr x8, x8, #(1 << 19)    // HCR_EL2.TSC.
        msr hcr_el2, x8
        cbz x27, .Lsync\@
        mrs x8, S3_4_C1_C1_6      // HFGITR_EL2.
        orr x8, x8, #(3 << 52)    // SVC_EL1 and SVC_EL0.
        msr S3_4_C1_C1_6, x8
.Lsync\@:
        isb
    .else
        cmp x28, #3
        b.ne .Lreturn_handler\@
        adr x21, el1_after_initial_el0
        mov x8, #el1h
        msr spsr_el1, x8
    .endif
.Lreturn_handler\@:
    msr elr_el\level, x21
    eret
.endm

_start:
    adr x18, startup
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne mismatch
    msr spsel, #1
    adr x0, vectors_el3
    msr vbar_el3, x0
    mrs x27, id_aa64mmfr0_el1
    ubfx x27, x27, #56, #4        // FEAT_FGT.
    mrs x0, scr_el3
    bic x0, x0, #(1 << 62)        // NSE = 0.
    bic x0, x0, #(1 << 7)         // SMD = 0 for genuine SMCs.
    ldr x1, =((1 << 10) | (1 << 8) | 1)
    orr x0, x0, x1                // RW, HCE, and Non-secure lower ELs.
    cbz x27, 1f
    orr x0, x0, #(1 << 27)        // FGTEn.
1:
    msr scr_el3, x0
    isb

    probe el3_svc, (svc_word|(0x1234<<5)), 3, 0xd, 0x200, (svc_esr|0x1234), 4
    probe el3_hvc, (hvc_word|(0x2345<<5)), 3, 0xd, 0x200, (hvc_esr|0x2345), 4
    probe el3_smc, (smc_word|(0x3456<<5)), 3, 0xd, 0x200, (smc_esr|0x3456), 4
    mrs x0, scr_el3
    bic x0, x0, #(1 << 8)
    msr scr_el3, x0
    isb
    probe hce_disabled_el3_hvc, (hvc_word|(0x4567<<5)), 3, 0xd, 0x200, uncategorized, 0
    mrs x0, scr_el3
    orr x0, x0, #(1 << 8)
    msr scr_el3, x0
    isb

    adr x0, el2_body
    msr elr_el3, x0
    mov x0, #el2h
    msr spsr_el3, x0
    eret

el2_body:
    adr x0, vectors_el2
    msr vbar_el2, x0
    mov x0, #(1 << 31)             // HCR_EL2.RW, TSC and TGE clear.
    msr hcr_el2, x0
    msr mdcr_el2, xzr
    cbz x27, 1f
    mrs x0, S3_4_C1_C1_6
    bic x0, x0, #(3 << 52)
    msr S3_4_C1_C1_6, x0
1:
    isb
    probe el2_svc, (svc_word|(0x2468<<5)), 2, 0x9, 0x200, (svc_esr|0x2468), 4
    probe el2_hvc, (hvc_word|(0x258a<<5)), 2, 0x9, 0x200, (hvc_esr|0x258a), 4
    probe el2_smc, (smc_word|(0x269c<<5)), 3, 0x9, 0x400, (smc_esr|0x269c), 4
    adr x0, el1_body
    msr elr_el2, x0
    mov x0, #el1h
    msr spsr_el2, x0
    eret

el1_body:
    adr x0, vectors_el1
    msr vbar_el1, x0
    isb
    probe el1_svc, (svc_word|(0x1357<<5)), 1, 0x5, 0x200, (svc_esr|0x1357), 4
    probe el1_brk, (brk_word|(0xabcd<<5)), 1, 0x5, 0x200, (brk_esr|0xabcd), 0
    probe el1_hlt, (hlt_word|(0x7890<<5)), 1, 0x5, 0x200, uncategorized, 0
    probe el1_udf, 0x0000a137, 1, 0x5, 0x200, uncategorized, 0
    adr x0, el0_initial
    msr elr_el1, x0
    mov x0, #el0t
    msr spsr_el1, x0
    eret

el0_initial:
    probe el0_hvc_undefined, (hvc_word|(0x1101<<5)), 1, 0, 0x400, uncategorized, 0
    probe el0_smc_undefined, (smc_word|(0x2202<<5)), 1, 0, 0x400, uncategorized, 0
    probe el0_svc, (svc_word|(0x3303<<5)), 1, 0, 0x400, (svc_esr|0x3303), 4, 3
    b mismatch

el1_after_initial_el0:
    probe el1_genuine_smc, (smc_word|(0x4321<<5)), 3, 0x5, 0x400, (smc_esr|0x4321), 4, 1
    probe smd_el1_smc_undefined, (smc_word|(0x5432<<5)), 1, 0x5, 0x200, uncategorized, 0
    probe el1_hvc, (hvc_word|(0x6543<<5)), 2, 0x5, 0x400, (hvc_esr|0x6543), 4, 2
    probe tsc_over_smd_el1_smc, (smc_word|(0x7654<<5)), 2, 0x5, 0x400, (smc_esr|0x7654), 0
    cbz x27, passed
    probe fgt_el1_svc, (svc_word|(0x8765<<5)), 2, 0x5, 0x400, (svc_esr|0x8765), 0
    adr x0, el0_fgt
    msr elr_el1, x0
    mov x0, #el0t
    msr spsr_el1, x0
    eret

el0_fgt:
    probe fgt_el0_svc, (svc_word|(0x9876<<5)), 2, 0, 0x400, (svc_esr|0x9876), 0, 4
    b mismatch

passed:
    adr x1, base_passed
    mov x0, #4
    hlt #0xf000
    adr x1, fgt_passed
    adr x2, fgt_unavailable
    cmp x27, #0
    csel x1, x1, x2, ne
    mov x0, #4
    hlt #0xf000
    adr x1, success
    b finish

mismatch:
    adr x1, failed
    mov x0, #4
    hlt #0xf000
    mov x1, x18
    mov x0, #4
    hlt #0xf000
    adr x1, failure

finish:
    mov x0, #0x20
    hlt #0xf000
    b .

handler 1
handler 2
handler 3
.ltorg
vectors 1
vectors 2
vectors 3

.rodata
startup: .asciz "startup\n"
base_passed: .asciz "A64 instruction exceptions matched ESR, ELR, target EL and vector\n"
fgt_passed: .asciz "A64 SVC fine-grained traps matched at EL0 and EL1\n"
fgt_unavailable: .asciz "A64 SVC fine-grained traps skipped: FEAT_FGT absent\n"
failed: .asciz "Unexpected A64 instruction exception in case: "
.balign 8
success: .quad 0x20026, 0
failure: .quad 0x20026, 1
