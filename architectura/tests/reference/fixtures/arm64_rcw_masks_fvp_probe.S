// Arm Base RevC 11.30.27, AArch64 at EL3, one PE. Link at 0x80200000.
.arch armv8-a
.text
.global _start

.equ msr_hard,  0xd518d0c0
.equ mrs_hard,  0xd538d0c0
.equ msrr_hard, 0xd558d0c0
.equ mrrs_hard, 0xd578d0c0
.equ msr_soft,  0xd518d060
.equ mrs_soft,  0xd538d060
.equ msrr_soft, 0xd558d060
.equ mrrs_soft, 0xd578d060
.equ rcwset64,  0x3820b141  // Rs=x0, Rt=x1, Rn=x10
.equ rcwset128, 0x1921b140  // Rt=x0, Rt2=x1, Rn=x10
.equ undefined, 0x02000000

.macro say msg
    adr x1, \msg
    mov x0, #4
    hlt #0xf000
.endm

.macro fault word, esr, el
    ldr x22, =(\esr)
    mov x23, #(\el * 4)
    adr x24, .Lfault\@
.Lfault\@:
    .inst \word
    cbnz x22, fail
.endm

.macro trap word, ec, el
    .set .Lw\@, \word
    .set .Liss\@, (((.Lw\@ >> 19) & 3) << 20) | (((.Lw\@ >> 5) & 7) << 17) | (((.Lw\@ >> 16) & 7) << 14) | (((.Lw\@ >> 12) & 15) << 10) | ((.Lw\@ & 31) << 5) | (((.Lw\@ >> 8) & 15) << 1) | ((.Lw\@ >> 21) & 1)
    fault .Lw\@, ((\ec << 26) | (1 << 25) | .Liss\@), \el
.endm

.macro low_write_read wr, rd, mask
    mov x0, #-1
    .inst \wr
    .inst \rd + 2
    ldr x11, =\mask
    cmp x2, x11
    b.ne fail
.endm

.macro paired_preserves_high wr, rd, narrow_wr
    mov x0, #0x20
    ldr x1, =0xa000000000000000       // upper bit 125 is RES0
    .inst \wr
    .inst \rd + 2
    cmp x2, #0x20
    b.ne fail
    mov x11, #1 << 63
    cmp x3, x11
    b.ne fail
    mov x0, #0x12
    .inst \narrow_wr
    .inst \rd + 2
    cmp x2, #0x12
    b.ne fail
    cmp x3, x11
    b.ne fail
.endm

_start:
    mov x29, #1
    mrs x11, CurrentEL
    cmp x11, #12
    b.ne fail
    adr x11, vectors3
    msr vbar_el3, x11
    isb
    mov x26, xzr
    mrs x11, id_aa64pfr1_el1
    ubfx x11, x11, #48, #4           // THE
.ifdef ABSENT_THE
    cbnz x11, fail
    fault mrs_hard + 2, undefined, 3
    fault msr_hard, undefined, 3
    fault mrs_soft + 2, undefined, 3
    fault msr_soft, undefined, 3
    fault mrrs_hard + 2, undefined, 3
    fault msrr_hard, undefined, 3
    fault mrrs_soft + 2, undefined, 3
    fault msrr_soft, undefined, 3
    say absent_the
    b success
.else
    cmp x11, #1
    b.ne fail
.endif
    mrs x11, S3_0_C0_C7_3             // ID_AA64MMFR3_EL1.D128
    ubfx x28, x11, #32, #4
    mrs x11, S3_0_C0_C6_2             // ID_AA64ISAR2_EL1.SYSREG_128
    ubfx x11, x11, #32, #4
    cbz x28, baseline
    cbz x11, fail

baseline:
    mov x29, #2
    low_write_read msr_hard, mrs_hard, 0xffec00000003fffe
    low_write_read msr_soft, mrs_soft, 0xfffc00000003fffe
    cbz x28, pairs_absent
    paired_preserves_high msrr_hard, mrrs_hard, msr_hard
    paired_preserves_high msrr_soft, mrrs_soft, msr_soft
    fault mrrs_hard + 3, undefined, 3   // odd first register
    fault msrr_soft + 3, undefined, 3
    say paired_banks
    b width_alignment
pairs_absent:
    fault mrrs_hard + 2, undefined, 3
    fault msrr_hard, undefined, 3
    fault mrrs_soft + 2, undefined, 3
    fault msrr_soft, undefined, 3
    say no_pairs
    b lower_el

width_alignment:
    // Observe effective descriptor width before alignment. No valid data
    // access is attempted here, so no Device Atomic_NOP choice is involved.
    mov x29, #3
    adr x10, misaligned
    add x10, x10, #1
    mrs x27, tcr_el3
    bic x11, x27, #(1 << 38)
    msr tcr_el3, x11
    isb
    fault rcwset128, undefined, 3
    fault rcwset64, 0x96000021, 3      // Same EL Data Abort, DFSC=0x21, WnR=0.
    orr x11, x27, #(1 << 38)
    msr tcr_el3, x11
    isb
    fault rcwset64, undefined, 3
    fault rcwset128, 0x96000021, 3
    msr tcr_el3, x27
    isb
    say checked_width

lower_el:
    mov x29, #4
    // FGTEn2, D128En, TCR2En, HXEn, FGTEn, RW, HCE, NS, with RCWMASKEn clear.
    ldr x11, =0x0800884008000501
    msr scr_el3, x11
    mov x11, #1 << 31
    msr hcr_el2, x11
    adr x11, vectors2
    msr vbar_el2, x11
    adr x11, vectors1
    msr vbar_el1, x11
    adr x11, start_el2
    msr elr_el3, x11
    mov x11, #0x3c9
    msr spsr_el3, x11
    eret

start_el2:
    cbz x28, 1f
    trap mrrs_soft + 18, 0x14, 3
1:
    mov x26, #1                     // Set SCR.RCWMASKEn and clear D128En.
    trap mrs_hard + 17, 0x18, 3
    cbz x28, 2f
    mov x26, #2                     // Re-enable D128En after its discrete trap.
    trap mrrs_hard + 18, 0x14, 3
2:
    .inst mrs_hard + 17              // First trap left destination untouched.
    say checked_el3

    mov x29, #5
    msr S3_4_C1_C2_2, xzr           // HCRX_EL2.D128En=0
    mrs x11, S3_4_C1_C1_4           // HFGRTR_EL2.nRCWMASK_EL1=0
    bic x11, x11, #(1 << 56)
    msr S3_4_C1_C1_4, x11
    mrs x11, S3_4_C1_C1_5           // HFGWTR_EL2.nRCWMASK_EL1=1
    orr x11, x11, #(1 << 56)
    msr S3_4_C1_C1_5, x11
    mrs x11, S3_4_C3_C1_2           // HFGRTR2_EL2.nRCWSMASK_EL1=1
    orr x11, x11, #(1 << 2)
    msr S3_4_C3_C1_2, x11
    mrs x11, S3_4_C3_C1_3           // HFGWTR2_EL2.nRCWSMASK_EL1=0
    bic x11, x11, #(1 << 2)
    msr S3_4_C3_C1_3, x11
    isb
    adr x11, start_el1
    msr elr_el2, x11
    mov x11, #0x3c5
    msr spsr_el2, x11
    eret

start_el1:
    mov x17, #0x5a5
    trap mrs_hard + 17, 0x18, 2
    cmp x17, #0x5a5
    b.ne fail
    mov x15, #0x16
    trap msr_soft + 15, 0x18, 2
    .inst mrs_soft + 17
    cmp x17, #0x16                  // Failed write must not supply this value.
    b.eq fail
    cbz x28, 3f
    mov x26, #1                     // EL2 handler enables HCRX.D128En.
    trap mrrs_soft + 18, 0x14, 2
    .inst mrrs_soft + 18
    cmp x18, #0x12
    b.ne fail
3:
    say checked_el2
    adr x11, start_el0
    msr elr_el1, x11
    mov x11, #0x3c0
    msr spsr_el1, x11
    eret

start_el0:
    mov x29, #6
    fault mrs_hard + 17, undefined, 1
    fault msr_hard + 17, undefined, 1
    fault mrs_soft + 17, undefined, 1
    fault msr_soft + 17, undefined, 1
    fault mrrs_hard + 18, undefined, 1
    fault msrr_hard + 18, undefined, 1
    fault mrrs_soft + 18, undefined, 1
    fault msrr_soft + 18, undefined, 1
    fault 0xd4000c81, 0x56000064, 1  // SVC #0x64. Resume at EL1h.
    say checked_el0
success:
    say passed
    adr x1, success_exit
    b exit

.macro vectors name, sync
.balign 2048
\name:
.rept 4
    b \sync
    .balign 128
    b fail
    .balign 128
    b fail
    .balign 128
    b fail
    .balign 128
.endr
.endm
vectors vectors1, sync1
vectors vectors2, sync2
vectors vectors3, sync3

.macro exception el
sync\el:
    mrs x11, CurrentEL
    mrs x12, esr_el\el
    mrs x13, elr_el\el
    cmp x11, x23
    b.ne exception_fail
    cmp x12, x22
    b.ne exception_fail
.if \el == 1
    ldr x11, =0x56000064
    cmp x12, x11
    b.ne .Lnot_svc\@
    add x24, x24, #4
    cmp x13, x24
    b.ne exception_fail
    mov x11, #0x3c5
    msr spsr_el1, x11
    mov x22, xzr
    eret
.Lnot_svc\@:
.endif
    cmp x13, x24
    b.ne exception_fail
.if \el == 2
    cbz x26, .Lno_effect\@
    mrs x11, S3_4_C1_C2_2
    orr x11, x11, #(1 << 17)
    msr S3_4_C1_C2_2, x11
    isb
    mov x26, xzr
.Lno_effect\@:
.endif
.if \el == 3
    cbz x26, .Lno_effect\@
    mrs x11, scr_el3
    orr x11, x11, #(1 << 42)
    cmp x26, #1
    b.ne .Lallow_d128\@
    bic x11, x11, #(1 << 47)
    b .Lconfig\@
.Lallow_d128\@:
    orr x11, x11, #(1 << 47)
.Lconfig\@:
    msr scr_el3, x11
    isb
    mov x26, xzr
.Lno_effect\@:
.endif
    add x13, x13, #4
    msr elr_el\el, x13
    mov x22, xzr
    eret
.endm
exception 1
exception 2
exception 3

exception_fail:
    mov x25, x12
    say unexpected_esr
    mov x0, x25
    bl print_hex
fail:
    say failed_phase
    mov x0, x29
    bl print_hex
    adr x1, failure_exit
exit:
    mov x0, #0x20
    hlt #0xf000
    b .

print_hex:
    adr x15, hex_buffer
    adr x16, hex_chars
    add x17, x15, #16
1:
    and x18, x0, #15
    ldrb w18, [x16, x18]
    strb w18, [x17, #-1]!
    lsr x0, x0, #4
    cmp x17, x15
    b.ne 1b
    mov x1, x15
    mov x0, #4
    hlt #0xf000
    ret

.ltorg
.balign 8
success_exit: .quad 0x20026, 0
failure_exit: .quad 0x20026, 1
absent_the: .asciz "RCW-FVP feature absent, eight encodings UNDEF\n"
paired_banks: .asciz "RCW-FVP both scalar/paired banks and high-half preservation verified\n"
no_pairs: .asciz "RCW-FVP scalar banks verified, paired feature absent\n"
checked_width: .asciz "RCW-FVP effective D128 width gate precedes alignment\n"
checked_el3: .asciz "RCW-FVP SCR RCWMASKEn/D128En routed traps verified\n"
checked_el2: .asciz "RCW-FVP FGT/FGT2 and HCRX routed traps verified\n"
checked_el0: .asciz "RCW-FVP all EL0 access directions and widths UNDEF\n"
passed: .asciz "RCW-FVP PASS\n"
unexpected_esr: .asciz "RCW-FVP unexpected ESR:\n"
failed_phase: .asciz "RCW-FVP failed phase:\n"
hex_chars: .ascii "0123456789abcdef"
.data
hex_buffer: .ascii "0000000000000000\n\0"
.balign 16
misaligned: .space 32
