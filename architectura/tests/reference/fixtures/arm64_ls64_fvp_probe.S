// Arm Base RevC AEM FVP, linked at 0x80200000. One PE and one FIFO slot.
.arch armv8-a
.text
.global _start

.equ ld64b,   0xf83fd140  // x0-x7,[x10]
.equ st64b,   0xf83f9140
.equ st64bv,  0xf829b140  // result x9
.equ st64bv0, 0xf829a140
.equ lda64b,  0xf8bfd140
.equ stl64b,  0xf87f9140
.equ stl64bv, 0xf869b140
.equ stl64bv0,0xf869a140
.equ ld64b_sp,   0xf83fd3e0
.equ st64bv0_sp, 0xf829a3e0

.macro say msg
    adr x1, \msg
    mov x0, #4
    hlt #0xf000
.endm

.macro seed first
    mov x0, #(\first+0)
    mov x1, #(\first+1)
    mov x2, #(\first+2)
    mov x3, #(\first+3)
    mov x4, #(\first+4)
    mov x5, #(\first+5)
    mov x6, #(\first+6)
    mov x7, #(\first+7)
.endm

.macro check_tail first
    cmp x1, #(\first+1)
    b.ne fail
    cmp x2, #(\first+2)
    b.ne fail
    cmp x3, #(\first+3)
    b.ne fail
    cmp x4, #(\first+4)
    b.ne fail
    cmp x5, #(\first+5)
    b.ne fail
    cmp x6, #(\first+6)
    b.ne fail
    cmp x7, #(\first+7)
    b.ne fail
.endm

.macro check first
    cmp x0, #\first
    b.ne fail
    check_tail \first
.endm

.macro fault word, esr, el
    ldr x22, =\esr
    mov x23, #(\el * 4)
    adr x24, .Lfault\@
.Lfault\@:
    .inst \word
    cbnz x22, fail
.endm

_start:
    mov x29, #1
    mrs x11, CurrentEL
    cmp x11, #12
    b.ne fail
    adr x11, vectors3
    msr vbar_el3, x11
    isb
    say banner
    mrs x16, id_aa64isar1_el1
    ubfx x19, x16, #60, #4
    mov x0, x19
    bl print_hex
    cmp x19, #3
    b.lo fail
    cmp x19, #4
    b.hi fail
    mrs x16, S3_0_C0_C6_3             // ID_AA64ISAR3_EL1
    ubfx x20, x16, #44, #4            // LSCP
    mov x0, x20
    bl print_hex
    mov x10, #0x1d00
    lsl x10, x10, #16                // LS64TestingFIFO identity-mapped device
    mov x22, xzr
    mov x25, xzr

    mov x29, #2
    seed 0x100
    .inst st64b
    dsb sy
    seed 0
    .inst ld64b
    check 0x100

    mov x29, #3
    seed 0x200
    .inst st64bv
    mov x26, x9
    dsb sy
    .inst ld64b
    check 0x200
    say status_empty
    mov x0, x26
    bl print_hex

    mov x29, #4
    ldr x11, =0xf1f2f3f4
    msr S3_0_C13_C0_5, x11            // ACCDATA_EL1
    isb
    seed 0x300
    ldr x0, =0x1234567865432100
    .inst st64bv0
    mov x27, x9
    dsb sy
    .inst ld64b
    ldr x11, =0x12345678f1f2f3f4
    cmp x0, x11
    b.ne fail
    check_tail 0x300
    say status_accdata
    mov x0, x27
    bl print_hex

    mov x29, #5
    seed 0x400
    .inst st64b
    dsb sy
    seed 0x500
    .inst st64bv
    mov x27, x9
    dsb sy
    .inst ld64b
    mov x28, x0
    say status_full
    mov x0, x27
    bl print_hex
    mov x0, x28
    bl print_hex
    // Both are model outputs. The architectural peripheral status has no
    // portable numeric interpretation for a full FIFO.

    mov x29, #6
    cmp x20, #2
    b.eq ordered_present
    fault lda64b,   0x02000000, 3
    fault stl64b,   0x02000000, 3
    fault stl64bv,  0x02000000, 3
    fault stl64bv0, 0x02000000, 3
    say ordered_absent
    b lower_el
ordered_present:
    seed 0x600
    .inst stl64b
    dsb sy
    .inst lda64b
    check 0x600
    seed 0x610
    .inst stl64bv
    dsb sy
    .inst lda64b
    check 0x610
    seed 0x620
    .inst stl64bv0
    dsb sy
    .inst lda64b
    ldr x11, =0xf1f2f3f4
    cmp x0, x11
    b.ne fail
    check_tail 0x620
    say ordered_ran

lower_el:
    mov x29, #7
    ldr x11, =0x6000000501          // HXEn=1, ADEn=1, EnAS0=0, RW=1, NS=1
    msr scr_el3, x11
    mov x11, #1 << 31
    msr hcr_el2, x11
    adr x11, vectors2
    msr vbar_el2, x11
    adr x11, vectors1
    msr vbar_el1, x11
    // Make the lower-EL synthetic SP case independent of reset values.
    mrs x11, sctlr_el2
    bic x11, x11, #1
    bic x11, x11, #(1 << 25)
    orr x11, x11, #(1 << 3)
    msr sctlr_el2, x11
    mrs x11, sctlr_el1
    bic x11, x11, #1
    bic x11, x11, #(0x7 << 54)
    msr sctlr_el1, x11
    adr x11, at_el2
    msr elr_el3, x11
    mov x11, #0x3c9
    msr spsr_el3, x11
    eret

at_el2:
    add x11, x10, #1
    mov sp, x11
    fault st64bv0_sp, 0x2a000001, 3 // SCR EnAS0 has priority over SP alignment
    fault ld64b_sp, 0x9a000000, 2   // EL2 SP alignment precedes data alignment
    add x11, x10, #16
    mov sp, x11
    fault ld64b_sp, 0x96000021, 2   // EL2 same-level Data Abort, ISV=0, DFSC=0x21
    adr x11, stack_top
    mov sp, x11
    say checked_alignment

    mov x29, #8
    msr S3_4_C1_C2_2, xzr           // HCRX_EL2.EL1 LD64B must trap.
    isb
    adr x11, at_el1
    msr elr_el2, x11
    mov x11, #0x3c5
    msr spsr_el2, x11
    eret

at_el1:
    mov x25, #1                     // During the EL2 trap, turn HCRX gates on.
    fault ld64b, 0x2a000002, 2
    say checked_el2
    adr x11, at_el0
    msr elr_el1, x11
    mov x11, #0x3c0
    msr spsr_el1, x11
    eret

at_el0:
    mov x29, #9
    fault ld64b,   0x2a000002, 1
    fault st64b,   0x2a000002, 1
    fault st64bv,  0x2a000000, 1
    // The disabled EL1 EnAS0 wins over the deferred SCR_EL3.EnAS0 trap.
    fault st64bv0, 0x2a000001, 1
    fault 0xd4000c81, 0x56000064, 1   // SVC #0x64, return to EL1h
    say success
    adr x1, success_exit
    b exit

.macro vectable name, handler
.balign 2048
\name:
.rept 4
    b \handler
    .balign 128
    b fail
    .balign 128
    b fail
    .balign 128
    b fail
    .balign 128
.endr
.endm
vectable vectors1, sync1
vectable vectors2, sync2
vectable vectors3, sync3

.macro handler el
sync\el:
    mrs x11, CurrentEL
    mrs x12, esr_el\el
    mrs x13, elr_el\el
    cmp x11, x23
    b.ne exception_fail
    cmp x12, x22
    b.ne exception_fail
.if \el == 1
    // SVC saves the address after the instruction.
    ldr x11, =0x56000064
    cmp x12, x11
    b.ne .Lnormal\@
    add x24, x24, #4
    cmp x13, x24
    b.ne exception_fail
    mov x11, #0x3c5
    msr spsr_el1, x11
    mov x22, xzr
    eret
.Lnormal\@:
.endif
    cmp x13, x24
    b.ne exception_fail
.if \el == 2
    cbz x25, .Lcontinue\@
    mov x11, #7
    msr S3_4_C1_C2_2, x11
    isb
    mov x25, xzr
.Lcontinue\@:
.endif
    add x13, x13, #4
    msr elr_el\el, x13
    mov x22, xzr
    eret
.endm
handler 1
handler 2
handler 3

exception_fail:
    mov x26, x12
    say bad_esr
    mov x0, x26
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

// Semihosting SYS_WRITE0 with 16 hex digits and a trailing newline.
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
banner: .asciz "LS64-FVP ID nibbles (LS64 then LSCP):\n"
status_empty: .asciz "LS64-FVP empty status:\n"
status_accdata: .asciz "LS64-FVP ACCDATA status:\n"
status_full: .asciz "LS64-FVP full status then dequeued X0:\n"
ordered_absent: .asciz "LS64-FVP ordered forms feature-absent (four UNDEF)\n"
ordered_ran: .asciz "LS64-FVP ordered forms retired (all four)\n"
checked_alignment: .asciz "LS64-FVP EL3 trap precedes SP, SP precedes data alignment\n"
checked_el2: .asciz "LS64-FVP HCRX_EL2 trap observed\n"
success: .asciz "LS64-FVP baseline and EL0 SCTLR_EL1 traps verified\n"
bad_esr: .asciz "LS64-FVP unexpected ESR:\n"
failed_phase: .asciz "LS64-FVP failed phase:\n"
hex_chars: .ascii "0123456789abcdef"
.data
hex_buffer: .ascii "0000000000000000\n\0"
.balign 16
.space 128
stack_top:
