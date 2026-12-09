// EL3 manual checks for forced-trivial TME or an unadvertised extension.
.text
.global _start

.equ tstart_x7, 0xd5233067
.equ ttest_x7, 0xd5233167
.equ tcommit, 0xd503307f
.equ tcancel, (0xd4600000 | (0xabcd << 5))

.macro attempt word
    add x22, x22, #1
    mov x19, #0
    adr x20, .Lattempt\@
.Lattempt\@:
    .inst \word
.endm

.macro expect_fault syndrome
    ldr x21, =\syndrome
    cmp x19, x21
    b.ne unexpected
.endm

_start:
    mov x22, #0
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne unexpected
    adr x0, vectors
    msr vbar_el3, x0
    isb
    mrs x0, id_aa64isar0_el1
    ubfx x0, x0, #24, #4          // ID_AA64ISAR0_EL1.TME.
    cbnz x0, configure

    attempt tstart_x7
    expect_fault 0x02000000
    attempt ttest_x7
    expect_fault 0x02000000
    attempt tcancel
    expect_fault 0x02000000
    attempt tcommit
    expect_fault 0x02000000
    adr x1, absent
    b report

configure:
    mov x22, #10
    mrs x0, sctlr_el3
    orr x0, x0, #(1 << 51)        // SCTLR_EL3.TMT.
    bic x0, x0, #(1 << 53)        // SCTLR_EL3.TME.
    msr sctlr_el3, x0
    isb
    mov x7, #0x55
    attempt tstart_x7
    expect_fault (0x6e000000 | (7 << 5))
    cmp x7, #0x55
    b.ne unexpected

    mrs x0, sctlr_el3
    orr x0, x0, #(1 << 53)
    msr sctlr_el3, x0
    isb
    attempt tstart_x7
    cbnz x19, unexpected
    mov x21, #(1 << 24)           // TRIVIAL, with RTRY clear.
    cmp x7, x21
    b.ne unexpected
    attempt ttest_x7
    cbnz x19, unexpected
    cbnz x7, unexpected
    attempt tcancel
    cbnz x19, unexpected
    attempt tcommit
    expect_fault 0x02000000
    adr x1, present
#ifdef TEST_ACTIVE_TME
    b exercise_active
#endif
    b report

#ifdef TEST_ACTIVE_TME
exercise_active:
    mov x22, #20
    mrs x0, sctlr_el3
    bic x0, x0, #(1 << 51)
    msr sctlr_el3, x0
    isb
    mov x8, #0x91
    mov x9, #0x92
    .inst tstart_x7
    cbnz x7, verify_abort
    .inst 0xd5233168              // TTEST X8, depth 1.
    cmp x8, #1
    b.ne unexpected
    .inst 0xd5233069              // Nested TSTART X9.
    cbnz x9, unexpected
    .inst 0xd5233168
    cmp x8, #2
    b.ne unexpected
    .inst tcommit
    .inst 0xd5233168
    cmp x8, #1
    b.ne unexpected
    .inst tcancel
    b unexpected
verify_abort:
    ldr x21, =0x1abcd
    cmp x7, x21
    b.ne unexpected
    cmp x8, #0x91
    b.ne unexpected
    cmp x9, #0x92
    b.ne unexpected
    .inst 0xd5233168
    cbnz x8, unexpected
    .inst tstart_x7
    cbnz x7, unexpected
    .inst tcommit
    .inst 0xd5233168
    cbnz x8, unexpected
    adr x1, active
    b report
#endif

unexpected:
    adr x1, failed
    mov x0, #4
    hlt #0xf000
    mov x24, x22
    bl print_hex
    mov x24, x19
    bl print_hex
    mov x24, x7
    bl print_hex
    adr x1, failure_exit
    b stop
report:
    mov x0, #4
    hlt #0xf000
    adr x1, exit_block
stop:
    mov x0, #0x20
    hlt #0xf000

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    mrs x19, esr_el3
    mrs x0, elr_el3
    cmp x0, x20
    b.ne unexpected
    add x0, x0, #4
    msr elr_el3, x0
    eret

print_hex:
    adr x1, output
    adr x2, digits
    mov x3, #60
1:
    lsr x4, x24, x3
    and x4, x4, #0xf
    ldrb w4, [x2, x4]
    strb w4, [x1], #1
    subs x3, x3, #4
    b.pl 1b
    adr x1, output
    mov x0, #4
    hlt #0xf000
    ret

.section .rodata
absent: .asciz "TME absent; four undefined instructions\n"
present: .asciz "TME forced-trivial, TSTART trap, zero depth, TCANCEL no-op and TCOMMIT undefined\n"
#ifdef TEST_ACTIVE_TME
active: .asciz "TME forced-trivial, traps, nested and outer commit, cancellation and rollback\n"
#endif
failed: .asciz "TME probe failed (stage, ESR, X7)\n"
digits: .ascii "0123456789abcdef"
.balign 8
exit_block: .quad 0x20026, 0
failure_exit: .quad 0x20026, 1

.data
output: .asciz "0000000000000000\n"
