// Observe event-register consumption through EL3 WFx traps on a single PE.
.arch armv8.7-a
.text
.global _start

.macro observe hint, operand
    mov x20, #0
    adr x21, 1f
1:
    \hint \operand
    mov x19, x20
    bl print_hex
.endm

_start:
#ifdef CHKFEAT
    mrs x23, ID_AA64PFR1_EL1
    ubfx x23, x23, #44, #4
    cbz x23, 1f
    msr S3_6_C2_C5_0, xzr          // GCSCR_EL3.PCRSEL=0.
    isb
1:
    mov x16, #-1
    .inst 0xd503251f
    mov x22, x16
    cbz x23, 2f
    mov x0, #1
    msr S3_6_C2_C5_0, x0           // Enable procedure return records at EL3.
    isb
2:
    mov x16, #-1
    .inst 0xd503251f
    mov x24, x16
    cbz x23, 3f
    msr S3_6_C2_C5_0, xzr          // Printing must not use a guarded stack.
    isb
3:
    mov x19, x23
    bl print_hex
    mov x19, x22
    bl print_hex
    mov x19, x24
    bl print_hex
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000
#endif
    adr x0, vectors
    msr vbar_el3, x0
    mov x0, #0x80000000            // HCR_EL2.RW, no EL2 WFx traps.
    msr hcr_el2, x0
    msr cntvoff_el2, xzr
    mov x0, #0x3401                // SCR_EL3.TWE, TWI, RW, NS.
    msr scr_el3, x0
    adr x0, lower_el
    msr elr_el3, x0
    mov x0, #0x3c5                 // A64 EL1h, DAIF masked.
    msr spsr_el3, x0
    eret

lower_el:
#ifdef TIMED_WFX
    mov x7, #-1
    mov x8, #(1 << 63)
    mov x9, x8
    mov x10, x7
    sevl
    observe wfet, x7                // Consume before checking the future deadline.
    observe wfet, x7                // Future deadline with an empty latch traps.
    observe wfet, xzr               // An expired timeout bypasses the trap.
    sevl
    observe wfit, x10               // WFIT traps and preserves the event latch.
    observe wfet, x7
    smc #1
    observe wfit, x10               // Pending interrupt bypasses the future trap.
    observe wfet, x7                // QEMU uses the pending interrupt as a WFET wakeup.
    smc #0
    observe wfit, x10
    observe wfit, xzr
    observe wfet, x8                // The high-bit deadlines are still in the future.
    observe wfit, x9
    smc #2                          // Offset places the virtual count above the deadline.
    observe wfet, x8
    observe wfit, x9
#else
    sevl
    observe wfe                     // Consume the local event.
    observe wfe                     // Empty latch, trap to EL3.
    sev
    observe wfe                     // SEV also signals this PE.
    observe wfe
    observe yield
    observe wfe                     // YIELD did not signal an event.
    sevl
    observe wfi                     // WFI does not consume the event latch.
    observe wfe
    observe wfe
    smc #1                          // Pend a masked virtual IRQ.
    observe wfi                     // Pending interrupt bypasses the trap.
    smc #0                          // Clear the virtual IRQ.
    observe wfi
#endif
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    mrs x20, esr_el3
    lsr x0, x20, #26
    cmp x0, #0x17
    b.eq hypervisor
    mrs x0, elr_el3
    cmp x0, x21
    b.eq 1f
    mov x20, #1                   // Invalid preferred exception return.
1:
    add x0, x0, #4
    msr elr_el3, x0
    eret

hypervisor:
    tbz x20, #1, 1f
    mov x0, #(1 << 63)
    msr cntvoff_el2, x0
    isb
    eret
1:
    mov x0, #0x80000000
    tbz x20, #0, 1f
    orr x0, x0, #(1 << 4)          // HCR_EL2.IMO.
    orr x0, x0, #(1 << 7)          // HCR_EL2.VI.
1:
    msr hcr_el2, x0
    isb
    eret

print_hex:
    adr x1, output
    adr x2, digits
    mov x3, #60
1:
    lsr x4, x19, x3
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
digits: .ascii "0123456789abcdef"
.balign 8
exit_block: .quad 0x20026, 0

.data
output: .asciz "0000000000000000\n"
