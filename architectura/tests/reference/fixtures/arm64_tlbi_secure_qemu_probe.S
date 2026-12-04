// Two-PE Secure EL1&0 broadcast probe for QEMU virt with TrustZone enabled.
.arch armv8.4-a
.text
.global _start

.macro report name, value
    mov x19, \value
    .pushsection .rodata
.Lname\@:
    .asciz "\name="
    .popsection
    adr x1, .Lname\@
    mov x0, #4
    hlt #0xf000
    bl print_hex
.endm

_start:
    mrs x0, mpidr_el1
    and x27, x0, #0xff
    mov x0, #0x40100000
    ldr x23, [x0]                    // issuer EEL2, recipient EEL2, local, SMMU
    mrs x0, id_aa64pfr0_el1
    ubfx x25, x0, #36, #4            // SEL2
    lsr x0, x23, x27
    and x0, x0, #1
    cmp x25, #0
    csel x24, xzr, x0, eq
    mov x1, #1 << 10                 // SCR_EL3.RW, Secure
    orr x1, x1, x24, lsl #18         // EEL2
    msr scr_el3, x1
    isb
    mrs x0, scr_el3
    ubfx x24, x0, #18, #1
    cbz x24, 1f
    mov x0, #1 << 31                 // AArch64 lower EL, stage 2 disabled
    msr hcr_el2, x0
    msr vttbr_el2, xzr
1:
    adr x26, sync
    cbnz x27, receiver
    report "sel2", x25
    report "config", x23
    report "issuer.eel2", x24
    tbz x23, #3, 1f
    mov x0, #0x09050000
    ldr w0, [x0]                     // SMMU_IDR0
    report "smmu.idr0", x0
1:
    adr x8, l1
    ldr x9, =0x40000701              // 1 GiB identity block for RAM
    str x9, [x8, #8]
    adr x9, probe_l2
    orr x10, x9, #3
    str x10, [x8, #24]
    adr x22, probe_l3
    orr x10, x22, #3
    str x10, [x9]
    ldr x9, =0x40400703
    str x9, [x22]
    mov x9, #0x40400000
    mov x10, #0x55
    str x10, [x9]
    dsb ishst
    mov w9, #1
    stlr w9, [x26]
2:
    ldar w9, [x26]
    cmp w9, #2
    b.ne 2b
    str xzr, [x22]
    dsb ishst
    tbz x23, #2, 1f
    tlbi vmalle1
    b 2f
1:
    tlbi vmalle1is
2:
    dsb ish
    isb
    mov w9, #3
    stlr w9, [x26]
3:
    ldar w9, [x26]
    cmp w9, #4
    b.ne 3b
    ldr x22, [x26, #8]
    ldr x23, [x26, #16]
    ldr x24, [x26, #24]
    ldr x25, [x26, #32]
    report "receiver.warm", x22
    report "receiver.trap", x23
    report "receiver.value", x24
    report "receiver.eel2", x25
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

receiver:
1:
    ldar w0, [x26]
    cbz w0, 1b
    adr x8, l1
    msr ttbr0_el1, x8
    mov x0, #0xff
    msr mair_el1, x0
    ldr x0, =0x803520                // 4 KiB, 32-bit VA, TTBR1 disabled
    msr tcr_el1, x0
    adr x0, vectors
    msr vbar_el1, x0
    mrs x0, sctlr_el1
    orr x0, x0, #1
    msr sctlr_el1, x0
    adr x0, receiver_el1
    msr elr_el3, x0
    mov x0, #0x3c5                   // EL1h with DAIF masked
    msr spsr_el3, x0
    isb
    eret

receiver_el1:
    mov x21, #0xc0000000
    ldr x9, [x21]
    str x9, [x26, #8]
    str x24, [x26, #32]
    mov w9, #2
    stlr w9, [x26]
1:
    ldar w9, [x26]
    cmp w9, #3
    b.ne 1b
    isb
    mov x20, #0
    mov x9, #0
    ldr x9, [x21]
    stp x20, x9, [x26, #16]
    mov w9, #4
    stlr w9, [x26]
1:
    wfe
    b 1b

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    mrs x18, elr_el1
    mrs x20, esr_el1
    lsr x20, x20, #26
    add x20, x20, #1
    add x18, x18, #4
    msr elr_el1, x18
    eret

print_hex:
    adr x1, hex_buffer
    adr x2, hex_digits
    mov x3, #60
1:
    lsr x4, x19, x3
    and x4, x4, #0xf
    ldrb w4, [x2, x4]
    strb w4, [x1], #1
    subs x3, x3, #4
    b.pl 1b
    adr x1, hex_buffer
    mov x0, #4
    hlt #0xf000
    ret

.section .rodata
hex_digits:
    .ascii "0123456789abcdef"
.balign 8
exit_block:
    .quad 0x20026, 0

.data
hex_buffer:
    .asciz "0000000000000000\n"

.bss
.balign 64
sync:
    .skip 64
.balign 4096
l1:
    .skip 4096
probe_l2:
    .skip 4096
probe_l3:
    .skip 4096
