// Arm Base RevC 11.30, AArch64 at EL3, single PE. Link at 0x80200000.
.arch armv8.4-a
.text
.global _start

.equ rcwcasal, 0x19e00942       // X0 compare/result, X2 new, X10 VA
.equ s1_normal_block, 0x701   // Normal WB, inner shareable, AF, block
.equ s1_normal_page, 0x703
.equ s2_normal_block, 0x7fd   // Normal WB, inner shareable, AF, S2AP=11
.equ s2_normal_page, 0x7ff
.equ s2_read_page, 0x77f
.equ s2_write_page, 0x7bf
.equ s2_device_read_page, 0x743

.macro address target, label
    adrp \target, \label
    add \target, \target, :lo12:\label
.endm

.macro descriptor table, index, base, flags
    ldr x0, =\base
    mov x1, #\flags
    orr x0, x0, x1
    address x1, \table
    str x0, [x1, #(8 * \index)]
.endm


.macro break_s2 index
    address x0, s2_low_l3
    str xzr, [x0, #(8 * \index)]
    dsb sy
    tlbi vmalls12e1is
    dsb sy
    isb
.endm
.macro say msg
    adr x1, \msg
    mov x0, #4
    hlt #0xf000
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne fail
    address x0, vectors3
    msr vbar_el3, x0
    mrs x0, id_aa64pfr1_el1
    ubfx x0, x0, #48, #4
    cmp x0, #1
    b.ne fail
    ldr x0, =0x08008c4008000501   // NS, HCE, RW, HXEn, and TCR2En.
    msr scr_el3, x0
    ldr x0, =0x80000000
    msr hcr_el2, x0                // VM remains off during setup.
    address x0, vectors2
    msr vbar_el2, x0
    address x0, vectors1
    msr vbar_el1, x0
    address x0, start_el2
    msr elr_el3, x0
    mov x0, #0x3c9
    msr spsr_el3, x0
    eret

start_el2:
    descriptor s1_l1, 0, s1_low_l2, 3
    descriptor s1_low_l2, 0, 0x7000, 3
    descriptor s1_low_l3, 0, 0x8000, s1_normal_page
    descriptor s1_l1, 2, s1_high_l2, 3
    descriptor s1_high_l2, 1, 0x80200000, s1_normal_block

    descriptor s2_l1, 0, s2_low_l2, 3
    descriptor s2_low_l2, 0, s2_low_l3, 3
    descriptor s2_low_l3, 7, s1_low_l3, s2_read_page
    descriptor s2_low_l3, 8, data_page, s2_normal_page
    descriptor s2_l1, 2, s2_high_l2, 3
    descriptor s2_high_l2, 1, 0x80200000, s2_normal_block

    address x0, data_page
    mov x1, #0x1234
    str x1, [x0, #0x48]
    address x0, s1_l1
    msr ttbr0_el1, x0
    mov x0, #0xff
    msr mair_el1, x0
    ldr x0, =0x0000000280903520    // 32-bit lower VA, 40-bit IPA, EPD1.
    msr tcr_el1, x0
    msr S3_0_C2_C0_3, xzr         // TCR2_EL1.D128, PIE, and other features off.
    mrs x0, sctlr_el1
    bic x0, x0, #(3 << 24)        // Little-endian descriptors and data.
    orr x0, x0, #4
    orr x0, x0, #1
    msr sctlr_el1, x0
    address x0, s2_l1
    msr vttbr_el2, x0
    ldr x0, =0x80023560            // 32-bit IPA, level 1, 40-bit PA, 4KiB.
    msr vtcr_el2, x0
    ldr x0, =0x80000005            // RW, PTW, and VM.
    msr hcr_el2, x0
    mov x19, #0                    // Case.
    mov x20, #0                    // Expected ESR subset.
    mov x21, #0                    // Expected HPFAR FIPA, as a page number.

dispatch:
    cmp x19, #1
    b.eq s2_readonly
    cmp x19, #2
    b.eq s2_writeonly
    cmp x19, #3
    b.eq s2_ptw
    cmp x19, #4
    b.eq passed
    b enter_el1

s2_readonly:
    break_s2 8
    descriptor s2_low_l3, 8, data_page, s2_read_page
    ldr x20, =0x9200004f            // EL2 Data Abort: write fault, level 3.
    mov x21, #8
    b enter_el1

s2_writeonly:
    break_s2 8
    descriptor s2_low_l3, 8, data_page, s2_write_page
    ldr x20, =0x9200000f            // EL2 Data Abort: read fault, level 3.
    mov x21, #8
    b enter_el1

s2_ptw:
    break_s2 8
    break_s2 7
    descriptor s2_low_l3, 8, data_page, s2_normal_page
    descriptor s2_low_l3, 7, s1_low_l3, s2_device_read_page
    ldr x20, =0x9200008f            // EL2 Data Abort: S1PTW, level 3.
    mov x21, #7

enter_el1:
    dsb sy
    isb
    tlbi vmalls12e1is
    dsb sy
    isb
    address x0, worker_el1
    msr elr_el2, x0
    mov x0, #0x3c5
    msr spsr_el2, x0
    eret

worker_el1:
    mov x0, #0x1234
    cbz x19, 1f
    mov x0, #0x2222               // Fault admission precedes failed comparison.
1:
    mov x2, #0x5678
    mov x10, #0x48
cas_pc:
    .inst rcwcasal
    cbnz x20, fail
    cbnz x19, 2f
    mrs x11, nzcv
    mov x14, #0x20000000
    cmp x11, x14
    b.ne fail
    mov x11, #0x1234
    cmp x0, x11
    b.ne fail
    ldr x11, [x10]
    cmp x11, x2
    b.ne fail
    b 3f
2:
    mov x11, #0x2222
    cmp x0, x11
    b.ne fail
3:
    hvc #0x55
    b fail

sync2:
    mrs x24, esr_el2
    ldr x11, =0x5a000055
    cmp x24, x11                 // HVC, no pending abort.
    b.eq next_case
    ldr x11, =0xfe0000ff
    and x11, x24, x11
    cmp x11, x20
    b.ne fail
    mrs x12, far_el2
    cmp x12, #0x48
    b.ne fail
    mrs x13, hpfar_el2
    ubfx x13, x13, #4, #36
    cmp x13, x21
    b.ne fail
    mrs x11, elr_el2
    adr x14, cas_pc
    cmp x11, x14
    b.ne fail
    add x11, x11, #4
    msr elr_el2, x11
    mov x20, #0
    eret

next_case:
    cbnz x20, fail
    add x19, x19, #1
    b dispatch

passed:
    address x0, data_page
    ldr x0, [x0, #0x48]
    mov x1, #0x5678
    cmp x0, x1
    b.ne fail
    say pass_text
    adr x1, success_exit
    b exit

fail:
    say fail_text
    ldr x0, =0xdead0000
    orr x0, x0, x19
    bl print_hex
    mov x0, x24
    bl print_hex
    mov x0, x12
    bl print_hex
    mov x0, x13
    bl print_hex
    adr x1, failure_exit
exit:
    mov x0, #0x20
    hlt #0xf000
    b .

print_hex:
    adr x2, hex_buffer
    adr x3, digits
    mov x4, #60
1:
    lsr x5, x0, x4
    and x5, x5, #15
    ldrb w5, [x3, x5]
    strb w5, [x2], #1
    subs x4, x4, #4
    b.pl 1b
    adr x1, hex_buffer
    mov x0, #4
    hlt #0xf000
    ret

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
vectors vectors1, fail
vectors vectors2, sync2
vectors vectors3, fail
.ltorg

.balign 8
success_exit: .quad 0x20026, 0
failure_exit: .quad 0x20026, 1
pass_text:    .asciz "RCW FVP passed: translated CAS, S2 WnR 1/0, S1PTW, FAR and HPFAR\n"
fail_text:    .asciz "RCW FVP translation failed: case, ESR, FAR, HPFAR page\n"
digits:       .ascii "0123456789abcdef"

.data
hex_buffer: .ascii "0000000000000000\n\0"
.balign 4096
s1_l1:       .zero 4096
s1_low_l2:   .zero 4096
s1_low_l3:   .zero 4096
s1_high_l2:  .zero 4096
s2_l1:       .zero 4096
s2_low_l2:   .zero 4096
s2_low_l3:   .zero 4096
s2_high_l2:  .zero 4096
data_page:   .zero 4096
