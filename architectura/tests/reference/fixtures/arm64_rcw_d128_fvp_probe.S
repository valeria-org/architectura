// Arm Base RevC 11.30, AArch64 at EL3, single PE. Link at 0x80200000.
.arch armv8.4-a
.text
.global _start

.equ rcwcaspal, 0x19e00d42      // RCWCASPAL X0, X1, X2, X3, [X10]
.equ msrr_ttbr0, 0xd5582000    // MSRR TTBR0_EL1, X0, X1
.equ mrrs_par, 0xd5787400      // MRRS PAR_EL1, X0, X1
.equ normal, 0x701            // Valid, AF, inner shareable, AttrIndx=0
.equ partial, 0x301           // Same descriptor with AF clear

.macro address target, label
    adrp \target, \label
    add \target, \target, :lo12:\label
.endm

.macro desc table, index, base, lowflags, skip, pi=0
    ldr x0, =\base
    mov x1, #\lowflags
    orr x0, x0, x1
    mov x1, #(\skip << 45)    // SKL is descriptor[110:109].
    .if \pi
    orr x1, x1, #(\pi << 51) // PIIndex is descriptor[118:115].
    .endif
    address x4, \table
    stp x0, x1, [x4, #(16 * \index)]
.endm

.macro say msg
    adr x1, \msg
    mov x0, #4
    hlt #0xf000
.endm

_start:
    mov x19, #0xa0
    address x0, vectors3
    msr vbar_el3, x0
    isb
    say boot_text
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne fail
    mrs x0, id_aa64pfr1_el1
    ubfx x0, x0, #48, #4
    cmp x0, #1
    b.ne fail
    mrs x0, S3_0_C0_C7_3     // ID_AA64MMFR3_EL1.D128
    ubfx x0, x0, #32, #4
    cbz x0, fail
    mrs x0, S3_0_C0_C6_2     // ID_AA64ISAR2_EL1.SYSREG_128
    ubfx x0, x0, #32, #4
    cbz x0, fail
    say id_text
    ldr x0, =0x0800ac4008000501   // Also permit reads from PIR_EL1 and PIRE0_EL1.
    msr scr_el3, x0
    mov x0, #0x80000000
    msr hcr_el2, x0               // AArch64 EL1, stage 2 disabled.
    ldr x0, =0x24000
    msr S3_4_C1_C2_2, x0          // HCRX_EL2.D128En and TCR2En.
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
    mov x19, #0xa1
    say el2_text
    desc s1_l1, 0, s1_l2, 1, 0
    desc s1_l2, 0, s1_l3, 1, 0
    desc s1_l3, 0, data_page, normal, 0
    // Use ordinary level-3 leaves for the high identity mapping. A failing
    // block descriptor must not make progress reporting itself inaccessible.
    desc s1_l1, 8, s1_high_l2, 1, 0
    desc s1_high_l2, 2, s1_high_l3, 1, 0
    address x4, s1_high_l3
    ldr x0, =0x80200000 | normal
    mov x5, #256
1:
    stp x0, xzr, [x4], #16
    add x0, x0, #4096
    subs x5, x5, #1
    b.ne 1b
    say tables_text
    address x0, data_page
    mov x1, #0x1234
    mov x2, #0x3456
    stp x1, x2, [x0, #0x40]
    address x0, s1_l1
    mov x1, #0
    .inst msrr_ttbr0
    say ttbr_text
    mov x0, #0xff
    msr mair_el1, x0
    mov x0, #0xc8e                // PIR index 0 RWX, 1 R, 2 RW. No overlays.
    msr S3_0_C10_C2_3, x0
    mov x0, #0x800                // PIRE0 index 2 R, other entries no access.
    msr S3_0_C10_C2_2, x0
    ldr x0, =0x0000000280903520
    msr tcr_el1, x0
    mov x0, #1 << 5
    msr S3_0_C2_C0_3, x0           // D128 forces stage-1 permission indirection.
    isb
    mrs x0, S3_0_C2_C0_3
    tbz x0, #5, fail
    say control_text
    mrs x0, sctlr_el1
    bic x0, x0, #(3 << 24)
    bic x0, x0, #(1 << 19)         // WXN clear for the executable identity map.
    orr x0, x0, #4
    orr x0, x0, #1
    msr sctlr_el1, x0
    dsb sy
    isb
    tlbi vmalle1is
    dsb sy
    isb
    say at_code_text
    address x25, worker_el1
    mov x23, x25
    at s1e1r, x25
    bl read_par
    say at_data_text
    mov x25, #0x40
    address x23, data_page
    at s1e1w, x25
    bl read_par
    say at_done_text
    mov x19, #0
    mov x20, #0
    b enter_el1

dispatch:
    cmp x19, #5
    b.eq passed
    address x0, s1_l3
    stp xzr, xzr, [x0]
    dsb sy
    tlbi vmalle1is
    dsb sy
    isb
    cmp x19, #1
    b.eq invalid_skip
    cmp x19, #2
    b.eq af_clear
    cmp x19, #3
    b.eq ap_readonly
    desc s1_l3, 0, data_page, normal, 0, 2
    ldr x20, =0x9600000f            // PAN denies the read before the write.
    b enter_el1

invalid_skip:
    desc s1_l3, 0, data_page, partial, 1
    ldr x20, =0x96000007            // Invalid effective L4, before AF.
    b enter_el1

af_clear:
    desc s1_l3, 0, data_page, partial, 0, 1
    ldr x20, =0x9600000b            // AF before write permission.
    b enter_el1

ap_readonly:
    desc s1_l3, 0, data_page, normal, 0, 1
    ldr x20, =0x9600004f            // Permission failure with WnR=1.

enter_el1:
    dsb sy
    isb
    tlbi vmalle1is
    dsb sy
    isb
    address x0, worker_el1
    msr elr_el2, x0
    mov x0, #0x3c5
    cmp x19, #4
    b.ne 1f
    orr x0, x0, #(1 << 22)         // PAN enabled for this pass.
1:
    msr spsr_el2, x0
    eret

worker_el1:
    say worker_text
    mov x0, #0x1234
    mov x1, #0x3456
    cbz x19, 1f
    mov x0, #0x4444                // The data compare would fail.
1:
    mov x2, #0x5678
    mov x3, #0x789a
    mov x10, #0x40
cas_pc:
    .inst rcwcaspal
    cbnz x20, fail
    cbnz x19, 2f
    mrs x11, nzcv
    mov x12, #0x20000000
    cmp x11, x12
    b.ne fail
    mov x11, #0x1234
    cmp x0, x11
    b.ne fail
    mov x11, #0x3456
    cmp x1, x11
    b.ne fail
    ldp x11, x12, [x10]
    cmp x11, x2
    b.ne fail
    cmp x12, x3
    b.ne fail
    b 3f
2:
    mov x11, #0x4444
    cmp x0, x11
    b.ne fail
3:
    hvc #0x55
    b fail

sync1:
    mrs x24, esr_el1
    mrs x12, far_el1
    mrs x28, elr_el1
    ldr x11, =0xfe0000ff
    and x11, x24, x11
    cmp x11, x20
    b.ne fail
    mrs x12, far_el1
    cmp x12, #0x40
    b.ne fail
    mrs x11, elr_el1
    adr x14, cas_pc
    cmp x11, x14
    b.ne fail
    add x11, x11, #4
    msr elr_el1, x11
    mov x20, #0
    eret

sync2:
    mrs x24, esr_el2
    mrs x12, far_el2
    mrs x28, elr_el2
    ldr x11, =0x5a000055
    cmp x11, x24
    b.ne fail
    cbnz x20, fail
    say case_text
    mov x0, x19
    bl print_hex
    add x19, x19, #1
    b dispatch

passed:
    address x0, data_page
    ldp x0, x1, [x0, #0x40]
    mov x2, #0x5678
    cmp x0, x2
    b.ne fail
    mov x2, #0x789a
    cmp x1, x2
    b.ne fail
    say pass_text
    adr x1, success_exit
    b exit

read_par:
    mov x29, x30
    isb
    .inst mrrs_par
    mov x26, x0
    mov x27, x1
    bl print_hex
    mov x0, x27
    bl print_hex
    tbnz x26, #0, fail
    tbz x27, #0, fail
    ubfx x13, x27, #12, #44
    cmp x13, x23, lsr #12
    b.ne fail
    ret x29

sync3:
    mrs x24, esr_el3
    mrs x12, far_el3
    mrs x28, elr_el3
fail:
    say fail_text
    mov x0, x19
    bl print_hex
    mov x0, x24
    bl print_hex
    mov x0, x12
    bl print_hex
    mov x0, x28
    bl print_hex
    adr x1, failure_exit
exit:
    mov x0, #0x20
    hlt #0xf000
    b .

print_hex:
    address x2, hex_buffer
    adr x3, digits
    mov x4, #60
1:
    lsr x5, x0, x4
    and x5, x5, #15
    ldrb w5, [x3, x5]
    strb w5, [x2], #1
    subs x4, x4, #4
    b.pl 1b
    address x1, hex_buffer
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
vectors vectors1, sync1
vectors vectors2, sync2
vectors vectors3, sync3
.ltorg

.balign 8
success_exit: .quad 0x20026, 0
failure_exit: .quad 0x20026, 1
pass_text:    .asciz "D128 RCW FVP passed: paired CAS and invalid SKL, AF, PIE, PAN aborts\n"
fail_text:    .asciz "D128 RCW FVP failure: phase, ESR, FAR, ELR\n"
boot_text:    .asciz "D128 FVP EL3 entry\n"
id_text:      .asciz "D128 FVP THE, D128 and SYSREG128 present\n"
el2_text:     .asciz "D128 FVP EL2 entry\n"
tables_text:  .asciz "D128 FVP descriptor RAM initialized\n"
ttbr_text:    .asciz "D128 FVP MSRR TTBR0_EL1 completed\n"
control_text: .asciz "D128 FVP TCR2_EL1.D128 reads enabled\n"
at_code_text: .asciz "D128 FVP AT S1E1R high code PAR low/high\n"
at_data_text: .asciz "D128 FVP AT S1E1W data PAR low/high\n"
at_done_text: .asciz "D128 FVP both D128 preflights succeeded\n"
worker_text:  .asciz "D128 FVP EL1 entry before paired CAS\n"
case_text:    .asciz "D128 FVP completed case\n"
digits:       .ascii "0123456789abcdef"

.data
hex_buffer: .ascii "0000000000000000\n\0"
.balign 4096
s1_l1:       .zero 4096
s1_l2:       .zero 4096
s1_l3:       .zero 4096
s1_high_l2:  .zero 4096
s1_high_l3:  .zero 4096
data_page:   .zero 4096
