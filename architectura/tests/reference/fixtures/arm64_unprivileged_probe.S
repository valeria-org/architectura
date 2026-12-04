// Stage 1 permission observations for A64 LDTR/STTR at EL1 and EL2.
.arch armv9.4-a
.text
.global _start

.macro report reg
    mov x19, \reg
    bl print_hex
.endm

.macro record reg
    .ifdef NATIVE_NV
    cmp x24, #4
    b.ne .Lreport\@
    str \reg, [x11], #8
    b .Ldone\@
.Lreport\@:
    .endif
    report \reg
.Ldone\@:
.endm

.macro el1_case mode, control
    mov x24, #\mode
    ldr x8, =(0x3c5 | (\control))
    bl run_el1
.endm

_start:
    mrs x8, CurrentEL
    cmp x8, #12
    b.ne start_el2
    mov x8, #0x501
    .ifdef NATIVE_CPA
    orr x8, x8, #(1 << 44)       // SCR_EL3.SCTLR2En
    orr x8, x8, #(1 << 38)       // SCR_EL3.HXEn
    .endif
    msr scr_el3, x8
    adr x8, start_el2
    msr elr_el3, x8
    mov x8, #0x3c9
    msr spsr_el3, x8
    eret

start_el2:
    adr x8, el2_vectors
    msr vbar_el2, x8
    mov x8, #1 << 31
    msr hcr_el2, x8
    isb

    adr x9, _start
    lsr x10, x9, #30
    adr x11, l1_code
    orr x11, x11, #3
    adr x12, l1
    str x11, [x12, x10, lsl #3]
    adr x11, l1_data
    orr x11, x11, #3
    str x11, [x12]
    lsr x10, x9, #21
    and x10, x10, #511
    lsr x9, x9, #21
    lsl x9, x9, #21
    mov x11, #0x701              // Access flag, Normal, inner-shareable, block
    orr x11, x9, x11
    adr x12, l1_code
    str x11, [x12, x10, lsl #3]

    add x9, x9, #(1 << 21)
    ldr x20, =0x8877665544332280
    str x20, [x9]
    adr x10, l1_data
    mov x11, #0x701
    orr x11, x11, x9
    mov x12, #1
1:
    str x11, [x10, x12, lsl #3]
    add x11, x11, #64             // AP[2:1]
    add x12, x12, #1
    cmp x12, #5
    b.ne 1b
    dsb sy

    mrs x9, id_aa64mmfr2_el1
    ubfx x26, x9, #4, #4         // UAO
    ubfx x18, x9, #24, #4        // NV
    mrs x9, id_aa64mmfr1_el1
    ubfx x27, x9, #8, #4         // VH
    ubfx x29, x9, #20, #4        // PAN
    report x26
    report x27
    report x29
    report x18

    adr x9, l1
    msr ttbr0_el1, x9
    mov x9, #0xff
    msr mair_el1, x9
    ldr x9, =0x803520            // 32-bit VA, 4 KiB, TTBR1 disabled
    msr tcr_el1, x9
    adr x9, el1_vectors
    msr vbar_el1, x9
    mrs x9, sctlr_el1
    bic x9, x9, #(1 << 25)
    orr x9, x9, #1               // M
    orr x9, x9, #8               // SA
    msr sctlr_el1, x9
    isb
    el1_case 0, 0
    cbz x26, 2f
    el1_case 1, (1 << 23)        // UAO
2:
    cbz x29, 3f
    el1_case 2, (1 << 22)        // PAN with UAO clear
    cbz x26, 3f
    el1_case 3, (3 << 22)        // PAN with UAO set
3:
    .ifdef NATIVE_NV
    cbz x18, 4f
    mov x8, #1 << 31
    orr x8, x8, #(3 << 42)      // NV and NV1
    msr hcr_el2, x8
    isb
    adr x11, nv_records
    el1_case 4, 0
    mov x8, #1 << 31
    msr hcr_el2, x8
    isb
    adr x12, nv_records
6:
    ldr x8, [x12], #8
    report x8
    cmp x12, x11
    b.lo 6b
4:
    .endif
    .ifdef NATIVE_CPA
    mrs x8, ID_AA64ISAR3_EL1
    and x8, x8, #15
    cmp x8, #2
    b.ne 8f
    mov x8, #1 << 15             // HCRX_EL2.SCTLR2En
    msr hcrx_el2, x8
    isb
    mov x10, #0
7:
    lsl x8, x10, #9
    msr sctlr2_el1, x8
    isb
    el1_case 8, 0
    cbz x26, 6f
    el1_case 9, (1 << 23)
6:
    add x10, x10, #1
    cmp x10, #4
    b.ne 7b
8:
    .endif

    mov x24, #5
    mov x8, #1 << 31             // Non-host EL2
    bl configure_el2
    bl cases
    cbz x27, finish
    mov x24, #6
    mov x8, #1 << 31
    orr x8, x8, #(1 << 34)       // E2H
    orr x8, x8, #(1 << 27)       // TGE
    bl configure_el2
    bl cases
    cbz x26, finish
    mov x24, #7
    msr uao, #1
    bl cases
    msr uao, #0
finish:
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000

// Set up the execution regime while keeping the code identity mapped.
configure_el2:
    mrs x9, sctlr_el2
    bic x9, x9, #1
    msr sctlr_el2, x9
    isb
    msr hcr_el2, x8
    isb
    adr x9, l1
    msr ttbr0_el2, x9
    mov x9, #0xff
    msr mair_el2, x9
    ldr x9, =0x80803520
    msr tcr_el2, x9
    tlbi alle2
    dsb sy
    isb
    mrs x9, sctlr_el2
    bic x9, x9, #(1 << 25)
    orr x9, x9, #1
    orr x9, x9, #8
    msr sctlr_el2, x9
    isb
    ret

run_el1:
    msr spsr_el2, x8
    adr x8, el1_cases
    msr elr_el2, x8
    mov x28, x30
    eret
el1_cases:
    .ifdef NATIVE_NV
    cmp x24, #4
    b.eq nv_case
    .endif
    .ifdef NATIVE_CPA
    cmp x24, #8
    b.hs cpa_case
    .endif
    bl cases
    hvc #0

.ifdef NATIVE_NV
nv_case:
    mov x13, #0x200000
    add x13, x13, #8
    mov x21, xzr
    mov x25, xzr
    mov x14, #0x9999
    ldtr x14, [x13, #-8]
    mov x22, x21
    mov x16, x25
    mov x21, xzr
    mov x25, xzr
    sttr x20, [x13, #-8]
    record x24
    record xzr
    record x22
    record x16
    record x14
    record x21
    record x25
    hvc #0
.endif

.ifdef NATIVE_CPA
cpa_case:
    ldr x13, =0x20fffffffffffff8
    mov x21, xzr
    mov x25, xzr
    mov x14, #0x9999
    ldtr x14, [x13, #8]
    mov x22, x21
    mov x16, x25
    mov x21, xzr
    mov x25, xzr
    sttr x20, [x13, #8]
    report x24
    report x10
    report x22
    report x16
    report x14
    report x21
    report x25
    hvc #0
.endif

cases:
    mov x15, x30
    mov x23, #0
1:
    add x12, x23, #1
    lsl x12, x12, #21
    add x13, x12, #8
    mov x21, xzr
    mov x25, xzr
    mov x14, #0x9999
    ldtr x14, [x13, #-8]
    mov x22, x21
    mov x16, x25
    mov x21, xzr
    mov x25, xzr
    sttr x20, [x13, #-8]
    record x24
    record x23
    record x22
    record x16
    record x14
    record x21
    record x25
    add x23, x23, #1
    cmp x23, #4
    b.ne 1b

    // The address is aligned; only the original SP is misaligned.
    mov x17, sp
    mov x12, #0x400000
    add x12, x12, #1
    mov sp, x12
    mov x21, xzr
    mov x25, xzr
    mov x14, #0x9999
    ldtr x14, [sp, #-1]
    mov x22, x21
    mov x16, x25
    mov x21, xzr
    mov x25, xzr
    sttr x20, [sp, #-1]
    mov sp, x17
    record x24
    record x23
    record x22
    record x16
    record x14
    record x21
    record x25
    ret x15

.macro vectors label, handler
    .balign 2048
\label:
    .rept 16
    b \handler
    .balign 128
    .endr
.endm
vectors el1_vectors, el1_fault
el1_fault:
    mrs x21, esr_el1
    mrs x25, far_el1
    mrs x1, elr_el1
    add x1, x1, #4
    msr elr_el1, x1
    eret

vectors el2_vectors, el2_fault
el2_fault:
    mrs x21, esr_el2
    lsr x1, x21, #26
    cmp x1, #0x16
    b.eq 1f
    mrs x25, far_el2
    mrs x1, elr_el2
    add x1, x1, #4
    msr elr_el2, x1
    eret
1:
    mov x1, #0x3c9
    msr spsr_el2, x1
    msr elr_el2, x28
    eret

print_hex:
    adr x1, hex_buffer
    adr x2, hex_digits
    mov x3, #60
1:
    lsr x4, x19, x3
    and x4, x4, #15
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
.balign 8
nv_records:
    .zero 280
.balign 4096
l1:
    .zero 4096
l1_code:
    .zero 4096
l1_data:
    .zero 4096
