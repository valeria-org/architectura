// Scalar EL1 PAuth with explicitly initialized keys and translation controls.
.arch armv8.3-a
.text
.global _start

.macro key high, low, index
    mov x0, #(0x9000 + \index)
    msr \high, x0
    mov x0, #(0x1000 + \index)
    msr \low, x0
.endm

.macro sample mnemonic, address, operands
    ldr x8, =\address
    \mnemonic x8, \operands
    bl report
.endm

.equ address, 0x0000123456789abc
.equ tagged,  0xab00123456789abc

_start:
    adr x0, vectors
    msr vbar_el1, x0
    ldr x0, =0x0000000080100010 // Two 48-bit 4 KiB ranges.
    msr tcr_el1, x0
    mrs x0, sctlr_el1
    orr x0, x0, #(3 << 30) // EnIA, EnIB.
    orr x0, x0, #(1 << 27) // EnDA.
    orr x0, x0, #(1 << 13) // EnDB.
    msr sctlr_el1, x0
    key APIAKeyHi_EL1, APIAKeyLo_EL1, 0
    key APIBKeyHi_EL1, APIBKeyLo_EL1, 1
    key APDAKeyHi_EL1, APDAKeyLo_EL1, 2
    key APDBKeyHi_EL1, APDBKeyLo_EL1, 3
    key APGAKeyHi_EL1, APGAKeyLo_EL1, 4
    isb

    mrs x8, id_aa64isar1_el1
    ubfx x8, x8, #4, #4
    cbnz x8, 1f
    mrs x8, id_aa64isar2_el1
    ubfx x8, x8, #12, #4
1:
    cbz x8, unexpected
    mov x18, x8
    bl report
    ldr x9, =0x000123456789abcd
    sample pacia, address, x9
    sample pacib, address, x9
    sample pacda, address, x9
    sample pacdb, address, x9
    ldr x8, =address
    pacga x8, x8, x9
    bl report

    ldr x0, =0x0008002080100010 // TBI0 + TBID0 preserve a data tag only.
    msr tcr_el1, x0
    isb
    sample pacda, tagged, x9
    sample pacia, address, x9
    ldr x8, =(tagged | 0x003e000000000000)
    xpacd x8
    bl report

    ldr x8, =tagged
    pacdb x8, x9
    autdb x8, x9
    ldr x10, =tagged
    cmp x8, x10
    b.ne unexpected
    cmp x18, #4         // FEAT_FPAC or later.
    b.lo passed
    pacdb x8, x9
    eor x8, x8, #(1 << 48)
    mov x17, x8
    mov x19, #-1
    adr x16, auth_failure_instruction
auth_failure_instruction:
    autdb x8, x9
    cmp x8, x17
    b.ne unexpected
    ldr x10, =0x72000003
    cmp x19, x10
    b.ne unexpected
    mov x8, x19
    bl report

passed:
    adr x1, success_exit
    b exit

report:
    adr x1, record
    add x2, x1, #6
    mov x3, #16
    mov x4, x8
2:
    lsr x5, x4, #60
    add x6, x5, #'0'
    add x7, x5, #('a' - 10)
    cmp x5, #9
    csel x5, x6, x7, ls
    strb w5, [x2], #1
    lsl x4, x4, #4
    subs x3, x3, #1
    b.ne 2b
    mov x0, #4
    hlt #0xf000
    ret

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    mrs x10, elr_el1
    cmp x10, x16
    b.ne unexpected
    mrs x19, esr_el1
    add x10, x10, #4
    msr elr_el1, x10
    eret

unexpected:
    adr x1, failure
    mov x0, #4
    hlt #0xf000
    adr x1, failed_exit
exit:
    mov x0, #0x20
    hlt #0xf000

.section .rodata
failure: .asciz "pauth: unexpected result\n"
.balign 8
success_exit: .quad 0x20026, 0
failed_exit: .quad 0x20026, 1

.data
record: .asciz "pauth 0000000000000000\n"
