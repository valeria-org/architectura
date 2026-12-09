// QEMU virt EL1 bare metal with one unguarded and one guarded 2 MiB block.
// Link at 0x40200000 and run with -cpu max. Cortex-A53 exercises hint NOPs.
.arch armv8.5-a
.text
.global _start

.equ far_sentinel, 0x1234
.equ esr_bti, 0x36000000
.equ esr_brk, 0xf2000091
.equ esr_alignment, 0x8a000000
.equ bti_c, 0xd503245f
.equ bti_j, 0xd503249f
.equ bti_jc, 0xd50324df

// Each target, successful or exceptional, returns to x22. The handler
// verifies the complete ESR and preferred ELR, then erets to that label.
.macro probe source, target, syndrome=0
    mov x0, #far_sentinel
    msr far_el1, x0
    ldr x20, =\target
    adr x22, .Lreturn\@
    ldr x23, =\syndrome
    mov x24, #0
    b \source
.Lreturn\@:
    mov x0, #1
    cmp x24, x0
    b.ne unexpected
.endm

_start:
    mrs x0, CurrentEL
    cmp x0, #4
    b.ne unexpected
    msr daifset, #15
    mrs x0, id_aa64pfr1_el1
    and x0, x0, #15
    cbz x0, absent
    adr x0, vectors
    msr vbar_el1, x0

    ldr x0, =l1_table
    ldr x1, =l2_table
    orr x1, x1, #3
    str x1, [x0, #8]           // VA 0x40000000..0x7fffffff uses L2.
    msr ttbr0_el1, x0

    ldr x0, =l2_table
    ldr x1, =0x40200701        // L2 block, normal memory, AF, inner-shareable.
    str x1, [x0, #8]           // Unguarded code and vectors.
    ldr x1, =0x4000040400701  // The next block has GP in bit 50.
    str x1, [x0, #16]
    mov x0, #0xff
    msr mair_el1, x0
    ldr x0, =0x100803519       // 39-bit VA, 4 KiB, EPD1, 36-bit PA.
    msr tcr_el1, x0
    dsb sy
    isb
    mrs x0, sctlr_el1
    bic x0, x0, #(3 << 30)    // Leave PAC key A/B hint execution disabled.
    bic x0, x0, #(1 << 36)    // Permit implicit PAC landing from BTYPE=3.
    orr x0, x0, #1
    msr sctlr_el1, x0
    isb
    mov x0, #far_sentinel
    msr far_el1, x0

    // BR on an unguarded page sets BTYPE 01, as do guarded BR X16/X17.
    probe unguarded_br, target_c
    probe unguarded_br, target_j
    probe unguarded_br, target_plain, (esr_bti | 1)
    probe guarded_br16, target_c
    probe guarded_br17, target_j

    // Other BR in a guarded page sets BTYPE 11. BLR sets 10 and RET
    // sets 00, even when its destination is guarded.
    probe guarded_br, target_j
    probe guarded_br, target_c, (esr_bti | 3)
    probe guarded_blr, target_c
    probe guarded_blr, target_j, (esr_bti | 2)
    probe guarded_ret, target_plain
    probe guarded_br, target_jc
    probe guarded_blr, target_bare, (esr_bti | 2)
    probe guarded_br, target_undefined, (esr_bti | 3)
    probe guarded_br, target_brk, esr_brk
    probe guarded_br, target_plain+2, esr_alignment

    probe guarded_br, target_paciasp
    probe guarded_br, target_pacibsp
    mrs x0, sctlr_el1
    orr x0, x0, #(1 << 36)
    msr sctlr_el1, x0
    isb
    probe guarded_br, target_paciasp, (esr_bti | 3)
    probe guarded_br, target_pacibsp, (esr_bti | 3)
    probe guarded_blr, target_paciasp

    adr x1, success_message
    b report

absent:
    .inst 0xd503241f
    .inst bti_c
    .inst bti_j
    .inst bti_jc
    adr x1, absent_message
    b report

unguarded_br:
    br x20

.balign 2048
vectors:
    .rept 4
    b unexpected
    .balign 128
    .endr
    b synchronous
    .balign 128
    .rept 11
    b unexpected
    .balign 128
    .endr

synchronous:
    mrs x0, esr_el1
    cmp x0, x23
    b.ne unexpected
    cbz x23, unexpected
    mrs x0, elr_el1
    cmp x0, x20
    b.ne unexpected
    mrs x1, spsr_el1
    lsr x0, x23, #26
    cmp x0, #0xd
    b.ne 1f
    ubfx x0, x1, #10, #2
    and x2, x23, #3
    cmp x0, x2
    b.ne unexpected
    mrs x0, far_el1
    mov x2, #far_sentinel
    cmp x0, x2
    b.ne unexpected
1:
    bic x1, x1, #(3 << 10)
    msr spsr_el1, x1
    msr elr_el1, x22
    mov x24, #1
    eret

report:
    mov x0, #4
    hlt #0xf000
    adr x1, success_exit
    b finish

unexpected:
    adr x1, failure_message
    mov x0, #4
    hlt #0xf000
    adr x1, failure_exit
finish:
    mov x0, #0x20
    hlt #0xf000
    b .

.balign 8
success_exit: .quad 0x20026, 0
failure_exit: .quad 0x20026, 1
success_message: .asciz "BTI QEMU: guarded branches, PAC, priority, ESR and ELR passed\n"
absent_message: .asciz "BTI QEMU: feature-absent hints retired\n"
failure_message: .asciz "BTI QEMU: unexpected landing, syndrome or saved state\n"
.ltorg

// Link address 0x40400000, in the guarded block.
.balign 2097152
guarded_br:
    br x20
guarded_br16:
    mov x16, x20
    br x16
guarded_br17:
    mov x17, x20
    br x17
guarded_blr:
    blr x20
    b unexpected
guarded_ret:
    ret x20

target_c:
    .inst bti_c
    b landed
target_j:
    .inst bti_j
    b landed
target_jc:
    .inst bti_jc
    b landed
target_bare:
    .inst 0xd503241f
    b landed
target_plain:
    nop
    b landed
target_undefined:
    .inst 0xffffffff
    b unexpected
target_brk:
    brk #0x91
    b unexpected
target_paciasp:
    .inst 0xd503233f
    b landed
target_pacibsp:
    .inst 0xd503237f
    b landed
landed:
    cbz x23, 1f
    b unexpected
1:
    mov x24, #1
    br x22

.bss
.balign 4096
l1_table: .skip 4096
l2_table: .skip 4096
