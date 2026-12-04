// Two EL1 PEs sharing a 4 KiB stage-1 translation table on QEMU virt.
.arch armv8-a
.text
.global _start

.equ rounds, 64
.equ target_va, 0x100000
.equ first_pa, 0x40a00000
.equ second_pa, 0x40a01000
.equ control_pa, 0x40a02000

.macro wait_for address, expected
.Lwait\@:
    ldar w9, [\address]
    cmp w9, \expected
    b.lo .Lwait\@                 // Acknowledgments can already name the next phase.
.endm

_start:
    adr x0, l1
    adr x1, l2
    orr x1, x1, #3
    str x1, [x0]
    ldr x1, =0x40000701           // Identity-mapped Normal, Inner Shareable RAM.
    str x1, [x0, #8]
    adr x0, l2
    adr x1, l3
    orr x1, x1, #3
    str x1, [x0]
    adr x0, l3
    ldr x24, =(first_pa | 0x703)
    ldr x23, =(second_pa | 0x703)
    str x24, [x0, #2048]
    ldr x1, =(control_pa | 0x703)
    str x1, [x0, #2056]
    ldr x0, =first_pa
    mov x1, #0x111
    str x1, [x0]
    ldr x0, =second_pa
    mov x1, #0x222
    str x1, [x0]
    ldr x0, =control_pa
    mov x1, #0x333
    str x1, [x0]
    dsb sy
    bl enable_el1_translation

    ldr x0, =0xc4000003           // PSCI CPU_ON.
    mov x1, #1
    adr x2, secondary
    mov x3, #0
    hvc #0
    cbnz x0, unexpected
    mov x19, #rounds
    mov w20, #1
    mov x21, #(target_va >> 12)
    adr x22, l3
    add x22, x22, #2048
    adr x26, writer_phase
    adr x27, reader_phase

writer_round:
    wait_for x27, w20              // PE1 has read the old mapping.

    str xzr, [x22]                 // Break.
    dsb ishst
    tlbi vaae1is, x21
    dsb ish
    isb
    add w20, w20, #1
    stlr w20, [x26]
    wait_for x27, w20              // PE1 has probed the invalid descriptor.

    str x23, [x22]                 // Make.
    dsb ishst
    add w20, w20, #1
    stlr w20, [x26]
    wait_for x27, w20              // PE1 has read the remapped backing.

    mov x9, x23
    mov x23, x24
    mov x24, x9
    add w20, w20, #1
    subs x19, x19, #1
    b.ne writer_round

    adr x1, passed
    mov x0, #4
    hlt #0xf000
    adr x1, exit_success
    b exit

secondary:
    bl enable_el1_translation
    mov x19, #rounds
    mov w20, #1
    mov x22, #target_va
    mov x23, #0x222
    mov x24, #0x111
    mov x25, #0x333
    adr x26, writer_phase
    adr x27, reader_phase

reader_round:
    ldr x9, [x22]
    cmp x9, x24
    b.ne unexpected
    stlr w20, [x27]
    add w20, w20, #1
    wait_for x26, w20
    isb

    mov x17, #1
    mov x15, #0
    mov x9, #0x7e
observe_break:
    ldr x9, [x22]
    mov x17, #0
    cmp x9, #0x7e
    b.ne unexpected
    lsr x10, x15, #26
    cmp x10, #0x25                // Data abort at current EL.
    b.ne unexpected
    and x10, x15, #0x3f
    cmp x10, #7                   // Level-3 translation fault.
    b.ne unexpected
    cmp x16, x22                  // FAR_EL1 names the probed VA.
    b.ne unexpected
    ldr x9, [x22, #4096]          // Neighbor still maps its original backing.
    cmp x9, x25
    b.ne unexpected
    stlr w20, [x27]
    add w20, w20, #1
    wait_for x26, w20
    isb

    ldr x9, [x22]
    cmp x9, x23
    b.ne unexpected
    stlr w20, [x27]
    mov x9, x23
    mov x23, x24
    mov x24, x9
    add w20, w20, #1
    subs x19, x19, #1
    b.ne reader_round
1:
    wfe
    b 1b

enable_el1_translation:
    mov x17, #0
    adr x0, vectors
    msr vbar_el1, x0
    adr x0, l1
    msr ttbr0_el1, x0
    mov x0, #0xff
    msr mair_el1, x0
    ldr x0, =0x803520             // 32-bit lower VA, 4 KiB, EPD1.
    msr tcr_el1, x0
    isb
    mrs x0, sctlr_el1
    orr x0, x0, #1                // Enable stage 1.
    orr x0, x0, #4                // Enable the data cache.
    msr sctlr_el1, x0
    isb
    ret

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    cbz x17, unexpected
    mrs x11, elr_el1
    adr x12, observe_break
    cmp x11, x12
    b.ne unexpected
    mrs x15, esr_el1
    mrs x16, far_el1
    add x11, x11, #4
    msr elr_el1, x11
    eret

unexpected:
    adr x1, failed
    mov x0, #4
    hlt #0xf000
    adr x1, exit_failure
exit:
    mov x0, #0x20
    hlt #0xf000

.section .rodata
passed: .asciz "tlbi-break-before-make: old=64 break=64 neighbor=64 new=64\n"
failed: .asciz "tlbi-break-before-make: unexpected result\n"
.balign 8
exit_success: .quad 0x20026, 0
exit_failure: .quad 0x20026, 1

.bss
.balign 4096
l1: .skip 4096
l2: .skip 4096
l3: .skip 4096
.balign 64
writer_phase: .skip 64
reader_phase: .skip 64
