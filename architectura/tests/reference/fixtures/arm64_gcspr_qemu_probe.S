// EL1 direct and EL0 checked access, plus EL2 VHE aliases on a second boot.
.arch armv8.2-a
.text
.global _start

.equ gcspr0, 0xd51b2520
.equ gcspr1, 0xd5182520
.equ gcspr2, 0xd51c2520
.equ gcspr12, 0xd51d2520
.equ read, 0x200000

.macro equivalent rt, expected
    cmp x\rt, \expected
    b.ne unexpected
.endm

_start:
    mrs x0, id_aa64pfr1_el1
    ubfx x0, x0, #44, #4
    cbz x0, unexpected
    mrs x0, CurrentEL
    cmp x0, #8
    b.eq host_el2
    cmp x0, #4
    b.ne unexpected
    adr x0, vectors
    msr vbar_el1, x0
    adr x0, stack_top
    mov sp, x0
    isb

    ldr x9, =0xab00000000123407
    and x20, x9, #~7
    .inst (gcspr1 | 9)
    .inst (gcspr1 | read | 10)
    equivalent 10, x20
    .inst (gcspr0 | 9)
    .inst (gcspr0 | read | 10)
    equivalent 10, x20
    .inst (gcspr1 | 31)
    .inst (gcspr1 | read | 10)
    cbnz x10, unexpected

    mov x0, #(1 << 10)        // GCSCRE0_EL1.nTR=1.
    msr S3_0_C2_C5_2, x0
    adr x0, user
    msr elr_el1, x0
    msr spsr_el1, xzr
    isb
    eret

user:
    .inst (gcspr0 | read | 10)
    equivalent 10, x20
    mov x25, #1
    .inst (gcspr1 | read | 9) // GCSPR_EL1 is not an EL0 register.
    mov x25, #2
    .inst (gcspr0 | 9)        // EL0 may read GCSPR_EL0 but cannot write it.
    mov x25, #3
    svc #0
    mov x25, #4
    .inst (gcspr0 | read | 31) // XZR destination still incurs the trap.
    mov x25, #5
    svc #0
    b unexpected

host_el2:
    mrs x0, id_aa64mmfr1_el1
    ubfx x0, x0, #8, #4
    cbz x0, unexpected
    mov x0, #(1 << 34)         // HCR_EL2.E2H=1.
    orr x0, x0, #(1 << 31)
    msr hcr_el2, x0
    isb
    mov x9, #0x1217
    .inst (gcspr12 | 9)        // Access the EL1 bank from the VHE host.
    mov x9, #0x2427
    .inst (gcspr1 | 9)         // EL1 spelling selects the EL2 bank in host.
    mov x20, #0x2420
    .inst (gcspr2 | read | 10)
    equivalent 10, x20
    .inst (gcspr1 | read | 10)
    equivalent 10, x20
    mov x20, #0x1210
    .inst (gcspr12 | read | 10)
    equivalent 10, x20
    adr x1, passed_el2
    b success

.balign 2048
vectors:
.rept 16
    b vector
    .balign 128
.endr

vector:
    mrs x10, esr_el1
    cmp x25, #3
    b.eq remove_permission
    cmp x25, #4
    b.eq checked_trap
    cmp x25, #5
    b.eq finish_el1
    cmp x25, #1
    b.eq undefined
    cmp x25, #2
    b.ne unexpected
undefined:
    mov x11, #0x02000000
    cmp x10, x11
    b.ne unexpected
skip:
    mrs x10, elr_el1
    add x10, x10, #4
    msr elr_el1, x10
    eret
remove_permission:
    mov x11, #0x56000000
    cmp x10, x11
    b.ne unexpected
    msr S3_0_C2_C5_2, xzr
    isb
    eret
checked_trap:
    ldr x11, =0x6232cbeb     // EC=0x18, read, Rt=31.
    cmp x10, x11
    b.ne unexpected
    b skip
finish_el1:
    mov x11, #0x56000000
    cmp x10, x11
    b.ne unexpected
    adr x1, passed_el1
success:
    mov x0, #4
    hlt #0xf000
    adr x1, success_exit
    b exit
unexpected:
    adr x1, failed
    mov x0, #4
    hlt #0xf000
    adr x1, failed_exit
exit:
    mov x0, #0x20
    hlt #0xf000

.section .rodata
passed_el1: .asciz "gcspr: EL1 direct, EL0 permissions and Rt/direction passed\n"
passed_el2: .asciz "gcspr: EL2 VHE aliases and RES0 passed\n"
failed: .asciz "gcspr: unexpected outcome\n"
.balign 8
success_exit: .quad 0x20026, 0
failed_exit: .quad 0x20026, 1

.bss
.balign 16
.skip 4096
stack_top:
