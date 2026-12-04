// Observe retirement of scalar prefetch hints with strict SP alignment.
.arch armv9.5-a
.text
.global _start

_start:
    mrs x20, CurrentEL
    adr x1, vectors
    cmp x20, #12
    b.ne 1f
    msr vbar_el3, x1
    mrs x2, sctlr_el3
    orr x2, x2, #8
    msr sctlr_el3, x2
    b 3f
1:
    cmp x20, #8
    b.ne 2f
    msr vbar_el2, x1
    mrs x2, sctlr_el2
    orr x2, x2, #8
    msr sctlr_el2, x2
    b 3f
2:
    msr vbar_el1, x1
    mrs x2, sctlr_el1
    orr x2, x2, #8
    msr sctlr_el1, x2
3:
    isb
    ldr x1, =0x20fffffffffffff9
    mov sp, x1
    mov x2, #2
    mov x19, #0
    .set hint, 0
    .rept 32
        .inst 0xf98007e0 | hint  // PRFM [SP,#8], crossing the tag-byte boundary.
        .inst 0xf8a25820 | hint  // PRFM [X1,W2,UXTW #3].
        .inst 0xf89f8020 | hint  // PRFUM [X1,#-8].
        .inst 0xd8000040 | hint  // PRFM PC-relative literal.
        .set hint, hint + 1
    .endr
    cbnz x19, failed
    adr x1, pass
    mov x0, #4
    hlt #0xf000
    adr x1, exit_block
    mov x0, #0x20
    hlt #0xf000
failed:
    adr x1, fail
    mov x0, #4
    hlt #0xf000
    adr x1, fail_block
    mov x0, #0x20
    hlt #0xf000
    .ltorg

.balign 2048
vectors:
.rept 16
    b exception
    .balign 128
.endr

exception:
    add x19, x19, #1
    cmp x20, #12
    b.ne 1f
    mrs x18, elr_el3
    add x18, x18, #4
    msr elr_el3, x18
    eret
1:
    cmp x20, #8
    b.ne 2f
    mrs x18, elr_el2
    add x18, x18, #4
    msr elr_el2, x18
    eret
2:
    mrs x18, elr_el1
    add x18, x18, #4
    msr elr_el1, x18
    eret

.section .rodata
pass: .asciz "128 scalar prefetch instructions retired without a fault\n"
fail: .asciz "scalar prefetch raised a fault\n"
.balign 8
exit_block: .quad 0x20026, 0
fail_block: .quad 0x20026, 1
