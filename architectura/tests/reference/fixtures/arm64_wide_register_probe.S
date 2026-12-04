// Check the full visible Z registers after an AdvSIMD LD4 lane load at EL3.
.arch armv8.2-a+sve
.text
.global _start

_start:
    mrs x0, CurrentEL
    cmp x0, #12
    b.ne fail_el
    mov x0, #(1 << 8)
    msr cptr_el3, x0
    mov x0, #15
    msr zcr_el3, x0
    isb
    rdvl x0, #1
    cmp x0, #256
    b.ne fail_vl

    ptrue p0.b
    dup z31.b, #0x7f
    dup z0.b, #0x7f
    dup z1.b, #0x7f
    dup z2.b, #0x7f
    adr x2, payload
    mov x3, x2
    ld4 {v31.d, v0.d, v1.d, v2.d}[1], [x2], #32
    sub x2, x2, x3
    cmp x2, #32
    b.ne fail_base

    adr x3, result
    st1b {z31.b}, p0, [x3]
    add x4, x3, #256
    st1b {z0.b}, p0, [x4]
    add x4, x4, #256
    st1b {z1.b}, p0, [x4]
    add x4, x4, #256
    st1b {z2.b}, p0, [x4]

    // Record which upper-register behavior the platform chose, then
    // check every byte of all four destinations against that observation.
    ldrb w23, [x3, #16]
    cbz w23, begin_verify
    cmp w23, #0x7f
    b.ne fail
begin_verify:
    mov x4, #4
next_register:
    mov x2, #0
next_byte:
    ldrb w6, [x3], #1
    mov w7, #0x7f
    cmp x2, #8
    b.lo verify
    mov w7, #0x5a
    cmp x2, #16
    b.lo verify
    mov w7, w23
verify:
    cmp w6, w7
    b.ne fail
    add x2, x2, #1
    cmp x2, #256
    b.ne next_byte
    subs x4, x4, #1
    b.ne next_register
    cmp w23, #0
    adr x1, cleared
    adr x0, preserved
    csel x1, x1, x0, eq
    adr x5, exit_success
    b finish
fail_el:
    adr x1, wrong_el
    b failed
fail_vl:
    adr x1, wrong_vl
    b failed
fail_base:
    adr x1, wrong_base
    b failed
fail:
    adr x1, mismatch
failed:
    adr x5, exit_failure
finish:
    mov x0, #4
    hlt #0xf000
    mov x1, x5
    mov x0, #0x20
    hlt #0xf000

.rodata
cleared: .asciz "LD4 2048-bit Z-register upper bytes cleared\n"
preserved: .asciz "LD4 2048-bit Z-register upper bytes preserved\n"
mismatch: .asciz "LD4 wide-register observation failed\n"
wrong_el: .asciz "Expected EL3\n"
wrong_vl: .asciz "Expected 2048-bit current vector length\n"
wrong_base: .asciz "LD4 writeback was incorrect\n"
.balign 8
exit_success: .quad 0x20026, 0
exit_failure: .quad 0x20026, 1
.balign 32
payload: .fill 32, 1, 0x5a

.bss
.balign 256
result: .space 1024
