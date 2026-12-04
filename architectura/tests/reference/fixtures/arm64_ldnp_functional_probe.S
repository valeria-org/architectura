// Compare all five LDNP variants against LDP with the same loaded base.
.arch armv8-a
.text
.global _start
_start:
    msr cptr_el3, xzr
    isb
    adr x0, data
    adr x10, pub
    stlr x0, [x10]
    ldr x0, [x10]
    ldnp w1, w2, [x0]
    ldp w4, w5, [x0]
    cmp w1, w4
    b.ne fail
    cmp w2, w5
    b.ne fail
    ldr x0, [x10]
    dmb ld
    ldnp x1, x2, [x0]
    ldp x4, x5, [x0]
    cmp x1, x4
    b.ne fail
    cmp x2, x5
    b.ne fail
    ldnp s0, s1, [x0]
    fmov w1, s0
    fmov w2, s1
    ldp w4, w5, [x0]
    cmp w1, w4
    b.ne fail
    cmp w2, w5
    b.ne fail
    ldnp d0, d1, [x0]
    fmov x1, d0
    fmov x2, d1
    ldp x4, x5, [x0]
    cmp x1, x4
    b.ne fail
    cmp x2, x5
    b.ne fail
    ldnp q0, q1, [x0]
    umov x1, v0.d[0]
    umov x2, v0.d[1]
    cmp x1, x4
    b.ne fail
    cmp x2, x5
    b.ne fail
    umov x1, v1.d[0]
    umov x2, v1.d[1]
    ldp x4, x5, [x0, #16]
    cmp x1, x4
    b.ne fail
    cmp x2, x5
    b.ne fail
    adr x1, success
    b finish
fail:
    adr x1, failure
finish:
    mov x0, #0x20
    hlt #0xf000
.data
.balign 32
data: .word 17,34,51,68,85,102,119,136
pub: .quad 0
success: .quad 0x20026,0
failure: .quad 0x20026,1
