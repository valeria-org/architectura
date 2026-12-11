#if defined(__APPLE__)
#define ENTRY _observe_transition
#else
#define ENTRY observe_transition
#endif
.text
.p2align 2
.globl ENTRY
ENTRY:
    mrs x8, svcr
    rdsvl x9, #1
    stp x8, x9, [x3]
    cbnz x8, Lreject
    cmp x9, #64             // Fixed 64-byte strides and a 64 by 64 ZA capture.
    b.ne Lreject
    sub sp, sp, #80
    stp d8, d9, [sp]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    mrs x8, fpcr
    mrs x9, fpsr
    stp x8, x9, [sp, #64]

    ldr x7, [x0]            // Set the starting SM and ZA independently.
    tbz x7, #0, 1f
    smstart sm
1:  tbz x7, #1, 2f
    smstart za
2:  mrs x8, svcr
    str x8, [x3, #16]
    tbz x7, #0, Lseed_q
    .irp r,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        ldr z\r, [x1, #\r, mul vl]
    .endr
    add x9, x1, #2048
    .irp r,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        ldr p\r, [x9, #\r, mul vl]
    .endr
    b Lseed_za
Lseed_q:
    .irp r,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        ldr q\r, [x1, #(\r * 64)]
    .endr
Lseed_za:
    tbz x7, #1, Ltarget
    add x9, x1, #2176
    mov w12, #0
3:  ldr za[w12, 0], [x9]
    add x9, x9, #64
    add w12, w12, #1
    cmp w12, #64
    b.lo 3b
    ldr zt0, [x9]
Ltarget:
    ldp x8, x9, [x0, #16]
    ldr x10, [x0, #32]
    msr fpcr, x8
    msr fpsr, x9
    msr nzcv, x10
    isb
    mrs x8, fpcr
    mrs x9, fpsr
    mrs x10, nzcv
    stp x8, x9, [x3, #24]
    str x10, [x3, #40]
    ldr x8, [x0, #8]        // Caller bounds-checks the six fixed table entries.
    adr x9, Lforms
    add x9, x9, x8, lsl #3
    br x9
.p2align 3
Lforms:
#ifdef SME_PROBE_CATALOG
    .macro streaming_probe word
        .inst \word
        b Lcapture
    .endm
#define FORM(id, word, mnemonic) streaming_probe word
#include SME_PROBE_CATALOG
#undef FORM
#else
    smstart sm
    b Lcapture
    smstart za
    b Lcapture
    smstart
    b Lcapture
    smstop sm
    b Lcapture
    smstop za
    b Lcapture
    smstop
    b Lcapture
#endif
Lcapture:
    mrs x7, svcr
    mrs x8, fpcr
    mrs x9, fpsr
    mrs x10, nzcv
    stp x7, x8, [x3, #48]
    stp x9, x10, [x3, #64]
    tbz x7, #0, Lsave_q
    .irp r,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        str z\r, [x2, #\r, mul vl]
    .endr
    add x9, x2, #2048
    .irp r,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        str p\r, [x9, #\r, mul vl]
    .endr
    b Lsave_za
Lsave_q:
    .irp r,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
        str q\r, [x2, #(\r * 64)]
    .endr
Lsave_za:
    tbz x7, #1, Lfinish
    add x9, x2, #2176
    mov w12, #0
4:  str za[w12, 0], [x9]
    add x9, x9, #64
    add w12, w12, #1
    cmp w12, #64
    b.lo 4b
    str zt0, [x9]
Lfinish:
    smstop
    mrs x8, svcr
    str x8, [x3, #80]
    ldp x8, x9, [sp, #64]
    msr fpcr, x8
    msr fpsr, x9
    ldp d8, d9, [sp]
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    add sp, sp, #80
    mov w0, #0
    ret
Lreject:
    mov w0, #1
    ret
