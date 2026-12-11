/* AAPCS64: X0 = input registers, X1 = output registers. Each entry executes
 * three literal instructions with no intervening flag or register changes. */
#if defined(__APPLE__)
#define ENTRY(name) _sequence_##name
#else
#define ENTRY(name) sequence_##name
#endif

.text
.p2align 2
.macro emit_sequence symbol, first, second, third
    .globl \symbol
\symbol:
    mov x8, x30
    bl Lprepare
    .long \first, \second, \third
    b Lcapture
.endm
#define SEQ(name, id, first, second, third) emit_sequence ENTRY(name), first, second, third
#include "forms.def"
#undef SEQ

Lprepare:
    mov x3, x0
    mov x4, x1
    mrs x9, fpcr
    mrs x10, fpsr
    mrs x13, nzcv
    ldp x0, x1, [x3]
    ldr x2, [x3, #16]
    ldur q0, [x3, #24]
    ldur q1, [x3, #40]
    ldur q2, [x3, #56]
    ldp x11, x12, [x3, #80]
    msr fpcr, x11
    msr fpsr, x12
    ldr x11, [x3, #72]
    msr nzcv, x11
    ret

Lcapture:
    mrs x11, nzcv
    mrs x12, fpsr
    stp x0, x1, [x4]
    str x2, [x4, #16]
    stur q0, [x4, #24]
    stur q1, [x4, #40]
    stur q2, [x4, #56]
    stp x11, x12, [x4, #72]
    msr nzcv, x13
    msr fpsr, x10
    msr fpcr, x9
    ret x8
