// Leaf routines for an isolated, initially nonstreaming macOS arm64 process.
.text
.p2align 2
.globl _sme_info
_sme_info:
    mrs x1, svcr
    rdsvl x2, #1
    stp x1, x2, [x0]
    ret

// x0 = form, x1 = ZA bytes, x2/x3 = Z bytes, x4/x5 = packed P bytes,
// x6 = output ZA bytes, x7 = uint64_t mode/vector and FP measurements.
.globl _sme_outer
_sme_outer:
    mrs x8, svcr
    cbnz x8, 8f
    rdsvl x9, #1
    // Darwin's nonstreaming ABI preserves the low halves of V8 through V15.
    sub sp, sp, #64
    stp d8, d9, [sp]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart
    cntb x10
    mrs x11, svcr
    stp x8, x9, [x7]
    stp x10, x11, [x7, #16]
    cmp x10, x9
    b.ne 7f
    ldr x11, [x7, #96]
    cbz x11, 9f
    ldr zt0, [x1]
9:
    // Independent register contents for SME2 groups and indexed vectors.
    ldr z0, [x1]
    ldr z1, [x1, #1, mul vl]
    ldr z4, [x1, #2, mul vl]
    ldr z5, [x1, #3, mul vl]
    ldr z6, [x1, #4, mul vl]
    ldr z7, [x1, #5, mul vl]
    mov w8, #61
    mov w12, #0
1:  ldr za[w12, 0], [x1]
    add x1, x1, x9
    add w12, w12, #1
    cmp w12, w9
    b.lo 1b
    ldr z2, [x2]
    ldr z3, [x3]
    ldr p0, [x4]
    ldr p1, [x5]
    // SMSTART sets cumulative FPSR bits. Seed them after the transition.
    mrs x10, fpsr
    str x10, [x7, #88]
    ldp x10, x11, [x7, #56]
    msr fpcr, x10
    msr fpsr, x11
    isb
    mrs x10, fpcr
    mrs x11, fpsr
    stp x10, x11, [x7, #72]
    mov x16, x2
    mov w12, #59
    .macro TRY_FORM id, word
    cmp x0, #\id
    b.ne 2f
    .inst \word
    b 3f
2:
    .endm
#define FORM(id, name, word, ...) TRY_FORM id, word
#include "outer.def"
#include "dot.def"
#include "fp.def"
#include "slice.def"
#include "group.def"
#undef FORM
    b 7f
3:  mrs x10, fpcr
    mrs x11, fpsr
    stp x10, x11, [x7, #40]
    mov w12, #0
4:  str za[w12, 0], [x6]
    add x6, x6, x9
    add w12, w12, #1
    cmp w12, w9
    b.lo 4b
    ldr x11, [x7, #96]
    cbz x11, 5f
    str z0, [x6]
    str z1, [x6, #1, mul vl]
    str z2, [x6, #2, mul vl]
    str z3, [x6, #3, mul vl]
    str z4, [x6, #4, mul vl]
    str z5, [x6, #5, mul vl]
    str z6, [x6, #6, mul vl]
    str z7, [x6, #7, mul vl]
    addvl x6, x6, #8
    str zt0, [x6]
5:
    mov x0, #0
    b 6f
7:  mov x0, #2
6:  smstop
    mrs x10, svcr
    str x10, [x7, #32]
    ldp d8, d9, [sp]
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    add sp, sp, #64
    ret
8:  mov x0, #1
    ret
