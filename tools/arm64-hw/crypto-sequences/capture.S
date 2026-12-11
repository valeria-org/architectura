#if defined(__APPLE__)
#define ENTRY _arm64_crypto_kernel
#else
#define ENTRY arm64_crypto_kernel
#endif
.text
.p2align 2
.globl ENTRY
ENTRY:
    // X0 = 32 initial Q registers; X1 = captured Q registers; W2 = catalog ID.
    // Preserve the ABI's callee-saved SIMD registers before loading guest data.
    sub sp, sp, #128
    stp q8,  q9,  [sp]
    stp q10, q11, [sp,#32]
    stp q12, q13, [sp,#64]
    stp q14, q15, [sp,#96]
    .macro load_pair lo, hi, offset
        ldp \lo, \hi, [x0,#\offset]
    .endm
    .macro save_pair lo, hi, offset
        stp \lo, \hi, [x1,#\offset]
    .endm
#define PAIR(lo,hi,off) load_pair lo, hi, off
#include "pairs.def"
#undef PAIR
    .macro select_kernel symbol, id
        cmp w2, #\id
        b.eq \symbol
    .endm
#define KERNEL(name,id) select_kernel Lkernel_##name, id
#define WORD(word)
#define END_KERNEL
#include "kernels.def"
#include "wide.def"
#undef END_KERNEL
#undef WORD
#undef KERNEL
    mov w0, #3
    b Lrestore
#define KERNEL(name,id) Lkernel_##name:
#define WORD(word) .long word
#define END_KERNEL b Lcapture
#include "kernels.def"
#include "wide.def"
#undef END_KERNEL
#undef WORD
#undef KERNEL
Lcapture:
#define PAIR(lo,hi,off) save_pair lo, hi, off
#include "pairs.def"
#undef PAIR
    mov w0, #0
Lrestore:
    ldp q8,  q9,  [sp]
    ldp q10, q11, [sp,#32]
    ldp q12, q13, [sp,#64]
    ldp q14, q15, [sp,#96]
    add sp, sp, #128
    ret
