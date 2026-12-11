#if defined(__APPLE__)
#define ENTRY _arm64_list
#else
#define ENTRY arm64_list
#endif
.text
.p2align 2
.globl ENTRY
ENTRY:
    // X0/X1 point to the 32 input and output Q registers; X3 starts in the private arena.
    sub sp, sp, #128
    stp q8, q9, [sp]
    stp q10, q11, [sp,#32]
    stp q12, q13, [sp,#64]
    stp q14, q15, [sp,#96]
    mov x4, x3
    mov x5, #24
#define PAIR(lo,hi,off) ldp lo,hi,[x0,off]
#include "../crypto-sequences/pairs.def"
#undef PAIR
    .macro select_word id
        cmp w2, #\id
        b.eq Lword\id
    .endm
#define FORM(id,word,asm) select_word id
#include "forms.def"
#undef FORM
    mov x0, #-1
    b Lrestore
    .macro observed_word id, word
    Lword\id:
        .long \word
        b Lsave
    .endm
#define FORM(id,word,asm) observed_word id,word
#include "forms.def"
#undef FORM
Lsave:
#define PAIR(lo,hi,off) stp lo,hi,[x1,off]
#include "../crypto-sequences/pairs.def"
#undef PAIR
    sub x0, x3, x4
Lrestore:
    ldp q8, q9, [sp]
    ldp q10, q11, [sp,#32]
    ldp q12, q13, [sp,#64]
    ldp q14, q15, [sp,#96]
    add sp, sp, #128
    ret
