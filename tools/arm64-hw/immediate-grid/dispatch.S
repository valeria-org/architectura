.text
.p2align 2
.globl _observe
_observe:
    adrp x9, _immediate_words@PAGE
    add x9, x9, _immediate_words@PAGEOFF
    add x9, x9, x5, lsl #3
    msr nzcv, x3
    br x9
_immediate_words:
#include "words.inc"
Lcapture:
    mrs x3, nzcv
    stp x0, x3, [x4]
    ret
