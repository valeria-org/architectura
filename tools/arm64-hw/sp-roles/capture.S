// x0 = (address mode, integer bias, initial X4, initial NZCV); x1 = observations.
// Only the common aligned 16-byte leaf frame changes SP.
.text
.p2align 2
.macro CAPTURE name, word
.globl _sp_role_\name
_sp_role_\name:
    sub sp,sp,#16
    mrs x12,nzcv
    mov x8,sp
    ldp x9,x5,[x0]
    ldp x4,x11,[x0,#16]
    cbz x9,2f
    cmp x9,#1
    b.ne 1f
    add x5,x8,x5
    b 2f
1:  sub x5,x5,x8
2:  stp x8,x5,[x1]
    msr nzcv,x11
    .inst \word
    mrs x10,nzcv
    mov x9,sp
    stp x4,x5,[x1,#16]
    stp x9,x10,[x1,#32]
    msr nzcv,x12
    add sp,sp,#16
    ret
.endm
#define FORM(name, word) CAPTURE name, word
#include "forms.def"
