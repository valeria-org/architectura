#if defined(__APPLE__)
#define INFO _stream_memory_info
#define RUN _stream_memory_run
#else
#define INFO stream_memory_info
#define RUN stream_memory_run
#endif
.text
.p2align 2
.globl INFO
INFO:
    mrs x1,svcr
    rdsvl x2,#1
    stp x1,x2,[x0]
    ret
.globl RUN
RUN:
    // Arguments: form, Z file, P file, private base, scalar index, mode readings.
    mrs x8,svcr
    cbnz x8,Lerror
    // Streaming transitions change vector state and may modify cumulative FPSR.
    sub sp,sp,#80
    stp d8,d9,[sp]
    stp d10,d11,[sp,#16]
    stp d12,d13,[sp,#32]
    stp d14,d15,[sp,#48]
    mrs x6,fpcr
    mrs x7,fpsr
    stp x6,x7,[sp,#64]
    rdsvl x9,#1
    stp x8,x9,[x5]
    smstart sm
    cntb x10
    mrs x11,svcr
    stp x10,x11,[x5,#16]
    cmp x10,x9
    b.ne Lbad_mode
    cmp x11,#1
    b.ne Lbad_mode
    ldr z31,[x1]
    ldr z0,[x1,#1,mul vl]
    ldr z1,[x1,#2,mul vl]
    ldr z2,[x1,#3,mul vl]
    ldr p0,[x2]
    ldr p3,[x2,#1,mul vl]
    ldr p7,[x2,#2,mul vl]
    mov x12,x3
    mov x13,x4
    .macro try_word id,word
        cmp x0,#\id
        b.ne 1f
        .inst \word
        b Lsave
    1:
    .endm
#define FORM(id,word,asm) try_word id,word
#include "forms.def"
#undef FORM
    b Lbad_mode
Lsave:
    str z31,[x1]
    str z0,[x1,#1,mul vl]
    str z1,[x1,#2,mul vl]
    str z2,[x1,#3,mul vl]
    str p0,[x2]
    str p3,[x2,#1,mul vl]
    str p7,[x2,#2,mul vl]
    sub x12,x12,x3
    str x12,[x5,#40]
    mov w0,#0
    b Lstop
Lbad_mode:
    mov w0,#1
Lstop:
    smstop sm
    mrs x8,svcr
    str x8,[x5,#32]
    ldp x6,x7,[sp,#64]
    msr fpcr,x6
    msr fpsr,x7
    ldp d8,d9,[sp]
    ldp d10,d11,[sp,#16]
    ldp d12,d13,[sp,#32]
    ldp d14,d15,[sp,#48]
    add sp,sp,#80
    ret
Lerror:
    mov w0,#1
    ret
