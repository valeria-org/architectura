#if defined(__APPLE__)
#define ENTRY _arm64_reg_program
#else
#define ENTRY arm64_reg_program
#endif
.text
.p2align 2
.globl ENTRY
ENTRY:
    // Arguments are the input state, checkpoint array, and static program ID.
    mrs x9, nzcv
    mrs x10, fpcr
    mrs x11, fpsr
    ldr x12, [x0,#32]
    ldr x8, [x0,#40]
    msr fpcr, x8
    ldr x8, [x0,#48]
    msr fpsr, x8
    ldp x4,x5,[x0]
    ldp x6,x7,[x0,#16]
    ldp q0,q1,[x0,#64]
    ldp q2,q3,[x0,#96]
    ldp q4,q5,[x0,#128]
    ldp q6,q7,[x0,#160]
    .macro select_program id
        cmp w2,#\id
        b.eq Lprogram\id
    .endm
#define PROGRAM(id) select_program id
#define WORD(word)
#define CHECKPOINT
#define END_PROGRAM
#include "prog.inc"
#undef END_PROGRAM
#undef CHECKPOINT
#undef WORD
#undef PROGRAM
    mov w0,#1
    b Lrestore
    .macro start_program id
    Lprogram\id:
        msr nzcv,x12
    .endm
    .macro checkpoint
        stp x4,x5,[x1]
        stp x6,x7,[x1,#16]
        mrs x8,nzcv
        str x8,[x1,#32]
        mrs x8,fpcr
        str x8,[x1,#40]
        mrs x8,fpsr
        str x8,[x1,#48]
        str xzr,[x1,#56]
        stp q0,q1,[x1,#64]
        stp q2,q3,[x1,#96]
        stp q4,q5,[x1,#128]
        stp q6,q7,[x1,#160]
        add x1,x1,#192
    .endm
#define PROGRAM(id) start_program id
#define WORD(word) .long word
#define CHECKPOINT checkpoint
#define END_PROGRAM b Ldone
#include "prog.inc"
Ldone:
    mov w0,#0
Lrestore:
    msr nzcv,x9
    msr fpcr,x10
    msr fpsr,x11
    ret
