/* x0 = private location to write, x1 = the peer's private location to read. */
.text
#define CAT_(a,b) a##b
#define CAT(a,b) CAT_(a,b)
#if defined(__APPLE__)
#define ENTRY(name) CAT(_,name)
#else
#define ENTRY(name) name
#endif
.macro sequence label, st, ld, fence=0
.p2align 2
.globl \label
\label:
    mov x2, #1
    .inst \st
    .if \fence
        .inst \fence
    .endif
    .inst \ld
    ret
.endm
#define PAIR(name, st, ld) sequence ENTRY(name), st, ld
#define FENCED(name, st, barrier, ld) sequence ENTRY(name), st, ld, barrier
#include "forms.def"
