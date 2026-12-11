#include <stddef.h>
#include <stdint.h>

// Each record contains the form ID, X0–X4, X6, NZCV and 64 bytes of scratch.
extern long read(int, void *, size_t);
extern long write(int, const void *, size_t);

static int observe(const uint64_t in[16], uint64_t out[16]) {
    _Alignas(16) uint8_t scratch[64];
    __builtin_memcpy(scratch, in + 8, sizeof(scratch));
    if (in[7] & ~UINT64_C(0xf0000000)) return 1;
    out[0] = in[0];
#define OBSERVE(sequence)                                                           \
    __asm__ volatile(                                                               \
        "mrs x8,nzcv\n ldr x7,[%[src],#56]\n msr nzcv,x7\n"                       \
        "ldp x0,x1,[%[src],#8]\n ldp x2,x3,[%[src],#24]\n"                        \
        "ldp x4,x6,[%[src],#40]\n mov x5,%[base]\n"                                \
        sequence                                                                     \
        "stp x0,x1,[%[dst],#8]\n stp x2,x3,[%[dst],#24]\n"                        \
        "stp x4,x6,[%[dst],#40]\n mrs x7,nzcv\n str x7,[%[dst],#56]\n msr nzcv,x8" \
        : : [src]"r"(in), [dst]"r"(out), [base]"r"(scratch + 16)                    \
        : "x0","x1","x2","x3","x4","x5","x6","x7","x8","cc","memory")
    switch (in[0]) {
#define CAS(id, name, bytes, members, cas) case id: OBSERVE(".long " #cas "\n"); break;
#define EX(id, name, bytes, members, load, store, retry)                             \
    case id: OBSERVE(".long " #load "\n.long " #store "\n.long " #retry "\n"); break; \
    case (id + 256): OBSERVE(".long " #load "\nclrex\n.long " #store "\n.long " #retry "\n"); break;
#include "forms.def"
#undef EX
#undef CAS
    default: return 1;
    }
#undef OBSERVE
    __builtin_memcpy(out + 8, scratch, sizeof(scratch));
    return 0;
}

int main(void) {
    uint64_t in[16], out[16];
    for (;;) {
        size_t used = 0;
        while (used < sizeof(in)) {
            long n = read(0, (char *)in + used, sizeof(in) - used);
            if (n == 0 && !used) return 0;
            if (n <= 0) return 2;
            used += (size_t)n;
        }
        if (observe(in, out)) return 3;
        used = 0;
        while (used < sizeof(out)) {
            long n = write(1, (const char *)out + used, sizeof(out) - used);
            if (n <= 0) return 4;
            used += (size_t)n;
        }
    }
}
