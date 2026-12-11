#include <stddef.h>
#include <stdint.h>

// Binary stdin/stdout are 38 little-endian uint64_t cells per record.
// The only instruction under test is one literal word from forms.def.
extern long read(int, void *, size_t);
extern long write(int, const void *, size_t);
enum index_mode { POSITIVE, SXTW, SXTX, UXTW };

static int admitted_index(enum index_mode mode, uint64_t raw) {
    switch (mode) {
    case POSITIVE: return raw <= 3;
    case SXTW: return (int32_t)raw >= -2 && (int32_t)raw <= 2;
    case SXTX: return (int64_t)raw >= -2 && (int64_t)raw <= 2;
    case UXTW: return (uint32_t)raw <= 3;
    }
    return 0;
}

static int observe(const uint64_t in[38], uint64_t out[38]) {
    _Alignas(16) uint8_t scratch[192];
    __builtin_memcpy(scratch, in + 14, sizeof(scratch));
    if ((in[4] & ~UINT64_C(0xf0000000)) || (in[5] & ~UINT64_C(0x0800009f))) return 1;
    switch (in[0]) {
#define FORM(name, word, mode, description)                                         \
    case word:                                                                      \
        if (!admitted_index(mode, in[3])) return 1;                                 \
        __asm__ volatile(                                                           \
            "mrs x8,nzcv\n mrs x9,fpsr\n"                                           \
            "ldp x4,x5,[%[src],#32]\n msr nzcv,x4\n msr fpsr,x5\n"                  \
            "ldr x0,[%[src],#8]\n mov x1,%[base]\n ldp x2,x3,[%[src],#16]\n"         \
            "ldp q0,q1,[%[src],#48]\n ldp q2,q3,[%[src],#80]\n"                     \
            ".long " #word "\n"                                                     \
            "sub x1,x1,%[base]\n stp x0,x1,[%[dst]]\n stp x2,x3,[%[dst],#16]\n"      \
            "mrs x4,nzcv\n mrs x5,fpsr\n stp x4,x5,[%[dst],#32]\n"                  \
            "stp q0,q1,[%[dst],#48]\n stp q2,q3,[%[dst],#80]\n"                     \
            "msr nzcv,x8\n msr fpsr,x9" :                                          \
            : [src]"r"(in), [dst]"r"(out), [base]"r"(scratch+64)                   \
            : "x0","x1","x2","x3","x4","x5","x8","x9","v0","v1","v2","v3","cc","memory"); \
        break;
#include "forms.def"
#undef FORM
    default: return 1;
    }
    __builtin_memcpy(out + 14, scratch, sizeof(scratch));
    return 0;
}

int main(void) {
    uint64_t input[38], output[38];
    for (;;) {
        size_t used = 0;
        while (used < sizeof(input)) {
            long n = read(0, (char *)input + used, sizeof(input) - used);
            if (n == 0 && !used) return 0;
            if (n <= 0) return 2;
            used += (size_t)n;
        }
        if (observe(input, output)) return 3;
        used = 0;
        while (used < sizeof(output)) {
            long n = write(1, (const char *)output + used, sizeof(output) - used);
            if (n <= 0) return 4;
            used += (size_t)n;
        }
    }
}
