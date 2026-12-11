#include <stddef.h>
#include <stdint.h>

extern long read(int, void *, size_t);
extern long write(int, const void *, size_t);
extern void (*signal(int, void (*)(int)))(int);
extern void _exit(int);
static void unsupported(int sig) { _exit(80 + sig); }

static int observe(const uint64_t in[13], uint64_t out[13]) {
    _Alignas(16) uint8_t scratch[64];
    __builtin_memcpy(scratch, in + 5, sizeof(scratch));
    if (in[4] & ~UINT64_C(0xf0000000)) return 1;
    out[0] = in[0];
#define OBSERVE(word, base_value, normalize_base)                                     \
    __asm__ volatile(                                                                \
        "mrs x8,nzcv\n ldr x7,[%[src],#32]\n msr nzcv,x7\n"                        \
        "ldr x0,[%[src],#8]\n mov x1,%[base]\n ldr x2,[%[src],#24]\n"              \
        ".long " #word "\n" normalize_base                                           \
        "stp x0,x1,[%[dst],#8]\n mrs x7,nzcv\n stp x2,x7,[%[dst],#24]\n msr nzcv,x8" \
        : : [src]"r"(in), [dst]"r"(out), [base]"r"(base_value)                        \
        : "x0","x1","x2","x7","x8","cc","memory")
    switch (in[0]) {
#define MEM(name, word, asm_text) case word: OBSERVE(word, scratch+32, "sub x1,x1,%[base]\n"); break;
#define TAG(name, word, asm_text) case word: OBSERVE(word, in[2], ""); break;
#include "forms.def"
#undef TAG
#undef MEM
    default: return 1;
    }
#undef OBSERVE
    __builtin_memcpy(out + 5, scratch, sizeof(scratch));
    return 0;
}
int main(void) {
    // Each run is a single fixed form. Keep a clean exit for unavailable features.
    signal(4, unsupported); // Darwin SIGILL
    uint64_t in[13], out[13];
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
