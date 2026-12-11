/* Compile on macOS with clang -arch arm64 -O2 native.c -o control-flow.
 * Input records are three little-endian uint64_t values (word, X1, NZCV).
 * A result contains next-PC delta, X0, X1, NZCV and X30. For ADR/ADRP the
 * X0 result is relative to the instruction PC/page. BL's X30 is PC-relative.
 */
#include <stdint.h>
extern long read(int, void *, unsigned long);
extern long write(int, const void *, unsigned long);

#define WORD_(w) #w
#define WORD(w) WORD_(w)
#define OBSERVE(word)                                                       \
    __asm__ volatile ("mov x15, x30\n\t"                                    \
        "mov x0, %[x0]\n\tmov x1, %[x1]\n\tmov x30, %[lr]\n\t"             \
        "msr nzcv, %[flags]\n\tb 2f\n\t"                                      \
        "1: adr x11, 1b\n\tb 4f\n\t" /* PC-8 */                               \
        "2: .inst " WORD(word) "\n\t"                                         \
        "3: adr x11, 3b\n\tb 4f\n\t" /* PC+4 */                               \
        "5: adr x11, 5b\n\t"         /* PC+12 */                              \
        "4: adr x10, 2b\n\tsub x11, x11, x10\n\tmrs x12, nzcv\n\t"           \
        "stp x11, x0, [%[out]]\n\tstp x1, x12, [%[out], #16]\n\t"           \
        "stp x30, x10, [%[out], #32]\n\tmov x30, x15"                      \
        : : [x0] "r"(UINT64_C(0x456789abdeadbeef)), [x1] "r"(in[1]),        \
            [lr] "r"(UINT64_C(0x1234)), [flags] "r"(in[2]), [out] "r"(out)  \
        : "x0", "x1", "x10", "x11", "x12", "x15", "x30", "cc", "memory")

static int observe(const uint64_t in[3], uint64_t out[6]) {
    if (in[0] > UINT32_MAX || (in[2] & ~UINT64_C(0xf0000000))) return 0;
    switch ((uint32_t)in[0]) {
#define FORM(name, word, kind) case word:                                   \
        OBSERVE(word);                                                       \
        if (kind == 1) out[4] -= out[5];                                    \
        if (kind == 2) out[1] -= out[5];                                    \
        if (kind == 3) out[1] -= out[5] & ~UINT64_C(4095);                  \
        return 1;
#include "forms.def"
#undef FORM
    default: return 0;
    }
}

int main(void) {
    for (;;) {
        uint64_t in[3], out[6];
        unsigned long n = 0;
        while (n < sizeof(in)) {
            long got = read(0, (char *)in + n, sizeof(in) - n);
            if (got < 0) return 2;
            if (got == 0) return n ? 3 : 0;
            n += (unsigned long)got;
        }
        if (!observe(in, out)) return 4;
        if (write(1, out, 5 * sizeof(*out)) != 5 * sizeof(*out)) return 5;
    }
}
