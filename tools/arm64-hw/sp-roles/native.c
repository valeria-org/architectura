#include <stddef.h>
#include <stdint.h>

extern long read(int, void *, size_t);
extern long write(int, const void *, size_t);
#define FORM(name, word) extern void sp_role_##name(const uint64_t *, uint64_t *);
#include "forms.def"
#undef FORM

int main(void) {
    uint64_t in[5], out[6];
    for (;;) {
        size_t used = 0;
        while (used < sizeof(in)) {
            long n = read(0, (char *)in + used, sizeof(in) - used);
            if (!n && !used) return 0;
            if (n <= 0) return 2;
            used += (size_t)n;
        }
        if (in[1] > 2 || in[4] & ~UINT64_C(0xf0000000)) return 3;
        switch (in[0]) {
#define FORM(name, word) case word: sp_role_##name(in + 1, out); break;
#include "forms.def"
#undef FORM
        default: return 3;
        }
        used = 0;
        while (used < sizeof(out)) {
            long n = write(1, (const char *)out + used, sizeof(out) - used);
            if (n <= 0) return 4;
            used += (size_t)n;
        }
    }
}
