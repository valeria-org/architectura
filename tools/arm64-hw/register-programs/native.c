#include <stddef.h>
#include <stdint.h>
#define PROGRAM(id)
#define WORD(word)
#define CHECKPOINT
#define END_PROGRAM
#include "prog.inc"

extern long read(int, void *, size_t);
extern long write(int, const void *, size_t);
extern unsigned arm64_reg_program(const void *, void *, unsigned);

int main(void) {
    uint64_t in[25], out[REGISTER_PROGRAM_STAGES][24];
    for (;;) {
        size_t used = 0;
        while (used < sizeof(in)) {
            long n = read(0, (char *)in + used, sizeof(in) - used);
            if (!n && !used) return 0;
            if (n <= 0) return 2;
            used += (size_t)n;
        }
        if (in[0] >= REGISTER_PROGRAM_COUNT) return 3;
        if (arm64_reg_program(in + 1, out, (unsigned)in[0])) return 3;
        used = 0;
        while (used < sizeof(out)) {
            long n = write(1, (const char *)out + used, sizeof(out) - used);
            if (n <= 0) return 4;
            used += (size_t)n;
        }
    }
}
