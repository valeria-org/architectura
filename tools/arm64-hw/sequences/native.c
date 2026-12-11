/* Build with clang -O2 native.c capture.S -o sequences on an arm64 Mac.
 * The stream selects a known sequence and seeds X0..2, Q0..2, NZCV, FPCR, FPSR.
 * Each output contains X0..2, Q0..2, NZCV and FPSR as eleven 64-bit limbs. */
#include <stdint.h>
#include <unistd.h>

#define SEQ(name, id, a, b, c) extern void sequence_##name(const uint64_t *, uint64_t *);
#include "forms.def"
#undef SEQ

int main(void) {
    uint64_t record[13], output[11];
    for (;;) {
        size_t used = 0;
        while (used < sizeof(record)) {
            ssize_t n = read(0, (char *)record + used, sizeof(record) - used);
            if (n < 0) return 1;
            if (n == 0) return used ? 2 : 0;
            used += (size_t)n;
        }
        if ((record[10] & ~UINT64_C(0xf0000000)) ||
            (record[11] & ~UINT64_C(0x03c00000)) || (record[12] & ~UINT64_C(0x0800009f))) {
            return 2;
        }
        switch (record[0]) {
#define SEQ(name, id, a, b, c) case id: sequence_##name(record + 1, output); break;
#include "forms.def"
#undef SEQ
        default: return 3;
        }
        used = 0;
        while (used < sizeof(output)) {
            ssize_t n = write(1, (const char *)output + used, sizeof(output) - used);
            if (n <= 0) return 4;
            used += (size_t)n;
        }
    }
}
