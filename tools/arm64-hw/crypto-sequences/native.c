#include <stddef.h>
#include <stdint.h>
extern long read(int, void *, size_t);
extern long write(int, const void *, size_t);
extern int arm64_crypto_kernel(const void *, void *, unsigned);

int main(void) {
    // One uint64 kernel ID followed by all 32 Q registers; outputs are all Q registers.
    uint64_t in[65], out[64];
    int previous = 0;
    for (;;) {
        size_t used = 0;
        while (used < sizeof(in)) {
            long n = read(0, (char *)in + used, sizeof(in) - used);
            if (n == 0 && !used) return 0;
            if (n <= 0) return 2;
            used += (size_t)n;
        }
        const unsigned carry = (unsigned)(in[0] >> 8) & 255;
        const unsigned xor_carry = (unsigned)(in[0] >> 16) & 1;
        if (in[0] >> 17 || carry > 32 || (carry && !previous) || (xor_carry && !carry)) return 3;
        for (unsigned j = 0; j < 2 * carry; ++j)
            in[1+j] = xor_carry ? in[1+j] ^ out[j] : out[j];
        if (arm64_crypto_kernel(in+1, out, (unsigned)in[0] & 255)) return 3;
        previous = 1;
        used = 0;
        while (used < sizeof(out)) {
            long n = write(1, (const char *)out + used, sizeof(out) - used);
            if (n <= 0) return 4;
            used += (size_t)n;
        }
    }
}
