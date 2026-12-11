/* Input: uint64_t form; full active ZA, Zn, Zm, Pn and Pm bytes.
 * Output: five uint64_t measurements followed by the full active ZA.
 * Call with 'info' to read initial SVCR and streaming vector bytes.
 */
#include <stdint.h>
extern long read(int, void *, unsigned long);
extern long write(int, const void *, unsigned long);
extern void sme_info(uint64_t [2]);
extern int sme_outer(uint64_t, const void *, const void *, const void *, const void *,
                     const void *, void *, uint64_t [5]);
static uint8_t before[256*256], after[256*256], a[256], b[256], pa[32], pb[32];

static int transfer(int output, void *data, unsigned long n) {
    uint8_t *p = data;
    while (n) {
        long got = output ? write(1, p, n) : read(0, p, n);
        if (got <= 0) return 0;
        p += got;
        n -= (unsigned long)got;
    }
    return 1;
}

int main(int argc, char **argv) {
    uint64_t mode[5] = {0}, form;
    sme_info(mode);
    if (argc == 2 && argv[1][0] == 'i') return !transfer(1, mode, 16);
    unsigned long n = mode[1];
    if (argc != 1 || mode[0] != 0 || n < 16 || n > 256 || n % 16) return 2;
    if (!transfer(0, &form, 8) || !transfer(0, before, n*n) ||
        !transfer(0, a, n) || !transfer(0, b, n) ||
        !transfer(0, pa, n/8) || !transfer(0, pb, n/8)) return 3;
    if (sme_outer(form, before, a, b, pa, pb, after, mode)) return 4;
    if (mode[0] || mode[1] != n || mode[2] != n || mode[3] != 3 || mode[4]) return 5;
    return !(transfer(1, mode, sizeof(mode)) && transfer(1, after, n*n));
}
