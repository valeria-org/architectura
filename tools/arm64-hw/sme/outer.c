/* Input: uint64_t form; full active ZA, Zn, Zm, Pn and Pm bytes.
 * Output: five mode/SVL measurements followed by the full active ZA.
 * 'fp' appends FPCR/FPSR to the input and inserts measured controls before ZA.
 * 'mem' appends the guarded private data buffer to the output.
 * 'group' appends all active bytes of Z0..Z7 and all 64 bytes of ZT0.
 * 'pred' appends Z0..Z31, P0..P15, X14, NZCV and FPSR.
 * Call with 'info' to read initial SVCR and streaming vector bytes.
 */
#include <stdint.h>
extern long read(int, void *, unsigned long);
extern long write(int, const void *, unsigned long);
extern void sme_info(uint64_t [2]);
extern int sme_outer(uint64_t, const void *, const void *, const void *, const void *,
                     const void *, void *, uint64_t [13]);
static uint8_t before[256*256], after[256*256+34*256+24], arena[32+256+32], b[256], pa[32], pb[32];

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

static void fp_state(uint64_t state[2]) {
    __asm__ volatile ("mrs %0, fpcr\n\tmrs %1, fpsr" : "=r"(state[0]), "=r"(state[1]));
}

static void set_fp_state(const uint64_t state[2]) {
    __asm__ volatile ("msr fpcr, %0\n\tmsr fpsr, %1\n\tisb" :: "r"(state[0]), "r"(state[1]) : "memory");
}

int main(int argc, char **argv) {
    uint64_t mode[13] = {0}, form, fp[10];
    sme_info(mode);
    if (argc == 2 && argv[1][0] == 'i') return !transfer(1, mode, 16);
    int measure_convert = argc == 2 && argv[1][0] == 'c';
    int measure_fp = measure_convert || (argc == 2 && argv[1][0] == 'f');
    int measure_memory = argc == 2 && argv[1][0] == 'm';
    int measure_group = measure_convert || (argc == 2 && argv[1][0] == 'g');
    int measure_pred = argc == 2 && argv[1][0] == 'p';
    mode[12] = measure_group + 2*measure_pred;
    uint8_t *a = arena + 32;
    // macOS may expose SVE only in streaming mode. Check each sentinel byte
    // in the ordinary C caller without allowing auto-vectorized SVE accesses.
    volatile uint8_t *guard = arena;
    unsigned long n = mode[1];
    if ((!measure_fp && !measure_memory && !measure_group && !measure_pred && argc != 1) ||
        mode[0] != 0 || n < 16 || n > 256 || n % 16) return 2;
    if (measure_memory) {
        for (unsigned long i = 0; i < sizeof(arena); ++i) guard[i] = 0xa5;
    }
    if (!transfer(0, &form, 8) || !transfer(0, before, n*n) ||
        !transfer(0, a, n) || !transfer(0, b, n) ||
        !transfer(0, pa, n/8) || !transfer(0, pb, n/8)) return 3;
    if (measure_fp && (!transfer(0, &mode[7], 2*sizeof(uint64_t)) ||
        mode[7] & ~UINT64_C(0x03c82003) || mode[8] & ~UINT64_C(0x0800009f))) return 3;
    fp_state(&fp[0]);
    int rc = sme_outer(form, before, a, b, pa, pb, after, mode);
    fp[2] = mode[9];
    fp[3] = mode[10];
    fp[4] = mode[5];
    fp[5] = mode[6];
    fp[8] = mode[11];
    uint64_t stopped[2];
    fp_state(stopped);
    fp[9] = stopped[1];
    set_fp_state(&fp[0]);
    fp_state(&fp[6]);
    if (fp[6] != fp[0] || fp[7] != fp[1]) return 6;
    if (rc) return 4;
    if (measure_memory) {
        for (unsigned long i = 0; i < sizeof(arena); ++i) {
            if ((i < 32 || i >= 32+n) && guard[i] != 0xa5) return 7;
        }
    }
    if (mode[0] || mode[1] != n || mode[2] != n || mode[3] != 3 || mode[4]) return 5;
    return !(transfer(1, mode, 5*sizeof(uint64_t)) && (!measure_fp || transfer(1, fp, sizeof(fp)))
             && transfer(1, after, n*n + (measure_group ? 8*n+64 : 0) + (measure_pred ? 34*n+24 : 0))
             && (!measure_memory || transfer(1, a, n)));
}
