/* The streaming leaf owns every mode change. C is entered and exited at SVCR=0. */
#include <stdint.h>

extern long read(int, void *, unsigned long);
extern long write(int, const void *, unsigned long);
extern int observe_transition(const uint64_t setup[5], const uint8_t input[6336],
                              uint8_t output[6336], uint64_t controls[11]);

#ifdef SME_PROBE_CATALOG
#include <signal.h>
extern void _exit(int);
static uint64_t controls[11];
enum { FORM_COUNT = 0
#define FORM(id, word, mnemonic) +1
#include SME_PROBE_CATALOG
#undef FORM
};
static void illegal_instruction(int sig) {
    /* A first-instruction trap preserves the measured initial mode and FP controls. */
    (void)write(1, controls, 6 * sizeof(uint64_t));
    _exit(128 + sig);
}
#else
enum { FORM_COUNT = 6 };
#endif

static int transfer(int output, void *buffer, unsigned long size) {
    unsigned long done = 0;
    while (done != size) {
        long n = output ? write(1, (char *)buffer + done, size - done)
                        : read(0, (char *)buffer + done, size - done);
        if (n <= 0) return !output && !n && !done ? 1 : 2;
        done += (unsigned long)n;
    }
    return 0;
}

int main(void) {
    uint64_t setup[5];
#ifdef SME_PROBE_CATALOG
    if (signal(SIGILL, illegal_instruction) == SIG_ERR) return 7;
#else
    uint64_t controls[11];
#endif
    _Alignas(64) uint8_t input[6336], output[6336];
    for (;;) {
        int rc = transfer(0, setup, sizeof(setup));
        if (rc) return rc == 1 ? 0 : rc;
        if (setup[0] > 3 || setup[1] >= FORM_COUNT || (setup[2] & ~UINT64_C(0x03c80000)) ||
            (setup[3] & ~UINT64_C(0x0800009f)) || (setup[4] & ~UINT64_C(0xf0000000))) return 3;
        if (transfer(0, input, sizeof(input))) return 4;
        // Inaccessible register portions are represented as absent by the capture.
        // Initialize their wire padding so it cannot contain data from a prior case.
        for (unsigned i = 0; i < sizeof(output); ++i) output[i] = 0;
        if (observe_transition(setup, input, output, controls)) return 5;
        if (transfer(1, controls, sizeof(controls)) || transfer(1, output, sizeof(output))) return 6;
    }
}
