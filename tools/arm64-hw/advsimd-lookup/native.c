#include <signal.h>
#include <stddef.h>
#include <stdint.h>

extern long read(int, void *, size_t);
extern long write(int, const void *, size_t);
extern void _exit(int);

static void illegal_instruction(int sig) {
    // Record SIGILL for this isolated executable and avoid creating a core file.
    _exit(128 + sig);
}

static int io(int writing, void *memory, size_t size) {
    size_t done = 0;
    while (done != size) {
        long n = writing ? write(1, (char *)memory + done, size - done)
                         : read(0, (char *)memory + done, size - done);
        if (n <= 0) return !writing && n == 0 && !done ? 1 : 2;
        done += (size_t)n;
    }
    return 0;
}

static int execute(uint64_t id, const uint64_t in[8], uint64_t out[8]) {
    switch (id) {
#define FORM(number, word, assembly) case number:                        \
        __asm__ volatile ("ldp q0, q1, [%0]\n\t"                         \
                          "ldp q2, q31, [%0,#32]\n\t"                    \
                          ".inst " #word "\n\t"                          \
                          "stp q0, q1, [%1]\n\t"                         \
                          "stp q2, q31, [%1,#32]"                        \
                          : : "r"(in), "r"(out) : "v0","v1","v2","v31","memory"); \
        return 0;
#include "forms.def"
#undef FORM
    default: return 3;
    }
}

int main(int argc, char **argv) {
    uint64_t svcr = UINT64_MAX, in[9], out[8];
    if (signal(SIGILL, illegal_instruction) == SIG_ERR) return 2;
    // Supply --svcr only on an SME-capable host. A fresh ordinary process
    // should enter with SM clear. This runner never enables streaming mode.
    if (argc == 2 && argv[1][0] == '-' && argv[1][1] == '-' && argv[1][2] == 's') {
        __asm__ volatile ("mrs %0, S3_3_C4_C2_2" : "=r"(svcr));
        if (svcr != 0) return 2;
    } else if (argc != 1) {
        return 2;
    }
    if (io(1, &svcr, sizeof(svcr))) return 2;
    for (;;) {
        int rc = io(0, in, sizeof(in));
        if (rc) return rc == 1 ? 0 : rc;
        if (execute(in[0], in + 1, out) || io(1, out, sizeof(out))) return 3;
    }
}
