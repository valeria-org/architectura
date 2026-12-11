/* Run each optional read in a separate process. The signal receipt includes
 * the SVCR captured immediately before the measured instruction. */
#include <signal.h>
#include <stdint.h>

extern long write(int, const void *, unsigned long);
extern void _exit(int);
static volatile sig_atomic_t before_word = -1;

static void illegal_instruction(int sig) {
    uint32_t svcr = (uint32_t)before_word;
    (void)write(1, &svcr, sizeof(svcr));
    _exit(128 + sig);
}

int main(int argc, char **argv) {
    if (argc != 2 || argv[1][0] < '0' || argv[1][0] > '3' || argv[1][1]) return 2;
    if (signal(SIGILL, illegal_instruction) == SIG_ERR) return 3;
    unsigned id = argv[1][0] - '0';  /* bit 1 FPMR; bit 0 streaming */
    __asm__ volatile (
        "mrs x10, fpsr\n\t"
        "tbz %w[id], #0, 1f\n\t.inst 0xd503437f\n\t"  /* SMSTART SM */
        "1: mrs x11, S3_3_C4_C2_2\n\tstr w11, [%[before]]\n\t"
        "tbnz %w[id], #1, 2f\n\t.inst 0x2519f000\n\tb 3f\n\t"  /* RDFFR P0.B */
        "2: .inst 0xd53b444f\n\t"                     /* MRS X15,FPMR */
        "3: tbz %w[id], #0, 4f\n\t.inst 0xd503427f\n\t"  /* SMSTOP SM */
        "4: msr fpsr, x10"
        : : [id] "r"(id), [before] "r"(&before_word)
        : "x10", "x11", "x15", "memory",
          "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31");
    uint32_t svcr = (uint32_t)before_word;
    return write(1, &svcr, sizeof(svcr)) == sizeof(svcr) ? 0 : 4;
}
