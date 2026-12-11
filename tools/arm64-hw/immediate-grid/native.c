/* The build supplies a table of literal arithmetic words and fixed input patterns.
 * The executable takes no input; the loop only visits compiled cases. */
typedef unsigned long long u64;
typedef unsigned int u32;
typedef struct __sFILE FILE;
extern FILE *__stdoutp;
extern unsigned long fwrite(const void *, unsigned long, unsigned long, FILE *);
extern void observe(u64, u64, u64, u64, u64 *, u64);
#include "inputs.h"

int main(void) {
    for (unsigned word = 0; word < WORDS; ++word) {
        for (unsigned i = 0; i < sizeof(patterns) / sizeof(patterns[0]); ++i) {
            u64 output[2];
            observe(patterns[i][0], patterns[i][1], patterns[i][2], patterns[i][3], output, word);
            if (fwrite(output, 12, 1, __stdoutp) != 1) return 2;
        }
    }
    return 0;
}
