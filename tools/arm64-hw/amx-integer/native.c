/* Only literal arithmetic/lookup words and controls supplied by cases.inc.
 * The complete 8 X, 8 Y and 64 Z rows reside in private aligned storage. */
#include <stdint.h>
typedef struct __sFILE FILE;
extern FILE *__stdinp, *__stdoutp;
extern unsigned long fread(void *,unsigned long,unsigned long,FILE *);
extern unsigned long fwrite(const void *,unsigned long,unsigned long,FILE *);
extern int ferror(FILE *);
struct Rows { _Alignas(64) uint8_t x[8][64], y[8][64], z[64][64]; };
_Static_assert(sizeof(struct Rows) == 5120, "AMX row layout");

#define TRANSFER(base, word) "add x0,%[" #base "],x9,lsl #6\n\t" \
    "orr x0,x0,x9,lsl #56\n\t.inst " #word "\n\t"
#define RUN(words, first, second) __asm__ volatile( \
    "nop\n\tnop\n\tnop\n\t.inst 0x00201220\n\tmov x9,#0\n1:\t" \
    TRANSFER(x,0x00201000) TRANSFER(y,0x00201020) \
    "add x9,x9,#1\n\tcmp x9,#8\n\tb.ne 1b\n\tmov x9,#0\n2:\t" \
    TRANSFER(z,0x00201080) \
    "add x9,x9,#1\n\tcmp x9,#64\n\tb.ne 2b\n\tmov x0,%[a]\n\t" words \
    "\n\tmov x9,#0\n3:\t" TRANSFER(x,0x00201040) TRANSFER(y,0x00201060) \
    "add x9,x9,#1\n\tcmp x9,#8\n\tb.ne 3b\n\tmov x9,#0\n4:\t" \
    TRANSFER(z,0x002010a0) \
    "add x9,x9,#1\n\tcmp x9,#64\n\tb.ne 4b\n\tnop\n\tnop\n\tnop\n\t.inst 0x00201221" \
    : : [x]"r"(r.x),[y]"r"(r.y),[z]"r"(r.z),[a]"r"((uint64_t)(first)),[b]"r"((uint64_t)(second)) \
    : "x0","x9","cc","memory")

int main(void) {
    uint32_t form;
    struct Rows r;
    while (fread(&form, 4, 1, __stdinp) == 1) {
        if (fread(&r, sizeof(r), 1, __stdinp) != 1) return 2;
        switch (form) {
#define ONE(id,w,ca) case id: RUN(".inst " #w, ca, 0); break;
#define TWO(id,w,ca,w2,cb) case id: RUN(".inst " #w "\n\tmov x0,%[b]\n\t.inst " #w2, ca, cb); break;
#include "cases.inc"
#undef TWO
#undef ONE
        default: return 3;
        }
        if (fwrite(&r, sizeof(r), 1, __stdoutp) != 1) return 4;
    }
    return ferror(__stdinp) ? 1 : 0;
}
