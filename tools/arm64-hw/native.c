/* Native side of the instruction differential. The switch is a whitelist of
 * literal instruction words. Input data never becomes code or an address.
 * Execute optional instructions in a process the driver can discard on a trap.
 */
#include <stdint.h>

#if !defined(__aarch64__) || defined(__AARCH64EB__)
#error "The hardware adapter requires a little-endian AArch64 target"
#endif

#define WORD_TEXT_(word) #word
#define WORD_TEXT(word) WORD_TEXT_(word)

static void amx_seed_rows(const uint64_t in[12], uint64_t x[8], uint64_t y[8], uint64_t dst[8]) {
    for (unsigned i = 0; i < 8; ++i) {
        x[i] = in[5 + i % 2];
        y[i] = in[7 + i % 2];
        dst[i] = in[3 + i % 2];
    }
}

static void amx_result(const uint64_t in[12], const uint64_t dst[8], uint64_t out[5]) {
    out[0] = in[0];
    out[1] = dst[0];
    out[2] = dst[1];
    out[3] = in[9];
    out[4] = in[11];
}

/* A composite test for Apple AMX's vector MAC16 mode. Only fixed controls
 * and aligned, private 64-byte rows reach the unit. Do all transfers between
 * SET and CLR in one block so no compiler-generated call can use the unit.
 * X[0] repeats v1, Y[0] repeats v2 and the initial Z[0] repeats v0. Return
 * the first 128 bits of Z[0] in the vector result slot.
 */
static void amx_mac16(const uint64_t in[12], uint64_t out[5]) {
    _Alignas(64) uint64_t x[8], y[8], z[8];
    amx_seed_rows(in, x, y, z);

    __asm__ volatile (
        "nop\n\tnop\n\tnop\n\t.inst 0x00201220\n\t" /* SET */
        "mov x0, %[x]\n\t.inst 0x00201000\n\t"      /* LDX */
        "mov x0, %[y]\n\t.inst 0x00201020\n\t"      /* LDY */
        "mov x0, %[z]\n\t.inst 0x00201080\n\t"      /* LDZ */
        "mov x0, #0x8000000000000000\n\t"
        ".inst 0x002011c0\n\t"                      /* MAC16 */
        "mov x0, %[z]\n\t.inst 0x002010a0\n\t"      /* STZ */
        "nop\n\tnop\n\tnop\n\t.inst 0x00201221"      /* CLR */
        :
        : [x] "r"(x), [y] "r"(y), [z] "r"(z)
        : "x0", "memory");

    amx_result(in, z, out);
}

/* GenLUT reads AMX X[0] and table Y[3], writing X[2]. The top byte of
 * each transfer operand selects the row; its low 56 bits address private
 * aligned storage. Scalar X0/X1 hold only the two literal GenLUT controls.
 */
enum genlut_form { amx_genlut_indices_i32, amx_genlut_lookup_u32 };

static void amx_genlut(enum genlut_form form, const uint64_t in[12], uint64_t out[5]) {
    _Alignas(64) uint64_t x[8], y[8], dst[8];
    amx_seed_rows(in, x, y, dst);
    const uint64_t addr_mask = UINT64_C(0x00ffffffffffffff);
    const uint64_t src = (uintptr_t)x & addr_mask;
    const uint64_t table = ((uintptr_t)y & addr_mask) | (UINT64_C(3) << 56);
    const uint64_t dest = ((uintptr_t)dst & addr_mask) | (UINT64_C(2) << 56);
    const int lookup = form == amx_genlut_lookup_u32;
    const uint64_t control = lookup ? UINT64_C(0x3960000000200000) : UINT64_C(0x3860000000200000);

    __asm__ volatile (
        "nop\n\tnop\n\tnop\n\t.inst 0x00201220\n\t" /* SET */
        "mov x0, %[src]\n\t.inst 0x00201000\n\t"     /* LDX X[0] */
        "mov x0, %[table]\n\t.inst 0x00201020\n\t"   /* LDY Y[3] */
        "mov x0, %[dest]\n\t.inst 0x00201000\n\t"    /* LDX X[2] */
        "cbnz %w[lookup], 1f\n\t"
        "mov x0, %[control]\n\t.inst 0x002012c0\n\tb 2f\n\t"
        "1: mov x1, %[control]\n\t.inst 0x002012c1\n\t"
        "2: mov x0, %[dest]\n\t.inst 0x00201040\n\t" /* STX X[2] */
        "nop\n\tnop\n\tnop\n\t.inst 0x00201221"      /* CLR */
        :
        : [src] "r"(src), [table] "r"(table), [dest] "r"(dest),
          [lookup] "r"(lookup), [control] "r"(control)
        : "x0", "x1", "memory");
    amx_result(in, dst, out);
}

/* Access to this per-thread EL0 register depends on the system's EnAFP
 * policy. Only DAZ[0] and FTZ[1] are written; compare the entire readback.
 * The worker terminates on a trap and no code runs with modified AFPCR
 * between calls. Padding slots are not observations for this composite.
 */
static void apple_afpcr_roundtrip(const uint64_t in[12], uint64_t out[5]) {
    uint64_t observed;
    __asm__ volatile (
        ".inst 0xd53ef2a9\n\t"       /* MRS X9, AFPCR_EL0 */
        "and x9, x9, #3\n\t"
        "and x1, %[requested], #3\n\t"
        ".inst 0xd51ef2a1\n\t"       /* MSR AFPCR_EL0, X1 */
        "isb\n\t"
        ".inst 0xd53ef2a0\n\t"       /* MRS X0, AFPCR_EL0 */
        ".inst 0xd51ef2a9\n\t"       /* MSR AFPCR_EL0, X9 */
        "isb\n\t"
        "mov %[observed], x0"
        : [observed] "=r"(observed)
        : [requested] "r"(in[1])
        : "x0", "x1", "x9", "memory");
    out[0] = observed;
    for (unsigned i = 1; i < 5; ++i)
        out[i] = 0;
}

/* The block owns every architectural operand of an ordinary catalogue word.
 * Loading NZCV last and reading it first keeps dispatch and capture from
 * affecting conditional instructions. Restore caller FP state before return.
 */
#define RUN_WORD(word) __asm__ volatile (                           \
    "mrs x9, fpcr\n\t"                                              \
    "mrs x10, fpsr\n\t"                                             \
    "ldp x0, x1, [%[in]]\n\t"                                       \
    "ldr x2, [%[in], #16]\n\t"                                      \
    "ldur q0, [%[in], #24]\n\t"                                     \
    "ldur q1, [%[in], #40]\n\t"                                     \
    "ldur q2, [%[in], #56]\n\t"                                     \
    "ldp x11, x12, [%[in], #80]\n\t"                                \
    "msr fpcr, x11\n\t"                                             \
    "msr fpsr, x12\n\t"                                             \
    "ldr x11, [%[in], #72]\n\t"                                     \
    "msr nzcv, x11\n\t"                                             \
    ".inst " WORD_TEXT(word) "\n\t"                                 \
    "mrs x11, nzcv\n\t"                                             \
    "mrs x12, fpsr\n\t"                                             \
    "str x0, [%[out]]\n\t"                                          \
    "stur q0, [%[out], #8]\n\t"                                     \
    "stp x11, x12, [%[out], #24]\n\t"                               \
    "msr fpcr, x9\n\t"                                              \
    "msr fpsr, x10"                                                 \
    : : [in] "r"(in), [out] "r"(out)                                \
    : "x0", "x1", "x2", "x9", "x10", "x11", "x12",                 \
      "v0", "v1", "v2", "cc", "memory")

/* in = x0, x1, x2, (v0, v1, v2 as low/high u64 pairs), NZCV, FPCR, FPSR.
 * out = x0, v0 low/high, NZCV, FPSR. The buffers must not overlap.
 * 0 means success, 1 means an unknown word, 2 means invalid control input.
 * The flag mask also admits Apple P/A (bits 27:26) for an enabled host.
 * FPCR allows RMode, FZ, DN, AHP, FZ16, EBF, NEP, AH and FIZ.
 * FPSR allows QC, IDC and the five IEEE flags.
 */
int archsem_native(uint32_t word, const uint64_t in[12], uint64_t out[5]) {
    if ((in[9] & ~UINT64_C(0xfc000000)) ||
        (in[10] & ~UINT64_C(0x07c82007)) ||
        (in[11] & ~UINT64_C(0x0800009f))) {
        return 2;
    }
    if (in[10] & UINT64_C(0x04082007)) {
        uint64_t saved, observed;
        __asm__ volatile("mrs %0, fpcr\n\tmsr fpcr, %2\n\tmrs %1, fpcr\n\tmsr fpcr, %0"
                         : "=&r"(saved), "=&r"(observed) : "r"(in[10]) : "memory");
        if (observed != in[10]) return 3;
    }
    switch (word) {
#define OP(name, code) case code:                 \
        if (code == 0x002011c0)                   \
            amx_mac16(in, out);                   \
        else if (code == 0xd53ef2a0)               \
            apple_afpcr_roundtrip(in, out);       \
        else                                      \
            RUN_WORD(code);                       \
        return 0;
#include "catalog.def"
#include "integer-extra.def"
#include "scalar-extra.def"
#include "vector-extra.def"
#include "alias-extra.def"
#undef OP
#define OP(name, code) case code: amx_genlut(name, in, out); return 0;
#include "apple-extra.def"
#undef OP
    default:
        return 1;
    }
}
