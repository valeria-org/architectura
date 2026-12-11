#include <stdint.h>

// Each catalog entry is a single fixed load/store using x1 as the base.
// The entire scratch region is observed, including neighboring bytes.
int archsem_memory(uint32_t word, const uint64_t in[12], uint64_t out[5]) {
    _Alignas(16) uint64_t bytes[2] = {in[3], in[4]};
    uint64_t x0, flags, status, saved_flags, saved_status;
#define OP(name, encoding)                                                   \
    case encoding:                                                           \
        __asm__ volatile(                                                    \
            "mrs %[sf], nzcv\n\t" "mrs %[ss], fpsr\n\t"                        \
            "msr nzcv, %[nf]\n\t" "msr fpsr, %[ns]\n\t"                        \
            "mov x0, %[value]\n\t" "mov x1, %[base]\n\t" "mov x2, %[src]\n\t"    \
            ".long " #encoding "\n\t"                                         \
            "mov %[result], x0\n\t" "mrs %[flags], nzcv\n\t"                    \
            "mrs %[status], fpsr\n\t" "msr fpsr, %[ss]\n\t" "msr nzcv, %[sf]"    \
            : [sf] "=&r"(saved_flags), [ss] "=&r"(saved_status),             \
              [result] "=&r"(x0), [flags] "=&r"(flags), [status] "=&r"(status) \
            : [nf] "r"(in[9]), [ns] "r"(in[11]), [value] "r"(in[0]),        \
              [base] "r"(bytes), [src] "r"(in[2])                            \
            : "x0", "x1", "x2", "cc", "memory");                             \
        break;
    switch (word) {
#include "memory.def"
#include "memory-extra.def"
    default: return 1;
    }
#undef OP
    out[0] = x0;
    out[1] = bytes[0];
    out[2] = bytes[1];
    out[3] = flags;
    out[4] = status;
    return 0;
}
