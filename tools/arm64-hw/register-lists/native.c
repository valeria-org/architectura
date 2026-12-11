#include <stddef.h>
#include <stdint.h>

extern long read(int, void *, size_t);
extern long write(int, const void *, size_t);
extern uint64_t arm64_list(const void *, void *, unsigned, void *);

struct row {
    uint64_t tag;
    uint8_t q[512];
    uint8_t arena[128];
};
_Static_assert(sizeof(struct row) == 648, "register-list record size");

int main(void) {
    struct row in, out;
    for (;;) {
        size_t used = 0;
        while (used < sizeof(in)) {
            long n = read(0, (char *)&in + used, sizeof(in) - used);
            if (!n && !used) return 0;
            if (n <= 0) return 2;
            used += (size_t)n;
        }
        if (in.tag > UINT32_MAX) return 3;
        for (size_t i = 0; i < sizeof(in.arena); i++) out.arena[i] = in.arena[i];
        out.tag = arm64_list(in.q, out.q, (unsigned)in.tag, out.arena + 32);
        if (out.tag > 64) return 3;
        used = 0;
        while (used < sizeof(out)) {
            long n = write(1, (const char *)&out + used, sizeof(out) - used);
            if (n <= 0) return 4;
            used += (size_t)n;
        }
    }
}
