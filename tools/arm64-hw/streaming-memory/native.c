#include <stddef.h>
#include <stdint.h>

extern long read(int, void *, size_t);
extern long write(int, const void *, size_t);
extern void stream_memory_info(uint64_t *);
extern int stream_memory_run(uint64_t, void *, void *, void *, int64_t, uint64_t *);

enum { FORMS = 0
#define FORM(id, word, assembly) +1
#include "forms.def"
#undef FORM
};

static int io(int writing, void *buf, size_t size) {
    size_t done = 0;
    while (done < size) {
        long n = writing ? write(1, (char *)buf + done, size - done)
                         : read(0, (char *)buf + done, size - done);
        if (n <= 0) return !writing && n == 0 && done == 0 ? 1 : 2;
        done += (size_t)n;
    }
    return 0;
}

int main(void) {
    uint64_t info[2], fields[3], measured[6];
    uint8_t z[4 * 256], p[3 * 32], arena[14 * 256 + 64];
    stream_memory_info(info);
    size_t n = info[1];
    if (info[0] != 0 || !n || n > 256 || n % 16 || io(1, info, sizeof(info))) return 2;
    for (;;) {
        int rc = io(0, fields, sizeof(fields));
        if (rc) return rc == 1 ? 0 : rc;
        int64_t index = (int64_t)fields[1];
        if (fields[0] >= FORMS || index < -3 || index > 3 || fields[2] > 3) return 2;
        size_t mem = 14 * n + 64;
        if (io(0, z, 4 * n) || io(0, p, 3 * n / 8) || io(0, arena, mem)) return 2;
        if (stream_memory_run(fields[0], z, p, arena + 6 * n + 32 + fields[2], index, measured)) return 3;
        if (io(1, measured, sizeof(measured)) || io(1, z, 4 * n)
            || io(1, p, 3 * n / 8) || io(1, arena, mem)) return 2;
    }
}
