/* Two ordinary threads, no affinity or process-wide configuration changes. */
#include <stdatomic.h>
#include <stdint.h>
#ifdef ARCHSEM_MINIMAL_DARWIN_SDK
/* Declarations for the SDK-free cross build; an ordinary Darwin build uses pthread.h. */
typedef struct _opaque_pthread_t *pthread_t;
extern int pthread_create(pthread_t *, const void *, void *(*)(void *), void *);
extern int pthread_join(pthread_t, void **);
extern int printf(const char *, ...);
#else
#include <pthread.h>
#include <stdio.h>
#endif

#define ROUNDS 65536
#define REPEATS 4
#ifndef ARCHSEM_PEER_SKEW_MASK
#define ARCHSEM_PEER_SKEW_MASK 63
#endif
typedef _Atomic(uint64_t) Word;
struct Slot { _Alignas(128) Word value; };
typedef uint64_t (*Sequence)(Word *, Word *);
struct Trial {
    struct Slot left, right, epoch, ready, done, result;
    Sequence sequence;
};
_Static_assert(sizeof(struct Slot) == 128, "counter spacing");
#define PAIR(name, ...) extern uint64_t name(Word *, Word *);
#define FENCED PAIR
#include "forms.def"
#undef PAIR
#undef FENCED

struct Kernel { const char *name; Sequence sequence; };
static const struct Kernel kernels[] = {
#define PAIR(name, ...) {#name, name},
#define FENCED PAIR
#include "forms.def"
#undef PAIR
#undef FENCED
};

static void await_epoch(const struct Slot *slot, uint64_t round) {
    while (atomic_load_explicit(&slot->value, memory_order_acquire) != round) {
        __asm__ volatile ("yield");
    }
}

static void *peer(void *context) {
    struct Trial *s = context;
    for (uint64_t round = 1; round <= ROUNDS; round++) {
        await_epoch(&s->epoch, round);
        atomic_store_explicit(&s->ready.value, round, memory_order_release);
        /* Vary the launch skew without adding any operation inside the litmus. */
        for (unsigned n = (round - 1) & ARCHSEM_PEER_SKEW_MASK; n > 0; --n)
            __asm__ volatile ("nop");
        uint64_t right = s->sequence(&s->right.value, &s->left.value);
        atomic_store_explicit(&s->result.value, right, memory_order_relaxed);
        atomic_store_explicit(&s->done.value, round, memory_order_release);
    }
    return 0;
}

static int sample(const struct Kernel *k, unsigned repeat) {
    struct Trial s = {.sequence = k->sequence};
    uint64_t counts[4] = {0}, invalid = 0;
    pthread_t thread;
    if (pthread_create(&thread, 0, peer, &s) != 0) return 2;
    for (uint64_t round = 1; round <= ROUNDS; round++) {
        atomic_store_explicit(&s.left.value, 0, memory_order_relaxed);
        atomic_store_explicit(&s.right.value, 0, memory_order_relaxed);
        atomic_store_explicit(&s.epoch.value, round, memory_order_release);
        await_epoch(&s.ready, round);
        uint64_t left = k->sequence(&s.left.value, &s.right.value);
        await_epoch(&s.done, round);
        uint64_t right = atomic_load_explicit(&s.result.value, memory_order_relaxed);
        if (left <= 1 && right <= 1) counts[left * 2 + right]++;
        else invalid++;
    }
    if (pthread_join(thread, 0) != 0) return 3;
    printf("{\"sequence\":\"%s\",\"repeat\":%u,\"rounds\":%u,"
           "\"outcomes\":[%llu,%llu,%llu,%llu],\"invalid\":%llu}\n",
           k->name, repeat, ROUNDS, (unsigned long long)counts[0],
           (unsigned long long)counts[1], (unsigned long long)counts[2],
           (unsigned long long)counts[3], (unsigned long long)invalid);
    return invalid != 0;
}

int main(void) {
    const unsigned n = sizeof(kernels) / sizeof(kernels[0]);
    for (unsigned repeat = 0; repeat < REPEATS; repeat++) {
        for (unsigned i = 0; i < n; i++) {
            int rc = sample(&kernels[(i + repeat) % n], repeat);
            if (rc) return rc;
        }
    }
    return 0;
}
