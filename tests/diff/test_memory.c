#include <gmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0x123456789abcdef0ULL;
static uint64_t next_u64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#define MAX_TRACK 1024
static struct {
    void *ptr;
    size_t sz;
} tracked[MAX_TRACK];

static int alloc_calls = 0;
static int realloc_calls = 0;
static int free_calls = 0;
static int size_mismatches = 0;
static size_t live_bytes = 0;

static void *my_alloc(size_t sz) {
    void *p = malloc(sz);
    alloc_calls++;
    live_bytes += sz;
    for (int i = 0; i < MAX_TRACK; i++) {
        if (tracked[i].ptr == NULL) {
            tracked[i].ptr = p;
            tracked[i].sz = sz;
            break;
        }
    }
    return p;
}

static void *my_realloc(void *ptr, size_t old_sz, size_t new_sz) {
    realloc_calls++;
    if (ptr == NULL) {
        return my_alloc(new_sz);
    }
    for (int i = 0; i < MAX_TRACK; i++) {
        if (tracked[i].ptr == ptr) {
            if (tracked[i].sz != old_sz) size_mismatches++;
            live_bytes -= tracked[i].sz;
            void *np = realloc(ptr, new_sz);
            tracked[i].ptr = np;
            tracked[i].sz = new_sz;
            live_bytes += new_sz;
            return np;
        }
    }
    return realloc(ptr, new_sz);
}

static void my_free(void *ptr, size_t sz) {
    free_calls++;
    if (ptr == NULL) return;
    for (int i = 0; i < MAX_TRACK; i++) {
        if (tracked[i].ptr == ptr) {
            if (tracked[i].sz != sz) size_mismatches++;
            live_bytes -= tracked[i].sz;
            tracked[i].ptr = NULL;
            tracked[i].sz = 0;
            break;
        }
    }
    free(ptr);
}

int main(void) {
    printf("limb_bits=%d numb_bits=%d mp_bits_per_limb=%d ver_ok=%d\n",
           GMP_LIMB_BITS, GMP_NUMB_BITS, mp_bits_per_limb,
           gmp_version != NULL && gmp_version[0] >= '6');

    void *(*def_a)(size_t) = NULL;
    void *(*def_r)(void *, size_t, size_t) = NULL;
    void (*def_f)(void *, size_t) = NULL;
    mp_get_memory_functions(&def_a, &def_r, &def_f);
    printf("defaults_nonnull=%d\n", def_a != NULL && def_r != NULL && def_f != NULL);

    mp_set_memory_functions(my_alloc, my_realloc, my_free);
    void *(*cur_a)(size_t) = NULL;
    void *(*cur_r)(void *, size_t, size_t) = NULL;
    void (*cur_f)(void *, size_t) = NULL;
    mp_get_memory_functions(&cur_a, &cur_r, &cur_f);
    printf("custom_installed=%d\n", cur_a == my_alloc && cur_r == my_realloc && cur_f == my_free);

    /* Partial NULL check */
    mp_get_memory_functions(&cur_a, NULL, NULL);
    printf("partial_get=%d\n", cur_a == my_alloc);

    /* Large mpn_tdiv_qr (16384 x 128 limbs) to exceed stack scratch threshold and force custom allocator */
    mp_limb_t *np = malloc(16384 * sizeof(mp_limb_t));
    mp_limb_t *dp = malloc(128 * sizeof(mp_limb_t));
    mp_limb_t *qp = malloc((16384 - 128 + 1) * sizeof(mp_limb_t));
    mp_limb_t *rp = malloc(128 * sizeof(mp_limb_t));
    for (int i = 0; i < 16384; i++) np[i] = (mp_limb_t)next_u64();
    for (int i = 0; i < 128; i++) dp[i] = (mp_limb_t)next_u64();
    np[16383] |= 1;
    dp[127] |= 1;
    mpn_tdiv_qr(qp, rp, 0, np, 16384, dp, 128);

    mp_limb_t up[200], vp[150], gp[150], sp[152];
    for (int i = 0; i < 200; i++) up[i] = (mp_limb_t)next_u64();
    for (int i = 0; i < 150; i++) vp[i] = (mp_limb_t)next_u64();
    up[199] |= 1;
    vp[149] |= 1;
    mp_size_t sn = 0;
    mp_size_t gn = mpn_gcdext(gp, sp, &sn, up, 200, vp, 150);

    printf("used_custom_alloc=%d live_zero=%d size_mismatch=%d\n",
           alloc_calls > 0, live_bytes == 0, size_mismatches == 0);
    printf("q0=%016lx q_top=%016lx r0=%016lx gn=%ld sn=%ld g0=%016lx\n",
           (unsigned long)qp[0], (unsigned long)qp[16384 - 128], (unsigned long)rp[0],
           (long)gn, (long)sn, (unsigned long)gp[0]);
    free(np);
    free(dp);
    free(qp);
    free(rp);

    /* Partial NULL restore */
    mp_set_memory_functions(my_alloc, NULL, NULL);
    mp_get_memory_functions(&cur_a, &cur_r, &cur_f);
    printf("partial_reset=%d\n", cur_a == my_alloc && cur_r == def_r && cur_f == def_f);

    /* Full NULL restore */
    mp_set_memory_functions(NULL, NULL, NULL);
    mp_get_memory_functions(&cur_a, &cur_r, &cur_f);
    printf("full_reset=%d\n", cur_a == def_a && cur_r == def_r && cur_f == def_f);

    return 0;
}
