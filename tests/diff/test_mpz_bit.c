#include <gmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t rng_state = 0xdeadc0de12345678ULL;
static uint64_t next_u64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rand_mpz(mpz_ptr x, int max_limbs) {
    int n = (int)(next_u64() % (uint64_t)(max_limbs + 1));
    if (n == 0) {
        mpz_set_ui(x, 0);
        return;
    }
    mp_ptr p = mpz_limbs_write(x, n);
    for (int i = 0; i < n; i++) p[i] = (mp_limb_t)next_u64();
    if (p[n - 1] == 0) p[n - 1] = 1;
    int neg = (int)(next_u64() & 1);
    mpz_limbs_finish(x, neg ? -n : n);
}

static void print_z(const char *tag, mpz_srcptr x) {
    char *s = mpz_get_str(NULL, 16, x);
    printf("%s:%s\n", tag, s);
    free(s);
}

int main(void) {
    mpz_t a, b, r, t;
    mpz_inits(a, b, r, t, NULL);

    /* Limb-crossing two's complement boundary: -(2^64 - 1) & -2 == -2^64 */
    mpz_set_ui(a, 1);
    mpz_mul_2exp(a, a, 64);
    mpz_sub_ui(a, a, 1);
    mpz_neg(a, a);
    mpz_set_si(b, -2);
    mpz_and(r, a, b); print_z("edge_and", r);
    mpz_ior(r, a, b); print_z("edge_ior", r);
    mpz_xor(r, a, b); print_z("edge_xor", r);
    mpz_com(r, a);    print_z("edge_com", r);

    const mp_bitcnt_t bit_positions[] = {0, 1, 5, 63, 64, 65, 127, 128, 191, 200};

    for (int iter = 0; iter < 150; iter++) {
        if (iter == 0) { mpz_set_ui(a, 0); mpz_set_si(b, -1); }
        else if (iter == 1) { mpz_set_si(a, -1); mpz_set_si(b, -2); }
        else if (iter == 2) { mpz_set_si(a, -1); mpz_mul_2exp(a, a, 128); mpz_set_ui(b, 1); }
        else { rand_mpz(a, 6); rand_mpz(b, 6); }

        mpz_and(r, a, b);
        mpz_set(t, a); mpz_and(t, t, b);
        if (mpz_cmp(r, t) != 0) return 1;
        if (iter < 20 || iter % 15 == 0) print_z("and", r);

        mpz_ior(r, a, b);
        mpz_set(t, b); mpz_ior(t, a, t);
        if (mpz_cmp(r, t) != 0) return 1;
        if (iter < 20 || iter % 15 == 0) print_z("ior", r);

        mpz_xor(r, a, b);
        mpz_set(t, a); mpz_xor(t, t, b);
        if (mpz_cmp(r, t) != 0) return 1;
        if (iter < 20 || iter % 15 == 0) print_z("xor", r);

        mpz_com(r, a);
        mpz_set(t, a); mpz_com(t, t);
        if (mpz_cmp(r, t) != 0) return 1;
        if (iter < 20 || iter % 15 == 0) print_z("com", r);

        printf("pop=%lu ham=%lu\n", (unsigned long)mpz_popcount(a), (unsigned long)mpz_hamdist(a, b));

        for (size_t bi = 0; bi < sizeof(bit_positions) / sizeof(bit_positions[0]); bi++) {
            mp_bitcnt_t pos = bit_positions[bi];
            if (iter < 20) {
                printf("scan(%zu):%lu:%lu:tst=%d\n", bi,
                       (unsigned long)mpz_scan0(a, pos),
                       (unsigned long)mpz_scan1(a, pos),
                       mpz_tstbit(a, pos));
            }
            mpz_set(r, a); mpz_setbit(r, pos);
            if (iter < 10 && bi < 5) print_z("setb", r);
            mpz_set(r, a); mpz_clrbit(r, pos);
            if (iter < 10 && bi < 5) print_z("clrb", r);
            mpz_set(r, a); mpz_combit(r, pos);
            if (iter < 10 && bi < 5) print_z("comb", r);
        }
    }

    mpz_clears(a, b, r, t, NULL);
    return 0;
}
