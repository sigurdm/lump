#include <gmp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint64_t rng_state = 0xfeedfacecafebeefULL;
static uint64_t next_u64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t edge_limb(int idx) {
    switch (idx) {
        case 0: return 0ULL;
        case 1: return 1ULL;
        case 2: return ~0ULL;
        case 3: return ~0ULL - 1;
        case 4: return 1ULL << 63;
        case 5: return (1ULL << 63) - 1;
        case 6: return 0x5555555555555555ULL;
        case 7: return 0xaaaaaaaaaaaaaaaaULL;
        default: return next_u64();
    }
}

static void fill_vec(mp_limb_t *p, mp_size_t n, int mode) {
    for (mp_size_t i = 0; i < n; i++) {
        p[i] = (mode < 8) ? edge_limb(mode) : (mp_limb_t)next_u64();
    }
}

static void print_limbs(const char *tag, mp_limb_t extra, const mp_limb_t *p, mp_size_t n) {
    printf("%s:%016lx", tag, (unsigned long)extra);
    for (mp_size_t i = 0; i < n; i++) {
        printf(":%016lx", (unsigned long)p[i]);
    }
    putchar('\n');
}

int main(void) {
    mp_limb_t a[40], b[40], r[40];

    /* 1. add_n / sub_n / add_1 / sub_1 / add / sub / neg (n >= 1 per GMP manual) */
    for (int iter = 0; iter < 550; iter++) {
        mp_size_t n = 1 + (iter % 24);
        int mode = iter < 8 ? iter : 99;
        fill_vec(a, n, mode);
        fill_vec(b, n, (iter + 3) < 8 ? (iter + 3) : 99);

        mp_limb_t c = mpn_add_n(r, a, b, n);
        if (iter < 30 || iter % 50 == 0) print_limbs("add_n", c, r, n);

        /* Verify sub_n reverses add_n */
        mp_limb_t br = mpn_sub_n(r, r, b, n);
        if (br != c || (n > 0 && mpn_cmp(r, a, n) != 0)) {
            printf("MISMATCH add/sub roundtrip iter=%d\n", iter);
            return 1;
        }

        if (n > 0) {
            mp_limb_t s2 = (iter < 8) ? edge_limb(iter) : (mp_limb_t)next_u64();
            mp_limb_t c1 = mpn_add_1(r, a, n, s2);
            mp_limb_t b1 = mpn_sub_1(r, r, n, s2);
            if (c1 != b1 || mpn_cmp(r, a, n) != 0) {
                printf("MISMATCH add1/sub1 roundtrip iter=%d\n", iter);
                return 1;
            }
            if (iter < 25 || iter % 60 == 0) {
                c1 = mpn_add_1(r, a, n, s2);
                print_limbs("add_1", c1, r, n);
                b1 = mpn_sub_1(r, a, n, s2);
                print_limbs("sub_1", b1, r, n);
            }

            mp_size_t n2 = 1 + (iter % n);
            mp_limb_t ca = mpn_add(r, a, n, b, n2);
            if (iter < 25 || iter % 60 == 0) print_limbs("add", ca, r, n);
            mp_limb_t cb = mpn_sub(r, a, n, b, n2);
            if (iter < 25 || iter % 60 == 0) print_limbs("sub", cb, r, n);
        }

        /* neg disjoint and in-place */
        mp_limb_t ng = mpn_neg(r, a, n);
        mp_limb_t ng2 = mpn_neg(a, a, n);
        if (ng != ng2 || (n > 0 && mpn_cmp(r, a, n) != 0)) {
            printf("MISMATCH neg inplace iter=%d\n", iter);
            return 1;
        }
        if (iter < 25 || iter % 60 == 0) print_limbs("neg", ng, r, n);
    }

    /* 2. lshift / rshift (disjoint, in-place, and shifted overlap!) */
    const unsigned int counts[] = {1, 2, 7, 31, 32, 63};
    for (int iter = 0; iter < 500; iter++) {
        mp_size_t n = 1 + (iter % 20);
        unsigned int cnt = counts[iter % 6];
        fill_vec(a, n, iter < 8 ? iter : 99);

        mp_limb_t hi = mpn_lshift(r, a, n, cnt);
        if (iter < 30 || iter % 50 == 0) print_limbs("lsh", hi, r, n);

        /* in-place lshift */
        memcpy(b, a, (size_t)n * sizeof(mp_limb_t));
        if (mpn_lshift(b, b, n, cnt) != hi || mpn_cmp(b, r, n) != 0) {
            printf("MISMATCH lshift inplace\n");
            return 1;
        }

        /* overlap rp > sp: rp = buf + 1, sp = buf */
        mp_limb_t ov[24];
        memcpy(ov, a, (size_t)n * sizeof(mp_limb_t));
        if (mpn_lshift(ov + 1, ov, n, cnt) != hi || mpn_cmp(ov + 1, r, n) != 0) {
            printf("MISMATCH lshift overlap\n");
            return 1;
        }

        mp_limb_t lo = mpn_rshift(r, a, n, cnt);
        if (iter < 30 || iter % 50 == 0) print_limbs("rsh", lo, r, n);

        /* overlap rp < sp: rp = buf, sp = buf + 1 */
        memcpy(ov + 1, a, (size_t)n * sizeof(mp_limb_t));
        if (mpn_rshift(ov, ov + 1, n, cnt) != lo || mpn_cmp(ov, r, n) != 0) {
            printf("MISMATCH rshift overlap\n");
            return 1;
        }
    }

    /* 3. cmp, zero_p, copyi, copyd, zero, com, 8 bitwise ops, popcount, hamdist */
    /* n == 0 cases for functions that allow n >= 0 */
    printf("cmp0=%d\n", mpn_cmp(a, b, 0));
    mpn_copyi(r, a, 0);
    mpn_copyd(r, a, 0);
    mpn_zero(r, 0);

    for (int iter = 0; iter < 500; iter++) {
        mp_size_t n = 1 + (iter % 18);
        fill_vec(a, n, iter < 8 ? iter : 99);
        fill_vec(b, n, (iter & 1) ? 99 : (iter < 8 ? iter : 0));

        int cval = mpn_cmp(a, b, n);
        int zp = mpn_zero_p(a, n);
        mpn_com(r, a, n);
        mp_bitcnt_t pc = mpn_popcount(a, n);
        mp_bitcnt_t hd = mpn_hamdist(a, b, n);

        if (iter < 25 || iter % 50 == 0) {
            printf("cmp=%d zp=%d pc=%lu hd=%lu", cval, zp, (unsigned long)pc, (unsigned long)hd);
            print_limbs(" com", 0, r, n);
        }

        if (n > 0) {
            mp_limb_t buf[24];
            fill_vec(buf, n + 2, 99);
            memcpy(r, buf + 2, (size_t)n * sizeof(mp_limb_t));
            mpn_copyi(buf, buf + 2, n);
            if (mpn_cmp(buf, r, n) != 0) return 1;

            fill_vec(buf, n + 2, 99);
            memcpy(r, buf, (size_t)n * sizeof(mp_limb_t));
            mpn_copyd(buf + 2, buf, n);
            if (mpn_cmp(buf + 2, r, n) != 0) return 1;

            mpn_zero(buf, n);
            if (mpn_zero_p(buf, n) != 1) return 1;
        }

        mpn_and_n(r, a, b, n);  if (iter < 12) print_limbs("and", 0, r, n);
        mpn_andn_n(r, a, b, n); if (iter < 12) print_limbs("andn", 0, r, n);
        mpn_nand_n(r, a, b, n); if (iter < 12) print_limbs("nand", 0, r, n);
        mpn_ior_n(r, a, b, n);  if (iter < 12) print_limbs("ior", 0, r, n);
        mpn_iorn_n(r, a, b, n); if (iter < 12) print_limbs("iorn", 0, r, n);
        mpn_nior_n(r, a, b, n); if (iter < 12) print_limbs("nior", 0, r, n);
        mpn_xor_n(r, a, b, n);  if (iter < 12) print_limbs("xor", 0, r, n);
        mpn_xnor_n(r, a, b, n); if (iter < 12) print_limbs("xnor", 0, r, n);
    }

    /* 4. scan0 / scan1 */
    const mp_bitcnt_t starts[] = {0, 1, 17, 63, 64, 65, 127, 128, 255};
    for (int iter = 0; iter < 100; iter++) {
        mp_size_t n = 6;
        fill_vec(a, n, 99);
        if (iter % 3 == 0) a[0] = 0;
        if (iter % 5 == 0) a[1] = ~0ULL;
        a[5] = 0xaaaaaaaaaaaaaaaaULL; /* guarantees both 0 and 1 sentinel bits exist */
        mp_bitcnt_t start = starts[iter % 9];
        mp_bitcnt_t s0 = mpn_scan0(a, start);
        mp_bitcnt_t s1 = mpn_scan1(a, start);
        printf("scan start=%lu s0=%lu s1=%lu\n",
               (unsigned long)start, (unsigned long)s0, (unsigned long)s1);
    }

    return 0;
}
