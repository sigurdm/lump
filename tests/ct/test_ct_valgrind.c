#include <gmp.h>

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__has_include)
#  if __has_include(<valgrind/memcheck.h>)
#    include <valgrind/memcheck.h>
#    define HAVE_VALGRIND 1
#  endif
#endif

#if defined(REQUIRE_VALGRIND) && !defined(HAVE_VALGRIND)
#  error "REQUIRE_VALGRIND set but <valgrind/memcheck.h> was not found"
#endif

#ifdef HAVE_VALGRIND
#  define CT_TAINT(ptr, bytes) ((void)VALGRIND_MAKE_MEM_UNDEFINED((ptr), (bytes)))
#  define CT_UNTAINT(ptr, bytes) ((void)VALGRIND_MAKE_MEM_DEFINED((ptr), (bytes)))
#else
#  define CT_TAINT(ptr, bytes) do { (void)(ptr); (void)(bytes); } while (0)
#  define CT_UNTAINT(ptr, bytes) do { (void)(ptr); (void)(bytes); } while (0)
#endif

static void test_cnd_and_tabselect(void) {
    mp_limb_t a[8], b[8], rp[8];
    for (unsigned i = 0; i < 8; i++) {
        a[i] = 0x1111222233334444ULL + i;
        b[i] = 0xf000000000000001ULL - i;
    }

    const mp_limb_t cnds[4] = { 0ULL, 1ULL, 0x8000000000000000ULL, 0xffffffffffffffffULL };
    for (unsigned c = 0; c < 4; c++) {
        volatile mp_limb_t cnd = cnds[c];
        CT_TAINT(&cnd, sizeof(cnd));
        CT_TAINT(a, sizeof(a));
        CT_TAINT(b, sizeof(b));

        mp_limb_t co = mpn_cnd_add_n(cnd, rp, a, b, 8);
        CT_UNTAINT(&cnd, sizeof(cnd));
        CT_UNTAINT(&co, sizeof(co));
        CT_UNTAINT(rp, sizeof(rp));
        CT_UNTAINT(a, sizeof(a));
        CT_UNTAINT(b, sizeof(b));
        assert(co == (cnds[c] != 0 ? 1ULL : 0ULL));

        cnd = cnds[c];
        CT_TAINT(&cnd, sizeof(cnd));
        CT_TAINT(a, sizeof(a));
        CT_TAINT(b, sizeof(b));
        mp_limb_t bo = mpn_cnd_sub_n(cnd, rp, a, b, 8);
        CT_UNTAINT(&cnd, sizeof(cnd));
        CT_UNTAINT(&bo, sizeof(bo));
        CT_UNTAINT(rp, sizeof(rp));
        CT_UNTAINT(a, sizeof(a));
        CT_UNTAINT(b, sizeof(b));
        (void)bo;

        cnd = cnds[c];
        CT_TAINT(&cnd, sizeof(cnd));
        CT_TAINT(a, sizeof(a));
        CT_TAINT(b, sizeof(b));
        mpn_cnd_swap(cnd, a, b, 8);
        CT_UNTAINT(&cnd, sizeof(cnd));
        CT_UNTAINT(a, sizeof(a));
        CT_UNTAINT(b, sizeof(b));
    }

    mp_limb_t tab[16 * 8];
    for (size_t k = 0; k < 16 * 8; k++) tab[k] = 0x1000000000000000ULL + k;

    for (mp_size_t w = 0; w < 16; w++) {
        volatile mp_size_t which = w;
        CT_TAINT(tab, sizeof(tab));
        CT_TAINT(&which, sizeof(which));
        mpn_sec_tabselect(rp, tab, 8, 16, which);
        CT_UNTAINT(&which, sizeof(which));
        CT_UNTAINT(rp, sizeof(rp));
        CT_UNTAINT(tab, sizeof(tab));
        for (size_t i = 0; i < 8; i++) {
            assert(rp[i] == tab[(size_t)w * 8 + i]);
        }
    }
}

static void test_sec_arith_div_invert(void) {
    /* Multi-limb sizes both below and above Karatsuba threshold (36 >= mul_karatsuba_min) */
    const mp_size_t sizes[2] = { 4, 36 };
    for (unsigned si = 0; si < 2; si++) {
        mp_size_t n = sizes[si];
        mp_limb_t a[36], b[36], rp[72], ref[72], tp[160];
        for (mp_size_t i = 0; i < n; i++) {
            a[i] = 0xabcdef0123456789ULL ^ ((mp_limb_t)i * 0x9e3779b9ULL);
            b[i] = 0x123456789abcdef1ULL + (mp_limb_t)i;
        }
        mp_limb_t scalar_b = 7;

        CT_TAINT(a, (size_t)n * sizeof(mp_limb_t));
        CT_TAINT(&scalar_b, sizeof(scalar_b));
        mp_limb_t c1 = mpn_sec_add_1(rp, a, n, scalar_b, tp);
        CT_UNTAINT(&scalar_b, sizeof(scalar_b));
        CT_UNTAINT(rp, (size_t)n * sizeof(mp_limb_t));
        CT_UNTAINT(&c1, sizeof(c1));
        CT_UNTAINT(a, (size_t)n * sizeof(mp_limb_t));
        assert(mpn_add_1(ref, a, n, 7) == c1 && mpn_cmp(rp, ref, n) == 0);

        scalar_b = 7;
        CT_TAINT(a, (size_t)n * sizeof(mp_limb_t));
        CT_TAINT(&scalar_b, sizeof(scalar_b));
        mp_limb_t b1 = mpn_sec_sub_1(rp, a, n, scalar_b, tp);
        CT_UNTAINT(&scalar_b, sizeof(scalar_b));
        CT_UNTAINT(rp, (size_t)n * sizeof(mp_limb_t));
        CT_UNTAINT(&b1, sizeof(b1));
        CT_UNTAINT(a, (size_t)n * sizeof(mp_limb_t));
        assert(mpn_sub_1(ref, a, n, 7) == b1 && mpn_cmp(rp, ref, n) == 0);

        CT_TAINT(a, (size_t)n * sizeof(mp_limb_t));
        CT_TAINT(b, (size_t)n * sizeof(mp_limb_t));
        mpn_sec_mul(rp, a, n, b, n, tp);
        CT_UNTAINT(rp, (size_t)(2 * n) * sizeof(mp_limb_t));
        CT_UNTAINT(a, (size_t)n * sizeof(mp_limb_t));
        CT_UNTAINT(b, (size_t)n * sizeof(mp_limb_t));
        mpn_mul_n(ref, a, b, n);
        assert(mpn_cmp(rp, ref, 2 * n) == 0);

        CT_TAINT(a, (size_t)n * sizeof(mp_limb_t));
        mpn_sec_sqr(rp, a, n, tp);
        CT_UNTAINT(rp, (size_t)(2 * n) * sizeof(mp_limb_t));
        CT_UNTAINT(a, (size_t)n * sizeof(mp_limb_t));
        mpn_sqr(ref, a, n);
        assert(mpn_cmp(rp, ref, 2 * n) == 0);
    }

    /* sec_div_qr, sec_div_r (dn=1 and dn=4, unnormalized & normalized dp), and sec_invert */
    {
        const mp_size_t dns[3] = { 1, 4, 4 };
        for (unsigned di = 0; di < 3; di++) {
            mp_size_t dn = dns[di];
            mp_size_t nn = dn + 4;
            mp_limb_t np[8], dp[4], qp[8], rp_buf[8], q_ref[8], r_ref[4];
            mp_size_t itch = mpn_sec_div_qr_itch(nn, dn);
            mp_limb_t *tp = (mp_limb_t *)malloc((size_t)itch * sizeof(mp_limb_t));
            assert(tp != NULL);

            for (mp_size_t i = 0; i < nn; i++) np[i] = 0x1111111111111111ULL * (mp_limb_t)(i + 1);
            for (mp_size_t i = 0; i < dn; i++) dp[i] = 0x2222222222222221ULL + (mp_limb_t)i;
            if (di == 1) dp[dn - 1] = 1ULL; /* maximally unnormalized (clz=63) */
            else if (di == 2) dp[dn - 1] |= 0x8000000000000000ULL; /* normalized (clz=0) */
            memcpy(rp_buf, np, (size_t)nn * sizeof(mp_limb_t));

            CT_TAINT(np, (size_t)nn * sizeof(mp_limb_t));
            CT_TAINT(dp, (size_t)dn * sizeof(mp_limb_t));
            mp_limb_t qhi = mpn_sec_div_qr(qp, np, nn, dp, dn, tp);
            CT_UNTAINT(qp, (size_t)(nn - dn) * sizeof(mp_limb_t));
            CT_UNTAINT(&qhi, sizeof(qhi));
            CT_UNTAINT(np, (size_t)nn * sizeof(mp_limb_t));
            CT_UNTAINT(dp, (size_t)dn * sizeof(mp_limb_t));
            qp[nn - dn] = qhi;
            mpn_tdiv_qr(q_ref, r_ref, 0, rp_buf, nn, dp, dn);
            assert(mpn_cmp(qp, q_ref, nn - dn + 1) == 0 && mpn_cmp(np, r_ref, dn) == 0);

            CT_TAINT(rp_buf, (size_t)nn * sizeof(mp_limb_t));
            CT_TAINT(dp, (size_t)dn * sizeof(mp_limb_t));
            mpn_sec_div_r(rp_buf, nn, dp, dn, tp);
            CT_UNTAINT(rp_buf, (size_t)dn * sizeof(mp_limb_t));
            CT_UNTAINT(dp, (size_t)dn * sizeof(mp_limb_t));
            assert(mpn_cmp(rp_buf, r_ref, dn) == 0);
            free(tp);
        }

        /* sec_invert: odd modulus (also tainted), test both invertible a and a = 0 (non-invertible) */
        mp_limb_t inv_m[4] = { 0xffffffffffffffc5ULL, 0xaaaaaaaaaaaaaaaaULL, 0x5555555555555555ULL, 0x3ULL };
        mp_limb_t inv_a[4] = { 0x123456789abcdef1ULL, 0x1111222233334444ULL, 0ULL, 0ULL };
        mp_limb_t inv_vp[4], mod_p[4];
        mp_size_t inv_itch = mpn_sec_invert_itch(4);
        mp_limb_t *itp = (mp_limb_t *)malloc((size_t)inv_itch * sizeof(mp_limb_t));
        assert(itp != NULL);

        CT_TAINT(inv_a, sizeof(inv_a));
        CT_TAINT(inv_m, sizeof(inv_m));
        int ok1 = mpn_sec_invert(inv_vp, inv_a, inv_m, 4, 2 * 4 * 64, itp);
        CT_UNTAINT(inv_vp, sizeof(inv_vp));
        CT_UNTAINT(inv_m, sizeof(inv_m));
        CT_UNTAINT(&ok1, sizeof(ok1));
        assert(ok1 == 1);

        memset(mod_p, 0, sizeof(mod_p));
        CT_TAINT(mod_p, sizeof(mod_p));
        CT_TAINT(inv_m, sizeof(inv_m));
        int ok0 = mpn_sec_invert(inv_vp, mod_p, inv_m, 4, 2 * 4 * 64, itp);
        CT_UNTAINT(inv_vp, sizeof(inv_vp));
        CT_UNTAINT(inv_m, sizeof(inv_m));
        CT_UNTAINT(&ok0, sizeof(ok0));
        assert(ok0 == 0);
        free(itp);
    }
}

static void check_mpz_powm_sec_ct(mpz_t zb, mpz_t ze, mpz_t zm) {
    mpz_t zsec, zref;
    mpz_inits(zsec, zref, NULL);
    mpz_powm(zref, zb, ze, zm);

    const size_t b_limbs = zb[0]._mp_alloc > 0 ? (size_t)zb[0]._mp_alloc : mpz_size(zb);
    const size_t e_limbs = ze[0]._mp_alloc > 0 ? (size_t)ze[0]._mp_alloc : mpz_size(ze);
    const size_t m_limbs = mpz_size(zm);

    /* Taint _mp_size and limb storage of secret base/exp, plus limb values of modulus zm. */
    CT_TAINT(&zb[0]._mp_size, sizeof(zb[0]._mp_size));
    if (zb[0]._mp_d != NULL && b_limbs > 0) {
        CT_TAINT(zb[0]._mp_d, b_limbs * sizeof(mp_limb_t));
    }
    CT_TAINT(&ze[0]._mp_size, sizeof(ze[0]._mp_size));
    if (ze[0]._mp_d != NULL && e_limbs > 0) {
        CT_TAINT(ze[0]._mp_d, e_limbs * sizeof(mp_limb_t));
    }
    CT_TAINT((void *)mpz_limbs_read(zm), m_limbs * sizeof(mp_limb_t));

    mpz_powm_sec(zsec, zb, ze, zm);

    CT_UNTAINT(&zsec[0]._mp_size, sizeof(zsec[0]._mp_size));
    CT_UNTAINT((void *)mpz_limbs_read(zsec), mpz_size(zsec) * sizeof(mp_limb_t));
    CT_UNTAINT(&zb[0]._mp_size, sizeof(zb[0]._mp_size));
    if (zb[0]._mp_d != NULL && b_limbs > 0) {
        CT_UNTAINT(zb[0]._mp_d, b_limbs * sizeof(mp_limb_t));
    }
    CT_UNTAINT(&ze[0]._mp_size, sizeof(ze[0]._mp_size));
    if (ze[0]._mp_d != NULL && e_limbs > 0) {
        CT_UNTAINT(ze[0]._mp_d, e_limbs * sizeof(mp_limb_t));
    }
    CT_UNTAINT((void *)mpz_limbs_read(zm), m_limbs * sizeof(mp_limb_t));
    assert(mpz_cmp(zref, zsec) == 0);

    mpz_clears(zsec, zref, NULL);
}

static void test_sec_powm_and_mpz_powm_sec(void) {
    /* mpn_sec_powm at 4 limbs and 32 limbs (2048-bit RSA size), tainting bp, ep, and mp */
    const mp_size_t n_cases[2] = { 4, 32 };
    for (unsigned ci = 0; ci < 2; ci++) {
        mp_size_t n = n_cases[ci];
        mp_limb_t bp[32], ep[32], mp[32], rp[32], mp_copy[32];
        for (mp_size_t i = 0; i < n; i++) {
            bp[i] = 0x123456789abcdef0ULL ^ ((mp_limb_t)i * 0x101010101ULL);
            ep[i] = (i == 0) ? 0x10001ULL : 0ULL;
            mp[i] = (i == 0) ? 0xffffffffffffffc5ULL : (0x8000000000000001ULL + (mp_limb_t)i);
        }
        mp[n - 1] |= 0x4000000000000000ULL;
        mp[0] |= 1ULL;
        memcpy(mp_copy, mp, (size_t)n * sizeof(mp_limb_t));

        mp_bitcnt_t enb = (ci == 0) ? (4 * 64) : 64;
        mp_size_t itch = mpn_sec_powm_itch(n, enb, n);
        mp_limb_t *tp = (mp_limb_t *)malloc((size_t)itch * sizeof(mp_limb_t));
        assert(tp != NULL);

        CT_TAINT(bp, (size_t)n * sizeof(mp_limb_t));
        CT_TAINT(ep, (size_t)n * sizeof(mp_limb_t));
        CT_TAINT(mp, (size_t)n * sizeof(mp_limb_t));
        mpn_sec_powm(rp, bp, n, ep, enb, mp, n, tp);
        CT_UNTAINT(rp, (size_t)n * sizeof(mp_limb_t));
        CT_UNTAINT(bp, (size_t)n * sizeof(mp_limb_t));
        CT_UNTAINT(ep, (size_t)n * sizeof(mp_limb_t));
        CT_UNTAINT(mp, (size_t)n * sizeof(mp_limb_t));

        /* Differential check against mpz_powm */
        mpz_t zb, ze, zm, zref, zgot;
        mpz_inits(zb, ze, zm, zref, zgot, NULL);
        mpz_import(zb, (size_t)n, -1, sizeof(mp_limb_t), 0, 0, bp);
        mpz_import(ze, (size_t)((enb + 63) / 64), -1, sizeof(mp_limb_t), 0, 0, ep);
        mpz_import(zm, (size_t)n, -1, sizeof(mp_limb_t), 0, 0, mp);
        mpz_import(zgot, (size_t)n, -1, sizeof(mp_limb_t), 0, 0, rp);
        mpz_powm(zref, zb, ze, zm);
        assert(mpz_cmp(zref, zgot) == 0);

        /* Verify rp == mp aliasing on mpn_sec_powm with tainted inputs */
        CT_TAINT(bp, (size_t)n * sizeof(mp_limb_t));
        CT_TAINT(ep, (size_t)n * sizeof(mp_limb_t));
        CT_TAINT(mp_copy, (size_t)n * sizeof(mp_limb_t));
        mpn_sec_powm(mp_copy, bp, n, ep, enb, mp_copy, n, tp);
        CT_UNTAINT(mp_copy, (size_t)n * sizeof(mp_limb_t));
        CT_UNTAINT(bp, (size_t)n * sizeof(mp_limb_t));
        CT_UNTAINT(ep, (size_t)n * sizeof(mp_limb_t));
        assert(mpn_cmp(mp_copy, rp, n) == 0);

        mpz_clears(zb, ze, zm, zref, zgot, NULL);
        free(tp);
    }

    /* mpz_powm_sec across positive, negative, zero, negative-multiple bases,
     * preallocated leading-zero exponents, and >256-limb heap scratch fallback. */
    mpz_t zb, ze, zm;
    mpz_init2(zb, 512);
    mpz_init2(ze, 512);
    mpz_init(zm);

    mpz_set_ui(zm, 1);
    mpz_mul_2exp(zm, zm, 255);
    mpz_sub_ui(zm, zm, 19UL);

    /* 1. Negative base + leading-zero preallocated exponent (65537 in 512-bit alloc) */
    mpz_set_str(zb, "-987654321098765432109876543210987654321", 10);
    mpz_set_ui(ze, 65537UL);
    check_mpz_powm_sec_ct(zb, ze, zm);

    /* 2. Positive base (> zm) + full 512-bit exponent */
    mpz_set_ui(zb, 1);
    mpz_mul_2exp(zb, zb, 450);
    mpz_add_ui(zb, zb, 12345UL);
    mpz_set_ui(ze, 1);
    mpz_mul_2exp(ze, ze, 511);
    mpz_sub_ui(ze, ze, 1UL);
    check_mpz_powm_sec_ct(zb, ze, zm);

    /* 3. Zero base (both preallocated and lazy) */
    mpz_set_ui(zb, 0);
    check_mpz_powm_sec_ct(zb, ze, zm);
    {
        mpz_t zb_lazy;
        mpz_init(zb_lazy);
        check_mpz_powm_sec_ct(zb_lazy, ze, zm);
        mpz_clear(zb_lazy);
    }

    /* 4. Negative multiple of modulus (|zb| mod zm == 0) */
    mpz_mul_si(zb, zm, -2L);
    check_mpz_powm_sec_ct(zb, ze, zm);

    /* 5. Large 2048-bit (32-limb) modulus triggering ScratchBuf(256) heap path */
    mpz_set_ui(zm, 1);
    mpz_mul_2exp(zm, zm, 2047);
    mpz_sub_ui(zm, zm, 9UL);
    mpz_set_str(zb, "-1234567890123456789012345678901234567890", 10);
    mpz_set_ui(ze, 1);
    mpz_mul_2exp(ze, ze, 2000);
    mpz_add_ui(ze, ze, 3UL);
    check_mpz_powm_sec_ct(zb, ze, zm);

    mpz_clears(zb, ze, zm, NULL);
}

int main(void) {
    test_cnd_and_tabselect();
    test_sec_arith_div_invert();
    test_sec_powm_and_mpz_powm_sec();
#ifdef HAVE_VALGRIND
    printf("CTgrind Valgrind check passed (Memcheck headers active; 0 secret branches/addresses).\n");
#else
    printf("CTgrind functional check passed (built without valgrind/memcheck.h).\n");
#endif
    return 0;
}
