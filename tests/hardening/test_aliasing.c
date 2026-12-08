#include <gmp.h>

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_z_tag(const char *tag, mpz_srcptr z) {
    char *s = mpz_get_str(NULL, 16, z);
    printf("%s=%s\n", tag, s);
    void (*ff)(void *, size_t) = NULL;
    mp_get_memory_functions(NULL, NULL, &ff);
    ff(s, strlen(s) + 1);
}

static void print_q_tag(const char *tag, mpq_srcptr q) {
    char *s = mpq_get_str(NULL, 16, q);
    printf("%s=%s\n", tag, s);
    void (*ff)(void *, size_t) = NULL;
    mp_get_memory_functions(NULL, NULL, &ff);
    ff(s, strlen(s) + 1);
}

static void print_f_tag(const char *tag, mpf_srcptr f) {
    mp_exp_t ex = 0;
    char *s = mpf_get_str(NULL, &ex, 16, 16, f);
    printf("%s=%s@%ld\n", tag, s, (long)ex);
    void (*ff)(void *, size_t) = NULL;
    mp_get_memory_functions(NULL, NULL, &ff);
    ff(s, strlen(s) + 1);
}

static void make_pattern_z(mpz_ptr rop, unsigned limbs, unsigned seed, int neg) {
    mpz_set_ui(rop, seed + 1);
    for (unsigned i = 1; i < limbs; i++) {
        mpz_mul_2exp(rop, rop, 64);
        mpz_add_ui(rop, rop, ((unsigned long)(i * 131 + seed) << 32) | (i ^ seed ^ 0x55aa55aaUL));
    }
    if (neg) mpz_neg(rop, rop);
}

static void test_mpz_unary_and_binary_aliasing(unsigned limbs) {
    mpz_t a0, b0, ref, w1, w2;
    mpz_inits(a0, b0, ref, w1, w2, NULL);
    make_pattern_z(a0, limbs, 17, 1);
    make_pattern_z(b0, limbs > 3 ? (limbs - 2) : limbs, 53, 0);

    /* Unary f(a, a) */
    mpz_set(w1, a0); mpz_abs(ref, a0); mpz_abs(w1, w1); assert(mpz_cmp(ref, w1) == 0);
    mpz_set(w1, a0); mpz_neg(ref, a0); mpz_neg(w1, w1); assert(mpz_cmp(ref, w1) == 0);
    mpz_set(w1, a0); mpz_com(ref, a0); mpz_com(w1, w1); assert(mpz_cmp(ref, w1) == 0);
    mpz_abs(w2, a0);
    mpz_set(w1, w2); mpz_sqrt(ref, w2); mpz_sqrt(w1, w1); assert(mpz_cmp(ref, w1) == 0);
    mpz_set(w1, w2); mpz_root(ref, w2, 3); mpz_root(w1, w1, 3); assert(mpz_cmp(ref, w1) == 0);
    if (limbs <= 8) {
        mpz_set(w1, w2); mpz_nextprime(ref, w2); mpz_nextprime(w1, w1); assert(mpz_cmp(ref, w1) == 0);
    }

    char tag[64];
    snprintf(tag, sizeof(tag), "z_unary_%u", limbs);
    print_z_tag(tag, w1);

    /* Binary aliasing: f(a, a, b), f(b, a, b), f(a, a, a) */
    #define CHECK_BIN_ALIAS(fn) do { \
        mpz_set(w1, a0); mpz_set(w2, b0); fn(ref, a0, b0); \
        fn(w1, w1, w2); assert(mpz_cmp(ref, w1) == 0); \
        mpz_set(w1, a0); mpz_set(w2, b0); \
        fn(w2, w1, w2); assert(mpz_cmp(ref, w2) == 0); \
        mpz_set(w1, a0); fn(ref, a0, a0); fn(w1, w1, w1); assert(mpz_cmp(ref, w1) == 0); \
    } while (0)

    CHECK_BIN_ALIAS(mpz_add);
    CHECK_BIN_ALIAS(mpz_sub);
    CHECK_BIN_ALIAS(mpz_mul);
    CHECK_BIN_ALIAS(mpz_and);
    CHECK_BIN_ALIAS(mpz_ior);
    CHECK_BIN_ALIAS(mpz_xor);
    CHECK_BIN_ALIAS(mpz_gcd);
    CHECK_BIN_ALIAS(mpz_lcm);
    CHECK_BIN_ALIAS(mpz_tdiv_q);
    CHECK_BIN_ALIAS(mpz_tdiv_r);
    CHECK_BIN_ALIAS(mpz_fdiv_q);
    CHECK_BIN_ALIAS(mpz_fdiv_r);
    CHECK_BIN_ALIAS(mpz_cdiv_q);
    CHECK_BIN_ALIAS(mpz_cdiv_r);
    CHECK_BIN_ALIAS(mpz_mod);
    #undef CHECK_BIN_ALIAS

    /* FMA aliasing: addmul / submul with all 3 aliased or 2 aliased */
    mpz_set(ref, a0); mpz_addmul(ref, a0, b0);
    mpz_set(w1, a0); mpz_addmul(w1, w1, b0); assert(mpz_cmp(ref, w1) == 0);
    mpz_set(ref, b0); mpz_addmul(ref, a0, b0);
    mpz_set(w2, b0); mpz_addmul(w2, a0, w2); assert(mpz_cmp(ref, w2) == 0);
    mpz_set(ref, a0); mpz_addmul(ref, a0, a0);
    mpz_set(w1, a0); mpz_addmul(w1, w1, w1); assert(mpz_cmp(ref, w1) == 0);

    mpz_set(ref, a0); mpz_submul(ref, a0, b0);
    mpz_set(w1, a0); mpz_submul(w1, w1, b0); assert(mpz_cmp(ref, w1) == 0);
    mpz_set(ref, a0); mpz_submul(ref, a0, a0);
    mpz_set(w1, a0); mpz_submul(w1, w1, w1); assert(mpz_cmp(ref, w1) == 0);

    /* Divexact & invert & remove & shifts & pow_ui */
    mpz_mul(w1, a0, b0);
    mpz_set(w2, w1); mpz_divexact(ref, w1, b0); mpz_divexact(w2, w2, b0); assert(mpz_cmp(ref, w2) == 0);
    mpz_set(w2, b0); mpz_divexact(w2, w1, w2); assert(mpz_cmp(ref, w2) == 0);
    mpz_set(w1, a0); mpz_divexact(w1, w1, w1); assert(mpz_cmp_si(w1, 1) == 0);
    {
        /* q == d reallocating 1-limb divisor to multi-limb quotient */
        mpz_t big, d1, d3, p3;
        mpz_inits(big, p3, NULL);
        make_pattern_z(big, 36, 17, 1);
        mpz_init_set_ui(d1, 1);
        mpz_divexact(d1, big, d1);
        assert(mpz_cmp(d1, big) == 0);
        mpz_init_set_ui(d3, 3);
        mpz_mul_ui(p3, big, 3);
        mpz_divexact(d3, p3, d3);
        assert(mpz_cmp(d3, big) == 0);
        mpz_clears(big, d1, d3, p3, NULL);
    }

    mpz_set(w1, a0); mpz_setbit(w2, 0);
    mpz_mul_ui(w2, w2, 2); mpz_add_ui(w2, w2, 1); /* odd modulus */
    if (mpz_invert(ref, w1, w2)) {
        mpz_t tmp1, tmp2;
        mpz_inits(tmp1, tmp2, NULL);
        mpz_set(tmp1, w1); mpz_set(tmp2, w2);
        assert(mpz_invert(tmp1, tmp1, tmp2) != 0 && mpz_cmp(ref, tmp1) == 0);
        mpz_set(tmp1, w1); mpz_set(tmp2, w2);
        assert(mpz_invert(tmp2, tmp1, tmp2) != 0 && mpz_cmp(ref, tmp2) == 0);
        mpz_clears(tmp1, tmp2, NULL);
    }

    mpz_t mult_f;
    mpz_init_set_ui(mult_f, 15);
    mpz_mul(w1, a0, mult_f);
    mpz_mul(w1, w1, mult_f);
    unsigned long rcnt_ref = mpz_remove(ref, w1, mult_f);
    mpz_set(w2, w1);
    unsigned long rcnt_al = mpz_remove(w2, w2, mult_f);
    assert(rcnt_ref == rcnt_al && mpz_cmp(ref, w2) == 0);
    mpz_clear(mult_f);

    snprintf(tag, sizeof(tag), "z_bin_%u", limbs);
    print_z_tag(tag, ref);

    mpz_clears(a0, b0, ref, w1, w2, NULL);
}

static void test_mpz_powm_and_multiout_aliasing(unsigned limbs) {
    mpz_t b0, e0, m0, ref, w1, w2, w3;
    mpz_inits(b0, e0, m0, ref, w1, w2, w3, NULL);
    make_pattern_z(b0, limbs, 9, 1);
    make_pattern_z(e0, 2, 3, 0);
    make_pattern_z(m0, limbs, 11, 0);
    mpz_setbit(m0, 0); /* odd modulus for powm_sec */

    /* All valid powm aliasings with distinct base/exp/mod shapes */
    mpz_powm(ref, b0, e0, m0);
    mpz_set(w1, b0); mpz_powm(w1, w1, e0, m0); assert(mpz_cmp(ref, w1) == 0);
    mpz_set(w2, e0); mpz_powm(w2, b0, w2, m0); assert(mpz_cmp(ref, w2) == 0);
    mpz_set(w3, m0); mpz_powm(w3, b0, e0, w3); assert(mpz_cmp(ref, w3) == 0);

    mpz_powm_sec(w1, b0, e0, m0); assert(mpz_cmp(ref, w1) == 0);
    mpz_set(w1, b0); mpz_powm_sec(w1, w1, e0, m0); assert(mpz_cmp(ref, w1) == 0);
    mpz_set(w2, e0); mpz_powm_sec(w2, b0, w2, m0); assert(mpz_cmp(ref, w2) == 0);
    mpz_set(w3, m0); mpz_powm_sec(w3, b0, e0, w3); assert(mpz_cmp(ref, w3) == 0);

    /* Same-operand aliasings b==e, b==m, e==m, r==b==e==m */
    mpz_powm(ref, e0, e0, m0);
    mpz_set(w1, e0); mpz_powm(w1, w1, w1, m0); assert(mpz_cmp(ref, w1) == 0);
    mpz_set(w1, e0); mpz_powm_sec(w1, w1, w1, m0); assert(mpz_cmp(ref, w1) == 0);

    if (limbs <= 8) {
        mpz_powm(ref, m0, m0, m0);
        mpz_set(w1, m0); mpz_powm(w1, w1, w1, w1); assert(mpz_cmp(ref, w1) == 0);
        mpz_set(w1, m0); mpz_powm_sec(w1, w1, w1, w1); assert(mpz_cmp(ref, w1) == 0);
    } else {
        mpz_t ms;
        mpz_init(ms);
        make_pattern_z(ms, 4, 15, 0);
        mpz_setbit(ms, 0);
        mpz_powm(ref, ms, ms, ms);
        mpz_set(w1, ms); mpz_powm_sec(w1, w1, w1, w1); assert(mpz_cmp(ref, w1) == 0);
        mpz_clear(ms);
    }

    /* tdiv_qr / fdiv_qr / cdiv_qr / sqrtrem / rootrem / gcdext multi-output aliasings */
    mpz_t qr_q, qr_r, d_nz;
    mpz_inits(qr_q, qr_r, d_nz, NULL);
    make_pattern_z(d_nz, limbs > 2 ? limbs / 2 : 1, 29, 0);

    mpz_tdiv_qr(qr_q, qr_r, b0, d_nz);
    mpz_set(w1, b0); mpz_set(w2, d_nz);
    mpz_tdiv_qr(w1, w2, w1, w2);
    assert(mpz_cmp(w1, qr_q) == 0 && mpz_cmp(w2, qr_r) == 0);

    mpz_fdiv_qr(qr_q, qr_r, b0, d_nz);
    mpz_set(w1, b0); mpz_set(w2, d_nz);
    mpz_fdiv_qr(w2, w1, w1, w2);
    assert(mpz_cmp(w2, qr_q) == 0 && mpz_cmp(w1, qr_r) == 0);

    mpz_abs(w3, b0);
    mpz_sqrtrem(qr_q, qr_r, w3);
    mpz_set(w1, w3);
    mpz_sqrtrem(w1, w2, w1);
    assert(mpz_cmp(w1, qr_q) == 0 && mpz_cmp(w2, qr_r) == 0);

    mpz_gcdext(ref, qr_q, qr_r, m0, d_nz);
    mpz_set(w1, m0); mpz_set(w2, d_nz);
    mpz_gcdext(w1, w2, NULL, w1, w2);
    assert(mpz_cmp(w1, ref) == 0 && mpz_cmp(w2, qr_q) == 0);

    mpz_set(w1, m0);
    mpz_gcdext(w1, w2, w3, w1, w1);
    assert(mpz_cmp(w1, m0) == 0);

    char tag[64];
    snprintf(tag, sizeof(tag), "z_powm_%u", limbs);
    print_z_tag(tag, qr_q);

    mpz_clears(b0, e0, m0, ref, w1, w2, w3, qr_q, qr_r, d_nz, NULL);
}

static void test_mpq_and_mpf_aliasing(void) {
    mpq_t q1, q2, qr, qt1, qt2;
    mpq_inits(q1, q2, qr, qt1, qt2, NULL);
    mpq_set_si(q1, -355, 113);
    mpq_set_si(q2, 22, 7);

    mpq_add(qr, q1, q2);
    mpq_set(qt1, q1); mpq_add(qt1, qt1, q2); assert(mpq_equal(qr, qt1));
    mpq_set(qt2, q2); mpq_add(qt2, q1, qt2); assert(mpq_equal(qr, qt2));
    mpq_add(qr, q1, q1);
    mpq_set(qt1, q1); mpq_add(qt1, qt1, qt1); assert(mpq_equal(qr, qt1));

    mpq_sub(qr, q1, q2);
    mpq_set(qt1, q1); mpq_sub(qt1, qt1, q2); assert(mpq_equal(qr, qt1));
    mpq_set(qt1, q1); mpq_sub(qt1, qt1, qt1); assert(mpq_sgn(qt1) == 0);

    mpq_mul(qr, q1, q2);
    mpq_set(qt1, q1); mpq_mul(qt1, qt1, q2); assert(mpq_equal(qr, qt1));
    mpq_div(qr, q1, q2);
    mpq_set(qt2, q2); mpq_div(qt2, q1, qt2); assert(mpq_equal(qr, qt2));
    mpq_set(qt1, q1); mpq_div(qt1, qt1, qt1); assert(mpq_cmp_ui(qt1, 1, 1) == 0);

    mpq_inv(qr, q1);
    mpq_set(qt1, q1); mpq_inv(qt1, qt1); assert(mpq_equal(qr, qt1));
    mpq_neg(qr, q1);
    mpq_set(qt1, q1); mpq_neg(qt1, qt1); assert(mpq_equal(qr, qt1));
    mpq_abs(qr, q1);
    mpq_set(qt1, q1); mpq_abs(qt1, qt1); assert(mpq_equal(qr, qt1));
    print_q_tag("q_alias", qr);

    mpf_t f1, f2, fr, ft1, ft2;
    mpf_init2(f1, 256);
    mpf_init2(f2, 256);
    mpf_init2(fr, 256);
    mpf_init2(ft1, 256);
    mpf_init2(ft2, 256);
    mpf_set_d(f1, -12.625);
    mpf_set_d(f2, 3.25);

    mpf_add(fr, f1, f2);
    mpf_set(ft1, f1); mpf_add(ft1, ft1, f2); assert(mpf_cmp(fr, ft1) == 0);
    mpf_set(ft2, f2); mpf_add(ft2, f1, ft2); assert(mpf_cmp(fr, ft2) == 0);
    mpf_mul(fr, f1, f1);
    mpf_set(ft1, f1); mpf_mul(ft1, ft1, ft1); assert(mpf_cmp(fr, ft1) == 0);
    mpf_div(fr, f1, f2);
    mpf_set(ft1, f1); mpf_div(ft1, ft1, f2); assert(mpf_cmp(fr, ft1) == 0);
    mpf_set(ft2, f2); mpf_div(ft2, f1, ft2); assert(mpf_cmp(fr, ft2) == 0);
    mpf_abs(fr, f1);
    mpf_sqrt(fr, fr);
    mpf_abs(ft1, f1); mpf_sqrt(ft1, ft1); assert(mpf_cmp(fr, ft1) == 0);
    print_f_tag("f_alias", fr);

    mpq_clears(q1, q2, qr, qt1, qt2, NULL);
    mpf_clears(f1, f2, fr, ft1, ft2, NULL);
}

static void test_mpn_aliasing(void) {
    mp_limb_t a[16], b[16], ref[16], work[20];
    for (unsigned i = 0; i < 16; i++) {
        a[i] = 0x1111222233334444ULL * (i + 1) + i;
        b[i] = 0x8000000000000001ULL ^ ((mp_limb_t)i << 20);
    }

    /* add_n / sub_n / mul_1 in-place and rp == s1 == s2 */
    mp_limb_t c_ref = mpn_add_n(ref, a, b, 15);
    memcpy(work, a, 15 * sizeof(mp_limb_t));
    assert(mpn_add_n(work, work, b, 15) == c_ref && mpn_cmp(work, ref, 15) == 0);
    memcpy(work, b, 15 * sizeof(mp_limb_t));
    assert(mpn_add_n(work, a, work, 15) == c_ref && mpn_cmp(work, ref, 15) == 0);

    c_ref = mpn_add_n(ref, a, a, 15);
    memcpy(work, a, 15 * sizeof(mp_limb_t));
    assert(mpn_add_n(work, work, work, 15) == c_ref && mpn_cmp(work, ref, 15) == 0);

    c_ref = mpn_mul_1(ref, a, 15, 0x123456789abcdef1ULL);
    memcpy(work, a, 15 * sizeof(mp_limb_t));
    assert(mpn_mul_1(work, work, 15, 0x123456789abcdef1ULL) == c_ref && mpn_cmp(work, ref, 15) == 0);

    /* Partial shift overlaps: lshift(rp == sp + 1), rshift(rp == sp - 1), and in-place */
    mp_limb_t sh_ref[10];
    mp_limb_t sh_ov[12];
    mp_limb_t sl = mpn_lshift(sh_ref, a, 10, 7);
    memcpy(sh_ov, a, 10 * sizeof(mp_limb_t));
    assert(mpn_lshift(sh_ov, sh_ov, 10, 7) == sl && mpn_cmp(sh_ov, sh_ref, 10) == 0);

    memset(sh_ov, 0, sizeof(sh_ov));
    memcpy(sh_ov, a, 10 * sizeof(mp_limb_t));
    assert(mpn_lshift(sh_ov + 1, sh_ov, 10, 7) == sl && mpn_cmp(sh_ov + 1, sh_ref, 10) == 0);

    mp_limb_t sr = mpn_rshift(sh_ref, b, 10, 11);
    memset(sh_ov, 0, sizeof(sh_ov));
    memcpy(sh_ov + 2, b, 10 * sizeof(mp_limb_t));
    assert(mpn_rshift(sh_ov, sh_ov + 2, 10, 11) == sr && mpn_cmp(sh_ov, sh_ref, 10) == 0);

    /* copyi d < s and copyd d > s */
    mp_limb_t cp[12];
    memcpy(cp, a, 12 * sizeof(mp_limb_t));
    mpn_copyi(cp, cp + 2, 8);
    assert(mpn_cmp(cp, a + 2, 8) == 0);
    memcpy(cp, a, 12 * sizeof(mp_limb_t));
    mpn_copyd(cp + 2, cp, 8);
    assert(mpn_cmp(cp + 2, a, 8) == 0);

    /* divrem_1 with r1p + qxn == s2p */
    mp_limb_t q_sep[8], ov_buf[8];
    mp_limb_t r_sep = mpn_divrem_1(q_sep, 2, a, 6, 97);
    memset(ov_buf, 0, sizeof(ov_buf));
    memcpy(ov_buf + 2, a, 6 * sizeof(mp_limb_t));
    assert(mpn_divrem_1(ov_buf, 2, ov_buf + 2, 6, 97) == r_sep && mpn_cmp(ov_buf, q_sep, 8) == 0);

    /* divexact_1 / divexact_by3 in-place */
    mp_limb_t de[8], de_out[8];
    mpn_mul_1(de, a, 6, 3);
    mpn_divexact_by3(de_out, de, 6);
    mpn_divexact_by3(de, de, 6);
    assert(mpn_cmp(de, de_out, 6) == 0);

    /* mpn_cnd_* / mpn_sec_add_1 / mpn_sec_sub_1 in-place */
    mp_limb_t sec_tp[8];
    memcpy(work, a, 8 * sizeof(mp_limb_t));
    mp_limb_t sc_ref = mpn_cnd_add_n(1, ref, a, b, 8);
    assert(mpn_cnd_add_n(1, work, work, b, 8) == sc_ref && mpn_cmp(work, ref, 8) == 0);
    memcpy(work, a, 8 * sizeof(mp_limb_t));
    mp_limb_t sa1 = mpn_sec_add_1(ref, a, 8, 999, sec_tp);
    assert(mpn_sec_add_1(work, work, 8, 999, sec_tp) == sa1 && mpn_cmp(work, ref, 8) == 0);

    printf("mpn_alias=%llx\n", (unsigned long long)ref[0]);
}

int main(void) {
    /* Exercise small (1..2 limbs) and large (110 limbs crossing Toom-33, BZ, and HGCD) */
    test_mpz_unary_and_binary_aliasing(2);
    test_mpz_unary_and_binary_aliasing(110);
    test_mpz_powm_and_multiout_aliasing(2);
    test_mpz_powm_and_multiout_aliasing(32);
    test_mpq_and_mpf_aliasing();
    test_mpn_aliasing();

    /* urandomm(r, st, r) */
    gmp_randstate_t rs;
    gmp_randinit_default(rs);
    gmp_randseed_ui(rs, 99);
    mpz_t u;
    mpz_init_set_ui(u, 1000000UL);
    mpz_urandomm(u, rs, u);
    assert(mpz_cmp_ui(u, 1000000UL) < 0);
    mpz_clear(u);
    gmp_randclear(rs);

    printf("aliasing_checks_ok=1\n");
    return 0;
}
