#include <gmp.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void acot_scaled_mpz(mpz_ptr rop, const mpz_t scale, unsigned long x) {
    mpz_t term, x2, tmp;
    mpz_inits(term, x2, tmp, NULL);
    mpz_set_ui(x2, x);
    mpz_mul_ui(x2, x2, x);
    mpz_tdiv_q_ui(term, scale, x);
    mpz_set(rop, term);

    unsigned long k = 3;
    int neg = 1;
    while (mpz_sgn(term) != 0) {
        mpz_tdiv_q(term, term, x2);
        if (mpz_sgn(term) == 0) break;
        mpz_tdiv_q_ui(tmp, term, k);
        if (mpz_sgn(tmp) == 0) break;
        if (neg) mpz_sub(rop, rop, tmp);
        else mpz_add(rop, rop, tmp);
        neg = !neg;
        k += 2;
    }
    mpz_clears(term, x2, tmp, NULL);
}

static void acot_mpf(mpf_ptr rop, unsigned long x, mp_bitcnt_t prec) {
    mpf_t term, tmp;
    mpf_init2(term, prec);
    mpf_init2(tmp, prec);
    unsigned long x2 = x * x;

    mpf_set_ui(term, 1);
    mpf_div_ui(term, term, x);
    mpf_set(rop, term);

    mpf_t eps;
    mpf_init2(eps, 64);
    mpf_set_ui(eps, 1);
    mpf_div_2exp(eps, eps, prec);

    unsigned long k = 3;
    int neg = 1;
    for (unsigned long iter = 0; iter < 5000; iter++) {
        mpf_div_ui(term, term, x2);
        mpf_div_ui(tmp, term, k);
        if (mpf_cmp(tmp, eps) < 0) break;
        if (neg) mpf_sub(rop, rop, tmp);
        else mpf_add(rop, rop, tmp);
        neg = !neg;
        k += 2;
    }
    mpf_clear(eps);
    mpf_clear(term);
    mpf_clear(tmp);
}

int main(void) {
    void (*ff)(void *, size_t);
    mp_get_memory_functions(NULL, NULL, &ff);

    /* (a) RSA-2048 keygen, encrypt/decrypt, powm_sec, and CRT verification */
    {
        mpz_t p, q, n, phi, e, d, msg, ct, pt1, pt2, dp, dq, qinv, m1, m2, h, pt_crt;
        mpz_inits(p, q, n, phi, e, d, msg, ct, pt1, pt2, dp, dq, qinv, m1, m2, h, pt_crt, NULL);

        mpz_set_ui(p, 1);
        mpz_mul_2exp(p, p, 1023);
        mpz_add_ui(p, p, 0x1234567UL);
        mpz_nextprime(p, p);

        mpz_set_ui(q, 3);
        mpz_mul_2exp(q, q, 1022);
        mpz_add_ui(q, q, 0x9abcdefUL);
        mpz_nextprime(q, q);

        assert(mpz_probab_prime_p(p, 25) >= 1);
        assert(mpz_probab_prime_p(q, 25) >= 1);
        assert(mpz_cmp(p, q) != 0);

        mpz_mul(n, p, q);
        mpz_sub_ui(m1, p, 1);
        mpz_sub_ui(m2, q, 1);
        mpz_mul(phi, m1, m2);

        mpz_set_ui(e, 65537UL);
        int inv_ok = mpz_invert(d, e, phi);
        assert(inv_ok != 0);

        mpz_set_str(msg, "48656c6c6f2064726f702d696e20474d50205253412d3230343821", 16);
        assert(mpz_cmp(msg, n) < 0);

        mpz_powm(ct, msg, e, n);
        mpz_powm(pt1, ct, d, n);
        mpz_powm_sec(pt2, ct, d, n);
        assert(mpz_cmp(pt1, msg) == 0);
        assert(mpz_cmp(pt2, msg) == 0);

        /* CRT decryption */
        mpz_mod(dp, d, m1);
        mpz_mod(dq, d, m2);
        assert(mpz_invert(qinv, q, p) != 0);
        mpz_powm(m1, ct, dp, p);
        mpz_powm(m2, ct, dq, q);
        mpz_sub(h, m1, m2);
        mpz_mul(h, h, qinv);
        mpz_mod(h, h, p);
        mpz_mul(pt_crt, h, q);
        mpz_add(pt_crt, pt_crt, m2);
        assert(mpz_cmp(pt_crt, msg) == 0);

        mpz_clears(p, q, n, phi, e, d, msg, ct, pt1, pt2, dp, dq, qinv, m1, m2, h, pt_crt, NULL);
    }

    /* (b) 1000-digit Pi via Machin's formula (mpz scaled + 4096-bit mpf) */
    {
        mpz_t ten, scale, t1, t2, pi_z;
        mpz_inits(ten, scale, t1, t2, pi_z, NULL);
        mpz_set_ui(ten, 10);
        mpz_pow_ui(scale, ten, 1020);
        acot_scaled_mpz(t1, scale, 5);
        acot_scaled_mpz(t2, scale, 239);
        mpz_mul_ui(t1, t1, 16);
        mpz_mul_ui(t2, t2, 4);
        mpz_sub(pi_z, t1, t2);
        char *z_str = mpz_get_str(NULL, 10, pi_z);

        mp_bitcnt_t prec = 4096;
        mpf_t f1, f2, pi_f;
        mpf_init2(f1, prec);
        mpf_init2(f2, prec);
        mpf_init2(pi_f, prec);
        acot_mpf(f1, 5, prec);
        acot_mpf(f2, 239, prec);
        mpf_mul_ui(f1, f1, 16);
        mpf_mul_ui(f2, f2, 4);
        mpf_sub(pi_f, f1, f2);
        mp_exp_t exp = 0;
        char *f_str = mpf_get_str(NULL, &exp, 10, 1005, pi_f);
        assert(exp == 1);

        const char *known_pi_100 =
            "31415926535897932384626433832795028841971693993751"
            "05820974944592307816406286208998628034825342117067";
        assert(strncmp(z_str, known_pi_100, 100) == 0);
        assert(strncmp(f_str, known_pi_100, 100) == 0);
        assert(strncmp(z_str, f_str, 1000) == 0);

        ff(z_str, strlen(z_str) + 1);
        ff(f_str, strlen(f_str) + 1);
        mpf_clear(f1);
        mpf_clear(f2);
        mpf_clear(pi_f);
        mpz_clears(ten, scale, t1, t2, pi_z, NULL);
    }

    /* (c) Harmonic rational mpq_t + gmp_snprintf / gmp_sscanf */
    {
        mpq_t sum, term, back;
        mpq_inits(sum, term, back, NULL);
        mpq_set_ui(sum, 0, 1);
        for (unsigned long k = 1; k <= 10; k++) {
            mpq_set_ui(term, 1, k);
            mpq_add(sum, sum, term);
        }
        assert(mpq_cmp_ui(sum, 7381, 2520) == 0);

        char buf[128];
        int nw = gmp_snprintf(buf, sizeof(buf), "%Qd", sum);
        assert(nw == 9 && strcmp(buf, "7381/2520") == 0);
        int nr = gmp_sscanf(buf, "%Qd", back);
        assert(nr == 1 && mpq_equal(sum, back) != 0);
        mpq_clears(sum, term, back, NULL);
    }

    printf("Drop-in C integration checks passed (RSA-2048, 1000-digit Pi, Harmonic mpq, gmp_printf/scanf).\n");
    return 0;
}
