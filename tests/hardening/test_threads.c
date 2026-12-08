#include <gmp.h>

#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NUM_THREADS 8
#define ITERS_PER_THREAD 24

typedef struct {
    unsigned tid;
    unsigned long checksum;
} WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    unsigned tid = wa->tid;
    unsigned long sum = 0;

    gmp_randstate_t rs;
    gmp_randinit_default(rs);
    gmp_randseed_ui(rs, 1000UL + tid);

    mpz_t a, b, c, m, sec;
    mpz_inits(a, b, c, m, sec, NULL);

    mpq_t q1, q2, q3;
    mpq_inits(q1, q2, q3, NULL);

    /* Exercises atomic default precision read + mpf_init */
    mpf_t f1, f2, f3;
    mpf_init(f1);
    mpf_init2(f2, 256);
    mpf_init2(f3, 256);

    mp_limb_t m_a[16], m_b[16], m_r[32];

    for (unsigned it = 0; it < ITERS_PER_THREAD; it++) {
        mpz_urandomb(a, rs, 2200); /* >34 limbs: hits Toom-22 & cold CPUID BMI2 dispatch concurrently */
        mpz_urandomb(b, rs, 1800);
        mpz_add_ui(a, a, 3);
        mpz_add_ui(b, b, 5);
        mpz_set(m, a);

        mpz_mul(c, a, b);
        mpz_mod(c, c, m);

        mpz_urandomb(sec, rs, 320);
        mpz_urandomb(m, rs, 320);
        mpz_setbit(m, 0);
        mpz_setbit(m, 319);
        mpz_add_ui(sec, sec, 3);
        mpz_powm_sec(sec, b, sec, m);
        sum ^= (unsigned long)mpz_get_ui(sec) ^ (unsigned long)mpz_size(c);

        /* Rationals */
        mpq_set_si(q1, (long)(tid + 1), (long)(it + 3));
        mpq_set_si(q2, (long)(it + 5), (long)(tid + 7));
        mpq_add(q3, q1, q2);
        mpq_mul(q3, q3, q1);
        sum ^= (unsigned long)mpz_get_ui(mpq_numref(q3));

        /* Floats & atomic mpf_random2 */
        mpf_set_ui(f1, (unsigned long)(tid + it + 2));
        mpf_sqrt(f2, f1);
        mpf_random2(f3, 3, 2);
        mpf_add(f3, f3, f2);
        sum ^= (unsigned long)mpf_get_ui(f3);

        /* MPN + atomic mpn_random / mpn_random2 */
        mpn_random(m_a, 16);
        mpn_random2(m_b, 16);
        sum ^= (unsigned long)mpn_add_n(m_r, m_a, m_b, 16);
        mpn_mul_n(m_r, m_a, m_b, 16);
        sum ^= (unsigned long)m_r[0];

        /* Thread-safe formatting & parsing */
        char buf[128];
        int n = gmp_snprintf(buf, sizeof(buf), "%Zx %Qd", sec, q3);
        assert(n > 0);
        mpz_t pz;
        mpq_t pq;
        mpz_init(pz);
        mpq_init(pq);
        int sc = gmp_sscanf(buf, "%Zx %Qd", pz, pq);
        assert(sc == 2 && mpz_cmp(pz, sec) == 0 && mpq_equal(pq, q3) != 0);
        mpz_clear(pz);
        mpq_clear(pq);
    }

    mpz_clears(a, b, c, m, sec, NULL);
    mpq_clears(q1, q2, q3, NULL);
    mpf_clears(f1, f2, f3, NULL);
    gmp_randclear(rs);

    wa->checksum = sum;
    return NULL;
}

int main(void) {
    assert(mpf_get_default_prec() >= 64);

    pthread_t threads[NUM_THREADS];
    WorkerArg args[NUM_THREADS];
    for (unsigned i = 0; i < NUM_THREADS; i++) {
        args[i].tid = i;
        args[i].checksum = 0;
        int rc = pthread_create(&threads[i], NULL, worker_fn, &args[i]);
        assert(rc == 0);
    }

    unsigned long combined = 0;
    for (unsigned i = 0; i < NUM_THREADS; i++) {
        int rc = pthread_join(threads[i], NULL);
        assert(rc == 0);
        combined ^= args[i].checksum + (i * 0x9e3779b9UL);
    }

    assert(combined != 0);
    printf("Threaded stress check passed (%d threads x %d iters, checksum=%lx).\n",
           NUM_THREADS, ITERS_PER_THREAD, combined);
    return 0;
}
