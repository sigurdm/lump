#include <stdarg.h>
#include <stdio.h>
#include <gmp.h>

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define CANARY_PRE 16
#define CANARY_POST 16
#define CANARY_PRE_BYTE 0xC3
#define CANARY_POST_BYTE 0x5A
#define ALLOC_POISON_BYTE 0xA5
#define FREE_POISON_BYTE 0xDE

typedef struct AllocRec {
    void *ptr;
    size_t size;
    struct AllocRec *next;
} AllocRec;

#define TABLE_BUCKETS 4093

static AllocRec *g_buckets[TABLE_BUCKETS];
static size_t g_live_allocs = 0;
static size_t g_live_bytes = 0;
static size_t g_total_allocs = 0;
static size_t g_total_reallocs = 0;
static size_t g_total_frees = 0;

static size_t hash_ptr(const void *p) {
    uintptr_t v = (uintptr_t)p;
    v ^= v >> 17;
    v *= (uintptr_t)0xbf58476d1ce4e5b9ULL;
    v ^= v >> 31;
    return (size_t)(v % TABLE_BUCKETS);
}

static void insert_rec(void *ptr, size_t sz) {
    size_t h = hash_ptr(ptr);
    for (AllocRec *it = g_buckets[h]; it != NULL; it = it->next) {
        if (it->ptr == ptr) {
            fprintf(stderr, "ALLOC CONTRACT ERROR: duplicate live pointer %p\n", ptr);
            abort();
        }
    }
    AllocRec *rec = (AllocRec *)malloc(sizeof(AllocRec));
    if (!rec) abort();
    rec->ptr = ptr;
    rec->size = sz;
    rec->next = g_buckets[h];
    g_buckets[h] = rec;
    g_live_allocs++;
    g_live_bytes += sz;
}

static size_t remove_rec(void *ptr) {
    size_t h = hash_ptr(ptr);
    AllocRec **prev = &g_buckets[h];
    while (*prev != NULL) {
        AllocRec *cur = *prev;
        if (cur->ptr == ptr) {
            size_t sz = cur->size;
            *prev = cur->next;
            free(cur);
            g_live_allocs--;
            g_live_bytes -= sz;
            return sz;
        }
        prev = &cur->next;
    }
    fprintf(stderr, "ALLOC CONTRACT ERROR: free/realloc of unknown or already-freed ptr %p\n", ptr);
    abort();
}

static void check_canaries(const unsigned char *user_ptr, size_t sz, const char *op) {
    const unsigned char *raw = user_ptr - CANARY_PRE;
    for (size_t i = 0; i < CANARY_PRE; i++) {
        if (raw[i] != CANARY_PRE_BYTE) {
            fprintf(stderr, "ALLOC CONTRACT ERROR: front canary corrupted during %s at ptr=%p off=%zu\n",
                    op, (const void *)user_ptr, i);
            abort();
        }
    }
    for (size_t i = 0; i < CANARY_POST; i++) {
        if (user_ptr[sz + i] != CANARY_POST_BYTE) {
            fprintf(stderr, "ALLOC CONTRACT ERROR: back canary corrupted during %s at ptr=%p size=%zu off=%zu\n",
                    op, (const void *)user_ptr, sz, i);
            abort();
        }
    }
}

static void *track_alloc(size_t sz) {
    if (sz == 0) {
        fprintf(stderr, "ALLOC CONTRACT ERROR: alloc(0) called\n");
        abort();
    }
    unsigned char *raw = (unsigned char *)malloc(CANARY_PRE + sz + CANARY_POST);
    if (!raw) abort();
    memset(raw, CANARY_PRE_BYTE, CANARY_PRE);
    memset(raw + CANARY_PRE, ALLOC_POISON_BYTE, sz);
    memset(raw + CANARY_PRE + sz, CANARY_POST_BYTE, CANARY_POST);
    void *user_ptr = raw + CANARY_PRE;
    insert_rec(user_ptr, sz);
    g_total_allocs++;
    return user_ptr;
}

static void track_free(void *ptr, size_t old_sz) {
    if (!ptr) {
        fprintf(stderr, "ALLOC CONTRACT ERROR: free(NULL, %zu) called\n", old_sz);
        abort();
    }
    if (old_sz == 0) {
        fprintf(stderr, "ALLOC CONTRACT ERROR: free(ptr=%p, old_sz=0) called\n", ptr);
        abort();
    }
    size_t rec_sz = remove_rec(ptr);
    if (rec_sz != old_sz) {
        fprintf(stderr, "ALLOC CONTRACT ERROR: free size mismatch ptr=%p expected=%zu got=%zu\n",
                ptr, rec_sz, old_sz);
        abort();
    }
    unsigned char *user_ptr = (unsigned char *)ptr;
    check_canaries(user_ptr, rec_sz, "free");
    memset(user_ptr - CANARY_PRE, FREE_POISON_BYTE, CANARY_PRE + rec_sz + CANARY_POST);
    free(user_ptr - CANARY_PRE);
    g_total_frees++;
}

static void *track_realloc(void *ptr, size_t old_sz, size_t new_sz) {
    if (!ptr || old_sz == 0 || new_sz == 0) {
        fprintf(stderr, "ALLOC CONTRACT ERROR: invalid realloc(ptr=%p, old=%zu, new=%zu)\n",
                ptr, old_sz, new_sz);
        abort();
    }
    size_t h = hash_ptr(ptr);
    AllocRec *found = NULL;
    for (AllocRec *it = g_buckets[h]; it != NULL; it = it->next) {
        if (it->ptr == ptr) {
            found = it;
            break;
        }
    }
    if (!found) {
        fprintf(stderr, "ALLOC CONTRACT ERROR: realloc of unknown ptr=%p\n", ptr);
        abort();
    }
    if (found->size != old_sz) {
        fprintf(stderr, "ALLOC CONTRACT ERROR: realloc old_size mismatch ptr=%p expected=%zu got=%zu\n",
                ptr, found->size, old_sz);
        abort();
    }
    check_canaries((const unsigned char *)ptr, old_sz, "realloc");

    /* Always relocate to catch dangling interior limb pointers immediately. */
    void *new_ptr = track_alloc(new_sz);
    size_t copy_n = old_sz < new_sz ? old_sz : new_sz;
    memcpy(new_ptr, ptr, copy_n);
    track_free(ptr, old_sz);
    g_total_reallocs++;
    return new_ptr;
}

static void assert_no_leaks(const char *section) {
    if (g_live_allocs != 0 || g_live_bytes != 0) {
        fprintf(stderr, "ALLOC CONTRACT ERROR in %s: live_allocs=%zu live_bytes=%zu\n",
                section, g_live_allocs, g_live_bytes);
        abort();
    }
}

static void test_mpz_contract(void) {
    mpz_t a, b, c, d, g, s, t;
    mpz_inits(a, b, c, d, g, s, t, NULL);

    /* Fast mul/sqr across Karatsuba, Toom-33, and 2-prime NTT (>= 8192 limbs), plus Burnikel-Ziegler & HGCD */
    mpz_set_ui(a, 1);
    mpz_mul_2exp(a, a, 120 * 64);
    mpz_sub_ui(a, a, 123456789UL);
    mpz_set_ui(b, 3);
    mpz_mul_2exp(b, b, 90 * 64);
    mpz_add_ui(b, b, 987654321UL);

    mpz_mul(c, a, b);
    mpz_mul(d, c, c);
    mpz_tdiv_qr(c, d, d, a);
    mpz_gcd(g, a, b);
    mpz_gcdext(g, s, t, a, b);
    mpz_add_ui(d, b, 17);
    mpz_setbit(d, 0);
    mpz_powm(c, a, b, d);
    /* Keep powm_sec at 8-limb Debug scale so Debug+ASan runs fast while still exercising multi-limb MontMul. */
    {
        mpz_t sb, se, sm;
        mpz_inits(sb, se, sm, NULL);
        mpz_set_ui(sb, 1); mpz_mul_2exp(sb, sb, 500); mpz_add_ui(sb, sb, 12345);
        mpz_set_ui(se, 1); mpz_mul_2exp(se, se, 300); mpz_add_ui(se, se, 65537);
        mpz_set_ui(sm, 1); mpz_mul_2exp(sm, sm, 511); mpz_add_ui(sm, sm, 999);
        mpz_powm_sec(c, sb, se, sm);
        mpz_clears(sb, se, sm, NULL);
    }

    /* NTT range (> 8200 limbs) */
    mpz_t n1, n2, n3;
    mpz_init2(n1, 8250 * 64);
    mpz_init2(n2, 8250 * 64);
    mpz_init(n3);
    mpz_set_ui(n1, 1);
    mpz_mul_2exp(n1, n1, 8210 * 64);
    mpz_sub_ui(n1, n1, 777);
    mpz_set_ui(n2, 1);
    mpz_mul_2exp(n2, n2, 8205 * 64);
    mpz_add_ui(n2, n2, 999);
    mpz_mul(n3, n1, n2);
    assert(mpz_size(n3) > 16000);
    mpz_clears(n1, n2, n3, NULL);

    /* Base conversion (> 512 digits heap buffers in get_str/set_str) and import/export */
    char *str62 = mpz_get_str(NULL, 62, c);
    assert(mpz_set_str(d, str62, 62) == 0);
    assert(mpz_cmp(c, d) == 0);
    track_free(str62, strlen(str62) + 1);

    size_t exp_cnt = 0;
    void *raw_exp = mpz_export(NULL, &exp_cnt, 1, 3, -1, 4, c);
    assert(raw_exp != NULL && exp_cnt > 0);
    mpz_import(d, exp_cnt, 1, 3, -1, 4, raw_exp);
    track_free(raw_exp, exp_cnt * 3);

    /* Raw & string stream I/O */
    FILE *fp = tmpfile();
    assert(fp != NULL);
    mpz_out_raw(fp, a);
    mpz_out_raw(fp, c);
    fputc('\n', fp);
    mpz_out_str(fp, 16, a);
    fputc('\n', fp);
    rewind(fp);
    assert(mpz_inp_raw(d, fp) > 4);
    assert(mpz_cmp(a, d) == 0);
    assert(mpz_inp_raw(d, fp) > 4);
    assert(mpz_cmp(c, d) == 0);
    fgetc(fp);
    assert(mpz_inp_str(d, fp, 16) > 0);
    assert(mpz_cmp(a, d) == 0);
    fclose(fp);

    /* Combinatorics & primality */
    mpz_fac_ui(c, 300);
    mpz_2fac_ui(c, 250);
    mpz_mfac_uiui(c, 200, 5);
    mpz_primorial_ui(c, 300);
    mpz_bin_uiui(c, 250, 120);
    mpz_fib2_ui(c, d, 1000);
    mpz_lucnum2_ui(c, d, 1000);
    mpz_set_ui(c, 1);
    mpz_mul_2exp(c, c, 255);
    mpz_add_ui(c, c, 12345);
    mpz_nextprime(c, c);

    /* Realloc2 shrink & grow */
    mpz_realloc2(c, 16384);
    mpz_set_ui(c, 42);
    mpz_realloc2(c, 128);
    assert(mpz_cmp_ui(c, 42) == 0);

    mpz_clears(a, b, c, d, g, s, t, NULL);
    assert_no_leaks("mpz");
}

static void test_mpq_contract(void) {
    mpq_t q1, q2, q3;
    mpq_inits(q1, q2, q3, NULL);
    mpq_set_str(q1, "-123456789012345678901234567890/987654321098765432109876543211", 10);
    mpq_canonicalize(q1);
    mpq_set_d(q2, 1.0 / 7.0);
    mpq_add(q3, q1, q2);
    mpq_mul(q3, q3, q1);
    mpq_div(q3, q3, q2);
    mpq_inv(q3, q3);
    char *qs = mpq_get_str(NULL, 16, q3);
    track_free(qs, strlen(qs) + 1);

    FILE *fp = tmpfile();
    assert(fp != NULL);
    mpq_out_str(fp, 10, q3);
    rewind(fp);
    assert(mpq_inp_str(q2, fp, 10) > 0);
    assert(mpq_equal(q2, q3) != 0);
    fclose(fp);

    mpq_clears(q1, q2, q3, NULL);
    assert_no_leaks("mpq");
}

static void test_mpf_contract(void) {
    mpf_t f1, f2, f3;
    mpf_inits(f1, f2, f3, NULL);
    mpf_set_prec(f1, 2048);
    mpf_set_prec(f2, 2048);
    mpf_set_prec(f3, 4096);

    mpf_set_ui(f1, 2);
    mpf_sqrt(f2, f1);
    mpf_mul(f3, f2, f2);
    mpf_reldiff(f1, f3, f1);
    mpf_pow_ui(f2, f2, 25);
    mpf_div(f3, f2, f1);
    assert(mpf_set_str(f1, "123456.789e-20", 10) == 0);

    mpf_set_prec(f3, 128);
    mp_bitcnt_t saved = mpf_get_prec(f3);
    mpf_set_prec_raw(f3, 64);
    mpf_set_d(f3, 3.5);
    mpf_set_prec_raw(f3, saved);

    mpf_random2(f1, 8, 5);
    mp_exp_t ex = 0;
    char *fs = mpf_get_str(NULL, &ex, 10, 0, f2);
    track_free(fs, strlen(fs) + 1);

    FILE *fp = tmpfile();
    assert(fp != NULL);
    mpf_out_str(fp, 10, 20, f2);
    rewind(fp);
    assert(mpf_inp_str(f3, fp, 10) > 0);
    fclose(fp);

    mpf_clears(f1, f2, f3, NULL);
    assert_no_leaks("mpf");
}

static void test_rand_and_io_contract(void) {
    gmp_randstate_t rs1, rs2, rs3, rs4;
    gmp_randinit_default(rs1);
    gmp_randinit_mt(rs2);
    mpz_t huge_seed, a, m, b;
    mpz_inits(huge_seed, a, m, b, NULL);
    mpz_set_ui(huge_seed, 1);
    mpz_mul_2exp(huge_seed, huge_seed, 5000);
    mpz_add_ui(huge_seed, huge_seed, 0xdeadbeefUL);
    gmp_randseed(rs1, huge_seed); /* Exercises heap word slice in MT randseed */
    gmp_randinit_set(rs3, rs1);

    assert(gmp_randinit_lc_2exp_size(rs4, 128) != 0);
    gmp_randseed_ui(rs4, 12345UL);

    mpz_set_ui(m, 1);
    mpz_mul_2exp(m, m, 300);
    mpz_urandomb(a, rs1, 512);
    mpz_urandomm(b, rs3, m);
    mpz_rrandomb(b, rs4, 512);

    mpf_t f;
    mpf_init2(f, 512);
    mpf_urandomb(f, rs2, 512);

    /* printf/scanf allocators including > 256 byte standard forwarded format & asprintf */
    char long_pad[600];
    memset(long_pad, 'x', sizeof(long_pad) - 1);
    long_pad[sizeof(long_pad) - 1] = 0;
    char *as = NULL;
    int nw = gmp_asprintf(&as, "%Zd %.30Ff %s", a, f, long_pad);
    assert(nw > 600 && as != NULL);
    track_free(as, (size_t)nw + 1);

    char small[32];
    int sn = gmp_snprintf(small, sizeof(small), "%Zd", a);
    assert(sn > 0);

    mpz_clears(huge_seed, a, m, b, NULL);
    mpf_clear(f);
    gmp_randclear(rs1);
    gmp_randclear(rs2);
    gmp_randclear(rs3);
    gmp_randclear(rs4);
    assert_no_leaks("rand_and_io");
}

int main(void) {
    mp_set_memory_functions(track_alloc, track_realloc, track_free);

    test_mpz_contract();
    test_mpq_contract();
    test_mpf_contract();
    test_rand_and_io_contract();

    assert_no_leaks("final");
    mp_set_memory_functions(NULL, NULL, NULL);

    printf("Allocator contract checks passed (allocs=%zu reallocs=%zu frees=%zu, 0 leaks, 0 size mismatches).\n",
           g_total_allocs, g_total_reallocs, g_total_frees);
    return 0;
}
