#include <stdarg.h>
#include <stdio.h>
#include <gmp.h>

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef FUZZ_DIFF_DRIVER
typedef struct FuzzAllocRec {
    void *ptr;
    size_t sz;
    struct FuzzAllocRec *next;
} FuzzAllocRec;

#define FZ_BUCKETS 1021
static FuzzAllocRec *g_fz_buckets[FZ_BUCKETS];
static size_t g_fz_live = 0;

static size_t fz_hash(const void *p) {
    uintptr_t v = (uintptr_t)p;
    v ^= v >> 17;
    return (size_t)(v % FZ_BUCKETS);
}

static void *fz_alloc(size_t sz) {
    assert(sz > 0);
    unsigned char *raw = (unsigned char *)malloc(16 + sz + 16);
    if (!raw) abort();
    memset(raw, 0xC3, 16);
    memset(raw + 16, 0xA5, sz);
    memset(raw + 16 + sz, 0x5A, 16);
    void *p = raw + 16;
    FuzzAllocRec *rec = (FuzzAllocRec *)malloc(sizeof(FuzzAllocRec));
    if (!rec) abort();
    size_t h = fz_hash(p);
    rec->ptr = p;
    rec->sz = sz;
    rec->next = g_fz_buckets[h];
    g_fz_buckets[h] = rec;
    g_fz_live++;
    return p;
}

static void fz_free(void *p, size_t old_sz) {
    assert(p != NULL && old_sz > 0);
    size_t h = fz_hash(p);
    FuzzAllocRec **pp = &g_fz_buckets[h];
    while (*pp) {
        if ((*pp)->ptr == p) {
            FuzzAllocRec *cur = *pp;
            assert(cur->sz == old_sz);
            *pp = cur->next;
            free(cur);
            unsigned char *u = (unsigned char *)p;
            for (size_t i = 0; i < 16; i++) {
                assert((u - 16)[i] == 0xC3);
                assert(u[old_sz + i] == 0x5A);
            }
            free(u - 16);
            g_fz_live--;
            return;
        }
        pp = &(*pp)->next;
    }
    abort();
}

static void *fz_realloc(void *p, size_t old_sz, size_t new_sz) {
    assert(p != NULL && old_sz > 0 && new_sz > 0);
    void *np = fz_alloc(new_sz);
    size_t cp = old_sz < new_sz ? old_sz : new_sz;
    memcpy(np, p, cp);
    fz_free(p, old_sz);
    return np;
}
#endif

static uint64_t next_u64(const uint8_t *data, size_t size, size_t *pos) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) {
        uint8_t b = data[(*pos) % size];
        (*pos)++;
        v = (v << 8) | b;
    }
    return v;
}

static uint8_t next_u8(const uint8_t *data, size_t size, size_t *pos) {
    uint8_t b = data[(*pos) % size];
    (*pos)++;
    return b;
}

static void fill_adv_z(mpz_ptr rop, const uint8_t *data, size_t size, size_t *pos) {
    static const unsigned thresh_sizes[] = {
        1, 2, 3, 4, 27, 28, 29, 30, 31, 35, 36, 37, 47, 48, 49,
        65, 66, 67, 79, 80, 81, 95, 96, 97, 110,
        127, 128, 129, 140, 159, 160, 161, 192, 256, 300, 383, 384, 385, 512
    };
    static const unsigned ssa_sizes[] = { 2048, 3072, 3075 };
    uint8_t kind = next_u8(data, size, pos) & 7;
    unsigned nlimbs = thresh_sizes[next_u8(data, size, pos) % (sizeof(thresh_sizes) / sizeof(thresh_sizes[0]))];
    if (kind == 7 && (next_u8(data, size, pos) & 7) == 0) {
        nlimbs = ssa_sizes[next_u8(data, size, pos) % (sizeof(ssa_sizes) / sizeof(ssa_sizes[0]))];
    }
    int neg = (next_u8(data, size, pos) & 1) != 0;

    if (kind == 0) {
        long sv = (long)(next_u8(data, size, pos) % 17) - 8;
        mpz_set_si(rop, sv);
        return;
    }

    mpz_set_ui(rop, 0);
    if (kind == 1) {
        /* 2^bits +/- delta */
        unsigned bits = nlimbs * 64;
        if (bits > 196800) bits = 196800;
        mpz_set_ui(rop, 1);
        mpz_mul_2exp(rop, rop, bits);
        uint64_t d = next_u8(data, size, pos);
        if (next_u8(data, size, pos) & 1) mpz_sub_ui(rop, rop, d);
        else mpz_add_ui(rop, rop, d);
    } else if (kind == 2) {
        /* Repeating bit pattern / alternating run (built via direct limb import for O(n) speed) */
        uint64_t *limbs = (uint64_t *)malloc((size_t)nlimbs * sizeof(uint64_t));
        if (!limbs) abort();
        uint64_t w = (next_u8(data, size, pos) & 1) ? 0xaaaaaaaaaaaaaaaaULL : 0xffffffffffffffffULL;
        for (unsigned i = 0; i < nlimbs; i++) {
            limbs[i] = w ^ ((uint64_t)(nlimbs - 1 - i) * 0x1010101ULL);
        }
        mpz_import(rop, nlimbs, -1, sizeof(uint64_t), -1, 0, limbs);
        free(limbs);
    } else {
        /* Import direct adversarial limb mix */
        uint64_t *limbs = (uint64_t *)malloc((size_t)nlimbs * sizeof(uint64_t));
        if (!limbs) abort();
        for (unsigned i = 0; i < nlimbs; i++) {
            uint8_t sel = next_u8(data, size, pos) % 5;
            if (sel == 0) limbs[i] = 0;
            else if (sel == 1) limbs[i] = UINT64_MAX;
            else if (sel == 2) limbs[i] = 1ULL << 63;
            else if (sel == 3) limbs[i] = 1ULL;
            else limbs[i] = next_u64(data, size, pos);
        }
        mpz_import(rop, nlimbs, -1, sizeof(uint64_t), -1, 0, limbs);
        free(limbs);
    }
    if (neg) mpz_neg(rop, rop);
}

static void clamp_z(mpz_ptr z, unsigned max_bits) {
    if (mpz_sizeinbase(z, 2) > max_bits) {
        int neg = mpz_sgn(z) < 0;
        mpz_tdiv_r_2exp(z, z, max_bits);
        if (neg) mpz_neg(z, z);
    }
}

static void clamp_q(mpq_ptr q) {
    clamp_z(mpq_numref(q), 4096);
    clamp_z(mpq_denref(q), 4096);
    if (mpz_sgn(mpq_denref(q)) == 0) mpz_set_ui(mpq_denref(q), 1);
    mpq_canonicalize(q);
}

static void clamp_f(mpf_ptr f) {
    if (mpf_sgn(f) == 0) return;
    signed long exp2 = 0;
    (void)mpf_get_d_2exp(&exp2, f);
    if (exp2 > 16384) {
        mpf_div_2exp(f, f, (mp_bitcnt_t)(exp2 - 256));
    } else if (exp2 < -16384) {
        mpf_mul_2exp(f, f, (mp_bitcnt_t)(-exp2 - 256));
    }
}

static uint64_t run_vm(const uint8_t *data, size_t size, int print_digest) {
    if (size < 8) return 0;

    mpz_t Z[8];
    mpq_t Q[4];
    mpf_t F[4];
    for (int i = 0; i < 8; i++) mpz_init_set_si(Z[i], (i - 3) * 17);
    for (int i = 0; i < 4; i++) {
        mpq_init(Q[i]);
        mpq_set_si(Q[i], (i + 1) * 5, (i + 2) * 3);
        mpq_canonicalize(Q[i]);
        mpf_init2(F[i], (mp_bitcnt_t)((i + 1) * 64));
        mpf_set_si(F[i], (i + 1) * 7);
    }

    size_t pos = 0;
    uint64_t acc = 0x123456789abcdef0ULL;

    /* Seed initial multi-limb values into first 4 Z registers */
    for (int i = 0; i < 4; i++) {
        fill_adv_z(Z[i], data, size, &pos);
        clamp_z(Z[i], 204800);
    }

    unsigned steps = 28 + (next_u8(data, size, &pos) % 24);
    for (unsigned s = 0; s < steps; s++) {
        uint8_t op = next_u8(data, size, &pos) % 42;
        uint8_t d = next_u8(data, size, &pos) & 7;
        uint8_t a = next_u8(data, size, &pos) & 7;
        uint8_t b = next_u8(data, size, &pos) & 7;
        uint8_t qd = d & 3, qa = a & 3, qb = b & 3;

        switch (op) {
            case 0: fill_adv_z(Z[d], data, size, &pos); clamp_z(Z[d], 204800); break;
            case 1: mpz_add(Z[d], Z[a], Z[b]); break;
            case 2: mpz_sub(Z[d], Z[a], Z[b]); break;
            case 3:
                if (mpz_size(Z[a]) >= 2048 || mpz_size(Z[b]) >= 2048) {
                    clamp_z(Z[a], 200000);
                    clamp_z(Z[b], 200000);
                } else {
                    clamp_z(Z[a], 32768);
                    clamp_z(Z[b], 32768);
                }
                if (a == b || (s & 3) == 3) {
                    mpz_mul(Z[d], Z[a], Z[a]);
                } else {
                    mpz_mul(Z[d], Z[a], Z[b]);
                }
                break;
            case 4:
                clamp_z(Z[a], 32768); clamp_z(Z[b], 32768); clamp_z(Z[d], 32768);
                mpz_addmul(Z[d], Z[a], Z[b]);
                break;
            case 5:
                clamp_z(Z[a], 32768); clamp_z(Z[b], 32768); clamp_z(Z[d], 32768);
                mpz_submul(Z[d], Z[a], Z[b]);
                break;
            case 6: {
                clamp_z(Z[a], 65536); clamp_z(Z[b], 32768);
                if (mpz_sgn(Z[b]) != 0) {
                    uint8_t rreg = (d + 1) & 7;
                    mpz_tdiv_qr(Z[d], Z[rreg], Z[a], Z[b]);
                }
                break;
            }
            case 7: {
                clamp_z(Z[a], 65536); clamp_z(Z[b], 32768);
                if (mpz_sgn(Z[b]) != 0) {
                    uint8_t rreg = (d + 1) & 7;
                    mpz_fdiv_qr(Z[d], Z[rreg], Z[a], Z[b]);
                }
                break;
            }
            case 8: {
                clamp_z(Z[a], 65536); clamp_z(Z[b], 32768);
                if (mpz_sgn(Z[b]) != 0) {
                    uint8_t rreg = (d + 1) & 7;
                    mpz_cdiv_qr(Z[d], Z[rreg], Z[a], Z[b]);
                }
                break;
            }
            case 9:
                clamp_z(Z[a], 65536); clamp_z(Z[b], 32768);
                if (mpz_sgn(Z[b]) != 0) mpz_mod(Z[d], Z[a], Z[b]);
                break;
            case 10: {
                mpz_t prod;
                mpz_init(prod);
                clamp_z(Z[a], 32768); clamp_z(Z[b], 32768);
                if (mpz_sgn(Z[b]) != 0) {
                    mpz_mul(prod, Z[a], Z[b]);
                    mpz_divexact(Z[d], prod, Z[b]);
                    assert(mpz_cmp(Z[d], Z[a]) == 0);
                }
                mpz_clear(prod);
                break;
            }
            case 11:
                clamp_z(Z[a], 16384); clamp_z(Z[b], 16384);
                mpz_gcd(Z[d], Z[a], Z[b]);
                break;
            case 12: {
                uint8_t sreg = (d + 1) & 7;
                uint8_t treg = (d + 2) & 7;
                clamp_z(Z[a], 16384); clamp_z(Z[b], 16384);
                mpz_gcdext(Z[d], Z[sreg], (s & 1) ? Z[treg] : NULL, Z[a], Z[b]);
                break;
            }
            case 13:
                clamp_z(Z[a], 16384); clamp_z(Z[b], 16384);
                mpz_lcm(Z[d], Z[a], Z[b]);
                break;
            case 14: {
                clamp_z(Z[a], 16384); clamp_z(Z[b], 16384);
                if (mpz_sgn(Z[b]) != 0) {
                    int ok = mpz_invert(Z[d], Z[a], Z[b]);
                    acc = (acc * 131) ^ (uint64_t)(ok != 0);
                }
                break;
            }
            case 15: mpz_and(Z[d], Z[a], Z[b]); break;
            case 16: mpz_ior(Z[d], Z[a], Z[b]); break;
            case 17: mpz_xor(Z[d], Z[a], Z[b]); break;
            case 18: mpz_com(Z[d], Z[a]); break;
            case 19: {
                mp_bitcnt_t sh = next_u8(data, size, &pos);
                mpz_mul_2exp(Z[d], Z[a], sh);
                break;
            }
            case 20: {
                mp_bitcnt_t sh = next_u8(data, size, &pos);
                mpz_fdiv_q_2exp(Z[d], Z[a], sh);
                break;
            }
            case 21: {
                mpz_abs(Z[d], Z[a]);
                uint8_t rreg = (d + 1) & 7;
                if (rreg != d) mpz_sqrtrem(Z[d], Z[rreg], Z[d]);
                break;
            }
            case 22: {
                unsigned long nroot = 2 + (next_u8(data, size, &pos) % 5);
                mpz_abs(Z[d], Z[a]);
                uint8_t rreg = (d + 1) & 7;
                if (rreg != d) {
                    mpz_rootrem(Z[d], Z[rreg], Z[d], nroot);
                    acc = (acc * 37) ^ (uint64_t)(mpz_sgn(Z[rreg]) != 0);
                }
                break;
            }
            case 23: {
                mpz_t base_cp, ex, md;
                mpz_init_set(base_cp, Z[a]);
                mpz_init_set(ex, Z[b]);
                mpz_init_set(md, Z[(b + 1) & 7]);
                mpz_abs(ex, ex);
                mpz_abs(md, md);
                clamp_z(md, 8192); /* reaches mont_redc_n_min >= 96 limbs (6144 bits) */
                clamp_z(ex, mpz_size(md) >= 64 ? 64 : 256);
                mpz_setbit(ex, 0);
                mpz_setbit(md, 0);
                mpz_powm(Z[d], Z[a], ex, md);
                if (mpz_size(md) <= 32) {
                    mpz_powm_sec(Z[(d + 1) & 7], base_cp, ex, md);
                    assert(mpz_cmp(Z[d], Z[(d + 1) & 7]) == 0);
                } else {
                    mpz_set(Z[(d + 1) & 7], Z[d]);
                }
                mpz_clears(base_cp, ex, md, NULL);
                break;
            }
            case 24: {
                unsigned long bit = next_u8(data, size, &pos);
                mpz_setbit(Z[d], bit);
                mpz_combit(Z[d], bit ^ 1);
                mpz_clrbit(Z[d], bit ^ 2);
                acc = (acc * 17) ^ (uint64_t)mpz_tstbit(Z[d], bit);
                break;
            }
            case 25: {
                unsigned long n = next_u8(data, size, &pos) % 45;
                unsigned long k = next_u8(data, size, &pos) % 20;
                mpz_t a_clamped;
                mpz_init_set(a_clamped, Z[a]);
                clamp_z(a_clamped, 128);
                mpz_bin_ui(Z[d], a_clamped, k);
                mpz_fac_ui(Z[(d + 1) & 7], n);
                mpz_clear(a_clamped);
                break;
            }
            case 26: {
                int j = (mpz_sgn(Z[b]) != 0 && mpz_odd_p(Z[b])) ? mpz_jacobi(Z[a], Z[b]) : mpz_kronecker(Z[a], Z[b]);
                acc = (acc * 257) ^ (uint64_t)(j + 2);
                break;
            }
            case 27: {
                mpq_set_z(Q[qd], Z[a]);
                if (mpz_sgn(Z[b]) != 0) {
                    mpq_set_num(Q[qd], Z[a]);
                    mpq_set_den(Q[qd], Z[b]);
                    mpq_canonicalize(Q[qd]);
                }
                break;
            }
            case 28: mpq_add(Q[qd], Q[qa], Q[qb]); clamp_q(Q[qd]); break;
            case 29: mpq_sub(Q[qd], Q[qa], Q[qb]); clamp_q(Q[qd]); break;
            case 30: mpq_mul(Q[qd], Q[qa], Q[qb]); clamp_q(Q[qd]); break;
            case 31:
                if (mpq_sgn(Q[qb]) != 0) {
                    mpq_div(Q[qd], Q[qa], Q[qb]);
                    clamp_q(Q[qd]);
                }
                break;
            case 32:
                if (mpq_sgn(Q[qa]) != 0) mpq_inv(Q[qd], Q[qa]);
                break;
            case 33: mpf_set_z(F[qd], Z[a]); break;
            case 34: mpf_set_q(F[qd], Q[qa]); break;
            case 35: {
                /* Guard mixed-precision catastrophic cancellation where GMP's extra guard limb
                 * lawfully differs from lump's exact _mp_prec storage. */
                int sa = mpf_sgn(F[qa]), sb = mpf_sgn(F[qb]);
                if (sa * sb < 0) {
                    mpf_t aa, bb;
                    mpf_init2(aa, mpf_get_prec(F[qa]));
                    mpf_init2(bb, mpf_get_prec(F[qb]));
                    mpf_abs(aa, F[qa]);
                    mpf_abs(bb, F[qb]);
                    int cancel = mpf_eq(aa, bb, 16);
                    mpf_clears(aa, bb, NULL);
                    if (cancel) {
                        mpf_sub(F[qd], F[qa], F[qb]);
                        break;
                    }
                }
                mpf_add(F[qd], F[qa], F[qb]);
                break;
            }
            case 36: {
                int sa = mpf_sgn(F[qa]), sb = mpf_sgn(F[qb]);
                if (sa * sb > 0 && mpf_eq(F[qa], F[qb], 16)) {
                    mpf_add(F[qd], F[qa], F[qb]);
                } else {
                    mpf_sub(F[qd], F[qa], F[qb]);
                }
                break;
            }
            case 37: mpf_mul(F[qd], F[qa], F[qb]); break;
            case 38:
                if (mpf_sgn(F[qb]) != 0) mpf_div(F[qd], F[qa], F[qb]);
                break;
            case 39:
                mpf_abs(F[qd], F[qa]);
                mpf_sqrt(F[qd], F[qd]);
                break;
            case 40: {
                mpf_t orig, fl, cl;
                mpf_init2(orig, mpf_get_prec(F[qa]));
                mpf_set(orig, F[qa]);
                mpf_init2(fl, mpf_get_prec(orig) + 128);
                mpf_init2(cl, mpf_get_prec(orig) + 128);
                mpf_floor(fl, orig);
                mpf_ceil(cl, orig);
                if (mpf_cmp(fl, orig) > 0) abort();
                if (mpf_cmp(orig, cl) > 0) abort();
                mpf_floor(F[qb], orig);
                mpf_trunc(F[qd], orig);
                mpf_ceil(F[qd], orig);
                mpf_clears(orig, fl, cl, NULL);

                mpz_t ztmp, zrt;
                mpz_inits(ztmp, zrt, NULL);
                mpz_set(ztmp, Z[a]);
                clamp_z(ztmp, 64);
                mpf_t ft;
                mpf_init2(ft, 128);
                mpf_set_z(ft, ztmp);
                mpz_set_f(zrt, ft);
                assert(mpz_cmp(ztmp, zrt) == 0);
                mpf_clear(ft);
                mpz_clears(ztmp, zrt, NULL);
                break;
            }
            case 41: {
                char *buf = NULL;
                int nw = gmp_asprintf(&buf, "%Zx %Qd", Z[a], Q[qa]);
                if (nw > 0 && buf != NULL) {
                    mpz_t pz;
                    mpq_t pq;
                    mpz_init(pz);
                    mpq_init(pq);
                    int rcnt = gmp_sscanf(buf, "%Zx %Qd", pz, pq);
                    acc = (acc * 65599ULL) ^ (uint64_t)rcnt ^ (uint64_t)nw;
                    mpz_clear(pz);
                    mpq_clear(pq);
                    void (*ff)(void *, size_t) = NULL;
                    mp_get_memory_functions(NULL, NULL, &ff);
                    ff(buf, (size_t)nw + 1);
                }
                char *fbuf = NULL;
                int fnw = gmp_asprintf(&fbuf, "%.6Fg", F[qb]);
                if (fnw > 0 && fbuf != NULL) {
                    mpf_t pf;
                    mpf_init2(pf, 128);
                    (void)gmp_sscanf(fbuf, "%Ff", pf);
                    mpf_clear(pf);
                    void (*ff)(void *, size_t) = NULL;
                    mp_get_memory_functions(NULL, NULL, &ff);
                    ff(fbuf, (size_t)fnw + 1);
                }
                break;
            }
        }
        clamp_z(Z[d], 204800);
        clamp_f(F[qd]);
        clamp_f(F[qb]);
        acc = (acc * 1315423911ULL) ^ (uint64_t)(mpz_size(Z[d]) + (size_t)(mpz_sgn(Z[d]) + 2));
        if (abs(F[qd]->_mp_size) > F[qd]->_mp_prec + 1) abort();
    }

    if (print_digest) {
        printf("acc=%016llx", (unsigned long long)acc);
        for (int i = 0; i < 8; i++) {
            char *zs = mpz_get_str(NULL, 16, Z[i]);
            printf("|Z%d=%s", i, zs);
            void (*ff)(void *, size_t) = NULL;
            mp_get_memory_functions(NULL, NULL, &ff);
            ff(zs, strlen(zs) + 1);
        }
        for (int i = 0; i < 4; i++) {
            char *qs = mpq_get_str(NULL, 16, Q[i]);
            printf("|Q%d=%s", i, qs);
            void (*ff)(void *, size_t) = NULL;
            mp_get_memory_functions(NULL, NULL, &ff);
            ff(qs, strlen(qs) + 1);
        }
        for (int i = 0; i < 4; i++) {
            mp_exp_t fexp = 0;
            char *fs = mpf_get_str(NULL, &fexp, 16, (size_t)((i + 1) * 16), F[i]);
            printf("|F%d=%s@%ld", i, fs, (long)fexp);
            void (*ff)(void *, size_t) = NULL;
            mp_get_memory_functions(NULL, NULL, &ff);
            ff(fs, strlen(fs) + 1);
        }
        putchar('\n');
    }

    for (int i = 0; i < 8; i++) mpz_clear(Z[i]);
    for (int i = 0; i < 4; i++) {
        mpq_clear(Q[i]);
        mpf_clear(F[i]);
    }
    return acc;
}

#ifndef FUZZ_DIFF_DRIVER
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    mp_set_memory_functions(fz_alloc, fz_realloc, fz_free);
    run_vm(data, size, 0);
    assert(g_fz_live == 0);
    mp_set_memory_functions(NULL, NULL, NULL);
    return 0;
}
#else
int main(int argc, char **argv) {
    unsigned gen_count = 0;
    uint64_t seed = 0x517cc1b727220a95ULL;

    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--gen=", 6) == 0) {
            gen_count = (unsigned)strtoul(argv[i] + 6, NULL, 10);
        } else if (strncmp(argv[i], "--seed=", 7) == 0) {
            seed = strtoull(argv[i] + 7, NULL, 10);
        } else {
            FILE *fp = fopen(argv[i], "rb");
            if (!fp) continue;
            fseek(fp, 0, SEEK_END);
            long sz = ftell(fp);
            fseek(fp, 0, SEEK_SET);
            if (sz > 0 && sz <= 1048576) {
                uint8_t *buf = (uint8_t *)malloc((size_t)sz);
                if (fread(buf, 1, (size_t)sz, fp) == (size_t)sz) {
                    printf("FILE:%s:", argv[i]);
                    run_vm(buf, (size_t)sz, 1);
                }
                free(buf);
            }
            fclose(fp);
        }
    }

    for (unsigned c = 0; c < gen_count; c++) {
        uint8_t prog[192];
        uint64_t x = seed + (uint64_t)c * 0x9e3779b97f4a7c15ULL;
        for (size_t j = 0; j < sizeof(prog); j++) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            prog[j] = (uint8_t)(x >> 32);
        }
        printf("GEN:%u:", c);
        run_vm(prog, sizeof(prog), 1);
    }
    return 0;
}
#endif
