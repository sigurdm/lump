#define _POSIX_C_SOURCE 200809L
#include <stdarg.h>
#include <stdio.h>
#include <gmp.h>

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct FzAlloc {
    void *ptr;
    size_t sz;
    struct FzAlloc *next;
} FzAlloc;

#define FZ_BINS 1021
static FzAlloc *g_bins[FZ_BINS];
static size_t g_live = 0;

static size_t fz_hash(const void *p) {
    return (size_t)(((uintptr_t)p ^ ((uintptr_t)p >> 17)) % FZ_BINS);
}

static void *fz_alloc(size_t sz) {
    assert(sz > 0);
    unsigned char *raw = (unsigned char *)malloc(16 + sz + 16);
    if (!raw) abort();
    memset(raw, 0xC3, 16);
    memset(raw + 16, 0xA5, sz);
    memset(raw + 16 + sz, 0x5A, 16);
    void *p = raw + 16;
    FzAlloc *rec = (FzAlloc *)malloc(sizeof(FzAlloc));
    if (!rec) abort();
    size_t h = fz_hash(p);
    rec->ptr = p;
    rec->sz = sz;
    rec->next = g_bins[h];
    g_bins[h] = rec;
    g_live++;
    return p;
}

static void fz_free(void *p, size_t old_sz) {
    assert(p != NULL && old_sz > 0);
    size_t h = fz_hash(p);
    FzAlloc **pp = &g_bins[h];
    while (*pp) {
        if ((*pp)->ptr == p) {
            FzAlloc *cur = *pp;
            assert(cur->sz == old_sz);
            *pp = cur->next;
            free(cur);
            unsigned char *u = (unsigned char *)p;
            for (size_t i = 0; i < 16; i++) {
                assert((u - 16)[i] == 0xC3);
                assert(u[old_sz + i] == 0x5A);
            }
            free(u - 16);
            g_live--;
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

static void fuzz_one(const uint8_t *data, size_t size) {
    if (size < 4) return;
    mp_set_memory_functions(fz_alloc, fz_realloc, fz_free);

    uint8_t sel0 = data[0];
    uint8_t sel1 = data[1];
    uint8_t sel2 = data[2];
    const uint8_t *body = data + 3;
    size_t blen = size - 3;

    /* Sanitize embedded NULs for C string parser fuzzing (preserve raw bytes in body). */
    char *cstr = (char *)malloc(blen + 1);
    if (!cstr) abort();
    for (size_t i = 0; i < blen; i++) {
        cstr[i] = body[i] ? (char)body[i] : ' ';
    }
    cstr[blen] = '\0';

    mpz_t z, z2;
    mpq_t q;
    mpf_t f;
    mpz_inits(z, z2, NULL);
    mpq_init(q);
    mpf_init2(f, 64 + ((sel1 & 3) * 64));

    /* 1. String parsers across valid bases & negative mpf base */
    static const int z_bases[] = { 0, 2, 8, 10, 16, 36, 62 };
    int zb = z_bases[sel0 % (sizeof(z_bases) / sizeof(z_bases[0]))];
    mpz_set_str(z, cstr, zb);

    int fb = (sel1 & 1) ? -zb : zb;
    if (fb == -1) fb = -10;
    if (mpf_set_str(f, cstr, fb) == 0) {
        size_t abs_fs = (size_t)(f->_mp_size < 0 ? -f->_mp_size : f->_mp_size);
        assert(abs_fs <= (size_t)f->_mp_prec);
    }
    if (mpq_set_str(q, cstr, zb) == 0 && mpz_sgn(mpq_denref(q)) != 0) {
        mpq_canonicalize(q);
    }

    /* 2. mpz_inp_raw / mpz_inp_str / mpf_inp_str over raw bytes via fmemopen */
    FILE *fp = fmemopen((void *)body, blen ? blen : 1, "rb");
    if (fp) {
        mpz_inp_raw(z2, fp);
        rewind(fp);
        mpz_inp_str(z2, fp, zb);
        rewind(fp);
        if (mpf_inp_str(f, fp, fb) > 0) {
            size_t abs_fs = (size_t)(f->_mp_size < 0 ? -f->_mp_size : f->_mp_size);
            assert(abs_fs <= (size_t)f->_mp_prec);
        }
        fclose(fp);
    }

    /* 3. mpz_import / mpz_export over fuzzed byte layouts & nails */
    if (blen > 0) {
        size_t wsize = 1 + (sel2 % 8);
        size_t wcount = blen / wsize;
        if (wcount > 0) {
            size_t nails = (sel0 >> 2) % (wsize * 8);
            int order = (sel1 & 2) ? 1 : -1;
            int endian = (sel2 & 8) ? ((sel2 & 16) ? 1 : -1) : 0;
            mpz_import(z2, wcount, order, wsize, endian, nails, body);
            size_t out_cnt = 0;
            void *exp_buf = mpz_export(NULL, &out_cnt, order, wsize, endian, nails, z2);
            if (exp_buf != NULL) {
                mpz_t back;
                mpz_init(back);
                mpz_import(back, out_cnt, order, wsize, endian, nails, exp_buf);
                assert(mpz_cmp(z2, back) == 0);
                mpz_clear(back);
                fz_free(exp_buf, out_cnt * wsize);
            }
        }
    }

    /* 4. gmp_sscanf with safe fixed format table over fuzzed data string */
    static const char *const scan_fmts[] = {
        "%Zi",
        "%10Zd",
        "%Qo",
        "%Qx",
        "%Ff",
        "%12Ff %Zd",
        "%Zi %Qd %Ff",
        "%*[ \t]%Zd",
        "%16[0-9a-fA-F+-/]%n",
        "%8[^xyz]%*s %Zd",
        "%Fa",
        "%2$Zd %1$ms"
    };
    size_t sfmt_idx = sel0 % (sizeof(scan_fmts) / sizeof(scan_fmts[0]));
    const char *sfmt = scan_fmts[sfmt_idx];
    switch (sfmt_idx) {
        case 2:
        case 3:
            gmp_sscanf(cstr, sfmt, q);
            break;
        case 4:
        case 10:
            gmp_sscanf(cstr, sfmt, f);
            break;
        case 5:
            gmp_sscanf(cstr, sfmt, f, z2);
            break;
        case 6:
            gmp_sscanf(cstr, sfmt, z2, q, f);
            break;
        case 8: {
            char buf16[24] = {0};
            int npos = 0;
            gmp_sscanf(cstr, sfmt, buf16, &npos);
            break;
        }
        case 9: {
            char buf8[16] = {0};
            gmp_sscanf(cstr, sfmt, buf8, z2);
            break;
        }
        case 11: {
            char *ms_out = NULL;
            gmp_sscanf(cstr, sfmt, &ms_out, z2);
            free(ms_out);
            break;
        }
        default:
            gmp_sscanf(cstr, sfmt, z2);
            break;
    }

    /* Also fuzz %ms directly */
    {
        char *ms_only = NULL;
        if (gmp_sscanf(cstr, "%32ms", &ms_only) == 1) {
            assert(ms_only != NULL);
            free(ms_only);
        } else {
            assert(ms_only == NULL);
        }
    }

    /* 5. gmp_snprintf / gmp_asprintf with safe fuzzed flags, width, prec on active values */
    char pfmt[32];
    size_t idx = 0;
    pfmt[idx++] = '%';
    if (sel0 & 1) pfmt[idx++] = '-';
    if (sel0 & 2) pfmt[idx++] = '+';
    if (sel0 & 4) pfmt[idx++] = ' ';
    if (sel0 & 8) pfmt[idx++] = '#';
    if (sel0 & 16) pfmt[idx++] = '0';
    if (sel0 & 32) pfmt[idx++] = '\'';
    unsigned w = sel1 % 24;
    if (sel2 & 64) {
        idx += (size_t)snprintf(pfmt + idx, sizeof(pfmt) - idx, "%u.", w);
    } else {
        unsigned pr = sel2 % 16;
        idx += (size_t)snprintf(pfmt + idx, sizeof(pfmt) - idx, "%u.%u", w, pr);
    }

    static const char *const specs[] = { "Zd", "Zx", "Zo", "Qd", "Qx", "Ff", "Fe", "Fg", "FG", "Fa", "FA", "Mx" };
    const char *sp = specs[(sel1 + sel2) % (sizeof(specs) / sizeof(specs[0]))];
    snprintf(pfmt + idx, sizeof(pfmt) - idx, "%s", sp);
    if (sp[0] == 'F' && sp[1] == 'f' && (f->_mp_exp > 64 || f->_mp_exp < -64)) {
        size_t plen = strlen(pfmt);
        if (plen > 0) pfmt[plen - 1] = 'e';
    }

    mp_exp_t f_exp_out = 0;
    char *f_raw_str = mpf_get_str(NULL, &f_exp_out, 10, 16, f);
    assert(f_raw_str != NULL);
    fz_free(f_raw_str, strlen(f_raw_str) + 1);

    char small[32];
    char *as_out = NULL;
    int ar = -1;
    if (sp[0] == 'Z') {
        gmp_snprintf(small, (sel2 % 20) + 1, pfmt, z);
        ar = gmp_asprintf(&as_out, pfmt, z);
    } else if (sp[0] == 'Q') {
        gmp_snprintf(small, (sel2 % 20) + 1, pfmt, q);
        ar = gmp_asprintf(&as_out, pfmt, q);
    } else if (sp[0] == 'F') {
        gmp_snprintf(small, (sel2 % 20) + 1, pfmt, f);
        ar = gmp_asprintf(&as_out, pfmt, f);
    } else {
        mp_limb_t mval = mpz_size(z) ? mpz_getlimbn(z, 0) : 0;
        gmp_snprintf(small, (sel2 % 20) + 1, pfmt, mval);
        ar = gmp_asprintf(&as_out, pfmt, mval);
    }
    if (ar >= 0 && as_out != NULL) {
        assert(strlen(as_out) == (size_t)ar);
        fz_free(as_out, (size_t)ar + 1);
    }

    /* Exercise positional printf formatting over fuzzed z, f */
    char pos_buf[128];
    gmp_snprintf(pos_buf, sizeof(pos_buf), "%2$*1$Fa|%3$Zd", (int)(w % 12), f, z);

    mpz_clears(z, z2, NULL);
    mpq_clear(q);
    mpf_clear(f);
    free(cstr);

    assert(g_live == 0);
    mp_set_memory_functions(NULL, NULL, NULL);
}

#ifndef FUZZ_STANDALONE
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    fuzz_one(data, size);
    return 0;
}
#else
int main(int argc, char **argv) {
    unsigned gen_count = 0;
    uint64_t seed = 0xdeadbeefcafebabeULL;
    size_t files_run = 0;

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
                    fuzz_one(buf, (size_t)sz);
                    files_run++;
                }
                free(buf);
            }
            fclose(fp);
        }
    }

    for (unsigned c = 0; c < gen_count; c++) {
        uint8_t buf[4096];
        uint64_t x = seed + (uint64_t)c * 0xbf58476d1ce4e5b9ULL;
        size_t len = ((c % 16) == 0) ? (512 + (c % 3584)) : (16 + (c % 220));
        if (len > sizeof(buf)) len = sizeof(buf);
        /* Mix adversarial ASCII numbers, raw binary headers, and random bytes */
        if ((c % 3) == 0) {
            buf[0] = (uint8_t)c;
            buf[1] = (uint8_t)(c >> 3);
            buf[2] = (uint8_t)(c >> 6);
            static const char digits[] = "0123456789abcdefABCDEFxyzXYZ.-+/@ eE\t ";
            for (size_t j = 3; j < len; j++) {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                buf[j] = (uint8_t)digits[x % (sizeof(digits) - 1)];
            }
        } else {
            for (size_t j = 0; j < len; j++) {
                x ^= x << 13; x ^= x >> 7; x ^= x << 17;
                buf[j] = (uint8_t)(x >> 24);
            }
            /* Inject huge truncated raw header case periodically to torture inp_raw */
            if ((c % 10) == 1 && len >= 8) {
                buf[3] = 0x7f; buf[4] = 0xff; buf[5] = 0xff; buf[6] = 0xff;
            }
        }
        fuzz_one(buf, len);
    }

    printf("Parser fuzzer passed (corpus_files=%zu, generated=%u, 0 leaks, 0 UB/ASan errors).\n",
           files_run, gen_count);
    return 0;
}
#endif
