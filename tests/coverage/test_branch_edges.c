#define _POSIX_C_SOURCE 200809L
#include <stdarg.h>
#include <stdio.h>
#include <gmp.h>

#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>

static void free_gmp_str(char *s) {
    if (!s) return;
    void (*ff)(void *, size_t) = NULL;
    mp_get_memory_functions(NULL, NULL, &ff);
    ff(s, strlen(s) + 1);
}

static int call_vsprintf(char *buf, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = gmp_vsprintf(buf, fmt, ap);
    va_end(ap);
    return r;
}

static int call_vsnprintf(char *buf, size_t sz, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = gmp_vsnprintf(buf, sz, fmt, ap);
    va_end(ap);
    return r;
}

static int call_vasprintf(char **out, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = gmp_vasprintf(out, fmt, ap);
    va_end(ap);
    return r;
}

static int call_vfprintf(FILE *fp, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = gmp_vfprintf(fp, fmt, ap);
    va_end(ap);
    return r;
}

static int call_vsscanf(const char *s, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = gmp_vsscanf(s, fmt, ap);
    va_end(ap);
    return r;
}

static int call_vfscanf(FILE *fp, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = gmp_vfscanf(fp, fmt, ap);
    va_end(ap);
    return r;
}

static void test_printf_edges(void) {
    mpz_t zpos, zneg, z0;
    mpq_t qpos, qneg, qint, q0;
    mpf_t fcarry, fzero, fneg, ftiny, fbig;
    mpz_inits(zpos, zneg, z0, NULL);
    mpq_inits(qpos, qneg, qint, q0, NULL);
    mpf_inits(fcarry, fzero, fneg, ftiny, fbig, NULL);
    mpf_set_prec(fcarry, 256);
    mpf_set_prec(fneg, 256);
    mpf_set_prec(ftiny, 256);
    mpf_set_prec(fbig, 256);

    mpz_set_str(zpos, "fedcba9876543210123456789abcdef", 16);
    mpz_set_si(zneg, -4095);
    mpz_set_ui(z0, 0);

    mpq_set_si(qpos, 355, 113);
    mpq_set_si(qneg, -17, 8);
    mpq_set_si(qint, -42, 1);
    mpq_set_ui(q0, 0, 1);

    mpf_set_str(fcarry, "9.9999", 10);
    mpf_set_ui(fzero, 0);
    mpf_set_str(fneg, "-0.0000125", 10);
    mpf_set_str(ftiny, "0.00000075", 10);
    mpf_set_str(fbig, "123456789.5", 10);

    char buf[2048];
    int r;

    /* 1. All C99 length modifiers (hh, h, l, ll, j, z, t, L) and standard conversions */
    signed char sc = -12;
    unsigned char uc = 0xab;
    short sh = -1234;
    unsigned short ush = 0xbeef;
    long lo = -100000L;
    unsigned long ulo = 0x12345678UL;
    long long llo = -987654321012LL;
    unsigned long long ullo = 0x123456789abcdef0ULL;
    intmax_t im = -5555555555LL;
    uintmax_t uim = 9999999999ULL;
    size_t szv = 4096;
    ptrdiff_t pdv = -321;
    long double ld = 3.5L;
    void *nullp = NULL;

    r = gmp_snprintf(buf, sizeof(buf),
        "std:%hhd:%hhu:%hd:%hu:%ld:%lx:%lld:%llX:%jd:%ju:%zu:%td:%.2Lf:%c:%s:%p:%%",
        sc, uc, sh, ush, lo, ulo, llo, ullo, im, uim, szv, pdv, ld, 'Q', "ok", nullp);
    printf("P1(%d):%s\n", r, buf);

    /* 2. All 8 %n length modifiers */
    signed char n_hh = 0;
    short n_h = 0;
    int n_i = 0;
    long n_l = 0;
    long long n_ll = 0;
    intmax_t n_j = 0;
    size_t n_z = 0;
    ptrdiff_t n_t = 0;
    r = gmp_snprintf(buf, sizeof(buf),
        "a%hhnb%hnc%nd%lne%llnf%jng%znh%tn!",
        &n_hh, &n_h, &n_i, &n_l, &n_ll, &n_j, &n_z, &n_t);
    printf("P2(%d):%d:%d:%d:%ld:%lld:%lld:%zu:%td\n",
           r, (int)n_hh, (int)n_h, n_i, n_l, n_ll, (long long)n_j, n_z, n_t);

    /* 3. Dynamic width/precision (*, .*) with positive and negative values + flags */
    r = gmp_snprintf(buf, sizeof(buf),
        "[%*Zd][%*Zd][%.*Zd][%.*Zd][%+*.*Zx][% 0#10Zx][%-+#10Zo]",
        8, zneg, -8, zneg, 6, zneg, -3, zneg, 12, 4, zpos, zneg, zneg);
    printf("P3(%d):%s\n", r, buf);

    /* 4. %N (xn = 0, > 0, < 0) and %M (0 and non-zero) */
    mp_limb_t limbs[2] = { 0x1122334455667788ULL, 0x2ULL };
    mp_limb_t m0 = 0, m1 = 0xfeedfaceULL;
    r = gmp_snprintf(buf, sizeof(buf),
        "NM:[%Nx][%Nx][%Nx][%Md][%#Mx][%#Mx][%.0Md]",
        limbs, (mp_size_t)0, limbs, (mp_size_t)2, limbs, (mp_size_t)-2, m0, m0, m1, m0);
    printf("P4(%d):%s\n", r, buf);

    /* 5. %Q variants across integer/fraction/zero/negative/oct/hex */
    r = gmp_snprintf(buf, sizeof(buf),
        "Q:[%Qd][%+Qd][% Qd][%012Qd][%-12Qd][%#Qx][%#QX][%#Qo][%Qd][%Qd]",
        qpos, qpos, qpos, qneg, qneg, qpos, qneg, qpos, qint, q0);
    printf("P5(%d):%s\n", r, buf);

    /* 6. %F rounding carry (9.9999 -> 10.00), zero/neg/tiny/big, %Ff/%Fe/%FE/%Fg/%FG/# */
    r = gmp_snprintf(buf, sizeof(buf),
        "F:[%.2Ff][%.3Ff][%.0Ff][%#.0Ff][%.2Fe][%.2FE][%.2Fg][%#.2Fg][%.3FG]",
        fcarry, fcarry, fcarry, fcarry, fcarry, fcarry, fcarry, fcarry, fcarry);
    printf("P6(%d):%s\n", r, buf);

    r = gmp_snprintf(buf, sizeof(buf),
        "F2:[%.3Ff][%+.2Fe][% 012.2Ff][%-12.2Fg][%#.3Fg][%.0Fe][%#.0Fe][%#.1Fg][%#.4Fg]",
        fneg, ftiny, ftiny, fbig, fbig, fzero, fzero, fzero, fzero);
    printf("P7(%d):%s\n", r, buf);

    /* 7. >256-byte forwarded output (hits heap buffer path in forward_std_printf) */
    r = gmp_snprintf(buf, sizeof(buf), "%300s|%300d", "edge", 77);
    printf("P8(%d):len=%zu:head=%.6s:tail=%.6s\n", r, strlen(buf), buf, buf + strlen(buf) - 6);

    /* 8. gmp_snprintf(NULL, 0, ...), truncation, sprintf, vsprintf, vsnprintf, asprintf, vasprintf, fprintf, vfprintf */
    int null_len = gmp_snprintf(NULL, 0, "len=%Zd:%Qd", zpos, qpos);
    char tiny[10];
    int tr_len = gmp_snprintf(tiny, sizeof(tiny), "len=%Zd:%Qd", zpos, qpos);
    printf("P9:null=%d:tr=%d:tiny=%s\n", null_len, tr_len, tiny);

    char spbuf[256];
    int spr = gmp_sprintf(spbuf, "sp:%Zd", zneg);
    int vspr = call_vsprintf(spbuf + spr, "|vsp:%Qd", qneg);
    char vsnbuf[64];
    int vsnr = call_vsnprintf(vsnbuf, sizeof(vsnbuf), "vsn:%#Zx:%.2Ff", zneg, fcarry);
    printf("P10(%d,%d,%d):%s|%s\n", spr, vspr, vsnr, spbuf, vsnbuf);

    char *as1 = NULL, *as2 = NULL;
    int ar1 = gmp_asprintf(&as1, "as1:%Zd:%Qd", zpos, qpos);
    int ar2 = call_vasprintf(&as2, "as2:%Zd:%.2Ff", zneg, fcarry);
    printf("P11(%d,%d):%s|%s\n", ar1, ar2, as1, as2);
    free_gmp_str(as1);
    free_gmp_str(as2);

    FILE *fp = tmpfile();
    assert(fp != NULL);
    int fr1 = gmp_fprintf(fp, "fp1:%Zd ", zneg);
    int fr2 = call_vfprintf(fp, "fp2:%Qd %.2Ff", qpos, fcarry);
    rewind(fp);
    char fbuf[256] = {0};
    size_t nr = fread(fbuf, 1, sizeof(fbuf) - 1, fp);
    fbuf[nr] = 0;
    fclose(fp);
    printf("P12(%d,%d):%s\n", fr1, fr2, fbuf);

    mpz_clears(zpos, zneg, z0, NULL);
    mpq_clears(qpos, qneg, qint, q0, NULL);
    mpf_clears(fcarry, fzero, fneg, ftiny, fbig, NULL);
}

static void test_scanf_edges(void) {
    /* 1. All standard integer/float/string/char/scanset/ptr/%%/%n/suppression conversions */
    signed char sc = 0; unsigned char uc = 0;
    short sh = 0; unsigned short ush = 0;
    int iv = 0; unsigned int uv = 0;
    long lv = 0; unsigned long ulv = 0;
    long long llv = 0; unsigned long long ullv = 0;
    intmax_t jv = 0; uintmax_t ujv = 0;
    size_t zv = 0; ptrdiff_t tv = 0;
    float fv = 0; double dv = 0; long double ldv = 0;
    char ch2[3] = {0};
    char sbuf[16] = {0}, set1[16] = {0}, set2[16] = {0};
    void *pv = NULL;
    signed char nhh = 0; short nh = 0; int ni = 0; long nl = 0;
    long long nll = 0; intmax_t nj = 0; size_t nz = 0; ptrdiff_t nt = 0;

    int rc1 = gmp_sscanf(
        "-5 200 -300 40000 0x20 077 -100000 123456 -9000000000 18000000000 -777 888 999 -111",
        "%hhd %hhu %hd %hu %i %o %ld %lu %lld %llu %jd %ju %zu %td",
        &sc, &uc, &sh, &ush, &iv, &uv, &lv, &ulv, &llv, &ullv, &jv, &ujv, &zv, &tv);
    printf("S1(%d):%d:%u:%d:%u:%d:%u:%ld:%lu:%lld:%llu:%lld:%llu:%zu:%td\n",
           rc1, (int)sc, (unsigned)uc, (int)sh, (unsigned)ush, iv, uv, lv, ulv,
           llv, ullv, (long long)jv, (unsigned long long)ujv, zv, tv);

    int rc2 = gmp_sscanf(
        "1.5 -2.25e1 3.75 % ab hello 0x1a2b ]a-z09 stop",
        "%f %lf %Lf %% %2c %*s %p %15[]a-z0-9-] %15[^p]%hhn%hn%n%ln%lln%jn%zn%tn",
        &fv, &dv, &ldv, ch2, &pv, set1, set2, &nhh, &nh, &ni, &nl, &nll, &nj, &nz, &nt);
    printf("S2(%d):%.2f:%.2f:%.2Lf:%.2s:%lx:%s:%s:%d:%d:%d:%ld:%lld:%lld:%zu:%td\n",
           rc2, fv, dv, ldv, ch2, (unsigned long)(uintptr_t)pv, set1, set2,
           (int)nhh, (int)nh, ni, nl, nll, (long long)nj, nz, nt);

    /* 2. GMP Z/Q/F with field widths, suppression, and hex/oct/auto bases */
    mpz_t z1, z2, z3;
    mpq_t q1, q2;
    mpf_t f1;
    mpz_inits(z1, z2, z3, NULL);
    mpq_inits(q1, q2, NULL);
    mpf_init2(f1, 256);

    int rc3 = gmp_sscanf(
        "  123456 -077 1a2b skip_me -12/5 17 12.5e-1",
        "%6Zd %Zi %Zx %*s %Qd %Qo %Ff",
        z1, z2, z3, q1, q2, f1);
    printf("S3(%d):z1=%ld:z2=%ld:z3=%lx:q1=%ld/%lu:q2=%ld/%lu:f1=%.2f\n",
           rc3, mpz_get_si(z1), mpz_get_si(z2), mpz_get_ui(z3),
           mpz_get_si(mpq_numref(q1)), mpz_get_ui(mpq_denref(q1)),
           mpz_get_si(mpq_numref(q2)), mpz_get_ui(mpq_denref(q2)),
           mpf_get_d(f1));

    /* 3. Backtrack, partial tokens, match failure (0) vs EOF (-1) */
    int rc_eof1 = gmp_sscanf("", "%Zd", z1);
    int rc_eof2 = gmp_sscanf("   \t\n", "%Zd", z1);
    int rc_fail1 = gmp_sscanf("xyz", "%Zd", z1);
    int rc_fail2 = gmp_sscanf("+", "%Zd", z1);
    int rc_fail3 = gmp_sscanf("-", "%Ff", f1);
    char rem1[16] = {0}, rem2[16] = {0};
    int rc_bt1 = gmp_sscanf("0xG", "%Zi%15s", z1, rem1);
    int rc_bt2 = gmp_sscanf("1.5e+z", "%Ff%15s", f1, rem2);
    int rc_qfail = gmp_sscanf("12/xyz", "%Qd", q1);
    printf("S4:eof=%d:%d:fail=%d:%d:%d:bt1=%d:%ld:%s:bt2=%d:%.2f:%s:qf=%d\n",
           rc_eof1, rc_eof2, rc_fail1, rc_fail2, rc_fail3,
           rc_bt1, mpz_get_si(z1), rem1,
           rc_bt2, mpf_get_d(f1), rem2, rc_qfail);

    /* 4. gmp_vsscanf and gmp_fscanf / gmp_vfscanf via tmpfile() */
    int rc_vs = call_vsscanf("  -999 7/3 4.5", "%Zd %Qd %Ff", z1, q1, f1);
    printf("S5(%d):%ld:%ld/%lu:%.2f\n", rc_vs, mpz_get_si(z1),
           mpz_get_si(mpq_numref(q1)), mpz_get_ui(mpq_denref(q1)), mpf_get_d(f1));

    FILE *fp = tmpfile();
    assert(fp != NULL);
    fputs("  0x2a  11/4  2.75  tail\n", fp);
    rewind(fp);
    int rc_vf = call_vfscanf(fp, "%Zi %Qd %Ff %15s", z2, q2, f1, sbuf);
    fclose(fp);
    printf("S6(%d):%ld:%ld/%lu:%.2f:%s\n", rc_vf, mpz_get_si(z2),
           mpz_get_si(mpq_numref(q2)), mpz_get_ui(mpq_denref(q2)), mpf_get_d(f1), sbuf);

    mpz_clears(z1, z2, z3, NULL);
    mpq_clears(q1, q2, NULL);
    mpf_clear(f1);
}

static void test_mpz_nt_edges(void) {
    mpz_t a, b, r;
    mpz_inits(a, b, r, NULL);

    /* Carmichael numbers must return 0 (composite) */
    const unsigned long carmichaels[] = { 561, 1105, 1729, 2465, 2821, 6601, 8911 };
    printf("carm:");
    for (size_t i = 0; i < sizeof(carmichaels) / sizeof(carmichaels[0]); i++) {
        mpz_set_ui(a, carmichaels[i]);
        printf("%d", mpz_probab_prime_p(a, 25));
    }
    putchar('\n');

    /* mpz_perfect_power_p edges */
    const long pp_vals[] = { -243, -64, -27, -16, -9, -8, -4, -1, 0, 1, 2, 4, 8, 9, 12, 16, 27, 64, 81, 125, 243, 256, 1000 };
    printf("pp:");
    for (size_t i = 0; i < sizeof(pp_vals) / sizeof(pp_vals[0]); i++) {
        mpz_set_si(a, pp_vals[i]);
        printf("%d", mpz_perfect_power_p(a));
    }
    putchar('\n');

    /* kronecker / jacobi / legendre edge cases */
    const long ka[] = { -9, -2, -1, 0, 1, 2, 3, 5, 6, 15 };
    const long kb[] = { -5, -2, -1, 0, 1, 2, 3, 5, 9, 15 };
    printf("kron:");
    for (size_t i = 0; i < sizeof(ka) / sizeof(ka[0]); i++) {
        mpz_set_si(a, ka[i]);
        mpz_set_si(b, kb[i]);
        printf("%d,", mpz_kronecker(a, b));
    }
    mpz_set_si(a, -7); mpz_set_si(b, 11);
    printf("jac=%d:leg=%d\n", mpz_jacobi(a, b), mpz_legendre(a, b));

    /* mpz_invert edge cases (mod 0, +-1, small) */
    const long inv_a[] = { 0, 1, -1, 5, -5 };
    const long inv_b[] = { 0, 1, -1, 7, -7 };
    for (size_t i = 0; i < 5; i++) {
        for (size_t j = 0; j < 5; j++) {
            mpz_set_si(a, inv_a[i]);
            mpz_set_si(b, inv_b[j]);
            mpz_set_si(r, 777);
            int ok = mpz_invert(r, a, b);
            printf("inv(%ld,%ld)=%d:%ld\n", inv_a[i], inv_b[j], ok != 0, mpz_get_si(r));
        }
    }

    /* bin_ui negative n, k=0, k>n; mfac_uiui; 2fac_ui; primorial_ui */
    mpz_set_si(a, -7);
    for (unsigned long k = 0; k <= 5; k++) {
        mpz_bin_ui(r, a, k);
        printf("bin_neg(%lu)=%ld\n", k, mpz_get_si(r));
    }
    mpz_set_ui(a, 5);
    mpz_bin_ui(r, a, 0); printf("bin5_0=%ld\n", mpz_get_si(r));
    mpz_bin_ui(r, a, 8); printf("bin5_8=%ld\n", mpz_get_si(r));

    for (unsigned long m = 0; m <= 5; m++) {
        mpz_mfac_uiui(r, 10, m);
        char *s = mpz_get_str(NULL, 10, r);
        printf("mfac(10,%lu)=%s\n", m, s);
        free_gmp_str(s);
    }
    mpz_2fac_ui(r, 11); printf("2fac11=%lu\n", mpz_get_ui(r));
    mpz_primorial_ui(r, 0); printf("prim0=%lu\n", mpz_get_ui(r));
    mpz_primorial_ui(r, 1); printf("prim1=%lu\n", mpz_get_ui(r));
    mpz_primorial_ui(r, 29); printf("prim29=%lu\n", mpz_get_ui(r));

    /* mpz_remove with factors 1, -1, 2, -2, 3, 17 and op=0, neg, exact powers */
    const long rf[] = { 1, -1, 2, -2, 3, 17 };
    mpz_set_si(a, -(long)(16 * 27 * 17 * 17));
    for (size_t i = 0; i < sizeof(rf) / sizeof(rf[0]); i++) {
        mpz_set_si(b, rf[i]);
        mp_bitcnt_t c = mpz_remove(r, a, b);
        printf("rem(%ld)=%lu:%ld\n", rf[i], (unsigned long)c, mpz_get_si(r));
    }
    mpz_set_ui(a, 0); mpz_set_ui(b, 3);
    mp_bitcnt_t c0 = mpz_remove(r, a, b);
    printf("rem0=%lu:%ld\n", (unsigned long)c0, mpz_get_si(r));

    mpz_clears(a, b, r, NULL);
}

static void test_io_mpq_mpf_edges(void) {
    mpz_t z, z2;
    mpz_inits(z, z2, NULL);

    /* 1. mpz_out_raw / mpz_inp_raw for 0, +, -, >512B multi-limb, and truncated stream */
    FILE *fp = tmpfile();
    assert(fp != NULL);
    mpz_set_ui(z, 0);
    size_t w0 = mpz_out_raw(fp, z);
    mpz_set_si(z, -123456789L);
    size_t wn = mpz_out_raw(fp, z);
    mpz_set_ui(z, 1);
    mpz_mul_2exp(z, z, 4480);
    mpz_add_ui(z, z, 0xabcdef12UL);
    size_t wb = mpz_out_raw(fp, z);

    rewind(fp);
    size_t r0 = mpz_inp_raw(z2, fp);
    int eq0 = (mpz_sgn(z2) == 0);
    size_t rn = mpz_inp_raw(z2, fp);
    int eqn = (mpz_cmp_si(z2, -123456789L) == 0);
    size_t rb = mpz_inp_raw(z2, fp);
    int eqb = (mpz_cmp(z2, z) == 0);
    fclose(fp);
    printf("raw:w=%zu:%zu:%zu:r=%zu:%zu:%zu:eq=%d:%d:%d\n", w0, wn, wb, r0, rn, rb, eq0, eqn, eqb);

    /* Truncated raw stream (header claims 10000 bytes, only 4 payload bytes exist) */
    fp = tmpfile();
    assert(fp != NULL);
    unsigned char trunc_raw[8] = { 0x00, 0x00, 0x27, 0x10, 0xaa, 0xbb, 0xcc, 0xdd };
    fwrite(trunc_raw, 1, sizeof(trunc_raw), fp);
    rewind(fp);
    size_t rt = mpz_inp_raw(z2, fp);
    fclose(fp);
    printf("raw_trunc=%zu\n", rt);

    /* 2. mpz_inp_str auto-base (0x, 0X, 0b, 0B, 0oct, dec), >512-digit int, invalid */
    const char *inp_cases[] = {
        "   0xdeadbeef", " -0X100", " 0b101101", " -0B1111", " 0755", " -987654321", "   "
    };
    for (size_t i = 0; i < sizeof(inp_cases) / sizeof(inp_cases[0]); i++) {
        fp = tmpfile();
        fputs(inp_cases[i], fp);
        rewind(fp);
        mpz_set_si(z2, 123);
        size_t nr = mpz_inp_str(z2, fp, 0);
        fclose(fp);
        printf("inp[%zu]=%zu:%ld\n", i, nr, mpz_get_si(z2));
    }

    /* >512-digit decimal string via mpz_inp_str */
    fp = tmpfile();
    fputc('7', fp);
    for (int i = 0; i < 600; i++) fputc('0' + (i % 10), fp);
    rewind(fp);
    size_t n601 = mpz_inp_str(z2, fp, 10);
    fclose(fp);
    printf("inp601=%zu:bits=%zu\n", n601, mpz_sizeinbase(z2, 2));

    /* 3. mpq edges: mpq_set_d subnormals/neg/0, mpq_get_d extreme ratios */
    mpq_t q;
    mpq_init(q);
    const double qds[] = { 0.0, -0.0, -3.75, 1e-310, 5e-324 };
    for (size_t i = 0; i < sizeof(qds) / sizeof(qds[0]); i++) {
        mpq_set_d(q, qds[i]);
        printf("qd[%zu]=%.17g\n", i, mpq_get_d(q));
    }
    mpz_set_ui(mpq_numref(q), 3);
    mpz_mul_2exp(mpq_numref(q), mpq_numref(q), 600);
    mpz_set_ui(mpq_denref(q), 1);
    mpz_mul_2exp(mpq_denref(q), mpq_denref(q), 602);
    mpq_canonicalize(q);
    printf("qratio=%.6f\n", mpq_get_d(q));
    mpq_clear(q);

    /* 4. mpf edges: negative bases, @/e exponents, cmp_d, cmp_z, reldiff, eq, inp_str/out_str */
    mpf_t f1, f2, frd;
    mpf_init2(f1, 256);
    mpf_init2(f2, 256);
    mpf_init2(frd, 256);

    int rc_f1 = mpf_set_str(f1, "-ff.8@2", -16);
    int rc_f2 = mpf_set_str(f2, "1.25e+3", 10);
    mpz_set_si(z, 1250);
    int cz = mpf_cmp_z(f2, z);
    int cd = mpf_cmp_d(f2, 1250.0);
    mpf_reldiff(frd, f2, f2);
    int eq1 = mpf_eq(f2, f2, 200);
    int eq2 = mpf_eq(f1, f2, 10);
    printf("mpf_e:rc=%d:%d:cz=%d:cd=%d:rd=%d:eq=%d:%d\n",
           rc_f1, rc_f2, (cz > 0) - (cz < 0), (cd > 0) - (cd < 0), mpf_sgn(frd), eq1, eq2);

    fp = tmpfile();
    size_t fw = mpf_out_str(fp, 10, 8, f2);
    rewind(fp);
    size_t fr = mpf_inp_str(f1, fp, 10);
    fclose(fp);
    printf("mpf_io:w=%zu:r=%zu:val=%.2f\n", fw, fr, mpf_get_d(f1));

    mpf_clears(f1, f2, frd, NULL);
    mpz_clears(z, z2, NULL);
}

int main(void) {
    test_printf_edges();
    test_scanf_edges();
    test_mpz_nt_edges();
    test_io_mpq_mpf_edges();
    return 0;
}
