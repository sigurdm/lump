#include <stdarg.h>
#include <stdio.h>
#include <gmp.h>
#include <locale.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void check_vsnprintf(char *buf, size_t sz, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = gmp_vsnprintf(buf, sz, fmt, ap);
    va_end(ap);
    printf("vsn(%d):%s\n", r, buf);
}

static void check_vsscanf(const char *s, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = gmp_vsscanf(s, fmt, ap);
    va_end(ap);
    printf("vsc=%d\n", r);
}

int main(void) {
    mpz_t z, z0, zneg;
    mpq_t q, qint;
    mpf_t f, f0, fneg;
    mpz_inits(z, z0, zneg, NULL);
    mpq_inits(q, qint, NULL);
    mpf_inits(f, f0, fneg, NULL);
    mpf_set_prec(f, 256);
    mpf_set_prec(fneg, 256);

    mpz_set_str(z, "123456789012345678901234567890", 10);
    mpz_set_ui(z0, 0);
    mpz_set_si(zneg, -255);
    mpq_set_si(q, -15, 4);
    mpq_set_si(qint, 42, 1);
    mpf_set_d(f, 1234.5625);
    mpf_set_ui(f0, 0);
    mpf_set_str(fneg, "-0.00001234567", 10);

    char buf[1024];
    int r;

    /* %Z variants */
    r = gmp_snprintf(buf, sizeof(buf), "[%Zd][%+Zd][% Zd][%08Zd][%-8Zd][%.4Zd][%.0Zd]",
                     zneg, z0, z0, zneg, zneg, zneg, z0);
    printf("Z1(%d):%s\n", r, buf);

    r = gmp_snprintf(buf, sizeof(buf), "[%Zx][%#Zx][%#ZX][%#Zo][%#Zx][%#.0Zo][%*.*Zx]",
                     z, z, z, zneg, z0, z0, 12, 6, zneg);
    printf("Z2(%d):%s\n", r, buf);

    /* %Q variants */
    r = gmp_snprintf(buf, sizeof(buf), "[%Qd][%+Qd][%08Qd][%-10Qd][%Qx][%#Qx][%Qd]",
                     q, qint, q, q, q, q, qint);
    printf("Q1(%d):%s\n", r, buf);

    /* %F variants */
    r = gmp_snprintf(buf, sizeof(buf), "[%Ff][%.2Ff][%+.3Ff][%012.2Ff][%-10.1Ff][%.0Ff][%#.0Ff]",
                     f, f, f, f, f, f, f);
    printf("F1(%d):%s\n", r, buf);

    r = gmp_snprintf(buf, sizeof(buf), "[%Fe][%.3FE][%Fg][%.4Fg][%#.4Fg][%Ff][%Fe][%Fg]",
                     f, fneg, f, fneg, f, f0, f0, f0);
    printf("F2(%d):%s\n", r, buf);

    /* %N and %M and mixed standard C specifiers + %n */
    mp_limb_t limbs[2] = {0xdeadbeefULL, 1ULL};
    mp_limb_t one_limb = 0xcafebabeULL;
    int n_pos = 0;
    r = gmp_snprintf(buf, sizeof(buf), "hi %d %s %Nx %#Mx%n tail %.2f",
                     42, "abc", limbs, (mp_size_t)-2, one_limb, &n_pos, 3.25);
    printf("NM(%d,n=%d):%s\n", r, n_pos, buf);

    /* gmp_asprintf + custom free */
    char *as = NULL;
    int ar = gmp_asprintf(&as, "as:%Zd:%Qd:%.2Ff", z, q, f);
    printf("as(%d):%s\n", ar, as);
    void (*ff)(void *, size_t) = NULL;
    mp_get_memory_functions(NULL, NULL, &ff);
    ff(as, (size_t)ar + 1);

    /* gmp_sprintf & vsnprintf & truncation */
    char small[8];
    int tr = gmp_snprintf(small, sizeof(small), "%Zd", z);
    printf("trunc(%d):%s\n", tr, small);
    gmp_sprintf(buf, "sp:%Zd", zneg);
    printf("%s\n", buf);
    check_vsnprintf(buf, sizeof(buf), "v:%Zd:%#Zx", zneg, zneg);

    /* gmp_sscanf mixed specifiers, %Zi, %[...], %n, * suppression */
    mpz_t sz;
    mpz_init(sz);
    mp_limb_t sm = 0;
    int sc_mx1 = gmp_sscanf("cafebabe", "%Mx", &sm);
    printf("mx1=%d:%lx\n", sc_mx1, (unsigned long)sm);
    sm = 0;
    int sc_mx2 = gmp_sscanf("0xcafebabe", "%Mi", &sm);
    printf("mx2=%d:%lx\n", sc_mx2, (unsigned long)sm);
    sm = 0;
    int sc_mx3 = gmp_sscanf("0xcafebabe", "%Mx", &sm);
    printf("mx3=%d:%lx\n", sc_mx3, (unsigned long)sm);
    mpz_set_ui(sz, 0);
    int sc_zx3 = gmp_sscanf("0xcafebabe", "%Zx", sz);
    printf("zx3=%d:%lx\n", sc_zx3, mpz_get_ui(sz));

    /* gmp_fprintf & gmp_fscanf via tmpfile() */
    FILE *fp = tmpfile();
    int fr = gmp_fprintf(fp, "  %Zd  %Qd  %.4Ff  %#Mx end\n", zneg, q, f, one_limb);
    rewind(fp);
    mpz_set_ui(sz, 0);
    mpq_t sq;
    mpf_t sf;
    sm = 0;
    mpq_init(sq);
    mpf_init2(sf, 256);
    char word[16] = {0};
    int sc = gmp_fscanf(fp, "%Zd %Qd %Ff %lx %15s", sz, sq, sf, &sm, word);
    printf("fsc(w=%d,r=%d):%ld:%ld/%lu:%.4f:%lx:%s\n",
           fr, sc, mpz_get_si(sz), mpz_get_si(mpq_numref(sq)), mpz_get_ui(mpq_denref(sq)),
           mpf_get_d(sf), (unsigned long)sm, word);
    fclose(fp);

    /* gmp_sscanf mixed specifiers, %Zi, %[...], %n, * suppression */
    int ci = 0, cn = 0;
    char cbuf[32] = {0};
    sc = gmp_sscanf("  -0xff +12/7 1.25e2 99 skip abc123", "%Zi %Qd %Ff %d %*s %[a-z0-9]%n",
                    sz, sq, sf, &ci, cbuf, &cn);
    printf("ssc=%d:z=%ld:q=%ld/%lu:f=%.2f:ci=%d:cbuf=%s:cn=%d\n",
           sc, mpz_get_si(sz), mpz_get_si(mpq_numref(sq)), mpz_get_ui(mpq_denref(sq)),
           mpf_get_d(sf), ci, cbuf, cn);

    check_vsscanf("777 -8/3", "%Zd %Qd", sz, sq);
    printf("vssc:%ld:%ld/%lu\n", mpz_get_si(sz), mpz_get_si(mpq_numref(sq)), mpz_get_ui(mpq_denref(sq)));

    /* Grouping flag '\'' forwarding for standard C integers */
    r = gmp_snprintf(buf, sizeof(buf), "[%'d][%0+ -'13ld]", 1234567, 1234567L);
    printf("grp_c(%d):%s\n", r, buf);
    if (setlocale(LC_NUMERIC, "en_US.utf8") != NULL) {
        r = gmp_snprintf(buf, sizeof(buf), "[%'d][%0+ -'13ld]", 1234567, 1234567L);
        printf("grp_en(%d):%s\n", r, buf);
        setlocale(LC_NUMERIC, "C");
    }

    /* %Fa / %FA hex-float formatting */
    mpf_t fa;
    mpf_init2(fa, 256);
    const double fa_vals[] = { 0.0, 1.0, 2.0, 8.0, 15.0, 16.0, 0.5, 0.0625, 1.5, -1.5, 0.1 };
    for (size_t i = 0; i < sizeof(fa_vals) / sizeof(fa_vals[0]); i++) {
        mpf_set_d(fa, fa_vals[i]);
        r = gmp_snprintf(buf, sizeof(buf), "[%Fa][%.0Fa][%#.0Fa][%.3Fa][%.3FA]",
                         fa, fa, fa, fa, fa);
        printf("Fa_%zu(%d):%s\n", i, r, buf);
    }

    mpf_set_str(fa, "1.ffff", -16);
    r = gmp_snprintf(buf, sizeof(buf), "[%Fa][%.2Fa][%.3Fa][%.0Fa][%+014.2Fa][%-14.2Fa][% .2FA]",
                     fa, fa, fa, fa, fa, fa, fa);
    printf("Fa_car(%d):%s\n", r, buf);

    const char *tie_strs[] = { "1.08", "1.18", "1.28", "1.8", "2.8", "f.8" };
    const char *tie_fmts[] = { "%.1Fa", "%.1Fa", "%.1Fa", "%.0Fa", "%.0Fa", "%.0Fa" };
    for (size_t i = 0; i < sizeof(tie_strs) / sizeof(tie_strs[0]); i++) {
        mpf_set_str(fa, tie_strs[i], -16);
        gmp_snprintf(buf, sizeof(buf), tie_fmts[i], fa);
        printf("Fa_tie_%zu:%s\n", i, buf);
    }

    mpf_set_str(fa, "123456789abcdef0123456789@5", -16);
    gmp_snprintf(buf, sizeof(buf), "[%Fa][%.6Fa][%FA]", fa, fa, fa);
    printf("Fa_big:%s\n", buf);

    mpf_set_ui(fa, 1);
    mpf_mul_2exp(fa, fa, 400000);
    gmp_snprintf(buf, sizeof(buf), "[%Fa][%.2Fa]", fa, fa);
    printf("Fa_huge_hi:%s\n", buf);
    mpf_set_ui(fa, 1);
    mpf_div_2exp(fa, fa, 400000);
    gmp_snprintf(buf, sizeof(buf), "[%Fa][%.2Fa]", fa, fa);
    printf("Fa_huge_lo:%s\n", buf);

    /* Bare '.' precision (%.Ff, %.Fe, %.Fg, %.Fa, %.Zd) using exact dyadic float (10 frac digits > 6 default) */
    mpf_set_str(fa, "12.5009765625", 10);
    gmp_snprintf(buf, sizeof(buf), "[%.Ff][%.0Ff][%.Fe][%.0Fe][%.Fg][%.0Fg][%.Fa][%.0Fa]",
                 fa, fa, fa, fa, fa, fa, fa, fa);
    printf("dot_f:%s\n", buf);
    mpf_set_ui(fa, 0);
    gmp_snprintf(buf, sizeof(buf), "[%.Ff][%#.Ff][%.Fe][%#.Fe][%.Fg][%.Fa]",
                 fa, fa, fa, fa, fa, fa);
    printf("dot_0:%s\n", buf);
    mpf_set_ui(fa, 42);
    gmp_snprintf(buf, sizeof(buf), "[%.Ff][%#.Ff][%.Fe][%#.Fe][%.Fg][%.Fa]",
                 fa, fa, fa, fa, fa, fa);
    printf("dot_42:%s\n", buf);
    gmp_snprintf(buf, sizeof(buf), "[%.Zd][%.0Zd][%.Qd][%.d][%.f]", z0, z0, q, 0, 1.5);
    printf("dot_zqs:%s\n", buf);

    /* Plain C positional args in gmp_snprintf */
    r = gmp_snprintf(buf, sizeof(buf), "%2$d:%1$*3$x", 255, -7, 6);
    printf("pos_c(%d):%s\n", r, buf);

    /* gmp_sscanf hex floats and inf/nan */
    const char *hf_in[] = {
        "0x1.8p+3", "0x1.8p-2", "-0X1.Fp+4", "0x.8p0", "0x1.p0", "0x1p4",
        "0x1.8", "0x1.8e+2", "0x0p+0", "-0x0.0p-10", "0x1.8p+z", "0x1.8p", "0x.p0", "0xG"
    };
    for (size_t i = 0; i < sizeof(hf_in) / sizeof(hf_in[0]); i++) {
        mpf_set_ui(fa, 999);
        char remF[32] = "-";
        int rF = gmp_sscanf(hf_in[i], "%Ff%31s", fa, remF);
        gmp_snprintf(buf, sizeof(buf), "%Fa", fa);
        double dv = 999.0;
        char remD[32] = "-";
        int rD = gmp_sscanf(hf_in[i], "%lf%31s", &dv, remD);
        printf("hf_%zu:F=%d(%s,%s):D=%d(%.6g,%s)\n", i, rF, buf, remF, rD, dv, remD);
    }

    const char *sp_in[] = {
        "inf", "+INF", "-infinity", "infx", "in", "infinit",
        "nan", "+NaN", "-NAN(foo_123)", "nan()", "nan(bad!)", "nan(abc", "na"
    };
    for (size_t i = 0; i < sizeof(sp_in) / sizeof(sp_in[0]); i++) {
        mpf_set_ui(fa, 777);
        int rF = gmp_sscanf(sp_in[i], "%Ff", fa);
        double dv = 777.0;
        char remD[32] = "-";
        int rD = gmp_sscanf(sp_in[i], "%lf%31s", &dv, remD);
        char dstr[32];
        if (isnan(dv)) snprintf(dstr, sizeof(dstr), "NAN");
        else if (isinf(dv)) snprintf(dstr, sizeof(dstr), dv < 0 ? "-INF" : "INF");
        else snprintf(dstr, sizeof(dstr), "%.4g", dv);
        printf("sp_%zu:F=%d(%d):D=%d(%s,%s)\n", i, rF, mpf_get_ui(fa) ? 1 : 0, rD, dstr, remD);
    }

    /* Field width termination for %Ff and %lf on hex floats */
    mpf_set_ui(fa, 999);
    char remW[32] = "-";
    int rw5 = gmp_sscanf("0x1.8p+3", "%5Ff%31s", fa, remW);
    double dw6 = 999.0;
    char remW6[32] = "-";
    int rdw6 = gmp_sscanf("0x1.8p+3", "%6lf%31s", &dw6, remW6);
    printf("w_hf:w5=%d(%.2f,%s):dw6=%d(%.2f,%s)\n",
           rw5, mpf_get_d(fa), remW, rdw6, dw6, remW6);

    mpf_clear(fa);

    mpz_clear(sz);
    mpq_clear(sq);
    mpf_clear(sf);
    mpz_clears(z, z0, zneg, NULL);
    mpq_clears(q, qint, NULL);
    mpf_clears(f, f0, fneg, NULL);
    return 0;
}
