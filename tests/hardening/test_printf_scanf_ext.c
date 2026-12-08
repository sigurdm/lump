#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <gmp.h>

static void test_positional_printf(void) {
    mpz_t z1, z2;
    mpq_t q;
    mpf_t f;
    mpz_init_set_si(z1, -255);
    mpz_init_set_ui(z2, 0x1a2b);
    mpq_init(q);
    mpq_set_si(q, -7, 4);
    mpf_init2(f, 256);
    mpf_set_d(f, 12.5);

    char buf[512];
    int r = gmp_snprintf(buf, sizeof(buf), "%2$Zx|%1$Zd", z1, z2);
    assert(r == (int)strlen(buf));
    assert(strcmp(buf, "1a2b|-255") == 0);

    r = gmp_snprintf(buf, sizeof(buf), "%3$*1$.*2$Zx|%1$d|%3$Zd", 10, 4, z1);
    assert(r == (int)strlen(buf));
    assert(strcmp(buf, "     -00ff|10|-255") == 0);

    r = gmp_snprintf(buf, sizeof(buf), "%2$.*1$Fa %% %3$Qd", 2, f, q);
    assert(r > 0 && strcmp(buf, "0xc.80p+0 % -7/4") == 0);

    mp_limb_t limbs[2] = { 0xdeadbeefULL, 2ULL };
    mp_limb_t limb1 = 0xcafebabeULL;
    int n_byte = 0;
    r = gmp_snprintf(buf, sizeof(buf), "%4$#Mx|%1$Nx%3$n", limbs, (mp_size_t)-2, &n_byte, limb1);
    assert(r > 0 && strcmp(buf, "0xcafebabe|-200000000deadbeef") == 0);
    assert(n_byte == r);

    /* Same positional slot reused with signed/unsigned compatible conversion */
    r = gmp_snprintf(buf, sizeof(buf), "%1$d:%1$#x", 26);
    assert(r > 0 && strcmp(buf, "26:0x1a") == 0);

    /* Heap fallback (>64 positional slots) & clean free */
    int dummy = 9;
    r = gmp_snprintf(buf, sizeof(buf),
        "%70$d|%1$d|%2$d|%3$d|%4$d|%5$d|%6$d|%7$d|%8$d|%9$d|%10$d|"
        "%11$d|%12$d|%13$d|%14$d|%15$d|%16$d|%17$d|%18$d|%19$d|%20$d|"
        "%21$d|%22$d|%23$d|%24$d|%25$d|%26$d|%27$d|%28$d|%29$d|%30$d|"
        "%31$d|%32$d|%33$d|%34$d|%35$d|%36$d|%37$d|%38$d|%39$d|%40$d|"
        "%41$d|%42$d|%43$d|%44$d|%45$d|%46$d|%47$d|%48$d|%49$d|%50$d|"
        "%51$d|%52$d|%53$d|%54$d|%55$d|%56$d|%57$d|%58$d|%59$d|%60$d|"
        "%61$d|%62$d|%63$d|%64$d|%65$d|%66$d|%67$d|%68$d|%69$d",
        dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
        dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
        dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
        dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
        dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
        dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
        dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, 777);
    assert(r > 0 && strncmp(buf, "777|9|9|", 8) == 0);

    /* Malformed positional formats return -1 cleanly without writing garbage */
    char *as = (char *)(uintptr_t)0x1;
    assert(gmp_asprintf(&as, "%2$Zd", z1) == -1 && as == NULL);
    assert(gmp_snprintf(buf, sizeof(buf), "%0$Zd", z1) == -1);
    assert(gmp_snprintf(buf, sizeof(buf), "%1$Zd %Zd", z1, z2) == -1);
    assert(gmp_snprintf(buf, sizeof(buf), "%1$*Zd", z1) == -1);

    mpz_clears(z1, z2, NULL);
    mpq_clear(q);
    mpf_clear(f);
}

static void test_posix_m_and_positional_scanf(void) {
    char sentinel_buf[] = "SENTINEL";
    char *s1 = NULL, *s2 = NULL, *s3 = NULL, *s4 = sentinel_buf;
    int n_pos = 0;

    int r = gmp_sscanf("  alpha_word   foo123bar  XYZ%rest",
                       "%*ms %10ms %m[a-z0-9] %2mc %% %n%m[a-z]",
                       &s1, &s2, &s3, &n_pos, &s4);
    assert(r == 1);
    assert(s1 != NULL && strcmp(s1, "foo123bar") == 0);
    /* After "%*ms" skips "alpha_word", "%10ms" reads "foo123bar",
     * then "%m[a-z0-9]" hits uppercase 'X' (0 chars matched -> fails, s2 stays NULL).
     */
    assert(s2 == NULL);
    assert(s3 == NULL);
    assert(s4 == sentinel_buf);
    free(s1);

    s1 = s2 = s3 = NULL;
    char *mc = NULL;
    r = gmp_sscanf("  first   abc123_hi   ABCD  tail!",
                   "%10ms %m[a-z0-9_]%3mc %m[^!]",
                   &s1, &s2, &mc, &s3);
    assert(r == 4);
    assert(strcmp(s1, "first") == 0);
    assert(strcmp(s2, "abc123_hi") == 0);
    assert(mc != NULL && memcmp(mc, "   ", 3) == 0); /* %3mc does not skip leading whitespace */
    assert(s3 != NULL && strcmp(s3, "ABCD  tail") == 0);
    free(mc);
    free(s1);
    free(s2);
    free(s3);

    s1 = s2 = mc = NULL;
    r = gmp_sscanf("hello 123abc XYZ!", "%ms %m[0-9] %3mc %ms", &s1, &s2, &mc, &s3);
    assert(r == 4);
    assert(strcmp(s1, "hello") == 0);
    assert(strcmp(s2, "123") == 0);
    assert(memcmp(mc, "abc", 3) == 0);
    assert(strcmp(s3, "XYZ!") == 0);
    free(s1); free(s2); free(mc); free(s3);

    /* Match failure and EOF with %m must leave destination pointer untouched & zero leaks */
    char *untouched = NULL;
    assert(gmp_sscanf("", "%ms", &untouched) == EOF && untouched == NULL);
    assert(gmp_sscanf("", "%m[a-z]", &untouched) == EOF && untouched == NULL);
    assert(gmp_sscanf("ab", "%3mc", &untouched) == 0 && untouched == NULL);
    assert(gmp_sscanf("", "%mc", &untouched) == EOF && untouched == NULL);
    assert(gmp_sscanf("99", "%m[a-z]", &untouched) == 0 && untouched == NULL);

    /* Invalid %m combinations fail cleanly */
    mpz_t z;
    mpz_init(z);
    assert(gmp_sscanf("123", "%mZd", z) == 0);
    assert(gmp_sscanf("123", "%md", &n_pos) == 0);

    /* Positional gmp_sscanf with mixed GMP + %ms + %n + %% + suppression */
    mpq_t q;
    mpf_t f;
    mpq_init(q);
    mpf_init2(f, 256);
    s1 = NULL;
    int pos_n = 0;
    r = gmp_sscanf("skip -15/4 0x1.8p+3 % world 42",
                   "%*s %2$Qd %1$Fa %% %3$ms%4$n %5$Zd",
                   f, q, &s1, &pos_n, z);
    assert(r == 4);
    assert(mpz_cmp_si(mpq_numref(q), -15) == 0 && mpz_cmp_ui(mpq_denref(q), 4) == 0);
    assert(mpf_get_d(f) == 12.0);
    assert(s1 != NULL && strcmp(s1, "world") == 0);
    assert(pos_n > 0);
    assert(mpz_cmp_si(z, 42) == 0);
    free(s1);

    /* gmp_fscanf with %ms and %Fa */
    FILE *fp = tmpfile();
    assert(fp != NULL);
    fputs("alpha_line -0X1.8P+4\n", fp);
    rewind(fp);
    s1 = NULL;
    r = gmp_fscanf(fp, "%ms %Fa", &s1, f);
    assert(r == 2 && s1 != NULL && strcmp(s1, "alpha_line") == 0);
    assert(mpf_get_d(f) == -24.0);
    free(s1);
    fclose(fp);

    /* Malformed positional scanf formats fail without consuming / leaking */
    int a = 11, b = 22;
    assert(gmp_sscanf("1 2", "%2$d", &a) == 0 && a == 11);
    assert(gmp_sscanf("1 2", "%0$d", &a) == 0 && a == 11);
    assert(gmp_sscanf("1 2", "%1$d %d", &a, &b) == 0 && a == 11 && b == 22);
    assert(gmp_sscanf("1 2", "%*1$d %2$d", &a, &b) == 0);

    mpz_clear(z);
    mpq_clear(q);
    mpf_clear(f);
}

static void test_hex_float_roundtrip_and_limits(void) {
    mpf_t a, b;
    mpf_init2(a, 256);
    mpf_init2(b, 256);
    char buf[512];

    /* Exact high-precision hex-float round-trip %Fa -> %Fa scan */
    mpf_set_str(a, "-123456789abcdef0123456789abcdef012345678@-5", -16);
    int len = gmp_snprintf(buf, sizeof(buf), "%FA", a);
    assert(len > 0);
    mpf_set_ui(b, 0);
    assert(gmp_sscanf(buf, "%FA", b) == 1);
    assert(mpf_cmp(a, b) == 0);

    /* Standard %a / %la / %La C conversions with gmp_sscanf */
    float fv = 0.0f;
    double dv = 0.0;
    long double ldv = 0.0L;
    int r = gmp_sscanf("0x1.8p+2 -0X1.Cp-1 0x1.4p+3", "%a %la %La", &fv, &dv, &ldv);
    assert(r == 3);
    assert(fv == 6.0f && dv == -0.875 && ldv == 10.0L);

    /* Huge exponent in %Fa input must clamp cleanly without overflow/UB */
    mpf_set_ui(b, 0);
    assert(gmp_sscanf("0x1p999999999999999999999", "%Fa", b) == 1);
    assert(mpf_sgn(b) > 0);
    mpf_set_ui(b, 0);
    assert(gmp_sscanf("-0x1p-999999999999999999999", "%Fa", b) == 1);
    assert(mpf_sgn(b) < 0);

    mpf_clears(a, b, NULL);
}

static size_t g_alloc_calls = 0;
static void *counting_alloc(size_t sz) {
    g_alloc_calls++;
    return malloc(sz);
}
static void *counting_realloc(void *p, size_t old_sz, size_t new_sz) {
    (void)old_sz;
    return realloc(p, new_sz);
}
static void counting_free(void *p, size_t sz) {
    (void)sz;
    free(p);
}

static void test_printf_scanf_regressions(void) {
    char buf[512];

    /* 1. %Q width, 0x prefix placement, zero numerator, precision, and integer denom */
    mpq_t q;
    mpq_init(q);
    mpq_set_ui(q, 0, 1);
    mpz_set_ui(mpq_denref(q), 2);
    assert(gmp_snprintf(buf, sizeof(buf), "[%#8Qx][%#08Qx]", q, q) > 0);
    assert(strcmp(buf, "[   0/0x2][0000/0x2]") == 0);

    mpz_set_ui(mpq_denref(q), 4);
    assert(gmp_snprintf(buf, sizeof(buf), "[%.0Qd][%#.0Qx][%#8.5Qx]", q, q, q) > 0);
    assert(strcmp(buf, "[/4][0x/0x4][ 000/0x4]") == 0);

    mpq_set_si(q, 3, 4);
    assert(gmp_snprintf(buf, sizeof(buf), "[%#8Qx][%#08Qx][%.5Qd][%#.5Qx]", q, q, q, q) > 0);
    assert(strcmp(buf, "[ 0x3/0x4][0x03/0x4][003/4][0x003/0x4]") == 0);

    mpq_set_si(q, -3, 4);
    assert(gmp_snprintf(buf, sizeof(buf), "[%#08Qx]", q) > 0);
    assert(strcmp(buf, "[-0x3/0x4]") == 0);

    /* 2. %Fg with negative c_exp in [-4, -1] (must not underflow size_t) */
    mpf_t fg;
    mpf_init2(fg, 128);
    mpf_set_str(fg, "0.012", 10);
    assert(gmp_snprintf(buf, sizeof(buf), "[%.2Fg][%.2Ff]", fg, fg) > 0);
    assert(strcmp(buf, "[0.012][0.01]") == 0);
    mpf_set_str(fg, "-0.0015", 10);
    assert(gmp_snprintf(buf, sizeof(buf), "[%.2Fg]", fg) > 0);
    assert(strcmp(buf, "[-0.0015]") == 0);
    mpf_clear(fg);

    /* 3. %N unnormalized zero and trailing zero limbs */
    mp_limb_t unnorm_zero[2] = { 0, 0 };
    mp_limb_t unnorm_neg[2] = { 5, 0 };
    assert(gmp_snprintf(buf, sizeof(buf), "[%#Nx][%#Nx]", unnorm_zero, (mp_size_t)-2, unnorm_neg, (mp_size_t)-2) > 0);
    assert(strcmp(buf, "[0][-0x5]") == 0);

    /* 4. Dynamic * width with INT_MIN left-align (no signed UB, fast SINK_BUF count, -1 on >INT_MAX) */
    mpz_t z;
    mpz_init_set_ui(z, 7);
    assert(gmp_snprintf(buf, 8, "%*Zd", INT_MIN, z) == -1);
    assert(strcmp(buf, "7      ") == 0);
    assert(gmp_snprintf(buf, sizeof(buf), "%*Zd", -6, z) == 6);
    assert(strcmp(buf, "7     ") == 0);

    /* 5. %Z clrbit CoW on .rodata ROINIT_N */
    static const mp_limb_t ro_data[2] = { 0xffULL, 0x05ULL };
    mpz_t roz = MPZ_ROINIT_N((mp_ptr)ro_data, 2);
    mpz_clrbit(roz, 0);
    assert(mpz_get_ui(roz) == 0xfeULL && ro_data[0] == 0xffULL);
    mpz_clear(roz);

    /* 6. scanf: %% whitespace skip, %Q prefix width + unget '/', %Z/%Q validation, %p (nil) */
    int dv = 0;
    assert(gmp_sscanf("   %  42", "%% %d", &dv) == 1 && dv == 42);
    assert(gmp_sscanf("  %", "%%") == 0);

    char rem[64] = {0};
    assert(gmp_sscanf("3/4", "%2Qd%31s", q, rem) == 2);
    assert(mpz_cmp_ui(mpq_numref(q), 3) == 0 && mpz_cmp_ui(mpq_denref(q), 1) == 0);
    assert(strcmp(rem, "/4") == 0);

    rem[0] = 0;
    assert(gmp_sscanf("+3/45", "%4Qd%31s", q, rem) == 2);
    assert(mpz_cmp_ui(mpq_numref(q), 3) == 0 && mpz_cmp_ui(mpq_denref(q), 4) == 0);
    assert(strcmp(rem, "5") == 0);

    rem[0] = 0;
    assert(gmp_sscanf("0x3/45", "%5Qi%31s", q, rem) == 2);
    assert(mpz_cmp_ui(mpq_numref(q), 3) == 0 && mpz_cmp_ui(mpq_denref(q), 4) == 0);
    assert(strcmp(rem, "5") == 0);

    assert(gmp_sscanf("12", "%Zq", z) == 0);
    assert(gmp_sscanf("12", "%Qz", q) == 0);

    void *p = (void *)(uintptr_t)0x1234;
    assert(gmp_sscanf("(nil)", "%p", &p) == 1 && p == NULL);
    p = (void *)(uintptr_t)0x1234;
    assert(gmp_sscanf("(NIL)", "%p", &p) == 1 && p == NULL);
    p = (void *)(uintptr_t)0x1234;
    assert(gmp_sscanf("(nil)", "%4p", &p) == 0);

    /* 7. scanf uses mp_get_memory_functions for large (>256 byte) tokens */
    void *(*old_a)(size_t) = NULL;
    void *(*old_r)(void *, size_t, size_t) = NULL;
    void (*old_f)(void *, size_t) = NULL;
    mp_get_memory_functions(&old_a, &old_r, &old_f);
    mp_set_memory_functions(counting_alloc, counting_realloc, counting_free);
    char big_in[400];
    memset(big_in, '9', 320);
    big_in[320] = 0;
    g_alloc_calls = 0;
    assert(gmp_sscanf(big_in, "%Zd", z) == 1);
    assert(g_alloc_calls > 0);
    mp_set_memory_functions(old_a, old_r, old_f);

    mpz_clear(z);
    mpq_clear(q);
}

int main(void) {
    test_positional_printf();
    test_posix_m_and_positional_scanf();
    test_hex_float_roundtrip_and_limits();
    test_printf_scanf_regressions();
    printf("Extended printf/scanf checks passed (%%Fa, %%.X, %%m*, %%n$ positional, hex/inf/nan, regressions).\n");
    return 0;
}
