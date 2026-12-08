#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern const int mp_bits_per_limb;
extern const int __gmp_bits_per_limb;
extern const char * const gmp_version;
extern const char * const __gmp_version;
extern unsigned long mpn_add_n(unsigned long *, const unsigned long *, const unsigned long *, long);
extern unsigned long __gmpn_add_n(unsigned long *, const unsigned long *, const unsigned long *, long);
extern int mpn_zero_p(const unsigned long *, long);
extern int __gmpn_zero_p(const unsigned long *, long);
extern void __gmp_set_memory_functions(
    void *(*)(size_t),
    void *(*)(void *, size_t, size_t),
    void (*)(void *, size_t));
extern void __gmp_get_memory_functions(
    void *(**)(size_t),
    void *(**)(void *, size_t, size_t),
    void (**)(void *, size_t));
typedef struct { int _mp_alloc; int _mp_size; unsigned long *_mp_d; } mpz_struct_probe;
extern void mpz_init(mpz_struct_probe *);
extern void __gmpz_init(mpz_struct_probe *);
extern void mpz_inits(mpz_struct_probe *, ...);
extern void __gmpz_inits(mpz_struct_probe *, ...);
extern void mpz_clears(mpz_struct_probe *, ...);
extern void __gmpz_clears(mpz_struct_probe *, ...);
extern void mpz_set_si(mpz_struct_probe *, long);
extern void __gmpz_add(mpz_struct_probe *, const mpz_struct_probe *, const mpz_struct_probe *);
extern long mpz_get_si(const mpz_struct_probe *);
typedef struct { mpz_struct_probe _mp_num; mpz_struct_probe _mp_den; } mpq_struct_probe;
typedef struct { int _mp_prec; int _mp_size; long _mp_exp; unsigned long *_mp_d; } mpf_struct_probe;
typedef struct { void *_mp_state; uintptr_t _mp_reserved[3]; } rand_struct_probe;
extern void __gmpq_init(mpq_struct_probe *);
extern void mpq_clear(mpq_struct_probe *);
extern void __gmpf_init(mpf_struct_probe *);
extern void mpf_clear(mpf_struct_probe *);
extern void __gmp_randinit_default(rand_struct_probe *);
extern void gmp_randclear(rand_struct_probe *);
extern int __gmp_snprintf(char *, size_t, const char *, ...);
extern int __gmp_sscanf(const char *, const char *, ...);

int main(void) {
    unsigned long a[2] = {10, 20}, b[2] = {30, 40}, r1[2], r2[2];
    if (mp_bits_per_limb != 64 || __gmp_bits_per_limb != 64) return 1;
    if (strcmp(gmp_version, __gmp_version) != 0) return 2;
    if (mpn_add_n(r1, a, b, 2) != 0) return 3;
    if (__gmpn_add_n(r2, a, b, 2) != 0) return 4;
    if (r1[0] != 40 || r1[1] != 60 || r2[0] != 40 || r2[1] != 60) return 5;
    if (mpn_zero_p(r1, 2) != 0 || __gmpn_zero_p(r2, 2) != 0) return 6;
    __gmp_set_memory_functions(NULL, NULL, NULL);
    void *(*af)(size_t) = NULL;
    __gmp_get_memory_functions(&af, NULL, NULL);
    if (!af) return 7;
    mpz_struct_probe x, y, z;
    mpz_init(&x);
    __gmpz_init(&y);
    __gmpz_inits(&z, NULL);
    mpz_set_si(&x, 123);
    mpz_set_si(&y, -23);
    __gmpz_add(&z, &x, &y);
    if (mpz_get_si(&z) != 100) return 8;
    mpq_struct_probe q;
    mpf_struct_probe f;
    rand_struct_probe rs;
    __gmpq_init(&q);
    __gmpf_init(&f);
    __gmp_randinit_default(&rs);
    char buf[64];
    if (__gmp_snprintf(buf, sizeof(buf), "%Zd", &z) != 3 || strcmp(buf, "100") != 0) return 9;
    if (__gmp_sscanf("456", "%Zd", &z) != 1 || mpz_get_si(&z) != 456) return 10;
    mpq_clear(&q);
    mpf_clear(&f);
    gmp_randclear(&rs);
    mpz_clears(&x, &y, NULL);
    __gmpz_clears(&z, NULL);
    return 0;
}
