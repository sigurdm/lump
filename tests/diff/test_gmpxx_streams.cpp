#include <gmpxx.h>

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>

static void check_eq(const std::string &actual, const std::string &expected, const char *label) {
    if (actual != expected) {
        std::cerr << "FAIL [" << label << "]: got \"" << actual
                  << "\" expected \"" << expected << "\"\n";
        std::exit(1);
    }
}

static void check_true(bool cond, const char *label) {
    if (!cond) {
        std::cerr << "FAIL [" << label << "]\n";
        std::exit(1);
    }
}

int main() {
    mpf_set_default_prec(128);

    mpz_class z1(-255), z0(0), zpos(42);
    mpq_class q1(-255, 16), qint(12, 1);
    mpf_class f1(-12.5, 128), f0(0.0, 128);

    {
        std::ostringstream oss;
        oss << std::hex << std::showbase << z1 << "|" << z0 << "|"
            << std::uppercase << z1 << "|" << q1 << "|" << qint;
        check_eq(oss.str(), "-0xff|0x0|-0XFF|-0XFF/0X10|0XC", "hex_showbase");
    }

    {
        mpq_class q0(0, 1), q0_uncanon(0, 16);
        std::ostringstream oss;
        oss << std::hex << std::showbase << q0 << "|" << std::uppercase << z0 << "|"
            << std::nouppercase << q0_uncanon << "|"
            << std::setw(6) << std::setfill('0') << std::internal << z0 << "|"
            << std::oct << z0 << "|" << std::hex << f0;
        check_eq(oss.str(), "0x0|0X0|0x0/0x10|0x0000|0|0x0", "zero_showbase");
    }

    {
        mpf_class fhalf(0.5, 128);
        std::ostringstream oss;
        oss << std::hex << std::showbase << f1 << "|"
            << std::uppercase << std::fixed << std::setprecision(2) << f1 << "|"
            << std::scientific << std::setprecision(2) << f1 << "|"
            << std::nouppercase << fhalf;
        check_eq(oss.str(), "-0xc.8|-0XC.80|-0XC.80@+00|0x8.00@-01", "float_hex");

        std::ostringstream oss_oct;
        oss_oct << std::oct << std::showbase << f1 << "|" << f0 << "|" << fhalf << "|"
                << std::fixed << std::setprecision(2) << f1;
        check_eq(oss_oct.str(), "-014.4|0|00.4|-014.40", "float_oct");
    }

    {
        std::ostringstream oss;
        oss << std::oct << std::showbase << z1 << "|" << zpos << "|" << q1;
        check_eq(oss.str(), "-0377|052|-0377/020", "oct_showbase");
    }

    {
        std::ostringstream oss;
        oss << std::showpos << zpos << "|" << z0 << "|" << q1;
        check_eq(oss.str(), "+42|+0|-255/16", "dec_showpos");
    }

    {
        std::ostringstream oss;
        oss << std::setw(10) << std::setfill('0') << std::internal << std::hex << std::showbase << z1 << "|"
            << std::setw(8) << std::setfill('*') << std::left << std::dec << std::noshowbase << zpos << "|"
            << std::setw(8) << std::setfill('_') << std::right << zpos;
        check_eq(oss.str(), "-0x00000ff|42******|______42", "width_fill_align");
    }

    {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3) << f1 << "|" << f0 << "|"
            << std::scientific << std::uppercase << std::showpos << f1;
        check_eq(oss.str(), "-12.500|0.000|-1.250E+01", "float_fixed_sci");
    }

    {
        std::ostringstream oss;
        oss << (zpos + 8) << "|" << f0;
        check_eq(oss.str(), "50|0", "expr_and_zero_float");
    }

    {
        std::ostringstream oss;
        oss << z1.get_mpz_t() << "|" << q1.get_mpq_t() << "|" << f1.get_mpf_t();
        check_eq(oss.str(), "-255|-255/16|-12.5", "raw_c_types");
    }

    // Input stream parsing
    {
        std::istringstream iss("+12345abc -ff 0x2a 3/8 -7/4 -1.25e2 xyz");
        mpz_class rz1, rz2, rz3;
        mpq_class rq1, rq2;
        mpf_class rf1(0, 128);
        std::string rem;
        iss >> rz1 >> rem;
        check_eq(rz1.get_str(), "12345", "in_plus_dec");
        check_eq(rem, "abc", "in_trailing");

        iss >> std::hex >> rz2;
        check_eq(rz2.get_str(), "-255", "in_hex");

        iss.unsetf(std::ios::basefield);
        iss >> rz3;
        check_eq(rz3.get_str(), "42", "in_auto_0x");

        iss >> rq1 >> rq2 >> rf1;
        check_eq(rq1.get_str(), "3/8", "in_mpq1");
        check_eq(rq2.get_str(), "-7/4", "in_mpq2");
        std::ostringstream fchk;
        fchk << std::fixed << std::setprecision(2) << rf1;
        check_eq(fchk.str(), "-125.00", "in_mpf");

        mpz_class bad_in(99);
        iss >> bad_in;
        check_true(iss.fail(), "in_failbit");
        check_eq(bad_in.get_str(), "99", "in_fail_preserves");
    }

    // Stream parsing raw C types + octal prefix
    {
        mpz_t cz;
        mpq_t cq;
        mpf_t cf;
        mpz_init(cz);
        mpq_init(cq);
        mpf_init2(cf, 128);
        std::istringstream iss("077 10/11 3.25");
        iss.unsetf(std::ios::basefield);
        iss >> cz >> cq >> cf;
        check_true(!iss.fail(), "raw_c_in_ok");
        std::ostringstream oss;
        oss << cz << "|" << cq << "|" << cf;
        check_eq(oss.str(), "63|10/11|3.25", "raw_c_roundtrip");
        mpz_clear(cz);
        mpq_clear(cq);
        mpf_clear(cf);
    }

    // Expression helper superset methods
    check_true((mpz_class(10) + 5).get_d() == 15.0, "expr_get_d");
    check_eq((mpz_class(10) + 5).get_str(16), "f", "expr_get_str");

#if __cplusplus >= 201103L
    // Decimal & raw-literal C++11 UDLs (including hex-float & digit-separator parsing)
    check_true(123456789012345678901234567890_mpz == mpz_class("123456789012345678901234567890"), "udl_dec_mpz");
    check_true(42_mpq == mpq_class(42, 1), "udl_dec_mpq");
    check_true(3.25_mpf == 3.25, "udl_dec_mpf");
    check_true(operator""_mpf("0x1.8p2") == 6.0, "udl_hex_raw_pos_exp");
    check_true(operator""_mpf("0x1.8p-2") == 0.375, "udl_hex_raw_neg_exp");
    check_true(-operator""_mpf("0X1'A.8P+4") == -424.0, "udl_hex_raw_sep_exp");
    check_true(operator""_mpf("0x1p0") == 1.0, "udl_hex_raw_zero_exp");
#if __cplusplus >= 201703L
    // Hex-float C++17 UDL syntax (decimal binary exponent 'p', NOT base-16 '@')
    check_true(0x1.8p2_mpf == 6.0, "udl_hex_pos_exp");
    check_true(0x1.8p-2_mpf == 0.375, "udl_hex_neg_exp");
    // Paired digit separators avoid C++11 preprocessor stray-apostrophe warnings in skipped #if
    check_true(-0X1'A'0.8P+0_mpf == -416.5, "udl_hex_sep_exp");
    check_true(0x1p0_mpf == 1.0, "udl_hex_zero_exp");
#endif

    // Non-allocating noexcept move ctors & safe reuse of moved-from mpq_class / mpf_class
    static_assert(std::is_nothrow_move_constructible<mpq_class>::value, "mpq_class move");
    static_assert(std::is_nothrow_move_constructible<mpf_class>::value, "mpf_class move");
    {
        static size_t hook_allocs = 0;
        struct Hooks {
            static void *a(size_t sz) { hook_allocs++; return std::malloc(sz); }
            static void *r(void *p, size_t, size_t nsz) { return std::realloc(p, nsz); }
            static void f(void *p, size_t) { std::free(p); }
        };
        mpq_class mq_src(7, 5);
        mpf_class mf_src(3.25, 256);

        void *(*oa)(size_t) = nullptr;
        void *(*or_)(void *, size_t, size_t) = nullptr;
        void (*of)(void *, size_t) = nullptr;
        mp_get_memory_functions(&oa, &or_, &of);
        mp_set_memory_functions(&Hooks::a, &Hooks::r, &Hooks::f);
        hook_allocs = 0;

        mpq_class mq_dst(std::move(mq_src));
        mpf_class mf_dst(std::move(mf_src));
        check_true(hook_allocs == 0, "move_ctor_zero_alloc");

        mp_set_memory_functions(oa, or_, of);

        check_true(mq_dst == mpq_class(7, 5), "mq_moved_value");
        check_true(mf_dst == 3.25, "mf_moved_value");
        check_eq(mq_src.get_str(), "0", "mq_moved_from_zero");
        check_true(mf_src == 0.0 && mf_src.get_prec() == 256, "mf_moved_from_zero_prec");
        mq_src = mpq_class(9, 4);
        mf_src = 2.5;
        mf_src += 1.5;
        check_true(mq_src == mpq_class(9, 4), "mq_moved_from_reuse");
        check_true(mf_src == 4.0, "mf_moved_from_reuse");
    }

    // Rule-of-Three for gmp_randclass
    {
        gmp_randclass r1(gmp_randinit_default);
        r1.seed(4242UL);
        gmp_randclass r2(gmp_randinit_default);
        r2.seed(99UL);
        r2 = r1;
        gmp_randclass &r2_alias = r2;
        r2 = r2_alias;
        check_true(r1.get_z_bits(64) == r2.get_z_bits(64), "randclass_copy_assign");
    }

    // Overflow/underflow-safe hypot across huge exponents
    {
        mpf_class big_a(3, 128), big_b(4, 128);
        big_a <<= 1000000UL;
        big_b <<= 1000000UL;
        mpf_class h = hypot(big_a, big_b);
        mpf_class exp_h(5, 128);
        exp_h <<= 1000000UL;
        check_true(h == exp_h, "hypot_huge_scale");
    }

    // Alias-safe get_num/get_den and self-assignment from parent mpq
    {
        mpq_class qself(11, 4);
        qself.get_num() = qself;
        check_true(qself.get_num() == 2 && qself.get_den() == 4, "get_num_assign_self_q");
    }

    // Long double precision >53 bits preserved
    if (LDBL_MANT_DIG >= 64) {
        long double ld = 1.0L + std::ldexp(1.0L, -60);
        mpf_class fld(ld, 128);
        mpf_class one(1, 128);
        check_true(fld > one && fld == ld, "long_double_prec");
    }

    // std::hexfloat and dangling exponent parse_mpf_stream
    {
        std::ostringstream hoss;
        hoss << std::hexfloat << std::setprecision(2) << mpf_class(1.5, 128);
        check_eq(hoss.str(), "0x1.80p+0", "stream_hexfloat");

        std::istringstream biss("1.5e+xyz");
        mpf_class bf(9.0, 128);
        biss >> bf;
        check_true(biss.fail(), "stream_dangling_exp_fail");
    }

    // RAII c_str_guard exception-safety check under ASan/LSan
    {
        struct ThrowingBuf : std::streambuf {
            int_type overflow(int_type) override { throw std::runtime_error("io"); }
            std::streamsize xsputn(const char *, std::streamsize) override { throw std::runtime_error("io"); }
        } tbuf;
        std::ostream tos(&tbuf);
        tos.exceptions(std::ios::badbit);
        mpz_class ez("123456789012345678901234567890");
        mpq_class eq(22, 7);
        mpf_class ef(3.125, 256);
        for (int k = 0; k < 3; k++) {
            bool caught = false;
            try {
                if (k == 0) tos << ez;
                else if (k == 1) tos << eq;
                else tos << ef;
            } catch (const std::exception &) {
                caught = true;
            }
            check_true(caught, "stream_throw_caught");
            tos.clear();
        }
    }
#endif

    std::cout << "All C++ stream & expression tests passed.\n";
    return 0;
}
