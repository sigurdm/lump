#include <gmpxx.h>

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

static int norm_cmp_val(int v) {
    return (v > 0) - (v < 0);
}

static std::string zs(const mpz_class &z, int base = 10) {
    return z.get_str(base);
}

static std::string qs(const mpq_class &q, int base = 10) {
    return q.get_str(base);
}

static std::string fs(const mpf_class &f, size_t digits = 0) {
    mp_exp_t exp = 0;
    std::string s = f.get_str(exp, 10, digits);
    if (s.empty()) return "0@0";
    return s + "@" + std::to_string(exp);
}

int main() {
    mpf_set_default_prec(128);

    std::cout << "--- mpz_class ---\n";
    {
        mpz_class a;
        mpz_class b(42);
        mpz_class c(-1234567L);
        mpz_class d(0xdeadbeefUL);
        mpz_class e("987654321098765432109876543210");
        mpz_class h("0xff00aa", 0);
        mpz_class cp(e);
        mpz_class mv(std::move(cp));
        std::cout << zs(a) << " " << zs(b) << " " << zs(c) << " " << zs(d) << "\n";
        std::cout << e.get_str() << " " << e.get_str(16) << " " << zs(h) << " " << zs(mv) << "\n";

        a = "0b101101";
        std::cout << "set_str=" << zs(a) << " ret=" << a.set_str("ff", 16) << " val=" << zs(a) << "\n";
        a.set_str("bad!", 10);
        std::cout << "after_bad_set_str=" << zs(a) << "\n";

        bool caught_z = false;
        try {
            mpz_class bad("not_a_number");
        } catch (const std::invalid_argument &) {
            caught_z = true;
        }
        bool caught_z_assign = false;
        try {
            a = "zzz";
        } catch (const std::invalid_argument &) {
            caught_z_assign = true;
        }
        std::cout << "caught_z=" << caught_z << "," << caught_z_assign << "\n";

        mpz_class x(17), y(-5);
        std::cout << "+/-/~: " << zs(+x) << " " << zs(-x) << " " << zs(~x) << " " << zs(~y) << "\n";
        std::cout << "arith: " << zs(x + y) << " " << zs(x - y) << " " << zs(x * y)
                  << " " << zs(x / y) << " " << zs(x % y)
                  << " " << zs((-x) / y) << " " << zs((-x) % y) << "\n";
        std::cout << "scalar: " << zs(x + 3) << " " << zs(3 - x) << " " << zs(x * (-4))
                  << " " << zs(100 / y) << " " << zs(100 % y) << "\n";
        std::cout << "bit: " << zs(x & 6) << " " << zs(x | 6) << " " << zs(x ^ 6)
                  << " " << zs(y & 7) << " " << zs(x << 4) << " " << zs(x >> 2)
                  << " " << zs(y >> 1) << "\n";

        mpz_class inc(10);
        std::cout << "inc: " << zs(++inc) << " " << zs(inc++) << " " << zs(inc)
                  << " " << zs(--inc) << " " << zs(inc--) << " " << zs(inc) << "\n";

        mpz_class acc(100);
        acc += x * y;
        std::cout << "addmul1=" << zs(acc) << "\n";
        acc -= (x + 1) * (y - 2);
        std::cout << "submul1=" << zs(acc) << "\n";
        acc += 3 * x;
        std::cout << "addmul_s=" << zs(acc) << "\n";

        // Self-aliasing expressions
        mpz_class al(7);
        al = (al + 3) * (al - 2);
        std::cout << "alias1=" << zs(al) << "\n";
        al = al + al * 2;
        std::cout << "alias2=" << zs(al) << "\n";

        std::cout << "rel: " << (x > y) << (x < y) << (x == 17) << (17 == x)
                  << (mpz_class(3) < 3.5) << (mpz_class(4) > 3.5)
                  << " cmp=" << norm_cmp_val(cmp(x, y)) << "," << cmp(x, 17) << "," << cmp(20, x)
                  << " sgn=" << sgn(x) << "," << sgn(mpz_class(0)) << "," << sgn(y) << "\n";

        std::cout << "fits/get: " << x.fits_sint_p() << x.fits_ulong_p() << y.fits_uint_p()
                  << " " << x.get_si() << " " << x.get_ui() << " " << x.get_d() << "\n";

        mpz_class sq = sqrt(mpz_class(1000000));
        std::cout << "math: sqrt=" << zs(sq) << " abs=" << zs(abs(y))
                  << " gcd=" << zs(gcd(mpz_class(48), 18)) << " lcm=" << zs(lcm(12, mpz_class(18)))
                  << " fac=" << zs(mpz_class::factorial(10)) << "," << zs(factorial(mpz_class(6)))
                  << " prim=" << zs(mpz_class::primorial(15)) << "," << zs(primorial(mpz_class(15)))
                  << " fib=" << zs(mpz_class::fibonacci(20)) << "," << zs(fibonacci(mpz_class(20))) << "\n";

        mpz_class s1(11), s2(22);
        swap(s1, s2);
        std::cout << "swap=" << zs(s1) << "," << zs(s2) << "\n";

        mpz_class expr_m = e * e + 1;
        std::cout << "expr_methods=" << expr_m.get_str(16) << " " << mpz_class(mpz_class(10) + 5).get_d() << "\n";
    }

    std::cout << "--- mpq_class ---\n";
    {
        mpq_class q1;
        mpq_class q2(6, 8);
        q2.canonicalize();
        mpq_class q3(mpz_class(-9), mpz_class(12));
        q3.canonicalize();
        mpq_class q4("15/25");
        q4.canonicalize();
        mpq_class q5(0.5);
        std::cout << qs(q1) << " " << qs(q2) << " " << qs(q3) << " " << qs(q4) << " " << qs(q5) << "\n";

        bool caught_q = false;
        try {
            mpq_class badq("1/0z");
        } catch (const std::invalid_argument &) {
            caught_q = true;
        }
        std::cout << "caught_q=" << caught_q << "\n";

        q2.get_num() += 4;
        q2.get_den() = q2.get_den() * 3;
        q2.canonicalize();
        std::cout << "num_den_mut=" << qs(q2) << " num=" << zs(q2.get_num()) << " den=" << zs(q2.get_den()) << "\n";

        // Alias between q and q.get_num() / q.get_den()
        mpq_class qa(3, 5);
        qa = qa + qa.get_num();
        std::cout << "q_alias1=" << qs(qa) << "\n";
        qa.get_num() = qa.get_num() + qa.get_den();
        qa.canonicalize();
        std::cout << "q_alias2=" << qs(qa) << "\n";

        mpq_class a(1, 3), b(1, 6);
        std::cout << "q_arith: " << qs(a + b) << " " << qs(a - b) << " " << qs(a * b) << " " << qs(a / b)
                  << " " << qs(-a) << " " << qs(abs(q3))
                  << " " << qs(a << 3) << " " << qs(b >> 2) << "\n";
        std::cout << "q_mixed: " << qs(a + mpz_class(2)) << " " << qs(mpz_class(2) - a)
                  << " " << qs(a + 1) << " " << qs(2 * b) << " " << qs(mpq_class(1, 2) + 0.5) << "\n";
        mpq_class q62(6, 2);
        q62.canonicalize();
        std::cout << "q_cmp: " << (mpq_class(1, 2) == 0.5) << (a < 0.34) << (a > 0.33)
                  << (q62 == mpz_class(3))
                  << " sgn=" << sgn(q3) << " cmp=" << norm_cmp_val(cmp(a, b)) << "\n";
        mpq_class qinc(3, 4);
        std::cout << "q_inc: " << qs(++qinc) << " " << qs(qinc--) << " " << qs(qinc) << "\n";
    }

    std::cout << "--- mpf_class ---\n";
    {
        mpf_class f1;
        mpf_class f2(1.5);
        mpf_class f3("1.25", 256);
        mpf_class f4(f3);
        mpf_class f5(f3, 64);
        std::cout << "precs=" << f1.get_prec() << "," << f3.get_prec()
                  << "," << f4.get_prec() << "," << f5.get_prec() << "\n";

        bool caught_f = false;
        try {
            mpf_class badf("@@@");
        } catch (const std::invalid_argument &) {
            caught_f = true;
        }
        std::cout << "caught_f=" << caught_f << "\n";

        mpf_class sum_expr = f3 + mpf_class(2.5, 192);
        std::cout << "sum_expr_prec=" << sum_expr.get_prec() << " val=" << fs(sum_expr) << "\n";

        mpf_class a(1, 256), b(3, 256);
        mpf_class third = a / b;
        mpf_class mixed = (mpz_class(5) + mpq_class(1, 2)) * mpf_class(2.0, 128);
        std::cout << "mixed=" << fs(mixed) << " sqrt2=" << fs(sqrt(mpf_class(2, 256)), 15) << "\n";
        std::cout << "hyp=" << fs(hypot(mpf_class(3, 128), mpf_class(4, 128)))
                  << " hyp_s=" << fs(hypot(mpf_class(5, 128), 12)) << "\n";

        mpf_class negf(-3.75, 128), posf(3.75, 128);
        std::cout << "round: " << fs(trunc(negf)) << " " << fs(floor(negf)) << " " << fs(ceil(negf))
                  << " | " << fs(trunc(posf)) << " " << fs(floor(posf)) << " " << fs(ceil(posf)) << "\n";

        mp_exp_t exp = 0;
        std::string s = mpf_class(123.5, 128).get_str(exp, 10, 6);
        std::cout << "get_str=" << s << " exp=" << exp << "\n";

        // Exact comparison between mpf and mpq
        mpf_class exact_half(0.5, 128);
        std::cout << "exact_cmp=" << (exact_half == mpq_class(1, 2))
                  << (third == mpq_class(1, 3))
                  << (mpf_class(4, 128) == mpz_class(4))
                  << (mpf_class(4.5, 128) > 4) << "\n";

        mpf_class dcheck = mpz_class(2) + 0.5;
        std::cout << "z_plus_d=" << fs(dcheck) << "\n";
    }

    std::cout << "--- gmp_randclass ---\n";
    {
        gmp_randclass r1(gmp_randinit_default);
        r1.seed(123456UL);
        mpz_class d1 = r1.get_z_bits(64);
        mpz_class rg1 = r1.get_z_range(mpz_class(1000));
        r1.seed(123456UL);
        mpz_class d1b = r1.get_z_bits(64);
        std::cout << "r_def=" << (d1 == d1b) << (d1 >= 0 && mpz_sizeinbase(d1.get_mpz_t(), 2) <= 64)
                  << (rg1 >= 0 && rg1 < 1000) << "\n";

        gmp_randclass r2(gmp_randinit_mt);
        r2.seed(mpz_class("98765432109876543210"));
        mpz_class m1 = r2.get_z_bits(mpz_class(80));
        mpf_class f1 = r2.get_f(128);
        r2.seed(mpz_class("98765432109876543210"));
        mpz_class m1b = r2.get_z_bits(mpz_class(80));
        std::cout << "r_mt=" << (m1 == m1b) << (mpz_sizeinbase(m1.get_mpz_t(), 2) <= 80)
                  << (f1 >= 0 && f1 < 1) << (f1.get_prec() >= 128) << "\n";

        gmp_randclass r3(gmp_randinit_lc_2exp, mpz_class("25214903917"), 11UL, 48UL);
        r3.seed(42UL);
        std::cout << "r_lc=" << zs(r3.get_z_bits(32)) << "\n";

        gmp_randclass r4(gmp_randinit_lc_2exp_size, 32UL);
        r4.seed(7UL);
        mpz_class l1 = r4.get_z_bits(16);
        r4.seed(7UL);
        mpz_class l1b = r4.get_z_bits(16);
        std::cout << "r_lcsz=" << (l1 == l1b) << (mpz_sizeinbase(l1.get_mpz_t(), 2) <= 16) << "\n";
    }

    std::cout << "--- literals & numeric_limits ---\n";
    {
        mpz_class lz = 123456789012345678901234567890_mpz;
        mpz_class lh = 0xdeadbeef_mpz;
        mpq_class lq = 42_mpq;
        mpf_class lf = 2.5e2_mpf;
        std::cout << zs(lz) << " " << zs(lh) << " " << qs(lq) << " " << fs(lf) << "\n";
        std::cout << "lim_z=" << std::numeric_limits<mpz_class>::is_specialized
                  << std::numeric_limits<mpz_class>::is_integer
                  << std::numeric_limits<mpz_class>::is_exact
                  << std::numeric_limits<mpz_class>::is_bounded
                  << " lim_q=" << std::numeric_limits<mpq_class>::is_integer
                  << std::numeric_limits<mpq_class>::is_exact
                  << " lim_f=" << std::numeric_limits<mpf_class>::is_exact
                  << std::numeric_limits<mpf_class>::radix << "\n";
    }

    return 0;
}
