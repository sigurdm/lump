#include <gmpxx.h>
#include <cassert>
#include <iostream>
#include <sstream>
#include <string>

#ifndef __GMP_PLUSPLUS__
#  error "__GMP_PLUSPLUS__ must be defined in C++"
#endif

int main() {
    mpf_set_default_prec(512);

    mpz_class fib = mpz_class::fibonacci(200);
    assert(fib.get_str() == "280571172992510140037611932413038677189525");

    mpq_class h(0);
    for (int k = 1; k <= 10; ++k) {
        h += mpq_class(1, k);
    }
    assert(h == mpq_class(7381, 2520));

    mpf_class phi = (1 + sqrt(mpf_class(5, 512))) / 2;
    mpf_class err = abs(phi * phi - phi - 1);
    mpf_class tol("1e-120", 512);
    assert(err < tol);

    std::ostringstream oss;
    oss << std::hex << std::showbase << mpz_class(0x1234abcd_mpz) << " " << h;
    std::istringstream iss(oss.str());
    mpz_class z_back;
    mpq_class q_back;
    iss >> std::hex >> z_back >> q_back;
    assert(!iss.fail());
    assert(z_back == 0x1234abcd_mpz);
    assert(q_back == h);

    std::cout << "Drop-in C++ integration checks passed.\n";
    return 0;
}
