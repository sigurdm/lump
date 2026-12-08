#include <gmpxx.h>

#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

int main() {
    mpf_set_default_prec(128);

    mpz_class z1(-255), z0(0), zpos(42);
    mpq_class q1(-255, 16), qint(12, 1);
    mpf_class f1(-12.5, 128), f0(0.0, 128);

    {
        mpq_class q0(0, 1), q0_uncanon(0, 16);
        std::ostringstream oss;
        oss << std::hex << std::showbase << z1 << "|" << z0 << "|"
            << std::uppercase << z1 << "|" << q1 << "|" << qint;
        std::cout << "hex_showbase:" << oss.str() << "\n";

        std::ostringstream oss0;
        oss0 << std::hex << std::showbase << std::uppercase << z0 << "|"
             << std::nouppercase << q0 << "|" << std::uppercase << q0 << "|"
             << q0_uncanon << "|" << f0;
        std::cout << "hex_zero_showbase:" << oss0.str() << "\n";

        mpf_class fhalf(0.5, 128);
        std::ostringstream ossf;
        ossf << std::hex << std::showbase << f1 << "|"
             << std::uppercase << std::fixed << std::setprecision(2) << f1 << "|"
             << std::scientific << std::setprecision(2) << f1 << "|"
             << std::nouppercase << fhalf << "|"
             << std::showpos << fhalf;
        std::cout << "hex_float:" << ossf.str() << "\n";
    }

    {
        mpf_class fhalf(0.5, 128);
        std::ostringstream oss;
        oss << std::oct << std::showbase << z1 << "|" << z0 << "|" << zpos << "|"
            << q1 << "|" << f1 << "|" << f0 << "|" << fhalf << "|"
            << std::fixed << std::setprecision(2) << f1 << "|"
            << std::scientific << std::setprecision(2) << f1;
        std::cout << "oct_showbase:" << oss.str() << "\n";
    }

    {
        std::ostringstream oss;
        oss << std::showpos << zpos << "|" << z0 << "|" << q1;
        std::cout << "dec_showpos:" << oss.str() << "\n";
    }

    {
        std::ostringstream oss;
        oss << std::setw(10) << std::setfill('0') << std::internal << std::hex << std::showbase << z1 << "|"
            << std::setw(8) << std::setfill('*') << std::left << std::dec << std::noshowbase << zpos << "|"
            << std::setw(8) << std::setfill('_') << std::right << zpos;
        std::cout << "width_fill:" << oss.str() << "\n";
    }

    {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3) << f1 << "|" << f0 << "|"
            << std::scientific << std::uppercase << std::showpos << f1;
        std::cout << "float_fmt:" << oss.str() << "\n";
    }

    {
        std::ostringstream oss;
        oss << (zpos + 8) << "|" << f0;
        std::cout << "expr_zero:" << oss.str() << "\n";
    }

    {
        std::ostringstream oss;
        oss << z1.get_mpz_t() << "|" << q1.get_mpq_t() << "|" << f1.get_mpf_t();
        std::cout << "raw_c:" << oss.str() << "\n";
    }

    /* Input stream parsing */
    {
        std::istringstream iss("+12345abc -ff 0x2a 3/8 -7/4 -1.25e2 xyz");
        mpz_class rz1, rz2, rz3;
        mpq_class rq1, rq2;
        mpf_class rf1(0, 128);
        std::string rem;

        iss >> rz1 >> rem;
        iss >> std::hex >> rz2;
        iss.unsetf(std::ios::basefield);
        iss >> rz3 >> rq1 >> rq2 >> rf1;

        std::ostringstream fchk;
        fchk << std::fixed << std::setprecision(2) << rf1;
        std::cout << "in_parsed:" << rz1.get_str() << "|" << rem << "|"
                  << rz2.get_str() << "|" << rz3.get_str() << "|"
                  << rq1.get_str() << "|" << rq2.get_str() << "|" << fchk.str() << "\n";

        mpz_class bad_in(99);
        iss >> bad_in;
        std::cout << "in_fail:" << (iss.fail() ? 1 : 0) << "|" << bad_in.get_str() << "\n";
    }

    /* Raw C types stream parsing */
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
        std::ostringstream oss;
        oss << cz << "|" << cq << "|" << cf;
        std::cout << "raw_c_in:" << (iss.fail() ? 1 : 0) << "|" << oss.str() << "\n";
        mpz_clear(cz);
        mpq_clear(cq);
        mpf_clear(cf);
    }

    return 0;
}
