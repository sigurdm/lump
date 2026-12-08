# Development & Source-Isolation Policy

This library is an independent implementation of the *public interface* of the
GNU Multiple Precision Arithmetic Library (GMP), licensed MIT OR Apache-2.0.

> **Note on AI-assisted development:** This codebase was developed with heavy
> assistance from AI coding agents operating under the source-isolation rules
> below (no direct inspection of GMP source code, headers, tests, or tuning
> tables).

## Rules

1. **Never read GMP source code** (`.c`, `.h`, `.asm`, its `gmp.h`/`gmpxx.h`
   headers, `gmp-impl.h`, `longlong.h`, the GMP test suite or its tuning
   tables). Do not copy from GMP-derived projects (e.g. mini-gmp, MPIR) either.
2. Permitted references:
   - The GMP *manual* (the documented API: function names, signatures,
     semantics, documented structure layouts, the `mpz_out_raw` format).
   - General literature: Knuth *TAOCP* vol. 2; Brent & Zimmermann, *Modern
     Computer Arithmetic*; Menezes et al., *Handbook of Applied Cryptography*;
     Crandall & Pomerance, *Prime Numbers*; Möller & Granlund, "Improved
     division by invariant integers" (2011); Montgomery (1985); Karatsuba,
     Toom–Cook, Schönhage–Strassen papers; Baillie–Wagstaff (1980);
     Matsumoto & Nishimura (MT19937, 1998); Wikipedia.
3. **Black-box testing is allowed**: the test and benchmark harnesses under
   `tests/runner/`, `tests/diff/`, `tests/fuzz/`, `tests/hardening/`,
   `tests/coverage/`, and `bench/` compile the *same* test program once against
   our headers/libraries
   and once against a black-box reference GMP (either a local build such as
   `$HOME/.local/opt/refgmp` or an installed system GMP via `--system-ref`), run
   both as separate processes, and compare their outputs. Only the documented
   public API is exercised; GMP's headers are consumed by the compiler only and
   are never inspected or copied. The reference GMP is never shipped or linked
   into this library.
4. Output formats that are observable through the public API (e.g. strings
   from `mpz_get_str`, `gmp_printf`) are matched by black-box comparison.

## Architecture

- The core implementation (`mpn`, `mpz`, `mpq`, `mpf`, `rand`, memory hooks) is
  written from scratch in Zig and exports the standard GMP C ABI (`libgmp.a`
  and `libgmp.so`), providing structural independence from GMP's C/m4 codebase.
- Clean-room public headers (`include/gmp.h` and `include/gmpxx.h`) are written
  from the public GMP manual specification, supplemented only by the explicitly
  governed interoperability shims listed under *Downstream Interoperability & ABI
  Compatibility* below.
- Clean-room C99 shims handle `FILE *` / `va_list` C ABI interop (`src/c_shim.c`),
  formatted GMP I/O (`src/printf/printf.c`, `src/printf/scanf.c`), and the static
  `libgmpxx.a` compatibility archive (`src/gmpxx_shim.c`) where standard C varargs
  or build-system `-lgmpxx` compatibility is required. (C++ wrappers in
  `include/gmpxx.h` are header-only to avoid `libstdc++`/`libc++` ABI coupling;
  no `libgmpxx.so.4` / `.dylib` shared ABI stub is shipped.)

## Downstream Interoperability & ABI Compatibility

Real-world downstream libraries compiled against GMP occasionally probe or call
macros, symbols, or ABI structures beyond the documented GMP manual. Any such
accommodation is governed by the following strict rule:

- **Governance rule:** No symbol, macro, or ABI accommodation beyond the
  documented GMP manual may be added unless it is demonstrably required to
  compile or link a real third-party downstream consumer, derived solely from
  that consumer's own build/header requirements (never from reading GMP source or
  headers), implemented cleanly from scratch, and explicitly documented here:
  - **Binary ABI compatibility:** Dual public + `__gmp*` symbol exports
    (`src/types.zig`), libtool-compatible `libgmp` SONAME (`10.5.0`), header-only
    C++ `<gmpxx.h>` + static compatibility archive `libgmpxx.a` (no shared
    `libgmpxx.so.4` stub), and ABI-sized opaque storage for `gmp_randstate_t`
    (`__gmp_randstate_struct`: `void *_mp_state; uintptr_t _mp_reserved[3];` —
    32 bytes / 8-byte aligned on LP64/LLP64, with zero GNU-internal field names).
  - **MPFR 4.2.x & MPC 1.4.x (top-level header macros in `include/gmp.h`):**
    `_GMP_H_HAVE_FILE` (detected via ISO C `EOF`), `_GMP_H_HAVE_VA_LIST`
    (detected via ISO C `va_start`), `_LONG_LONG_LIMB` (on LLP64 targets; also
    checked by FLINT), `__GMP_DECLSPEC` (also checked by FLINT), and
    `__GMP_LIBGMP_DLL` (default `0`, or `1` under Windows `-Dlinkage=dynamic`).
  - **Intentional MT19937 seeding divergence (MPFR XFAILs & FLINT `arb_urandom` sample size):** `gmp_randinit_default`
    and `gmp_randinit_mt` (`src/random/random.zig`) use standard Matsumoto &
    Nishimura (2002) `mt19937ar` seeding (`1812433253` / `init_by_array` with
    `19650218`) rather than GNU GMP's undocumented internal MT19937 seeding
    routine. Because exact PRNG output sequences intentionally differ from GNU
    GMP, `zig build consumers` passes `XFAIL_TESTS="trandom turandom tnrandom"`
    for the 3 MPFR tests that hardcode GNU GMP's internal MT19937 output vectors
    (requiring all statistical PRNG tests and the remaining 193 MPFR tests to
    pass), and widens FLINT's `src/arb/test/t-urandom.c` sample count from
    `N=10000` (`±1.73σ` mean / `±1.11σ` variance, ~33% false-failure rate across
    seeds) to `N=100000` (`±5.48σ` mean / `±3.52σ` variance) while keeping the
    exact `0.5 +/- 0.005` mean and `0.083333 +/- 0.00083` variance assertions.
  - **FLINT 3.3.1:**
    - *Header-declared in the segregated downstream-interoperability block at the
      bottom of `include/gmp.h`*: `mpn_divrem_2` (`src/mpn_mod/ring.c`),
      `mpn_divexact_1` (`src/fmpz_factor/factor_*.c`), `mpn_gcdext_1`
      (`src/fmpz/xgcd.c`), `_mpz_realloc` (`src/fmpz/profile/p-aors_ui.c`),
      macro alias `mpz_realloc` (`src/flint.h.in`), and legacy macro alias
      `mpz_div_2exp` (`src/mpn_extras/test/t-mulmod_preinvn.c`) with its
      symmetric companion `mpz_mod_2exp`.
    - *Link-only C ABI exports (not declared in `include/gmp.h`, exported via
      `exportDual` in Zig)*: `mpn_gcd_11` (`configure`, `src/ulong_extras.h`),
      `mpn_mul_basecase` (`configure`, `src/mpn_extras/mul.c`), and `mpn_div_q`
      (`configure`).
  - **Nettle 3.10.2 & general C/C++ consumers:** Include guard `__GMP_H__`,
    `__GNU_MP__`, `__GMP_PLUSPLUS__` (C++), `lump` package version macros
    (`__LUMP__`, `__LUMP_VERSION__` `"0.1.0"`), numeric release version macro
    `__GNU_MP_RELEASE` (computed from the documented `__GNU_MP_VERSION*` macros
    for C/C++ build probes), dual `__gmp*` linkage aliases, and standard
    documented public APIs.

## No Hand-Written Assembly (Pure-Zig Kernel Strategy)

Hand-written `.S`/`.asm` files (and inline arithmetic assembly) are
intentionally excluded from this repository:

- **Clean-room provenance & auditability:** Low-level carry-chain and
  multiply-accumulate instruction sequences naturally converge across
  multi-precision libraries, making standalone assembly files harder to audit for
  independent authorship. Writing all arithmetic kernels in Zig provides clean
  structural independence alongside simpler cross-OS ABI maintenance (ELF,
  Mach-O, PE/COFF).
- **Wide-integer pure-Zig implementation:** Hot limb inner loops
  (`src/limbs/kernels_implementation.zig`, `src/limbs/kernels.zig`,
  `src/limbs/kernels_bmi2.zig`, `src/limbs/shift_bit.zig`) use Zig's
  arbitrary-width integer operations and unrolled limb loops so LLVM lowers
  directly to native carry/wide-multiply instructions:
  - `addEqual` / `subEqual`: 7-limb chunked `u512` carry/borrow chains (`adcq`/`sbbq` on
    x86-64; `adcs`/`sbcs` + `ldp`/`stp` on AArch64), aliasing-safe with no
    `noalias` assumptions.
  - `mulLimb` / `addMulLimb` / `subMulLimb` / `addMulTwoLimbs`: 4x-unrolled `u256`
    multiply-accumulate loops (with `noalias` fast paths matching the MPN
    non-overlap contract, an aliasing-safe fallback for in-place `mul_1`, and
    split-pass `addMulTwoLimbs` for two-limb rows), plus whole-kernel `mulBasecase`,
    `squareBasecase`, and `montgomeryReduce1` implementations and 4x-unrolled aliasing-safe
    `shiftLeft` / `shiftRight`.
- **Multi-target BMI2+ADX dispatch via `build.zig`:** On x86-64, `build.zig`
  compiles `src/limbs/kernels_bmi2.zig` as an auxiliary `+bmi2,+adx` object and
  links it into `libgmp` with hidden symbol visibility (`lump_zig_*_bmi2`). At
  runtime, `kernels.zig` either executes `kernels_implementation` inline (when
  the build target already enables BMI2+ADX) or dispatches to the `+bmi2,+adx`
  object after a cached `cpuid` leaf 7 probe (checking BMI2 bit 8 and ADX bit 19),
  delivering portable baseline binaries with `mulx`/`adcx`/`adox` acceleration
  across Linux, macOS, and Windows.
- **Policy:** Do not add `.S`/`.s`/`.asm` source files or inline arithmetic
  assembly. Only the minimal architectural `cpuid` query in `src/limbs/kernels.zig`
  is permitted for x86-64 runtime feature detection.
