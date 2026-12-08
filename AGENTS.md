---
description: Mandatory clean-room, multi-agent worktree, CI gating, testing/fuzzing/coverage, constant-time, packaging, and review rules for the lump repository.
---

# Repository Rules (`lump`)

Every agent and contributor operating in this repository MUST follow these rules without exception.

## 1. Clean-Room Policy (Hard Boundary)

* Obey [CLEANROOM.md](CLEANROOM.md) strictly: **NEVER read, list, grep, or inspect** `$HOME/.local/opt/refgmp/`, any upstream GNU GMP source/headers/tests/tuning tables, or GMP-derived projects (`mini-gmp`, `MPIR`).
* Only black-box differential execution via the project test/benchmark harnesses (`tests/runner/`, `tests/diff/`, `tests/fuzz/`, `tests/coverage/`, `bench/`) is allowed. Never inspect or copy system/reference GMP headers directly.
* **No hand-written assembly:** Do not add `.S`/`.s`/`.asm` files or inline arithmetic assembly (only the minimal architectural `cpuid` query in `src/limbs/kernels.zig`).
* **Downstream ABI accommodations:** Do not add symbols, macros, or struct/ABI shims beyond the documented GMP manual without a concrete third-party downstream build/link requirement, derived solely from that downstream consumer and explicitly recorded in `CLEANROOM.md`.

## 2. Git, Worktrees & Multi-Agent Isolation

* **One isolated git worktree + feature branch per task or conversation:** Create worktrees under `.worktrees/<slug>` (ignored locally via `.git/info/exclude`), branched from `origin/main` (e.g. `fix/*`, `feat/*`, `opt/*`, `chore/*`). Never allow multiple active conversations to edit the root checkout concurrently.
* **Explicit staging only:** NEVER run `git add -A` or `git add .` in any checkout. Always inspect `git status` and `git diff --cached` and stage explicit file paths (`git commit --only -- <paths>`).
* **Do not land another thread's mid-flight work:** Never sweep unfinished, un-diff-tested, or unfuzzed changes from another thread or worktree onto `main`. Verify completeness and full tests first.
* **No build artifacts or secrets:** Never commit binaries, `zig-out/`, `.zig-cache/`, `.env`, databases, or crash/fuzz scratch artifacts. Never run `git push --force` without explicit user confirmation.

## 3. CI Is a Hard Gate — Zero Silent Skips

* **Always verify GitHub Actions after pushing:** Run `gh run list --limit 5` and `gh run watch` (plus `gh run view <id> --log-failed` on failure). Never mark a task finished or stack new feature commits onto a red `main` without fixing or explicitly reporting the failing CI jobs.
* **Zero silent skips:** Never swallow missing-tool failures with `|| true` (`2>/dev/null || true`) or report a skipped check as passing. When host tools (`clang`/libFuzzer, `valgrind`, `llvm-cov`, `kcov`, `pkg-config`, `g++`/libstdc++, Windows runtime) are absent locally, print and report **`SKIPPED (UNVERIFIED LOCALLY)`** and treat CI as the required verification.
* **No local-vs-CI flag drift:** Run the same differential flags locally when dependencies are available (e.g. pass `--diff-cxx-streams` whenever reference `libgmpxx` is linkable).
* **Never replace a failing differential oracle with a self-check:** If a differential check fails to build or mismatches reference GMP, fix the linkage or implementation—never downgrade it into an ours-only assertion.
* **Keep CI jobs decoupled:** Never let a fuzzer crash skip downstream security verification (e.g. Valgrind CTgrind and Dudect must run in their own step/job even if fuzzing fails).

## 4. Testing, Fuzzing & Coverage Standards

* **Threshold-coupled tests & fuzzers:** Every test and fuzzer targeting a thresholded algorithm in `src/limbs/thresholds.zig` (`div_burnikel_ziegler_min`, `exact_div_divide_and_conquer_min`, `mul_karatsuba_min`, `square_karatsuba_min`, `mul_toom3_min`, `square_toom3_min`, `mul_toom4_min`, `square_toom4_min`, `mul_schonhage_strassen_min`, `square_schonhage_strassen_min`, `gcd_lehmer_min`, `gcd_half_min`, `format_digits_divide_and_conquer_min`, `parse_digits_divide_and_conquer_min`, `montgomery_reduce_n_min`) MUST compute operand/tail sizes dynamically from `thresholds.*`—never magic constants that fall back to basecase if a threshold rises.
* **Systematic boundary & property sweeps (never only happy-path constants):** Test numeric, formatting, parsing, combinatoric, PRNG, and API changes differentially across:
  * **Value boundaries:** `0`, `±1`, `±2`, `2^k ± 1`, `2^k` (`2^31`, `2^32`, `2^63`, `2^64`, `2^127 ± 1`), `10^m ± 1`, `10^m` (especially `[8,10)`, `[512,1000)`, `[65536,100000)` powers-of-2 vs powers-of-10 transitions), `INT_MIN`, `INT_MAX`, `ULONG_MAX` (covering both 64-bit LP64 and 32-bit `c_long`/`mp_exp_t` on Windows LLP64).
  * **Parameter boundaries:** `n_digits ∈ {0, 1, 2, 3, 10}`, bases (`INT_MIN`, `-62..-2`, `0`, `2..62`, `256`), `reps > 74`, `m2exp ∈ {0, 1, 64, 128, 256}`, invalid prefixes (`"0x"`, `"-0x"`, `"0b"`, `"-0b"`), and zero divisors (`*_div_ui(..., 0)`).
  * **Aliasing & read-only storage:** Test aliased operands (`rop == op1`, `rop == op2`, `op1 == op2`) and test every `mpz` mutator (including `mpz_clrbit`) on a `static const` `MPZ_ROINIT_N` integer placed in `.rodata` to verify copy-on-write promotion.
  * **C++ (`include/gmpxx.h`):** Test copy construction, copy assignment (`operator=`), self-assignment, move construction/assignment, stream flags (`showbase`/`hex`/`oct` on `0` and negatives), `ios::exceptions` exception safety under ASan/LSan, and all user-defined literals (`_mpz`, `_mpq`, decimal and `0x...p...` `_mpf`).
  * **`printf`/`scanf` & `mpf` fuzzing:** Fuzz format strings directly (not only a fixed allowlist), exercise custom `mp_set_memory_functions` (including `NULL` OOM behavior), and keep `mpf` states covered in differential fuzzing.
* **Optimization-pass merge gate:** Every optimization change under `src/limbs/`, `src/integer/`, `src/rational/`, or `src/float/` MUST pass before landing on `main`:
  1. `zig build check` and `zig build diff` (Debug + ReleaseFast).
  2. High-case differential fuzzing (`>= 2000` cases in Debug and ReleaseFast via `fuzz_diff_opt` + `fuzz_diff_vm`) exercising extreme inputs (`ULONG_MAX`, `2^127 + 1`, huge roots/exponents), plus a wall-clock runtime budget check against reference GMP to catch algorithmic complexity cliffs.
  3. Coverage inspection ensuring no modified algorithmic branch or tail drops to 0% coverage (including `kcov` per-file checks in CI).
* **Public Zig API safety & coverage:** Every `pub fn` in `src/zig/*.zig` must be called by at least one unit test; slice wrappers must validate slice lengths before passing `.ptr` to `mpn_*`; and public API boundaries must not rely solely on `std.debug.assert` (which compiles to LLVM UB in `ReleaseFast`).

## 5. Constant-Time (`mpn_sec_*`, `mpz_powm_sec`) Rules

* **Never weaken CT verification to pass tests:** Keep Dudect at `|t| < 4.5` with no automatic free `min(t, t2)` retry and statistically meaningful sample counts (`>= 5000`); taint `_mp_size`, modulus limbs, and negative/zero bases in Valgrind CTgrind.
* **Never strip `volatile` or branch on secret metadata:** Do not use `@volatileCast` to defeat volatile loads/stores in CT table selection; never branch on secret sign/zero/length (`_mp_size`); always zero secret scratch buffers with `std.crypto.secureZero` before freeing.
* **Verify machine code:** Inspect ReleaseFast disassembly (`objdump -d`) whenever modifying `mpn_sec_*` or `mpz_powm_sec` to confirm zero secret-dependent branches remain.
* **Strict doc truth:** Header/doc CT claims (e.g., `_mp_alloc` vs `_mp_size` loop bounds) must strictly match the implementation.

## 6. Packaging, ABI & Platform Honesty

* **Package fetchability:** Keep test runners and dev-only steps gated inside `if (b.isRoot())` whenever `build.zig.zon` excludes `tests/`. Verify every `build.zig` or `build.zig.zon` edit by building a temporary consumer using `b.dependency("lump", ...)` from a stripped package containing only `build.zig.zon`'s `.paths`.
* **No deceptive ABI stubs or broken `pkg-config`:** Never stamp a GNU `SONAME` onto a stub library lacking the real ABI symbols. Verify `pkg-config --cflags --libs` (dynamic and `--static`) by compiling and linking real C/C++ binaries, and keep shared-library (`.so`) downstream consumer testing working alongside static builds.
* **Compile-time target guards:** Maintain `#error` (C headers) and `@compileError` (Zig) checks for unsupported target architectures (non-64-bit, big-endian), keep `__GMP_DECLSPEC` complete on exported C symbols for Windows DLLs, and ensure all `c_long`/`mp_exp_t` paths are Windows LLP64-safe.

## 7. Review, Audit & Documentation Discipline

* **Never document a bug and move on:** If a documentation, naming, formatting, or clean-room pass encounters a Rule-of-Three omission, broken doc example, hardcoded cap, or doc/code contradiction, fix it or file/flag it explicitly—never codify broken behavior as a neutral comment.
* **Document intentional divergences:** Record any deliberate behavioral difference from GMP (such as standard `mt19937ar` seeding and resulting consumer XFAILs) in both `README.md` and `CLEANROOM.md`.
