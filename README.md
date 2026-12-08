# lump

`lump` (`0.1.0`) is a multi-precision arithmetic library for arbitrary-size integers, rationals, and floating-point numbers, written in Zig with no hand-written assembly. It provides a GMP 6.3.0-compatible C API (`gmp.h`, `libgmp`), header-only C++ expression templates (`gmpxx.h` + static compatibility archive `libgmpxx.a`), and a native Zig module (`lump`).

It is quite fast in `ReleaseFast` builds, using sub-quadratic algorithms for large operands, though it is still not as fast as GMP on most operations (typically around 1.1x to 1.6x of GMP in benchmarks).

`lump` is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). It was developed from public GMP documentation and textbook algorithms with heavy assistance from AI coding agents, without inspecting GMP source code, headers, tests, or tuning tables, and is verified via black-box differential testing (see [CLEANROOM.md](CLEANROOM.md)).

## Platform support, OOM contract & versioning

- **Supported targets:**
  - **64-bit little-endian targets:** LP64 (Linux `x86_64`/`aarch64`, Android `aarch64-linux-android`, macOS `aarch64`, iOS `aarch64-ios` / `aarch64-ios-simulator`, BSD) and LLP64 (64-bit Windows). Shared libraries built for Android (`aarch64-linux-android`) automatically set `-z max-page-size=16384` (16 KB ELF `PT_LOAD` alignment for Android API 35+).
  - **WebAssembly (`wasm32`):** Uses 64-bit limbs (`unsigned long long` / `_LONG_LONG_LIMB 1` in `gmp.h`, `u64` in Zig) and defaults to static linkage in `build.zig`. Both the C ABI library (`libgmp.a`, via WASI libc) and the pure-Zig `lump` module support `wasm32-wasi`; `wasm32-freestanding` is supported via the pure-Zig `lump` module (no `libc` dependency; internal formatting fallback uses `std.heap.wasm_allocator`).
  - Other 32-bit targets and big-endian targets are rejected at compile time via `#error` in `include/gmp.h` and `@compileError` in Zig.
- **OOM contract (C ABI vs pure-Zig `lump` module):**
  - **C ABI (`libgmp`):** Matches GNU GMP semantics — allocation failure calls `abort()` (including if a custom hook installed via `mp_set_memory_functions` returns `NULL`), because standard GMP C functions have no error return path.
  - **Native Zig module (`lump`):** Never aborts on allocation failure — every allocating or mutating method on `lump.Int`, `lump.Rational`, `lump.Float`, `lump.Random`, and `lump.limbs` returns `std.mem.Allocator.Error` (`error.OutOfMemory`) while leaving existing values valid (verified with `std.testing.checkAllAllocationFailures`). Consumers requiring non-aborting OOM handling (e.g. FFI bridges returning error codes) should use the pure-Zig `lump` module directly.
- **Version identity:** `lump` itself is version `0.1.0` (`build.zig.zon`, `__LUMP_VERSION__`), while the GMP C ABI/API compatibility level is `6.3.0` (`gmp_version`, `__GNU_MP_VERSION*`, `gmp.pc`).
- **C++ bindings (`<gmpxx.h>` + `libgmpxx.a`):** All C++ wrapper classes, expression templates, and stream operators are header-only in `include/gmpxx.h` so consumers can compile cleanly against either `libstdc++` or `libc++`. A static compatibility archive `libgmpxx.a` is installed for build systems passing `-lgmpxx`, and no shared `libgmpxx.so.4` / `.dylib` ABI stub is shipped.
- **MT19937 seeding (intentional divergence):** `gmp_randinit_default` / `gmp_randinit_mt` implement standard Mersenne Twister MT19937 with Matsumoto & Nishimura's 2002 `mt19937ar` seeding (`1812433253` / `init_by_array` / `19650218`) rather than GNU GMP's undocumented internal MT19937 seeding sequence. All statistical PRNG properties hold, while exact output sequences differ from GNU GMP; accordingly, `zig build consumers` passes `XFAIL_TESTS="trandom turandom tnrandom"` for the 3 MPFR tests that assert hardcoded GNU-specific PRNG outputs (the remaining 193 MPFR tests pass), and widens FLINT's `arb/test/t-urandom.c` sample count from `N=10000` (where `±0.005` mean is `±1.73σ` and `±0.00083` variance is `±1.11σ`, a ~33% false-failure rate on arbitrary seeds) to `N=100000` while keeping FLINT's exact mean/variance bounds.

## Building and testing

Requires **Zig `0.17.1`** (minimum supported version). Building writes `libgmp`, `libgmpxx.a`, `gmp.h`, `gmpxx.h`, and `pkg-config` files (`gmp.pc`, `gmpxx.pc`) to `zig-out/` (or a custom `--prefix`).

```sh
zig build -Doptimize=ReleaseFast
zig build test
```

Build options:
- `-Doptimize=Debug|ReleaseSafe|ReleaseFast|ReleaseSmall`
- `-Dlinkage=static|dynamic` (standalone builds both by default; dependency builds default to `static`; on Windows, `-Dlinkage=dynamic` configures installed `gmp.h` with `__GMP_LIBGMP_DLL=1`)
- `-Dstrip=true|false` (defaults to `true` for Release builds and `false` for `Debug`)
- `-Dlibdir=<dir>` (library install directory relative to `--prefix` or absolute path for `pkg-config`, e.g. `lib64` or `lib/x86_64-linux-gnu`; defaults to `lib`)
- `-Dpc-prefix=<prefix>` (prefix written into `.pc` files; defaults to relocatable `${pcfiledir}/..` paths)
- `-Dlibc=<path>` (path to a Zig `--libc` specification file applied only to cross-compiled C-ABI artifacts, e.g. Android NDK or iOS SDK, without overriding the host build runner's libc)

`build.zig` also includes steps for installing (`zig build -Doptimize=ReleaseFast --prefix /usr/local`) and for running differential tests, hardening/sanitizers, fuzzing, constant-time checks, coverage, drop-in/downstream consumer suites, or benchmarks against a local GMP installation (`zig build check`, `zig build diff`, `zig build bench`, etc.; run `zig build --help` for the full list).

## Zig `build.zig` consumer usage

Requires **Zig `0.17.1`**. Add `lump` to your project's `build.zig.zon`:

```sh
zig fetch --save https://github.com/sigurdmeldgaard/lump/archive/<commit-or-tag>.tar.gz
```

In your `build.zig`, forward `.target` and `.optimize` to `b.dependency("lump", ...)`. On `x86_64` `Debug` builds, set `.use_llvm = true` on executables/tests that import `lump` or link `gmp` so Zig links the auxiliary `+bmi2,+adx` SIMD/wide-integer object cleanly:

```zig
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const lump_dep = b.dependency("lump", .{
        .target = target,
        .optimize = optimize,
    });

    const exe = b.addExecutable(.{
        .name = "my-app",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
        }),
        // Required on x86_64 Debug for auxiliary BMI2+ADX object / C-shim interop.
        .use_llvm = if (target.result.cpu.arch == .x86_64 and optimize == .debug) true else null,
    });

    // Pure-Zig API (no libc dependency, no C symbol exports):
    exe.root_module.addImport("lump", lump_dep.module("lump"));

    // Or, for the C ABI (`<gmp.h>` / `libgmp`), pass `.linkage = .static` or `.dynamic`
    // to `b.dependency("lump", ...)` and link `lump_dep.artifact("gmp")`:
    // exe.root_module.linkLibrary(lump_dep.artifact("gmp"));

    b.installArtifact(exe);
}
```

Then use `lump.Int`, `lump.Rational`, `lump.Float`, `lump.Random`, `lump.limbs`, and `lump.constant_time` directly in Zig:

```zig
const std = @import("std");
const lump = @import("lump");

fn example(gpa: std.mem.Allocator) !void {
    var a = try lump.Int.initParse(gpa, "123456789012345678901234567890", 10);
    defer a.deinit(gpa);
    var b = try lump.Int.initInt(gpa, @as(u128, 1) << 100);
    defer b.deinit(gpa);

    try a.mul(gpa, &a, &b);
    std.debug.print("{x}\n", .{a});
}
```
