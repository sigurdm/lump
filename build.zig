// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zig build script for `lump` (clean-room drop-in GMP C ABI replacement + native Zig module).
//!
//! Emitted artifacts:
//! - C-ABI library: `libgmp` (static + shared, SONAME `10.5.0`), matching upstream GMP 6.3.0 C ABI.
//! - C++ support: header-only `include/gmpxx.h` plus static compatibility archive `libgmpxx.a`
//!   (no `libgmpxx.so.4` / `.dylib` stub, avoiding `libstdc++`/`libc++` ABI coupling).
//! - Public headers: `include/gmp.h` and `include/gmpxx.h`.
//! - Pure-Zig package module `lump` (`src/lump.zig`, zero `libc` / C-ABI exports).
//! - Unit test runners `lump-tests` (C ABI + subsystems) and `lump-zig-tests` (`lump`).
//!
//! Options: `-Dlinkage=static|dynamic`, `-Dstrip=true|false`, `-Dlibdir=<path>`,
//! `-Dpc-prefix=<prefix>`, `-Dsanitize-c=true` (C UBSan), and `-Dtsan=true` (ThreadSanitizer).
//! On x86-64, `src/limbs/kernels_bmi2.zig` is compiled as an auxiliary `+bmi2,+adx`
//! object and dispatched at runtime via `cpuid` so baseline builds remain portable.

const std = @import("std");

/// Internal configuration passed to library and unit-test module builders.
const BuildOpts = struct {
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    is_dynamic: bool,
    strip: ?bool,
    sanitize_c: bool,
    sanitize_thread: bool,
    /// Disables C sanitizer-coverage instrumentation on unit-test binaries so
    /// Zig's `--fuzz` coverage counters are not polluted by C shims.
    disable_c_cov: bool = false,
    use_llvm: ?bool = null,
};

fn buildCFlags(b: *std.Build, opts: BuildOpts) []const []const u8 {
    var flags: std.ArrayList([]const u8) = .empty;
    flags.appendSlice(b.allocator, &.{ "-std=c99", "-Wall", "-Wextra" }) catch @panic("OOM");
    // Zig enables C UBSan by default; disable it unless `-Dsanitize-c=true` so
    // external C/C++ consumers linking `libgmp.a` need no UBSan runtime symbols.
    if (!opts.sanitize_c) {
        flags.append(b.allocator, "-fno-sanitize=undefined") catch @panic("OOM");
    }
    if (opts.sanitize_thread) {
        flags.append(b.allocator, "-fsanitize=thread") catch @panic("OOM");
    }
    if (opts.disable_c_cov) {
        flags.append(b.allocator, "-fsanitize-coverage=0") catch @panic("OOM");
    }
    // Activate `__declspec(dllexport)` in `include/gmp.h` for Windows DLL builds.
    if (opts.is_dynamic and opts.target.result.os.tag == .windows) {
        flags.append(b.allocator, "-D__LUMP_BUILDING_DLL") catch @panic("OOM");
    }
    return flags.toOwnedSlice(b.allocator) catch @panic("OOM");
}

/// Compiles `src/limbs/kernels_bmi2.zig` into an auxiliary `lump_kernels_bmi2` object
/// with `+bmi2,+adx` forced on on x86-64, isolating `mulx`/`adcx`/`adox` codegen
/// behind runtime `cpuid` dispatch in `src/limbs/kernels.zig`.
fn addBmi2Object(
    b: *std.Build,
    mod: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    pic: ?bool,
    strip: ?bool,
    sanitize_thread: bool,
    use_llvm: ?bool,
) void {
    if (target.result.cpu.arch == .x86_64) {
        var bmi2_query = target.query;
        bmi2_query.cpu_arch = target.result.cpu.arch;
        const bmi2_feat = std.Target.x86.featureSet(&.{ .bmi2, .adx });
        bmi2_query.cpu_features_add.addFeatureSet(bmi2_feat);
        bmi2_query.cpu_features_sub.removeFeatureSet(bmi2_feat);
        const bmi2_target = b.resolveTargetQuery(bmi2_query);

        const bmi2_mod = b.createModule(.{
            .root_source_file = b.path("src/limbs/kernels_bmi2.zig"),
            .target = bmi2_target,
            .optimize = optimize,
            .pic = pic,
            .strip = strip,
            .sanitize_thread = if (sanitize_thread) true else null,
        });
        const bmi2_obj = b.addObject(.{
            .name = "lump_kernels_bmi2",
            .root_module = bmi2_mod,
            .use_llvm = use_llvm,
        });
        mod.addObject(bmi2_obj);
    }
}

/// Builds the full C-ABI `libgmp` module (`src/root.zig` + C99 shims + BMI2 object).
fn createLibModule(b: *std.Build, opts: BuildOpts) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .pic = if (opts.target.result.abi.isAndroid()) true else null,
        .strip = opts.strip,
        .sanitize_c = if (opts.sanitize_c) .full else null,
        .sanitize_thread = if (opts.sanitize_thread) true else null,
    });
    mod.addIncludePath(b.path("include"));
    mod.addCSourceFiles(.{
        .files = &.{
            "src/c_shim.c",
            "src/printf/printf.c",
            "src/printf/scanf.c",
        },
        .flags = buildCFlags(b, opts),
    });
    addBmi2Object(
        b,
        mod,
        opts.target,
        opts.optimize,
        if (opts.target.result.os.tag == .windows) null else true,
        opts.strip,
        opts.sanitize_thread and !opts.is_dynamic,
        opts.use_llvm,
    );
    return mod;
}

/// Builds the static compatibility archive module `libgmpxx.a` (`src/gmpxx_shim.c`);
/// C++ wrapper logic is header-only in `include/gmpxx.h` to avoid C++ stdlib ABI coupling.
fn createGmpxxModule(b: *std.Build, opts: BuildOpts) *std.Build.Module {
    const mod = b.createModule(.{
        .target = opts.target,
        .optimize = opts.optimize,
        .link_libc = true,
        .pic = if (opts.target.result.abi.isAndroid()) true else null,
        .strip = opts.strip,
        .sanitize_c = if (opts.sanitize_c) .full else null,
        .sanitize_thread = if (opts.sanitize_thread) true else null,
    });
    mod.addIncludePath(b.path("include"));
    mod.addCSourceFiles(.{
        .files = &.{"src/gmpxx_shim.c"},
        .flags = buildCFlags(b, opts),
    });
    return mod;
}

/// Returns `include/gmp.h` directly unless building a Windows DLL-only install (`-Dlinkage=dynamic`),
/// in which case `__GMP_LIBGMP_DLL` defaults to `1` in the installed header.
fn resolveGmpHeader(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    linkage: ?std.builtin.LinkMode,
) std.Build.LazyPath {
    if (!(target.result.os.tag == .windows and linkage == .dynamic)) {
        return b.path("include/gmp.h");
    }
    b.dependOnFileContents(b.path("include/gmp.h"));
    const rel = b.root.join(b.allocator, "include/gmp.h") catch @panic("OOM");
    const raw = rel.root_dir.handle.readFileAlloc(
        b.graph.io,
        rel.sub_path,
        b.allocator,
        .limited(1024 * 1024),
    ) catch @panic("failed to read include/gmp.h");
    const needle = "#  define __GMP_LIBGMP_DLL 0";
    const repl = "#  define __GMP_LIBGMP_DLL 1";
    const idx = std.mem.indexOf(u8, raw, needle) orelse @panic("missing __GMP_LIBGMP_DLL default in include/gmp.h");
    const patched = std.fmt.allocPrint(
        b.allocator,
        "{s}{s}{s}",
        .{ raw[0..idx], repl, raw[idx + needle.len ..] },
    ) catch @panic("OOM");
    const wf = b.addWriteFiles();
    return wf.add("gmp.h", patched);
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const linkage = b.option(
        std.builtin.LinkMode,
        "linkage",
        "Linkage for libgmp (defaults to static when used as a dependency; standalone builds both)",
    );
    const strip_opt = b.option(
        bool,
        "strip",
        "Strip debug info and local symbols (defaults to true for Release builds, false for Debug)",
    );
    const strip = strip_opt orelse (optimize != .debug);
    const sanitize_c = b.option(bool, "sanitize-c", "Enable C UBSan instrumentation") orelse false;
    const sanitize_thread = b.option(bool, "tsan", "Enable ThreadSanitizer instrumentation") orelse false;
    const use_llvm_opt = b.option(bool, "use-llvm", "Force LLVM backend for C-ABI libraries (needed for kcov DWARF on x86_64 Debug)");
    const test_filter_opt = b.option([]const u8, "test-filter", "Substring filter applied to unit/fuzz test binaries");
    const libdir_opt = b.option(
        []const u8,
        "libdir",
        "Library installation directory (relative to prefix or absolute; defaults to lib)",
    ) orelse "lib";
    const pc_prefix_opt = b.option(
        []const u8,
        "pc-prefix",
        "Prefix written into installed pkg-config files (defaults to relocatable ${pcfiledir}/../..)",
    );
    const libc_file_opt = b.option(
        []const u8,
        "libc",
        "Path to a Zig libc specification file applied to target C-ABI libraries (e.g. Android NDK or iOS SDK)",
    );
    const target_libc_file: ?std.Build.LazyPath = if (libc_file_opt) |p| .{ .cwd_relative = p } else null;

    const trimmed_libdir = if (libdir_opt.len > 1) std.mem.trimEnd(u8, libdir_opt, "/\\") else libdir_opt;
    const libdir_raw = if (trimmed_libdir.len == 0) "lib" else trimmed_libdir;
    const libdir_is_abs = std.fs.path.isAbsolute(libdir_raw);
    const install_libdir: std.Build.InstallDir = if (!libdir_is_abs and !std.mem.eql(u8, libdir_raw, "lib"))
        .{ .custom = libdir_raw }
    else
        .lib;
    const lib_install_dir_opt: std.Build.Step.InstallArtifact.Options.Dir = if (install_libdir == .lib)
        .default
    else
        .{ .override = install_libdir };

    const pc_prefix = pc_prefix_opt orelse blk: {
        if (install_libdir == .lib) break :blk "${pcfiledir}/../..";
        var depth: usize = 1; // trailing `/pkgconfig`
        var it = std.mem.tokenizeAny(u8, libdir_raw, "/\\");
        while (it.next()) |seg| {
            if (seg.len > 0 and !std.mem.eql(u8, seg, ".")) depth += 1;
        }
        var buf: std.ArrayList(u8) = .empty;
        buf.appendSlice(b.allocator, "${pcfiledir}") catch @panic("OOM");
        for (0..depth) |_| {
            buf.appendSlice(b.allocator, "/..") catch @panic("OOM");
        }
        break :blk buf.toOwnedSlice(b.allocator) catch @panic("OOM");
    };
    const pc_libdir_line = if (libdir_is_abs)
        b.fmt("libdir={s}", .{libdir_raw})
    else
        b.fmt("libdir=${{exec_prefix}}/{s}", .{libdir_raw});

    const gmp_header_lp = resolveGmpHeader(b, target, linkage);

    const base_static_opts = BuildOpts{
        .target = target,
        .optimize = optimize,
        .is_dynamic = false,
        .strip = strip,
        .sanitize_c = sanitize_c,
        .sanitize_thread = sanitize_thread,
        .use_llvm = use_llvm_opt,
    };
    const base_shared_opts = BuildOpts{
        .target = target,
        .optimize = optimize,
        .is_dynamic = true,
        .strip = strip,
        .sanitize_c = sanitize_c,
        .sanitize_thread = sanitize_thread,
        .use_llvm = use_llvm_opt,
    };

    const static_lib = b.addLibrary(.{
        .linkage = .static,
        .name = "gmp",
        .root_module = createLibModule(b, base_static_opts),
        .use_llvm = use_llvm_opt,
    });
    if (use_llvm_opt == true) {
        static_lib.bundle_compiler_rt = true;
    }
    static_lib.installHeader(gmp_header_lp, "gmp.h");

    const shared_lib = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "gmp",
        .root_module = createLibModule(b, base_shared_opts),
        // Match upstream GMP 6.3.0 libtool SONAME (`libgmp.so.10`) for drop-in ABI compatibility.
        .version = .{ .major = 10, .minor = 5, .patch = 0 },
        .use_llvm = use_llvm_opt,
    });
    shared_lib.installHeader(gmp_header_lp, "gmp.h");
    if (target.result.abi.isAndroid()) {
        // Android API 35+ requires 16 KB ELF PT_LOAD alignment (ps16k).
        shared_lib.link_z_max_page_size = 16384;
    }
    if (target.result.os.tag.isDarwin()) {
        shared_lib.install_name = "@rpath/libgmp.10.dylib";
        shared_lib.headerpad_max_install_names = true;
    }

    const gmpxx_static_lib = b.addLibrary(.{
        .linkage = .static,
        .name = "gmpxx",
        .root_module = createGmpxxModule(b, base_static_opts),
        .use_llvm = use_llvm_opt,
    });
    gmpxx_static_lib.installHeader(gmp_header_lp, "gmp.h");
    gmpxx_static_lib.installHeader(b.path("include/gmpxx.h"), "gmpxx.h");
    gmpxx_static_lib.root_module.linkLibrary(
        if (!b.isRoot() and linkage == .dynamic) shared_lib else static_lib,
    );
    if (target_libc_file) |lf| {
        static_lib.setLibCFile(lf);
        shared_lib.setLibCFile(lf);
        gmpxx_static_lib.setLibCFile(lf);
    }

    if (b.isRoot()) {
        const supports_shared = !target.result.cpu.arch.isWasm() and target.result.os.tag != .freestanding;
        const want_static = linkage == null or linkage == .static;
        const want_shared = (linkage == null and supports_shared and !sanitize_thread) or linkage == .dynamic;

        if (target.result.os.tag == .windows) {
            if (want_static) {
                // Install static archives with MinGW/pkg-config `lib*.a` naming on Windows.
                b.getInstallStep().dependOn(&b.addInstallFileWithDir(static_lib.getEmittedBin(), install_libdir, "libgmp.a").step);
                b.getInstallStep().dependOn(&b.addInstallFileWithDir(gmpxx_static_lib.getEmittedBin(), install_libdir, "libgmpxx.a").step);
            } else {
                // Still provide static libgmpxx.a compatibility archive alongside DLL-only installs.
                b.getInstallStep().dependOn(&b.addInstallFileWithDir(gmpxx_static_lib.getEmittedBin(), install_libdir, "libgmpxx.a").step);
            }
            if (want_shared) {
                b.getInstallStep().dependOn(&b.addInstallArtifact(shared_lib, .{
                    .h_dir = .disabled,
                    .implib_dir = lib_install_dir_opt,
                }).step);
            }
        } else {
            if (want_static) {
                b.getInstallStep().dependOn(&b.addInstallArtifact(static_lib, .{
                    .dest_dir = lib_install_dir_opt,
                    .h_dir = .disabled,
                }).step);
            }
            // Always install static libgmpxx.a compatibility archive (no shared libgmpxx.so.4 stub).
            b.getInstallStep().dependOn(&b.addInstallArtifact(gmpxx_static_lib, .{
                .dest_dir = lib_install_dir_opt,
                .h_dir = .disabled,
            }).step);
            if (want_shared) {
                b.getInstallStep().dependOn(&b.addInstallArtifact(shared_lib, .{
                    .dest_dir = lib_install_dir_opt,
                    .h_dir = .disabled,
                }).step);
            }
        }

        b.getInstallStep().dependOn(&b.addInstallFileWithDir(gmp_header_lp, .header, "gmp.h").step);
        b.getInstallStep().dependOn(&b.addInstallFileWithDir(b.path("include/gmpxx.h"), .header, "gmpxx.h").step);

        const darwin_rpath = if (target.result.os.tag.isDarwin()) " -Wl,-rpath,${libdir}" else "";
        const pc_files = b.addWriteFiles();
        const gmp_pc = pc_files.add("gmp.pc", b.fmt(
            \\prefix={s}
            \\exec_prefix=${{prefix}}
            \\includedir=${{prefix}}/include
            \\{s}
            \\
            \\Name: lump
            \\Description: Clean-room MIT/Apache-2.0 multi-precision arithmetic library (GMP 6.3.0 C ABI)
            \\URL: https://github.com/sigurdmeldgaard/lump
            \\Version: 6.3.0
            \\Cflags: -I${{includedir}}
            \\Libs: -L${{libdir}}{s} -lgmp
            \\Libs.private: -lm
            \\
        , .{ pc_prefix, pc_libdir_line, darwin_rpath }));
        const gmpxx_pc = pc_files.add("gmpxx.pc", b.fmt(
            \\prefix={s}
            \\exec_prefix=${{prefix}}
            \\includedir=${{prefix}}/include
            \\{s}
            \\
            \\Name: lump C++
            \\Description: Header-only C++ bindings (<gmpxx.h>) and libgmpxx.a compatibility archive for lump
            \\URL: https://github.com/sigurdmeldgaard/lump
            \\Version: 6.3.0
            \\Requires: gmp
            \\Cflags: -I${{includedir}}
            \\Libs: -L${{libdir}} -lgmpxx
            \\
        , .{ pc_prefix, pc_libdir_line }));
        b.getInstallStep().dependOn(&b.addInstallFileWithDir(gmp_pc, install_libdir, "pkgconfig/gmp.pc").step);
        b.getInstallStep().dependOn(&b.addInstallFileWithDir(gmpxx_pc, install_libdir, "pkgconfig/gmpxx.pc").step);
    } else {
        // Expose a single unambiguous `gmp` and `gmpxx` artifact for `dep.artifact(...)`.
        switch (linkage orelse .static) {
            .static => {
                b.getInstallStep().dependOn(&b.addInstallArtifact(static_lib, .{
                    .dest_dir = lib_install_dir_opt,
                    .h_dir = .disabled,
                }).step);
            },
            .dynamic => {
                b.getInstallStep().dependOn(&b.addInstallArtifact(shared_lib, .{
                    .h_dir = .disabled,
                    .dest_dir = if (target.result.os.tag == .windows) .default else lib_install_dir_opt,
                    .implib_dir = lib_install_dir_opt,
                }).step);
            },
        }
        b.getInstallStep().dependOn(&b.addInstallArtifact(gmpxx_static_lib, .{
            .dest_dir = lib_install_dir_opt,
        }).step);
    }

    const unit_test_opts = BuildOpts{
        .target = target,
        .optimize = optimize,
        .is_dynamic = false,
        .strip = strip_opt,
        .sanitize_c = sanitize_c,
        .sanitize_thread = sanitize_thread,
        .disable_c_cov = true,
        .use_llvm = true,
    };

    const lump_mod = b.addModule("lump", .{
        .root_source_file = b.path("src/lump.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip_opt,
    });
    addBmi2Object(
        b,
        lump_mod,
        target,
        optimize,
        if (target.result.os.tag == .windows) null else true,
        strip_opt,
        false,
        use_llvm_opt,
    );

    const zig_tests_mod = b.createModule(.{
        .root_source_file = b.path("src/lump.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip_opt,
    });
    addBmi2Object(
        b,
        zig_tests_mod,
        target,
        optimize,
        if (target.result.os.tag == .windows) null else true,
        strip_opt,
        sanitize_thread,
        true,
    );
    if (sanitize_thread) {
        zig_tests_mod.sanitize_thread = true;
    }

    const test_filters: []const []const u8 = if (test_filter_opt) |f| &.{f} else &.{};

    // `.use_llvm = true` is required on test executables for C shim interop,
    // sanitizer/fuzzing instrumentation, and linking the auxiliary BMI2+ADX object.
    const zig_api_tests = b.addTest(.{
        .name = "lump-zig-tests",
        .root_module = zig_tests_mod,
        .filters = test_filters,
        .use_llvm = true,
    });
    const run_zig_tests = b.addRunArtifact(zig_api_tests);

    const unit_tests = b.addTest(.{
        .name = "lump-tests",
        .root_module = createLibModule(b, unit_test_opts),
        .filters = test_filters,
        .use_llvm = true,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run Zig unit tests");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_zig_tests.step);

    const test_core_step = b.step("test-core", "Run core/fuzz Zig unit tests (lump-tests only)");
    test_core_step.dependOn(&run_unit_tests.step);

    const test_zig_step = b.step("test-zig", "Run pure-Zig API unit tests");
    test_zig_step.dependOn(&run_zig_tests.step);

    const install_tests = b.addInstallArtifact(unit_tests, .{});
    const install_zig_tests = b.addInstallArtifact(zig_api_tests, .{});
    const build_test_step = b.step("build-test", "Build and install Zig unit test binaries (zig-out/bin/lump-tests, lump-zig-tests)");
    build_test_step.dependOn(&install_tests.step);
    build_test_step.dependOn(&install_zig_tests.step);

    // Unified host test & benchmark runner (`tests/runner/main.zig`); gated on `b.isRoot()`
    // because `tests/` is intentionally excluded from `build.zig.zon`'s `.paths`.
    if (b.isRoot()) {
        const runner_mod = b.createModule(.{
            .root_source_file = b.path("tests/runner/main.zig"),
            .target = b.graph.host,
            .optimize = .debug,
        });
        const runner_exe = b.addExecutable(.{
            .name = "lump-runner",
            .root_module = runner_mod,
        });

        const runner_steps = [_]struct { name: []const u8, desc: []const u8, needs_install: bool = false }{
            .{ .name = "check", .desc = "Run Debug and ReleaseFast unit + differential test suites" },
            .{ .name = "diff", .desc = "Run differential C/C++ test suite vs reference GMP", .needs_install = true },
            .{ .name = "hardening", .desc = "Run sanitizer (ASan/UBSan/TSan), allocator, aliasing & thread checks" },
            .{ .name = "fuzz", .desc = "Run Zig native fuzzing, differential VM, parser & libFuzzer suites" },
            .{ .name = "ct", .desc = "Run constant-time verification (Valgrind CTgrind + Dudect)" },
            .{ .name = "coverage", .desc = "Run branch-edge differential tests, llvm-cov & kcov coverage" },
            .{ .name = "dropin", .desc = "Run staged install + pkg-config + C/C++ shared drop-in check" },
            .{ .name = "consumers", .desc = "Build & test Nettle, MPFR, MPC, and FLINT against lump" },
            .{ .name = "bench", .desc = "Run benchmark comparison vs reference GMP" },
        };
        for (runner_steps) |spec| {
            const run_cmd = b.addRunArtifact(runner_exe);
            run_cmd.addArg(spec.name);
            run_cmd.addPassthruArgs();
            if (spec.needs_install) {
                run_cmd.step.dependOn(b.getInstallStep());
            }
            const step = b.step(spec.name, spec.desc);
            step.dependOn(&run_cmd.step);
        }
    }
}
