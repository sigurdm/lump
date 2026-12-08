const std = @import("std");
const util = @import("util.zig");
const Context = util.Context;
const Compiler = util.Compiler;
const RefGmp = util.RefGmp;

pub fn run(ctx: *const Context, args: []const []const u8) !void {
    const alloc = ctx.allocator;
    var cc_override: ?[]const u8 = null;
    var libfuzzer_cc_override: ?[]const u8 = null;
    var system_ref = false;
    var optimize: []const u8 = "Debug";
    var skip_zig_fuzz = false;
    var zig_iters: []const u8 = "10K";
    var zig_optimize: []const u8 = "ReleaseSafe";
    var diff_cases: usize = 500;
    var diff_seed: []const u8 = "987654321";
    var opt_cases: usize = 40;
    var opt_seed: []const u8 = "20261205";
    var opt_heavy = false;
    var parser_cases: usize = 2000;
    var run_libfuzzer = false;
    var libfuzzer_secs: usize = 15;

    for (args) |arg| {
        if (util.parseFlagValue(arg, "--cc=")) |v| {
            cc_override = v;
        } else if (util.parseFlagValue(arg, "--libfuzzer-cc=")) |v| {
            libfuzzer_cc_override = v;
        } else if (std.mem.eql(u8, arg, "--system-ref")) {
            system_ref = true;
        } else if (util.parseFlagValue(arg, "--optimize=")) |v| {
            if (!std.mem.eql(u8, v, "Debug") and !std.mem.eql(u8, v, "ReleaseFast")) {
                ctx.fail("Invalid --optimize={s} (expected Debug or ReleaseFast)\n", .{v});
            }
            optimize = v;
        } else if (std.mem.eql(u8, arg, "--skip-zig-fuzz")) {
            skip_zig_fuzz = true;
        } else if (util.parseFlagValue(arg, "--zig-iters=")) |v| {
            zig_iters = v;
        } else if (util.parseFlagValue(arg, "--zig-optimize=")) |v| {
            zig_optimize = v;
        } else if (util.parseFlagValue(arg, "--diff-cases=")) |v| {
            diff_cases = std.fmt.parseInt(usize, v, 10) catch ctx.fail("Invalid --diff-cases={s}\n", .{v});
        } else if (util.parseFlagValue(arg, "--diff-seed=")) |v| {
            _ = std.fmt.parseInt(u64, v, 10) catch ctx.fail("Invalid --diff-seed={s}\n", .{v});
            diff_seed = v;
        } else if (util.parseFlagValue(arg, "--opt-cases=")) |v| {
            opt_cases = std.fmt.parseInt(usize, v, 10) catch ctx.fail("Invalid --opt-cases={s}\n", .{v});
        } else if (util.parseFlagValue(arg, "--opt-seed=")) |v| {
            _ = std.fmt.parseInt(u64, v, 10) catch ctx.fail("Invalid --opt-seed={s}\n", .{v});
            opt_seed = v;
        } else if (std.mem.eql(u8, arg, "--opt-heavy")) {
            opt_heavy = true;
        } else if (util.parseFlagValue(arg, "--parser-cases=")) |v| {
            parser_cases = std.fmt.parseInt(usize, v, 10) catch ctx.fail("Invalid --parser-cases={s}\n", .{v});
        } else if (std.mem.eql(u8, arg, "--libfuzzer")) {
            run_libfuzzer = true;
        } else if (util.parseFlagValue(arg, "--libfuzzer-secs=")) |v| {
            libfuzzer_secs = std.fmt.parseInt(usize, v, 10) catch ctx.fail("Invalid --libfuzzer-secs={s}\n", .{v});
        } else {
            ctx.fail("Unknown argument: {s}\n", .{arg});
        }
    }

    const is_release = std.mem.eql(u8, optimize, "ReleaseFast");
    const cc = Compiler.c(ctx, cc_override);
    const ref_cc = if (system_ref) Compiler.c(ctx, cc_override orelse "gcc") else cc;
    const ref_gmp = RefGmp.init(ctx);
    if (!system_ref) ref_gmp.verify(ctx);

    const out_dir = "build/fuzz";
    ctx.ensureDir(out_dir);

    const corpus_names = ctx.listFilesSorted("tests/fuzz/corpus");
    var corpus_paths: std.ArrayList([]const u8) = .empty;
    for (corpus_names) |name| {
        try corpus_paths.append(alloc, ctx.fmt("tests/fuzz/corpus/{s}", .{name}));
    }

    if (skip_zig_fuzz) {
        ctx.out("=== 1. Zig native coverage-guided fuzzing (skipped via --skip-zig-fuzz) ===\n", .{});
    } else {
        // Discover all `test "fuzz: ..."` entries in src/fuzz_tests.zig and fuzz each one
        // individually with `-Dtest-filter=...` because Zig's `--fuzz` runner executes only
        // the first matching fuzz test per invocation.
        const fuzz_src = ctx.readFile("src/fuzz_tests.zig");
        var fuzz_names: std.ArrayList([]const u8) = .empty;
        for (util.splitLines(alloc, fuzz_src)) |line| {
            const prefix = "test \"fuzz: ";
            if (std.mem.startsWith(u8, line, prefix)) {
                const start = "test \"".len;
                if (std.mem.indexOfScalarPos(u8, line, start, '"')) |end| {
                    try fuzz_names.append(alloc, line[start..end]);
                }
            }
        }
        if (fuzz_names.items.len < 10) {
            ctx.fail("FAIL: Expected >= 10 Zig fuzz tests in src/fuzz_tests.zig, found {d}\n", .{fuzz_names.items.len});
        }

        ctx.out("=== 1. Zig native coverage-guided fuzzing ({d} targets, {s}, --fuzz={s} each) ===\n", .{
            fuzz_names.items.len, zig_optimize, zig_iters,
        });
        const fuzz_flag = ctx.fmt("--fuzz={s}", .{zig_iters});
        const opt_flag = ctx.fmt("-Doptimize={s}", .{zig_optimize});
        const crash_marker = ".zig-cache/f/crash";

        for (fuzz_names.items, 0..) |fname, idx| {
            if (ctx.fileExists(crash_marker)) {
                std.Io.Dir.cwd().deleteFile(ctx.io, crash_marker) catch {};
            }
            const filter_flag = ctx.fmt("-Dtest-filter={s}", .{fname});
            const resolved = [_][]const u8{ ctx.zig, "build", "test-core", opt_flag, filter_flag, fuzz_flag };
            const fuzz_res = std.process.run(alloc, ctx.io, .{
                .argv = &resolved,
                .environ_map = &ctx.default_env,
            }) catch |e| {
                ctx.fail("FAIL spawn [zig build test-core {s} {s}]: {}\n", .{ filter_flag, fuzz_flag, e });
            };
            if (!fuzz_res.term.success() or
                std.mem.indexOf(u8, fuzz_res.stderr, "error: test '") != null or
                std.mem.indexOf(u8, fuzz_res.stderr, "terminated with signal") != null or
                std.mem.indexOf(u8, fuzz_res.stderr, "panic:") != null or
                ctx.fileExists(crash_marker))
            {
                if (fuzz_res.stdout.len > 0) ctx.outRaw(fuzz_res.stdout);
                if (fuzz_res.stderr.len > 0) std.Io.File.stderr().writeStreamingAll(ctx.io, fuzz_res.stderr) catch {};
                ctx.fail("FAIL [zig build test-core {s} {s}] reported test panic/crash\n", .{ filter_flag, fuzz_flag });
            }
            if (std.mem.indexOf(u8, fuzz_res.stderr, "FUZZING REPORT") == null and
                std.mem.indexOf(u8, fuzz_res.stdout, "FUZZING REPORT") == null)
            {
                if (fuzz_res.stdout.len > 0) ctx.outRaw(fuzz_res.stdout);
                if (fuzz_res.stderr.len > 0) std.Io.File.stderr().writeStreamingAll(ctx.io, fuzz_res.stderr) catch {};
                ctx.fail("FAIL [zig build test-core {s} {s}] produced no FUZZING REPORT\n", .{ filter_flag, fuzz_flag });
            }
            ctx.out("  PASS  [{d}/{d}] {s}\n", .{ idx + 1, fuzz_names.items.len, fname });
        }
        ctx.out("  PASS  All {d} Zig native coverage-guided fuzzers passed ({s}, {s} iterations each)\n", .{
            fuzz_names.items.len, zig_optimize, zig_iters,
        });
    }

    if (is_release) {
        ctx.out("\n=== 2. Building -Doptimize=ReleaseFast static library for C fuzzers ===\n", .{});
        ctx.runInherit(&.{ ctx.zig, "build", "-Doptimize=ReleaseFast" }, null, null, "zig build -Doptimize=ReleaseFast");
    } else {
        ctx.out("\n=== 2. Building -Dsanitize-c=true static library for C fuzzers ===\n", .{});
        ctx.runInherit(&.{ ctx.zig, "build", "-Dsanitize-c=true" }, null, null, "zig build -Dsanitize-c=true");
    }

    const our_inc_flag = "-Izig-out/include";
    const our_lib = "zig-out/lib/libgmp.a";
    const ours_cflags: []const []const u8 = if (is_release)
        &.{ "-O2", "-Wall", "-Wextra", "-UNDEBUG" }
    else
        &.{ "-O1", "-g", "-Wall", "-Wextra", "-UNDEBUG", "-fsanitize=address,undefined", "-fno-omit-frame-pointer" };

    ctx.out("\n=== 3. Stateful Differential Bytecode VM Fuzzer ({d} cases + {d} corpus, seed={s}) ===\n", .{ diff_cases, corpus_paths.items.len, diff_seed });
    const vm_ours = ctx.fmt("{s}/fuzz_diff_vm_ours", .{out_dir});
    const vm_ref = ctx.fmt("{s}/fuzz_diff_vm_ref", .{out_dir});

    try compileOursBin(ctx, cc, ours_cflags, &.{"-DFUZZ_DIFF_DRIVER"}, our_inc_flag, "tests/fuzz/fuzz_diff_vm.c", our_lib, vm_ours, "compile fuzz_diff_vm_ours");
    try compileRefBin(ctx, ref_cc, &.{"-DFUZZ_DIFF_DRIVER"}, system_ref, ref_gmp, "tests/fuzz/fuzz_diff_vm.c", vm_ref, "compile fuzz_diff_vm_ref");

    const diff_seed_flag = ctx.fmt("--seed={s}", .{diff_seed});
    var ours_run_args: std.ArrayList([]const u8) = .empty;
    try ours_run_args.appendSlice(alloc, &.{ vm_ours, ctx.fmt("--gen={d}", .{diff_cases}), diff_seed_flag });
    try ours_run_args.appendSlice(alloc, corpus_paths.items);

    var ref_run_args: std.ArrayList([]const u8) = .empty;
    try ref_run_args.appendSlice(alloc, &.{ vm_ref, ctx.fmt("--gen={d}", .{diff_cases}), diff_seed_flag });
    try ref_run_args.appendSlice(alloc, corpus_paths.items);

    const ours_out = ctx.runCapture(ours_run_args.items, null, null, "run fuzz_diff_vm_ours");
    const ref_out = ctx.runCapture(ref_run_args.items, null, null, "run fuzz_diff_vm_ref");
    verifyVmDiffOutputs(ctx, alloc, ours_out, ref_out);
    const matched_lines = util.countLines(alloc, ours_out);
    ctx.out("  PASS  fuzz_diff_vm matched reference GMP across {d} programs (Z/Q exact + F >=44-bit)\n", .{matched_lines});

    ctx.out("\n=== 4. Optimization-Targeted Differential Fuzzer (cases={d}, seed={s}, heavy={any}) ===\n", .{ opt_cases, opt_seed, opt_heavy });
    const opt_ours = ctx.fmt("{s}/fuzz_diff_opt_ours", .{out_dir});
    const opt_ref = ctx.fmt("{s}/fuzz_diff_opt_ref", .{out_dir});

    try compileOursBin(ctx, cc, ours_cflags, &.{}, our_inc_flag, "tests/fuzz/fuzz_diff_opt.c", our_lib, opt_ours, "compile fuzz_diff_opt_ours");
    try compileRefBin(ctx, ref_cc, &.{}, system_ref, ref_gmp, "tests/fuzz/fuzz_diff_opt.c", opt_ref, "compile fuzz_diff_opt_ref");

    const opt_cases_flag = ctx.fmt("--cases={d}", .{opt_cases});
    const opt_seed_flag = ctx.fmt("--seed={s}", .{opt_seed});
    var opt_ours_args: std.ArrayList([]const u8) = .empty;
    try opt_ours_args.appendSlice(alloc, &.{ opt_ours, opt_cases_flag, opt_seed_flag });
    if (opt_heavy) try opt_ours_args.append(alloc, "--heavy");

    var opt_ref_args: std.ArrayList([]const u8) = .empty;
    try opt_ref_args.appendSlice(alloc, &.{ opt_ref, opt_cases_flag, opt_seed_flag });
    if (opt_heavy) try opt_ref_args.append(alloc, "--heavy");

    const opt_ours_out = ctx.runCapture(opt_ours_args.items, null, null, "run fuzz_diff_opt_ours");
    const opt_ref_out = ctx.runCapture(opt_ref_args.items, null, null, "run fuzz_diff_opt_ref");
    if (!std.mem.eql(u8, opt_ours_out, opt_ref_out)) {
        ctx.reportDiff("fuzz_diff_opt", opt_ours_out, opt_ref_out, 5);
        std.process.exit(1);
    }
    const opt_lines = util.countLines(alloc, opt_ours_out);
    ctx.out("  PASS  fuzz_diff_opt matched reference GMP across {d} checks\n", .{opt_lines});

    ctx.out("\n=== 5. Parser / Formatter Torture Fuzzer ({d} cases + {d} corpus) ===\n", .{ parser_cases, corpus_paths.items.len });
    const parser_bin = ctx.fmt("{s}/fuzz_parsers", .{out_dir});
    try compileOursBin(ctx, cc, ours_cflags, &.{"-DFUZZ_STANDALONE"}, our_inc_flag, "tests/fuzz/fuzz_parsers.c", our_lib, parser_bin, "compile fuzz_parsers");
    {
        var run_args: std.ArrayList([]const u8) = .empty;
        try run_args.appendSlice(alloc, &.{ parser_bin, ctx.fmt("--gen={d}", .{parser_cases}), "--seed=1234567" });
        try run_args.appendSlice(alloc, corpus_paths.items);
        ctx.runInherit(run_args.items, null, null, "run fuzz_parsers");
    }

    if (run_libfuzzer) {
        ctx.out("\n=== 6. libFuzzer in-process coverage fuzzing ({d}s each) ===\n", .{libfuzzer_secs});
        ctx.runInherit(&.{ ctx.zig, "build", "-Dsanitize-c=true" }, null, null, "zig build -Dsanitize-c=true (for libFuzzer)");

        const lf_cc = libfuzzer_cc_override orelse cc_override orelse "clang";
        const lf_vm = ctx.fmt("{s}/libfuzzer_vm", .{out_dir});
        const lf_parsers = ctx.fmt("{s}/libfuzzer_parsers", .{out_dir});
        const lf_corpus_vm = ctx.fmt("{s}/lf_corpus_vm", .{out_dir});
        const lf_corpus_parsers = ctx.fmt("{s}/lf_corpus_parsers", .{out_dir});

        for ([_][]const u8{ lf_corpus_vm, lf_corpus_parsers }) |dir_path| {
            ctx.recreateDir(dir_path);
            for (corpus_names, corpus_paths.items) |name, src_path| {
                ctx.copyFile(src_path, ctx.fmt("{s}/{s}", .{ dir_path, name }));
            }
        }

        const c_sources = [_][]const u8{
            "src/printf/printf.c",
            "src/printf/scanf.c",
            "src/c_shim.c",
        };
        const max_time_flag = ctx.fmt("-max_total_time={d}", .{libfuzzer_secs});

        {
            var cmd: std.ArrayList([]const u8) = .empty;
            try cmd.appendSlice(alloc, &.{
                lf_cc, "-O1", "-g", "-UNDEBUG", "-fno-omit-frame-pointer",
                "-fsanitize=fuzzer,address,undefined", our_inc_flag,
            });
            try cmd.appendSlice(alloc, &c_sources);
            try cmd.appendSlice(alloc, &.{
                "tests/fuzz/fuzz_diff_vm.c", our_lib,
                "-Wl,--allow-multiple-definition", "-lm",
                "-o", lf_vm,
            });
            ctx.runInherit(cmd.items, null, null, "compile libfuzzer_vm");
            ctx.runInherit(&.{ lf_vm, max_time_flag, "-max_len=4096", lf_corpus_vm }, null, null, "run libfuzzer_vm");
        }

        {
            var cmd: std.ArrayList([]const u8) = .empty;
            try cmd.appendSlice(alloc, &.{
                lf_cc, "-O1", "-g", "-UNDEBUG", "-fno-omit-frame-pointer",
                "-fsanitize=fuzzer,address,undefined", our_inc_flag,
            });
            try cmd.appendSlice(alloc, &c_sources);
            try cmd.appendSlice(alloc, &.{
                "tests/fuzz/fuzz_parsers.c", our_lib,
                "-Wl,--allow-multiple-definition", "-lm",
                "-o", lf_parsers,
            });
            ctx.runInherit(cmd.items, null, null, "compile libfuzzer_parsers");
            ctx.runInherit(&.{ lf_parsers, max_time_flag, "-max_len=4096", lf_corpus_parsers }, null, null, "run libfuzzer_parsers");
        }
        ctx.out("  PASS  libFuzzer runs passed cleanly\n", .{});
    }

    ctx.out("\nAll fuzzing suites passed!\n", .{});
}

fn compileOursBin(
    ctx: *const Context,
    cc: Compiler,
    cflags: []const []const u8,
    extra_defs: []const []const u8,
    inc_flag: []const u8,
    src_path: []const u8,
    lib_path: []const u8,
    out_path: []const u8,
    label: []const u8,
) !void {
    const alloc = ctx.allocator;
    var cmd: std.ArrayList([]const u8) = .empty;
    cc.appendPrefix(alloc, &cmd);
    try cmd.appendSlice(alloc, extra_defs);
    try cmd.appendSlice(alloc, cflags);
    try cmd.appendSlice(alloc, &.{ inc_flag, src_path, lib_path, "-lm", "-o", out_path });
    ctx.runInherit(cmd.items, null, null, label);
}

fn compileRefBin(
    ctx: *const Context,
    ref_cc: Compiler,
    extra_defs: []const []const u8,
    system_ref: bool,
    ref_gmp: RefGmp,
    src_path: []const u8,
    out_path: []const u8,
    label: []const u8,
) !void {
    const alloc = ctx.allocator;
    var cmd: std.ArrayList([]const u8) = .empty;
    ref_cc.appendPrefix(alloc, &cmd);
    try cmd.appendSlice(alloc, extra_defs);
    try cmd.appendSlice(alloc, &.{ "-O2", "-Wall", "-Wextra", "-UNDEBUG" });
    if (system_ref) {
        try cmd.appendSlice(alloc, &.{ src_path, "-lgmp", "-lm", "-o", out_path });
    } else {
        try cmd.appendSlice(alloc, &.{
            ctx.fmt("-I{s}", .{ref_gmp.include}),
            src_path,
            ref_gmp.lib,
            "-lm",
            "-o",
            out_path,
        });
    }
    ctx.runInherit(cmd.items, null, null, label);
}

fn verifyVmDiffOutputs(ctx: *const Context, alloc: std.mem.Allocator, ours_out: []const u8, ref_out: []const u8) void {
    const o_lines = util.splitLines(alloc, ours_out);
    const r_lines = util.splitLines(alloc, ref_out);
    if (o_lines.len != r_lines.len) {
        ctx.reportDiff("fuzz_diff_vm", ours_out, ref_out, 5);
        std.process.exit(1);
    }

    for (o_lines, r_lines, 0..) |ol, rl, line_idx| {
        if (std.mem.eql(u8, ol, rl)) continue;
        var o_it = std.mem.splitScalar(u8, ol, '|');
        var r_it = std.mem.splitScalar(u8, rl, '|');
        while (true) {
            const ot = o_it.next();
            const rt = r_it.next();
            if (ot == null and rt == null) break;
            if (ot == null or rt == null) {
                ctx.err("DIFF MISMATCH in fuzz_diff_vm line {d} (field count mismatch):\n  ours: {s}\n  ref : {s}\n", .{ line_idx + 1, ol, rl });
                std.process.exit(1);
            }
            const of = ot.?;
            const rf = rt.?;
            if (std.mem.eql(u8, of, rf)) continue;
            if (of.len >= 3 and rf.len >= 3 and of[0] == 'F' and rf[0] == 'F' and
                of[1] == rf[1] and of[2] == '=' and rf[2] == '=')
            {
                if (mpfFieldsClose(of[3..], rf[3..])) continue;
            }
            ctx.err("DIFF MISMATCH in fuzz_diff_vm line {d}:\n  ours field: {s}\n  ref  field: {s}\n", .{ line_idx + 1, of, rf });
            std.process.exit(1);
        }
    }
}

const ParsedFloat = struct {
    neg: bool,
    zero: bool,
    top_bits: u128,
    bit_exp: i64,
};

fn parseHexFloat(s: []const u8) ?ParsedFloat {
    const at = std.mem.indexOfScalar(u8, s, '@') orelse return null;
    const mant_raw = s[0..at];
    const exp_digits = std.fmt.parseInt(i64, s[at + 1 ..], 10) catch return null;
    if (mant_raw.len == 0) return .{ .neg = false, .zero = true, .top_bits = 0, .bit_exp = 0 };
    const neg = mant_raw[0] == '-';
    const hex = if (neg) mant_raw[1..] else mant_raw;
    if (hex.len == 0) return .{ .neg = false, .zero = true, .top_bits = 0, .bit_exp = 0 };

    // Normalize up to 24 hex digits (96 bits) into top_bits with bit_exp = exp_digits * 4
    var val: u128 = 0;
    const take: usize = @min(hex.len, @as(usize, 24));
    for (hex[0..take]) |ch| {
        const d = std.fmt.charToDigit(ch, 16) catch return null;
        val = (val << 4) | d;
    }
    if (val == 0) return .{ .neg = false, .zero = true, .top_bits = 0, .bit_exp = 0 };
    const rem_digits: usize = @as(usize, 24) - take;
    const shift_up: u7 = @intCast(rem_digits * 4);
    val <<= shift_up;
    const lz: i64 = @intCast(@clz(val));
    // Shift so MSB is at bit 95 (96-bit normalized mantissa in [2^95, 2^96))
    const norm_shift_i: i64 = @max(@as(i64, 0), lz - 32);
    const norm_shift: u7 = @intCast(norm_shift_i);
    val <<= norm_shift;
    return .{
        .neg = neg,
        .zero = false,
        .top_bits = val,
        .bit_exp = exp_digits * 4 - (lz - 32),
    };
}

fn mpfFieldsClose(ours_s: []const u8, ref_s: []const u8) bool {
    const o = parseHexFloat(ours_s) orelse return false;
    const r = parseHexFloat(ref_s) orelse return false;
    if (o.zero and r.zero) return true;
    if (o.zero != r.zero or o.neg != r.neg) return false;

    const ediff = o.bit_exp - r.bit_exp;
    if (ediff > 1 or ediff < -1) return false;

    var om = o.top_bits;
    var rm = r.top_bits;
    if (ediff == 1) {
        om <<= 1;
    } else if (ediff == -1) {
        rm <<= 1;
    }
    const diff = if (om >= rm) om - rm else rm - om;
    const max_m = @max(om, rm);
    // Require >= 44 bits relative agreement (tolerates guard-limb / 1-ULP rounding differences)
    return diff <= (max_m >> 44);
}

test "parseHexFloat and mpfFieldsClose handle varied mantissa lengths and 1-ULP rounding" {
    try std.testing.expect(mpfFieldsClose("@0", "@0"));
    try std.testing.expect(mpfFieldsClose("-@0", "@0"));
    try std.testing.expect(mpfFieldsClose("7@1", "700000000000000000@1"));
    try std.testing.expect(mpfFieldsClose("1@-1271", "ffffffffffffffff@-1272"));
    try std.testing.expect(mpfFieldsClose("-1c8edcdef69a170e3ffffffffffffffff@4081", "-1c8edcdef69a170e40000000000000000@4081"));
    try std.testing.expect(!mpfFieldsClose("1@1", "1@2"));
    try std.testing.expect(!mpfFieldsClose("-1@1", "1@1"));
}
