const std = @import("std");
const util = @import("util.zig");
const Context = util.Context;
const Compiler = util.Compiler;
const RefGmp = util.RefGmp;

pub fn run(ctx: *const Context, args: []const []const u8) !void {
    const alloc = ctx.allocator;
    var cc_override: ?[]const u8 = null;
    var cxx_override: ?[]const u8 = null;
    var system_ref = false;
    var run_tsan = false;

    for (args) |arg| {
        if (util.parseFlagValue(arg, "--cc=")) |v| {
            cc_override = v;
        } else if (util.parseFlagValue(arg, "--cxx=")) |v| {
            cxx_override = v;
        } else if (std.mem.eql(u8, arg, "--system-ref")) {
            system_ref = true;
        } else if (std.mem.eql(u8, arg, "--tsan")) {
            run_tsan = true;
        } else {
            ctx.fail("Unknown argument: {s}\n", .{arg});
        }
    }

    const cc = Compiler.c(ctx, cc_override);
    const cxx = Compiler.cxx(ctx, cxx_override);

    const ref_gmp = RefGmp.init(ctx);
    if (!system_ref) ref_gmp.verify(ctx);

    const out_dir = "build/hardening";
    ctx.ensureDir(out_dir);

    ctx.out("=== 1. Building and running Zig unit tests with -Dsanitize-c=true ===\n", .{});
    ctx.runInherit(&.{ ctx.zig, "build", "-Dsanitize-c=true" }, null, null, "zig build -Dsanitize-c=true");
    ctx.runInherit(&.{ ctx.zig, "build", "test", "-Dsanitize-c=true", "--summary", "all" }, null, null, "zig build test -Dsanitize-c=true");

    const our_inc_flag = "-Izig-out/include";
    const our_lib = "zig-out/lib/libgmp.a";
    const our_xx_lib = "zig-out/lib/libgmpxx.a";

    ctx.out("\n=== 2. Running ASan + UBSan suite (allocator contract, aliasing, threads, printf/scanf, gmpxx) ===\n", .{});

    const CSuite = struct {
        name: []const u8,
        src: []const u8,
        extra_libs: []const []const u8,
    };
    const asan_c_suites = [_]CSuite{
        .{ .name = "test_allocator_contract", .src = "tests/hardening/test_allocator_contract.c", .extra_libs = &.{} },
        .{ .name = "test_aliasing_asan", .src = "tests/hardening/test_aliasing.c", .extra_libs = &.{} },
        .{ .name = "test_threads_asan", .src = "tests/hardening/test_threads.c", .extra_libs = &.{"-lpthread"} },
        .{ .name = "test_printf_scanf_asan", .src = "tests/diff/test_printf_scanf.c", .extra_libs = &.{} },
        .{ .name = "test_printf_scanf_ext_asan", .src = "tests/hardening/test_printf_scanf_ext.c", .extra_libs = &.{} },
    };

    for (asan_c_suites) |suite| {
        const bin = ctx.fmt("{s}/{s}", .{ out_dir, suite.name });
        var cmd: std.ArrayList([]const u8) = .empty;
        cc.appendPrefix(alloc, &cmd);
        try cmd.appendSlice(alloc, &.{
            "-O1", "-g", "-Wall", "-Wextra", "-UNDEBUG",
            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            our_inc_flag, suite.src, our_lib, "-lm",
        });
        try cmd.appendSlice(alloc, suite.extra_libs);
        try cmd.appendSlice(alloc, &.{ "-o", bin });
        ctx.runInherit(cmd.items, null, null, ctx.fmt("compile {s}", .{suite.name}));
        ctx.runInherit(&.{bin}, null, null, ctx.fmt("run {s}", .{suite.name}));
        ctx.out("  PASS  {s}\n", .{suite.name});
    }

    const asan_cxx_suites = [_][2][]const u8{
        .{ "test_gmpxx_asan", "tests/diff/test_gmpxx.cpp" },
        .{ "test_gmpxx_streams_asan", "tests/diff/test_gmpxx_streams.cpp" },
    };
    for (asan_cxx_suites) |suite| {
        const name = suite[0];
        const src = suite[1];
        const bin = ctx.fmt("{s}/{s}", .{ out_dir, name });
        var cmd: std.ArrayList([]const u8) = .empty;
        cxx.appendPrefix(alloc, &cmd);
        try cmd.appendSlice(alloc, &.{
            "-std=c++17", "-O1", "-g", "-Wall", "-Wextra", "-UNDEBUG",
            "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
            our_inc_flag, src, our_xx_lib, our_lib, "-lm",
            "-o", bin,
        });
        ctx.runInherit(cmd.items, null, null, ctx.fmt("compile {s}", .{name}));
        ctx.runInherit(&.{bin}, null, null, ctx.fmt("run {s}", .{name}));
        ctx.out("  PASS  {s}\n", .{name});
    }

    ctx.out("\n=== 3. Differential check of aliasing matrix vs reference GMP ===\n", .{});
    const alias_ref_bin = ctx.fmt("{s}/test_aliasing_ref", .{out_dir});
    const ref_cc = if (system_ref) Compiler.c(ctx, cc_override orelse "gcc") else cc;
    var ref_cmd: std.ArrayList([]const u8) = .empty;
    ref_cc.appendPrefix(alloc, &ref_cmd);
    try ref_cmd.appendSlice(alloc, &.{ "-O2", "-Wall", "-Wextra", "-UNDEBUG" });
    if (system_ref) {
        try ref_cmd.appendSlice(alloc, &.{ "tests/hardening/test_aliasing.c", "-lgmp", "-lm", "-o", alias_ref_bin });
    } else {
        try ref_cmd.appendSlice(alloc, &.{
            ctx.fmt("-I{s}", .{ref_gmp.include}),
            "tests/hardening/test_aliasing.c",
            ref_gmp.lib,
            "-lm",
            "-o",
            alias_ref_bin,
        });
    }
    ctx.runInherit(ref_cmd.items, null, null, "compile test_aliasing (ref)");

    const ours_out = ctx.runCapture(&.{ctx.fmt("{s}/test_aliasing_asan", .{out_dir})}, null, null, "run test_aliasing (ours)");
    const ref_out = ctx.runCapture(&.{alias_ref_bin}, null, null, "run test_aliasing (ref)");
    if (!std.mem.eql(u8, ours_out, ref_out)) {
        ctx.err("FAIL: test_aliasing output differed from reference GMP!\n--- ours ---\n{s}\n--- ref ---\n{s}\n", .{ ours_out, ref_out });
        std.process.exit(1);
    }
    const lines = util.countLines(alloc, ours_out);
    ctx.out("  PASS  test_aliasing matched reference GMP ({d} lines)\n", .{lines});

    if (run_tsan) {
        ctx.out("\n=== 4. ThreadSanitizer (-Dtsan=true) multi-threaded race check ===\n", .{});
        ctx.runInherit(&.{ ctx.zig, "build", "-Dtsan=true" }, null, null, "zig build -Dtsan=true");
        ctx.runInherit(&.{ ctx.zig, "build", "test", "-Dtsan=true", "--summary", "all" }, null, null, "zig build test -Dtsan=true");
        const tsan_bin = ctx.fmt("{s}/test_threads_tsan", .{out_dir});
        var tsan_cmd: std.ArrayList([]const u8) = .empty;
        cc.appendPrefix(alloc, &tsan_cmd);
        try tsan_cmd.appendSlice(alloc, &.{
            "-O1", "-g", "-Wall", "-Wextra", "-UNDEBUG",
            "-fsanitize=thread",
            our_inc_flag, "tests/hardening/test_threads.c", our_lib, "-lm", "-lpthread",
            "-o", tsan_bin,
        });
        ctx.runInherit(tsan_cmd.items, null, null, "compile test_threads_tsan");
        ctx.runInherit(&.{tsan_bin}, null, null, "run test_threads_tsan");
        ctx.out("  PASS  test_threads_tsan\n", .{});
    }

    ctx.out("\nAll hardening checks passed!\n", .{});
}
