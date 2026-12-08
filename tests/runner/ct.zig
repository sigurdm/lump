const std = @import("std");
const builtin = @import("builtin");
const util = @import("util.zig");
const Context = util.Context;
const Compiler = util.Compiler;

pub fn run(ctx: *const Context, args: []const []const u8) !void {
    const alloc = ctx.allocator;
    var cc_override: ?[]const u8 = null;
    var require_valgrind = false;

    for (args) |arg| {
        if (util.parseFlagValue(arg, "--cc=")) |v| {
            cc_override = v;
        } else if (std.mem.eql(u8, arg, "--require-valgrind")) {
            require_valgrind = true;
        } else {
            ctx.fail("Unknown argument: {s}\n", .{arg});
        }
    }

    const cc = Compiler.c(ctx, cc_override);
    const out_dir = "build/ct";
    ctx.ensureDir(out_dir);

    ctx.out("=== 1. Building ReleaseFast libgmp for constant-time verification ===\n", .{});
    if (builtin.cpu.arch == .x86_64) {
        // Use baseline x86_64 (+ runtime CPUID BMI2/ADX object) so Valgrind's
        // instruction decoder never hits SIGILL on AVX-512 CI runners.
        ctx.runInherit(
            &.{ ctx.zig, "build", "-Doptimize=ReleaseFast", "-Dcpu=x86_64" },
            null,
            null,
            "zig build -Doptimize=ReleaseFast -Dcpu=x86_64",
        );
    } else {
        ctx.runInherit(&.{ ctx.zig, "build", "-Doptimize=ReleaseFast" }, null, null, "zig build -Doptimize=ReleaseFast");
    }

    const our_inc_flag = "-Izig-out/include";
    const our_lib = "zig-out/lib/libgmp.a";

    ctx.out("\n=== 2. Valgrind CTgrind / secret-taint verification ===\n", .{});
    const vg_bin = ctx.fmt("{s}/test_ct_valgrind", .{out_dir});
    {
        var cmd: std.ArrayList([]const u8) = .empty;
        cc.appendPrefix(alloc, &cmd);
        try cmd.appendSlice(alloc, &.{ "-O2", "-g", "-Wall", "-Wextra", "-UNDEBUG" });
        if (require_valgrind) try cmd.append(alloc, "-DREQUIRE_VALGRIND");
        try cmd.appendSlice(alloc, &.{ our_inc_flag, "tests/ct/test_ct_valgrind.c", our_lib, "-lm", "-o", vg_bin });
        ctx.runInherit(cmd.items, null, null, "compile test_ct_valgrind");
    }

    if (ctx.which("valgrind", null)) |valgrind_exe| {
        ctx.runInherit(
            &.{ valgrind_exe, "--tool=memcheck", "--error-exitcode=1", "--track-origins=yes", "-q", vg_bin },
            null,
            null,
            "valgrind CTgrind Memcheck",
        );
        ctx.out("  PASS  Valgrind CTgrind passed with zero secret branches/addresses\n", .{});
    } else if (require_valgrind) {
        ctx.fail("FAIL: --require-valgrind specified but valgrind was not found on PATH\n", .{});
    } else {
        ctx.out("Note: valgrind not installed on host; running test_ct_valgrind functionally\n", .{});
        ctx.runInherit(&.{vg_bin}, null, null, "test_ct_valgrind (functional)");
    }

    ctx.out("\n=== 3. Dudect statistical timing Welch t-test (ReleaseFast) ===\n", .{});
    const du_bin = ctx.fmt("{s}/test_ct_dudect", .{out_dir});
    {
        var cmd: std.ArrayList([]const u8) = .empty;
        cc.appendPrefix(alloc, &cmd);
        try cmd.appendSlice(alloc, &.{
            "-O2", "-Wall", "-Wextra", "-UNDEBUG",
            our_inc_flag, "tests/ct/test_ct_dudect.c", our_lib, "-lm",
            "-o", du_bin,
        });
        ctx.runInherit(cmd.items, null, null, "compile test_ct_dudect");
    }
    ctx.runInherit(&.{du_bin}, null, null, "run test_ct_dudect");

    ctx.out("\nAll constant-time checks passed!\n", .{});
}
