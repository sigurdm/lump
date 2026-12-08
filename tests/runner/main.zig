//! Unified host test & benchmark runner for `lump`.
//!
//! Invoked via `zig build <subcommand> -- [args...]`:
//!   check | diff | hardening | fuzz | ct | coverage | dropin | consumers | bench

const std = @import("std");
const util = @import("util.zig");
const diff = @import("diff.zig");
const hardening = @import("hardening.zig");
const fuzz = @import("fuzz.zig");
const ct = @import("ct.zig");
const coverage = @import("coverage.zig");
const dropin = @import("dropin.zig");
const consumers = @import("consumers.zig");
const bench = @import("bench.zig");

pub fn main(init: std.process.Init) !void {
    const ctx = try util.Context.init(init);
    const alloc = ctx.allocator;

    var arg_it = try init.minimal.args.iterateAllocator(alloc);
    defer arg_it.deinit();

    _ = arg_it.skip(); // argv[0]
    const subcmd = arg_it.next() orelse {
        usage(&ctx);
        std.process.exit(1);
    };

    var rest: std.ArrayList([]const u8) = .empty;
    while (arg_it.next()) |arg| {
        try rest.append(alloc, try alloc.dupe(u8, arg));
    }

    if (std.mem.eql(u8, subcmd, "check")) {
        try runCheck(&ctx, rest.items);
    } else if (std.mem.eql(u8, subcmd, "diff")) {
        try diff.run(&ctx, rest.items);
    } else if (std.mem.eql(u8, subcmd, "hardening")) {
        try hardening.run(&ctx, rest.items);
    } else if (std.mem.eql(u8, subcmd, "fuzz")) {
        try fuzz.run(&ctx, rest.items);
    } else if (std.mem.eql(u8, subcmd, "ct")) {
        try ct.run(&ctx, rest.items);
    } else if (std.mem.eql(u8, subcmd, "coverage")) {
        try coverage.run(&ctx, rest.items);
    } else if (std.mem.eql(u8, subcmd, "dropin")) {
        try dropin.run(&ctx, rest.items);
    } else if (std.mem.eql(u8, subcmd, "consumers")) {
        try consumers.run(&ctx, rest.items);
    } else if (std.mem.eql(u8, subcmd, "bench")) {
        try bench.run(&ctx, rest.items);
    } else if (std.mem.eql(u8, subcmd, "-h") or std.mem.eql(u8, subcmd, "--help")) {
        usage(&ctx);
    } else {
        ctx.err("Unknown subcommand: {s}\n", .{subcmd});
        usage(&ctx);
        std.process.exit(1);
    }
}

fn runCheck(ctx: *const util.Context, extra_diff_args: []const []const u8) !void {
    const alloc = ctx.allocator;
    inline for (.{ "Debug", "ReleaseFast" }) |mode| {
        ctx.out("=== check ({s}): zig build + test + diff ===\n", .{mode});
        ctx.runInherit(&.{ ctx.zig, "build", "-Doptimize=" ++ mode }, null, null, "zig build (" ++ mode ++ ")");
        ctx.runInherit(&.{ ctx.zig, "build", "test", "-Doptimize=" ++ mode }, null, null, "zig build test (" ++ mode ++ ")");

        var diff_args: std.ArrayList([]const u8) = .empty;
        try diff_args.append(alloc, "--optimize=" ++ mode);
        try diff_args.appendSlice(alloc, extra_diff_args);
        try diff.run(ctx, diff_args.items);
    }
}

fn usage(ctx: *const util.Context) void {
    ctx.err(
        \\Usage: lump-runner <subcommand> [options...]
        \\
        \\Subcommands:
        \\  check      Debug and ReleaseFast unit + differential test suites
        \\  diff       Differential C/C++ test suite vs reference GMP
        \\  hardening  Sanitizer (ASan/UBSan/TSan), allocator, aliasing & thread checks
        \\  fuzz       Zig native fuzzing, differential VM, parser & libFuzzer suites
        \\  ct         Constant-time verification (Valgrind CTgrind + Dudect)
        \\  coverage   Branch-edge differential tests, llvm-cov & kcov coverage
        \\  dropin     Staged install + pkg-config + C/C++ shared drop-in check
        \\  consumers  Build & test Nettle, MPFR, MPC, and FLINT against lump
        \\  bench      Benchmark comparison vs reference GMP
        \\
    , .{});
}
