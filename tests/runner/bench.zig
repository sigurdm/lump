const std = @import("std");
const util = @import("util.zig");
const Context = util.Context;
const RefGmp = util.RefGmp;

const BenchEntry = struct {
    name: []const u8,
    us: f64,
};

pub fn run(ctx: *const Context, args: []const []const u8) !void {
    const alloc = ctx.allocator;
    var system_ref = false;

    for (args) |arg| {
        if (std.mem.eql(u8, arg, "--system-ref")) {
            system_ref = true;
        } else {
            ctx.fail("Unknown argument: {s}\n", .{arg});
        }
    }

    const ref_gmp = RefGmp.init(ctx);
    if (!system_ref) ref_gmp.verify(ctx);

    ctx.out("Building ReleaseFast library...\n", .{});
    ctx.runSilent(&.{ ctx.zig, "build", "-Doptimize=ReleaseFast" }, null, null, "zig build -Doptimize=ReleaseFast");

    const out_dir = "build/bench";
    ctx.ensureDir(out_dir);
    const ours_bin = ctx.fmt("{s}/bench_ours", .{out_dir});
    const ref_bin = ctx.fmt("{s}/bench_ref", .{out_dir});

    ctx.runSilent(&.{
        ctx.zig, "cc", "-O3", "-Wall", "-Wextra",
        "-Izig-out/include", "bench/bench.c", "zig-out/lib/libgmp.a",
        "-o", ours_bin,
    }, null, null, "compile bench (ours)");

    if (system_ref) {
        ctx.runSilent(&.{
            "gcc", "-O3", "-Wall", "-Wextra",
            "bench/bench.c", "-lgmp",
            "-o", ref_bin,
        }, null, null, "compile bench (ref)");
    } else {
        ctx.runSilent(&.{
            ctx.zig, "cc", "-O3", "-Wall", "-Wextra",
            ctx.fmt("-I{s}", .{ref_gmp.include}), "bench/bench.c", ref_gmp.lib,
            "-o", ref_bin,
        }, null, null, "compile bench (ref)");
    }

    ctx.out("Running benchmarks (ours ReleaseFast vs refgmp)...\n", .{});
    const ours_raw = ctx.runCapture(&.{ours_bin}, null, null, "run bench_ours");
    const ref_raw = ctx.runCapture(&.{ref_bin}, null, null, "run bench_ref");

    const ours_entries = parseBenchOutput(alloc, ours_raw);
    const ref_entries = parseBenchOutput(alloc, ref_raw);

    ctx.out("\n{s: <20} {s: >12} {s: >12} {s: >12}\n", .{ "Benchmark", "Ours (us)", "Ref (us)", "Ratio (O/R)" });
    ctx.out("{s} {s} {s} {s}\n", .{ "--------------------", "------------", "------------", "------------" });

    var mul_8k: ?f64 = null;
    var mul_32k: ?f64 = null;

    for (ours_entries) |e| {
        const r = findBench(ref_entries, e.name) orelse 0.0;
        const ratio = if (r > 0.0) e.us / r else 0.0;
        const ours_s = ctx.fmt("{d:.2}", .{e.us});
        const ref_s = ctx.fmt("{d:.2}", .{r});
        const ratio_s = ctx.fmt("{d:.2}x", .{ratio});
        ctx.out("{s: <20} {s: >12} {s: >12} {s: >12}\n", .{ e.name, ours_s, ref_s, ratio_s });
        if (std.mem.eql(u8, e.name, "mul_8192")) mul_8k = e.us;
        if (std.mem.eql(u8, e.name, "mul_32768")) mul_32k = e.us;
    }

    // Verify sub-quadratic scaling in NTT regime: 32768 / 8192 (4x size) should be << 16x
    if (mul_8k != null and mul_32k != null and mul_8k.? > 0.0) {
        const factor = mul_32k.? / mul_8k.?;
        ctx.out(
            "\nSub-quadratic mul check (NTT): 32768/8192 limbs (4x size) time factor = {d:.2}x (O(n^2) would be ~16x)\n",
            .{factor},
        );
        if (factor > 8.0) {
            ctx.fail("FAIL: mul scaling appears quadratic ({d:.2})\n", .{factor});
        }
    }
}

fn parseBenchOutput(alloc: std.mem.Allocator, txt: []const u8) []const BenchEntry {
    var list: std.ArrayList(BenchEntry) = .empty;
    for (util.splitLines(alloc, txt)) |line| {
        var it = std.mem.tokenizeAny(u8, line, " \t");
        const k = it.next() orelse continue;
        const v_str = it.next() orelse continue;
        if (it.next() != null) continue;
        const v = std.fmt.parseFloat(f64, v_str) catch continue;
        list.append(alloc, .{ .name = k, .us = v }) catch @panic("OOM");
    }
    return list.items;
}

fn findBench(entries: []const BenchEntry, name: []const u8) ?f64 {
    for (entries) |e| {
        if (std.mem.eql(u8, e.name, name)) return e.us;
    }
    return null;
}
