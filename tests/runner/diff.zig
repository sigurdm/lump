const std = @import("std");
const util = @import("util.zig");
const Context = util.Context;
const Compiler = util.Compiler;
const RefGmp = util.RefGmp;

pub fn run(ctx: *const Context, args: []const []const u8) !void {
    const alloc = ctx.allocator;
    var opt_label: []const u8 = "default";
    var cc_override: ?[]const u8 = null;
    var cxx_override: ?[]const u8 = null;
    var system_ref = false;
    var diff_cxx_streams = false;

    for (args) |arg| {
        if (util.parseFlagValue(arg, "--optimize=")) |v| {
            opt_label = v;
        } else if (util.parseFlagValue(arg, "--cc=")) |v| {
            cc_override = v;
        } else if (util.parseFlagValue(arg, "--cxx=")) |v| {
            cxx_override = v;
        } else if (std.mem.eql(u8, arg, "--system-ref")) {
            system_ref = true;
        } else if (std.mem.eql(u8, arg, "--diff-cxx-streams")) {
            diff_cxx_streams = true;
        } else {
            ctx.fail("Unknown argument: {s}\n", .{arg});
        }
    }

    const our_include = "zig-out/include";
    const our_static_lib = "zig-out/lib/libgmp.a";
    const our_static_xx_lib = "zig-out/lib/libgmpxx.a";
    const our_lib_dir = "zig-out/lib";

    if (!ctx.fileExists(our_static_lib) or
        !ctx.fileExists(our_static_xx_lib) or
        !ctx.fileExists("zig-out/include/gmp.h") or
        !ctx.fileExists("zig-out/include/gmpxx.h"))
    {
        ctx.fail("Missing zig-out GMP/GMPXX artifacts. Run `zig build` first.\n", .{});
    }

    const ref_gmp = RefGmp.init(ctx);
    if (!system_ref) ref_gmp.verify(ctx);

    const cc = Compiler.c(ctx, cc_override);
    const cxx = Compiler.cxx(ctx, cxx_override);

    const out_dir = "build/diff";
    ctx.ensureDir(out_dir);

    const all_files = ctx.listFilesSorted("tests/diff");
    var test_files: std.ArrayList([]const u8) = .empty;
    for (all_files) |name| {
        if (!std.mem.startsWith(u8, name, "test_")) continue;
        if (!std.mem.endsWith(u8, name, ".c") and !std.mem.endsWith(u8, name, ".cpp")) continue;
        if (std.mem.eql(u8, name, "test_gmpxx_streams.cpp")) continue;
        if (std.mem.eql(u8, name, "test_gmpxx_streams_diff.cpp") and !diff_cxx_streams) continue;
        try test_files.append(alloc, name);
    }

    if (test_files.items.len == 0) {
        ctx.fail("No tests/diff/test_*.{{c,cpp}} files found.\n", .{});
    }

    ctx.out("=== Differential test run ({s}): {d} suites ===\n", .{ opt_label, test_files.items.len });

    const rpath_flag = ctx.fmt("-Wl,-rpath,{s}/{s}", .{ ctx.cwd, our_lib_dir });
    const our_inc_flag = ctx.fmt("-I{s}", .{our_include});
    const ref_inc_flag = ctx.fmt("-I{s}", .{ref_gmp.include});
    const our_lib_flag = ctx.fmt("-L{s}", .{our_lib_dir});

    var passed: usize = 0;
    for (test_files.items) |base_name| {
        const is_cpp = std.mem.endsWith(u8, base_name, ".cpp");
        const stem = if (is_cpp) base_name[0 .. base_name.len - 4] else base_name[0 .. base_name.len - 2];
        const src_path = ctx.fmt("tests/diff/{s}", .{base_name});
        const ours_bin = ctx.fmt("{s}/{s}_ours", .{ out_dir, stem });
        const ref_bin = ctx.fmt("{s}/{s}_ref", .{ out_dir, stem });

        if (is_cpp) {
            var ours_cmd: std.ArrayList([]const u8) = .empty;
            cxx.appendPrefix(alloc, &ours_cmd);
            try ours_cmd.appendSlice(alloc, &.{
                "-std=c++17", "-O2", "-Wall", "-Wextra",
                our_inc_flag, src_path, our_static_xx_lib, our_static_lib, "-lm",
                "-o", ours_bin,
            });
            ctx.runSilent(ours_cmd.items, null, null, ctx.fmt("compile {s} (ours static C++17)", .{stem}));

            var ref_cmd: std.ArrayList([]const u8) = .empty;
            cxx.appendPrefix(alloc, &ref_cmd);
            try ref_cmd.appendSlice(alloc, &.{ "-std=c++17", "-O2", "-Wall", "-Wextra" });
            if (system_ref) {
                try ref_cmd.appendSlice(alloc, &.{ src_path, "-lgmpxx", "-lgmp", "-lm", "-o", ref_bin });
            } else {
                try ref_cmd.appendSlice(alloc, &.{ ref_inc_flag, src_path, ref_gmp.xx_lib, ref_gmp.lib, "-lm", "-o", ref_bin });
            }
            ctx.runSilent(ref_cmd.items, null, null, ctx.fmt("compile {s} (ref static C++17)", .{stem}));
        } else {
            var ours_cmd: std.ArrayList([]const u8) = .empty;
            cc.appendPrefix(alloc, &ours_cmd);
            try ours_cmd.appendSlice(alloc, &.{
                "-O2", "-Wall", "-Wextra",
                our_inc_flag, src_path, our_static_lib, "-lm",
                "-o", ours_bin,
            });
            ctx.runSilent(ours_cmd.items, null, null, ctx.fmt("compile {s} (ours static)", .{stem}));

            var ref_cmd: std.ArrayList([]const u8) = .empty;
            cc.appendPrefix(alloc, &ref_cmd);
            try ref_cmd.appendSlice(alloc, &.{ "-O2", "-Wall", "-Wextra" });
            if (system_ref) {
                try ref_cmd.appendSlice(alloc, &.{ src_path, "-lgmp", "-lm", "-o", ref_bin });
            } else {
                try ref_cmd.appendSlice(alloc, &.{ ref_inc_flag, src_path, ref_gmp.lib, "-lm", "-o", ref_bin });
            }
            ctx.runSilent(ref_cmd.items, null, null, ctx.fmt("compile {s} (ref static)", .{stem}));
        }

        const ours_out = ctx.runCapture(&.{ours_bin}, null, null, ctx.fmt("{s} (ours)", .{stem}));
        const ref_out = ctx.runCapture(&.{ref_bin}, null, null, ctx.fmt("{s} (ref)", .{stem}));

        if (!std.mem.eql(u8, ours_out, ref_out)) {
            ctx.reportDiff(stem, ours_out, ref_out, 10);
            std.process.exit(1);
        }

        const line_count = util.countLines(alloc, ours_out);
        ctx.out("  PASS  {s} ({d} output lines matched)\n", .{ stem, line_count });
        passed += 1;
    }

    // Shared library link & runtime check on test_mpn_basic.c
    if (ctx.fileExists("tests/diff/test_mpn_basic.c")) {
        const shared_bin = ctx.fmt("{s}/test_mpn_basic_shared", .{out_dir});
        var cmd: std.ArrayList([]const u8) = .empty;
        cc.appendPrefix(alloc, &cmd);
        try cmd.appendSlice(alloc, &.{
            "-O2", "-Wall", "-Wextra", our_inc_flag,
            "tests/diff/test_mpn_basic.c",
            our_lib_flag, rpath_flag, "-lgmp", "-lm",
            "-o", shared_bin,
        });
        ctx.runSilent(cmd.items, null, null, "compile test_mpn_basic (ours shared)");

        const shared_out = ctx.runCapture(&.{shared_bin}, null, null, "test_mpn_basic (shared)");
        const ref_out = ctx.runCapture(&.{ctx.fmt("{s}/test_mpn_basic_ref", .{out_dir})}, null, null, "test_mpn_basic (ref)");
        if (!std.mem.eql(u8, shared_out, ref_out)) {
            ctx.reportDiff("test_mpn_basic_shared", shared_out, ref_out, 10);
            std.process.exit(1);
        }
        ctx.out("  PASS  test_mpn_basic (shared libgmp.so)\n", .{});
    }

    // Shared C++ library + C++11/C++20 checks on test_gmpxx.cpp
    if (ctx.fileExists("tests/diff/test_gmpxx.cpp")) {
        const ref_xx_out = ctx.runCapture(&.{ctx.fmt("{s}/test_gmpxx_ref", .{out_dir})}, null, null, "test_gmpxx (ref)");

        const shared_xx_bin = ctx.fmt("{s}/test_gmpxx_shared", .{out_dir});
        var shared_cmd: std.ArrayList([]const u8) = .empty;
        cxx.appendPrefix(alloc, &shared_cmd);
        try shared_cmd.appendSlice(alloc, &.{
            "-std=c++17", "-O2", "-Wall", "-Wextra", our_inc_flag,
            "tests/diff/test_gmpxx.cpp",
            our_lib_flag, rpath_flag, "-lgmpxx", "-lgmp", "-lm",
            "-o", shared_xx_bin,
        });
        ctx.runSilent(shared_cmd.items, null, null, "compile test_gmpxx (ours shared)");
        const shared_xx_out = ctx.runCapture(&.{shared_xx_bin}, null, null, "test_gmpxx (shared)");
        if (!std.mem.eql(u8, shared_xx_out, ref_xx_out)) {
            ctx.reportDiff("test_gmpxx_shared", shared_xx_out, ref_xx_out, 10);
            std.process.exit(1);
        }
        ctx.out("  PASS  test_gmpxx (header-only <gmpxx.h> + libgmpxx.a + shared libgmp.so)\n", .{});

        for ([_][2][]const u8{
            .{ "-std=c++11", "std_c++11" },
            .{ "-std=c++20", "std_c++20" },
        }) |pair| {
            const std_flag = pair[0];
            const tag = pair[1];
            const std_bin = ctx.fmt("{s}/test_gmpxx_{s}", .{ out_dir, tag });
            var std_cmd: std.ArrayList([]const u8) = .empty;
            cxx.appendPrefix(alloc, &std_cmd);
            try std_cmd.appendSlice(alloc, &.{
                std_flag, "-O2", "-Wall", "-Wextra", our_inc_flag,
                "tests/diff/test_gmpxx.cpp", our_static_xx_lib, our_static_lib, "-lm",
                "-o", std_bin,
            });
            ctx.runSilent(std_cmd.items, null, null, ctx.fmt("compile test_gmpxx (ours {s})", .{std_flag}));
            const std_out = ctx.runCapture(&.{std_bin}, null, null, ctx.fmt("test_gmpxx ({s})", .{std_flag}));
            if (!std.mem.eql(u8, std_out, ref_xx_out)) {
                ctx.reportDiff(ctx.fmt("test_gmpxx ({s})", .{std_flag}), std_out, ref_xx_out, 10);
                std.process.exit(1);
            }
            ctx.out("  PASS  test_gmpxx ({s})\n", .{std_flag});
        }
    }

    // Self-checking C++ stream & expression superset tests
    if (ctx.fileExists("tests/diff/test_gmpxx_streams.cpp")) {
        for ([_][2][]const u8{
            .{ "-std=c++11", "std_c++11" },
            .{ "-std=c++17", "std_c++17" },
            .{ "-std=c++20", "std_c++20" },
        }) |pair| {
            const std_flag = pair[0];
            const tag = pair[1];
            const bin = ctx.fmt("{s}/test_gmpxx_streams_{s}", .{ out_dir, tag });
            var cmd: std.ArrayList([]const u8) = .empty;
            cxx.appendPrefix(alloc, &cmd);
            try cmd.appendSlice(alloc, &.{
                std_flag, "-O2", "-Wall", "-Wextra", our_inc_flag,
                "tests/diff/test_gmpxx_streams.cpp", our_static_xx_lib, our_static_lib, "-lm",
                "-o", bin,
            });
            ctx.runSilent(cmd.items, null, null, ctx.fmt("compile test_gmpxx_streams ({s} static)", .{std_flag}));
            ctx.runSilent(&.{bin}, null, null, ctx.fmt("test_gmpxx_streams ({s} static)", .{std_flag}));
        }

        const shared_streams_bin = ctx.fmt("{s}/test_gmpxx_streams_shared", .{out_dir});
        var scmd: std.ArrayList([]const u8) = .empty;
        cxx.appendPrefix(alloc, &scmd);
        try scmd.appendSlice(alloc, &.{
            "-std=c++17", "-O2", "-Wall", "-Wextra", our_inc_flag,
            "tests/diff/test_gmpxx_streams.cpp",
            our_lib_flag, rpath_flag, "-lgmpxx", "-lgmp", "-lm",
            "-o", shared_streams_bin,
        });
        ctx.runSilent(scmd.items, null, null, "compile test_gmpxx_streams (shared)");
        ctx.runSilent(&.{shared_streams_bin}, null, null, "test_gmpxx_streams (shared)");
        ctx.out("  PASS  test_gmpxx_streams (C++11/17/20 static + shared)\n", .{});
    }

    // Dual symbol probe (__gmp* and public names) against our libgmp.a
    const probe_bin = ctx.fmt("{s}/dual_probe", .{out_dir});
    var probe_cmd: std.ArrayList([]const u8) = .empty;
    cc.appendPrefix(alloc, &probe_cmd);
    try probe_cmd.appendSlice(alloc, &.{
        "-O2", "-Wall", "-Wextra",
        "tests/diff/dual_probe.c", our_static_lib, "-lm",
        "-o", probe_bin,
    });
    ctx.runSilent(probe_cmd.items, null, null, "compile dual_probe");
    ctx.runSilent(&.{probe_bin}, null, null, "dual_probe");
    ctx.out("  PASS  dual symbol ABI probe (public + __gmp* symbols)\n", .{});

    ctx.out("All {d} differential suites + shared + dual-symbol checks passed!\n", .{passed});
}
