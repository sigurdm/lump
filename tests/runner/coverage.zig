const std = @import("std");
const Io = std.Io;
const Dir = Io.Dir;
const util = @import("util.zig");
const Context = util.Context;
const Compiler = util.Compiler;
const RefGmp = util.RefGmp;

pub fn run(ctx: *const Context, args: []const []const u8) !void {
    const alloc = ctx.allocator;
    var cc_override: ?[]const u8 = null;
    var cxx_override: ?[]const u8 = null;
    var system_ref = false;
    var require_tools = false;
    var min_kcov: f64 = 70.0;

    for (args) |arg| {
        if (util.parseFlagValue(arg, "--cc=")) |v| {
            cc_override = v;
        } else if (util.parseFlagValue(arg, "--cxx=")) |v| {
            cxx_override = v;
        } else if (std.mem.eql(u8, arg, "--system-ref")) {
            system_ref = true;
        } else if (std.mem.eql(u8, arg, "--require-tools")) {
            require_tools = true;
        } else if (util.parseFlagValue(arg, "--min-kcov=")) |v| {
            min_kcov = std.fmt.parseFloat(f64, v) catch ctx.fail("Invalid --min-kcov={s}\n", .{v});
        } else {
            ctx.fail("Unknown argument: {s}\n", .{arg});
        }
    }

    const cc = Compiler.c(ctx, cc_override);
    const ref_gmp = RefGmp.init(ctx);
    if (!system_ref) ref_gmp.verify(ctx);

    const out_dir = "build/coverage";
    ctx.ensureDir(out_dir);

    ctx.out("=== 1. Building Debug libgmp + libgmpxx (-Duse-llvm=true for full DWARF/kcov) ===\n", .{});
    ctx.runInherit(&.{ ctx.zig, "build", "-Duse-llvm=true" }, null, null, "zig build -Duse-llvm=true");

    const our_inc_flag = "-Izig-out/include";
    const our_lib = "zig-out/lib/libgmp.a";
    const our_xx_lib = "zig-out/lib/libgmpxx.a";

    ctx.out("\n=== 2. Differential Branch-Edge Suite (test_branch_edges.c vs reference GMP) ===\n", .{});
    const edge_ours = ctx.fmt("{s}/test_branch_edges_ours", .{out_dir});
    const edge_ref = ctx.fmt("{s}/test_branch_edges_ref", .{out_dir});

    {
        var cmd: std.ArrayList([]const u8) = .empty;
        cc.appendPrefix(alloc, &cmd);
        try cmd.appendSlice(alloc, &.{
            "-O1", "-g", "-Wall", "-Wextra", "-UNDEBUG",
            our_inc_flag, "tests/coverage/test_branch_edges.c", our_lib, "-lm",
            "-o", edge_ours,
        });
        ctx.runInherit(cmd.items, null, null, "compile test_branch_edges (ours)");
    }

    {
        const ref_cc = if (system_ref) Compiler.c(ctx, cc_override orelse "gcc") else cc;
        var cmd: std.ArrayList([]const u8) = .empty;
        ref_cc.appendPrefix(alloc, &cmd);
        try cmd.appendSlice(alloc, &.{ "-O1", "-Wall", "-Wextra", "-UNDEBUG" });
        if (system_ref) {
            try cmd.appendSlice(alloc, &.{ "tests/coverage/test_branch_edges.c", "-lgmp", "-lm", "-o", edge_ref });
        } else {
            try cmd.appendSlice(alloc, &.{
                ctx.fmt("-I{s}", .{ref_gmp.include}),
                "tests/coverage/test_branch_edges.c",
                ref_gmp.lib,
                "-lm",
                "-o",
                edge_ref,
            });
        }
        ctx.runInherit(cmd.items, null, null, "compile test_branch_edges (ref)");
    }

    const ours_out = ctx.runCapture(&.{edge_ours}, null, null, "run test_branch_edges (ours)");
    const ref_out = ctx.runCapture(&.{edge_ref}, null, null, "run test_branch_edges (ref)");
    if (!std.mem.eql(u8, ours_out, ref_out)) {
        ctx.reportDiff("test_branch_edges", ours_out, ref_out, 10);
        std.process.exit(1);
    }
    const edge_lines = util.countLines(alloc, ours_out);
    ctx.out("  PASS  test_branch_edges matched reference GMP across {d} lines\n", .{edge_lines});

    const summary_path = ctx.base_env.get("GITHUB_STEP_SUMMARY");
    const clang_exe = ctx.which(cc_override orelse "clang", null);
    const clangxx_exe = ctx.which(cxx_override orelse "clang++", null);
    const llvm_profdata = ctx.which("llvm-profdata", null);
    const llvm_cov = ctx.which("llvm-cov", null);

    ctx.out("\n=== 3. LLVM Source-Based C Branch Coverage (llvm-cov --show-branch-summary) ===\n", .{});
    if (clang_exe != null and clangxx_exe != null and llvm_profdata != null and llvm_cov != null) {
        // Clean stale .profraw files
        const existing = ctx.listFilesSorted(out_dir);
        for (existing) |fname| {
            if (std.mem.endsWith(u8, fname, ".profraw")) {
                Dir.cwd().deleteFile(ctx.io, ctx.fmt("{s}/{s}", .{ out_dir, fname })) catch {};
            }
        }

        const cov_c_sources = [_][]const u8{
            "src/printf/printf.c",
            "src/printf/scanf.c",
            "src/c_shim.c",
            "src/gmpxx_shim.c",
        };
        var cov_objs: std.ArrayList([]const u8) = .empty;
        for (cov_c_sources) |src| {
            const flat = try alloc.dupe(u8, src);
            std.mem.replaceScalar(u8, flat, '/', '_');
            const obj = ctx.fmt("{s}/{s}.o", .{ out_dir, flat });
            ctx.runInherit(&.{
                clang_exe.?, "-std=c99", "-O0", "-g",
                "-fprofile-instr-generate", "-fcoverage-mapping",
                our_inc_flag, "-c", src, "-o", obj,
            }, null, null, ctx.fmt("compile instrumented {s}", .{src}));
            try cov_objs.append(alloc, obj);
        }

        const c_suites = [_][2][]const u8{
            .{ "cov_branch_edges", "tests/coverage/test_branch_edges.c" },
            .{ "cov_printf_scanf", "tests/diff/test_printf_scanf.c" },
            .{ "cov_printf_scanf_ext", "tests/hardening/test_printf_scanf_ext.c" },
            .{ "cov_allocator", "tests/hardening/test_allocator_contract.c" },
            .{ "cov_aliasing", "tests/hardening/test_aliasing.c" },
            .{ "cov_mpz_io", "tests/diff/test_mpz_io.c" },
        };
        const cxx_suites = [_][2][]const u8{
            .{ "cov_gmpxx", "tests/diff/test_gmpxx.cpp" },
            .{ "cov_gmpxx_streams", "tests/diff/test_gmpxx_streams.cpp" },
        };

        var cov_bins: std.ArrayList([]const u8) = .empty;
        var profraws: std.ArrayList([]const u8) = .empty;

        for (c_suites) |suite| {
            const name = suite[0];
            const src = suite[1];
            const bin = ctx.fmt("{s}/{s}", .{ out_dir, name });
            var cmd: std.ArrayList([]const u8) = .empty;
            try cmd.appendSlice(alloc, &.{
                clang_exe.?, "-O0", "-g", "-UNDEBUG",
                "-fprofile-instr-generate", "-fcoverage-mapping",
                our_inc_flag, src,
            });
            try cmd.appendSlice(alloc, cov_objs.items);
            try cmd.appendSlice(alloc, &.{ our_lib, "-Wl,--allow-multiple-definition", "-lm", "-o", bin });
            ctx.runInherit(cmd.items, null, null, ctx.fmt("link {s}", .{name}));

            const pf = ctx.fmt("{s}/{s}.profraw", .{ out_dir, name });
            const run_env = try ctx.makeEnv(&.{.{ .key = "LLVM_PROFILE_FILE", .val = pf }});
            ctx.runSilent(&.{bin}, null, &run_env, ctx.fmt("run {s}", .{name}));
            try cov_bins.append(alloc, bin);
            try profraws.append(alloc, pf);
        }

        for (cxx_suites) |suite| {
            const name = suite[0];
            const src = suite[1];
            const bin = ctx.fmt("{s}/{s}", .{ out_dir, name });
            var cmd: std.ArrayList([]const u8) = .empty;
            try cmd.appendSlice(alloc, &.{
                clangxx_exe.?, "-std=c++17", "-O0", "-g", "-UNDEBUG",
                "-fprofile-instr-generate", "-fcoverage-mapping",
                our_inc_flag, src,
            });
            try cmd.appendSlice(alloc, cov_objs.items);
            try cmd.appendSlice(alloc, &.{ our_xx_lib, our_lib, "-Wl,--allow-multiple-definition", "-lm", "-o", bin });
            ctx.runInherit(cmd.items, null, null, ctx.fmt("link {s}", .{name}));

            const pf = ctx.fmt("{s}/{s}.profraw", .{ out_dir, name });
            const run_env = try ctx.makeEnv(&.{.{ .key = "LLVM_PROFILE_FILE", .val = pf }});
            ctx.runSilent(&.{bin}, null, &run_env, ctx.fmt("run {s}", .{name}));
            try cov_bins.append(alloc, bin);
            try profraws.append(alloc, pf);
        }

        const merged_prof = ctx.fmt("{s}/merged.profdata", .{out_dir});
        {
            var merge_cmd: std.ArrayList([]const u8) = .empty;
            try merge_cmd.appendSlice(alloc, &.{ llvm_profdata.?, "merge", "-sparse" });
            try merge_cmd.appendSlice(alloc, profraws.items);
            try merge_cmd.appendSlice(alloc, &.{ "-o", merged_prof });
            ctx.runInherit(merge_cmd.items, null, null, "llvm-profdata merge");
        }

        var cov_cmd: std.ArrayList([]const u8) = .empty;
        try cov_cmd.appendSlice(alloc, &.{
            llvm_cov.?, "report", "--show-branch-summary",
            ctx.fmt("--instr-profile={s}", .{merged_prof}),
            cov_bins.items[0],
        });
        for (cov_bins.items[1..]) |b| {
            try cov_cmd.append(alloc, ctx.fmt("-object={s}", .{b}));
        }
        try cov_cmd.appendSlice(alloc, &cov_c_sources);

        const report = ctx.runCapture(cov_cmd.items, null, null, "llvm-cov report");
        ctx.out("{s}\n", .{report});

        const total_line = findTotalLine(alloc, report) orelse {
            ctx.fail("FAIL: Could not find TOTAL row in llvm-cov report\n", .{});
        };
        const branch_pct = parseLastPercent(total_line) orelse {
            ctx.fail("FAIL: Could not parse branch percentage from: {s}\n", .{total_line});
        };
        ctx.out("  C Branch Coverage (TOTAL): {d:.2}% (threshold >= 75.00%)\n", .{branch_pct});
        if (summary_path) |sp| {
            if (sp.len > 0) {
                ctx.appendFile(sp, ctx.fmt("## C Source Branch Coverage (`llvm-cov`)\n\n```\n{s}```\n\n", .{report}));
            }
        }
        if (branch_pct < 75.0) {
            ctx.fail("FAIL: C branch coverage {d:.2}% is below required 75.0%\n", .{branch_pct});
        }
    } else if (require_tools) {
        ctx.fail(
            "FAIL: --require-tools set, but missing LLVM coverage tools (clang={?s}, clang++={?s}, llvm-profdata={?s}, llvm-cov={?s})\n",
            .{ clang_exe, clangxx_exe, llvm_profdata, llvm_cov },
        );
    } else {
        ctx.out("Note: clang/llvm-profdata/llvm-cov not installed on host; skipping LLVM branch coverage.\n", .{});
    }

    ctx.out("\n=== 4. Combined Zig Unit + Differential Test Coverage (kcov) ===\n", .{});
    if (ctx.which("kcov", null)) |kcov_exe| {
        ctx.runInherit(&.{ ctx.zig, "build", "build-test" }, null, null, "zig build build-test");
        const kcov_lump = ctx.fmt("{s}/zig-kcov-lump", .{out_dir});
        const kcov_api = ctx.fmt("{s}/zig-kcov-api", .{out_dir});
        const kcov_edges = ctx.fmt("{s}/zig-kcov-edges", .{out_dir});
        const kcov_merged = ctx.fmt("{s}/zig-kcov", .{out_dir});
        for ([_][]const u8{ kcov_lump, kcov_api, kcov_edges, kcov_merged }) |d| {
            if (ctx.dirExists(d)) {
                Dir.cwd().deleteTree(ctx.io, d) catch {};
            }
        }

        var kcov_dirs: std.ArrayList([]const u8) = .empty;
        ctx.runInherit(&.{ kcov_exe, "--include-pattern=/src/", kcov_lump, "zig-out/bin/lump-tests" }, null, null, "kcov lump-tests");
        try kcov_dirs.append(alloc, kcov_lump);
        ctx.runInherit(&.{ kcov_exe, "--include-pattern=/src/", kcov_api, "zig-out/bin/lump-zig-tests" }, null, null, "kcov lump-zig-tests");
        try kcov_dirs.append(alloc, kcov_api);
        _ = ctx.runCapture(&.{ kcov_exe, "--include-pattern=/src/", kcov_edges, edge_ours }, null, null, "kcov test_branch_edges");
        try kcov_dirs.append(alloc, kcov_edges);

        // Compile & trace C/C++ differential suites against Debug libgmp/libgmpxx
        // so Zig MPN/MPZ/MPQ/MPF/RAND paths exercised only via C ABI are measured too.
        const cxx = Compiler.cxx(ctx, cxx_override);
        for (ctx.listFilesSorted("tests/diff")) |fname| {
            if (!std.mem.startsWith(u8, fname, "test_")) continue;
            if (std.mem.eql(u8, fname, "test_gmpxx_streams_diff.cpp")) continue;
            const is_c = std.mem.endsWith(u8, fname, ".c");
            const is_cpp = std.mem.endsWith(u8, fname, ".cpp");
            if (!is_c and !is_cpp) continue;

            const stem = if (is_cpp) fname[0 .. fname.len - 4] else fname[0 .. fname.len - 2];
            const src_path = ctx.fmt("tests/diff/{s}", .{fname});
            const bin_path = ctx.fmt("{s}/kcov_{s}", .{ out_dir, stem });
            const kd = ctx.fmt("{s}/zig-kcov-{s}", .{ out_dir, stem });
            if (ctx.dirExists(kd)) {
                Dir.cwd().deleteTree(ctx.io, kd) catch {};
            }

            var cmd: std.ArrayList([]const u8) = .empty;
            if (is_cpp) {
                cxx.appendPrefix(alloc, &cmd);
                try cmd.appendSlice(alloc, &.{
                    "-std=c++17", "-O1", "-g", "-UNDEBUG", our_inc_flag, src_path, our_xx_lib, our_lib, "-lm", "-o", bin_path,
                });
            } else {
                cc.appendPrefix(alloc, &cmd);
                try cmd.appendSlice(alloc, &.{
                    "-O1", "-g", "-UNDEBUG", our_inc_flag, src_path, our_lib, "-lm", "-o", bin_path,
                });
            }
            ctx.runInherit(cmd.items, null, null, ctx.fmt("compile kcov {s}", .{stem}));
            _ = ctx.runCapture(&.{ kcov_exe, "--include-pattern=/src/", kd, bin_path }, null, null, ctx.fmt("kcov {s}", .{stem}));
            try kcov_dirs.append(alloc, kd);
        }

        var merge_args: std.ArrayList([]const u8) = .empty;
        try merge_args.appendSlice(alloc, &.{ kcov_exe, "--merge", kcov_merged });
        try merge_args.appendSlice(alloc, kcov_dirs.items);
        ctx.runInherit(merge_args.items, null, null, "kcov merge");

        const cov_json_path = ctx.fmt("{s}/kcov-merged/coverage.json", .{kcov_merged});
        if (!ctx.fileExists(cov_json_path)) {
            ctx.fail("FAIL: Expected kcov coverage.json at {s}\n", .{cov_json_path});
        }
        const raw = ctx.readFile(cov_json_path);
        const parsed = std.json.parseFromSlice(std.json.Value, alloc, raw, .{}) catch |e| {
            ctx.fail("Failed to parse {s}: {}\n", .{ cov_json_path, e });
        };
        const obj = parsed.value.object;
        const pct_str = formatJsonScalar(ctx, obj.get("percent_covered"));
        const cov_str = formatJsonScalar(ctx, obj.get("covered_lines"));
        const tot_str = formatJsonScalar(ctx, obj.get("total_lines"));
        const kcov_pct = parseJsonFloat(obj.get("percent_covered")) orelse
            ctx.fail("FAIL: Could not parse percent_covered from {s}\n", .{cov_json_path});
        const cov_lines = parseJsonInt(obj.get("covered_lines")) orelse 0;
        const tot_lines = parseJsonInt(obj.get("total_lines")) orelse 0;

        const line = ctx.fmt(
            "  Zig kcov merged line coverage (unit + diff): {s}% ({s}/{s} lines, threshold >= {d:.2}%)",
            .{ pct_str, cov_str, tot_str, min_kcov },
        );
        ctx.out("{s}\n", .{line});
        if (summary_path) |sp| {
            if (sp.len > 0) {
                ctx.appendFile(sp, ctx.fmt("## Combined Zig Line Coverage (`kcov`, unit + diff)\n\n{s}\n\n", .{line}));
            }
        }
        if (tot_lines == 0 or cov_lines == 0) {
            ctx.fail("FAIL: kcov recorded zero covered lines ({d}/{d}) in {s}\n", .{ cov_lines, tot_lines, cov_json_path });
        }
        if (obj.get("files")) |files_val| {
            if (files_val == .array) {
                var zero_cov_files: usize = 0;
                for (files_val.array.items) |entry| {
                    if (entry != .object) continue;
                    const fname = if (entry.object.get("file")) |fv| (if (fv == .string) fv.string else "") else "";
                    if (!std.mem.endsWith(u8, fname, ".zig")) continue;
                    const f_tot = parseJsonInt(entry.object.get("total_lines")) orelse 0;
                    const f_cov = parseJsonInt(entry.object.get("covered_lines")) orelse 0;
                    if (f_tot > 0 and f_cov == 0) {
                        ctx.out("  ZERO COVERAGE: {s} (0/{d} lines)\n", .{ fname, f_tot });
                        zero_cov_files += 1;
                    }
                }
                if (zero_cov_files > 0) {
                    ctx.fail("FAIL: {d} Zig source file(s) had 0% line coverage in merged kcov report\n", .{zero_cov_files});
                }
            }
        }
        if (kcov_pct < min_kcov) {
            ctx.fail("FAIL: Combined kcov line coverage {d:.2}% is below required {d:.2}%\n", .{ kcov_pct, min_kcov });
        }
    } else if (require_tools) {
        ctx.fail("FAIL: --require-tools set, but kcov was not found on PATH\n", .{});
    } else {
        ctx.out("Note: kcov not installed on host; skipping Zig kcov coverage.\n", .{});
    }

    ctx.out("\nAll coverage checks passed!\n", .{});
}

fn findTotalLine(alloc: std.mem.Allocator, report: []const u8) ?[]const u8 {
    for (util.splitLines(alloc, report)) |line| {
        if (std.mem.startsWith(u8, line, "TOTAL")) return line;
    }
    return null;
}

fn parseLastPercent(line: []const u8) ?f64 {
    var last: ?f64 = null;
    var it = std.mem.tokenizeAny(u8, line, " \t");
    while (it.next()) |tok| {
        if (tok.len >= 2 and tok[tok.len - 1] == '%') {
            if (std.fmt.parseFloat(f64, tok[0 .. tok.len - 1])) |val| {
                last = val;
            } else |_| {}
        }
    }
    return last;
}

fn parseJsonFloat(maybe_val: ?std.json.Value) ?f64 {
    const val = maybe_val orelse return null;
    return switch (val) {
        .float => |f| f,
        .integer => |n| @floatFromInt(n),
        .string => |s| std.fmt.parseFloat(f64, std.mem.trim(u8, s, " \t\r\n%")) catch null,
        .number_string => |s| std.fmt.parseFloat(f64, std.mem.trim(u8, s, " \t\r\n%")) catch null,
        else => null,
    };
}

fn parseJsonInt(maybe_val: ?std.json.Value) ?i64 {
    const val = maybe_val orelse return null;
    return switch (val) {
        .integer => |n| n,
        .float => |f| @intFromFloat(f),
        .string => |s| std.fmt.parseInt(i64, std.mem.trim(u8, s, " \t\r\n"), 10) catch null,
        .number_string => |s| std.fmt.parseInt(i64, std.mem.trim(u8, s, " \t\r\n"), 10) catch null,
        else => null,
    };
}

fn formatJsonScalar(ctx: *const Context, maybe_val: ?std.json.Value) []const u8 {
    const val = maybe_val orelse return "?";
    return switch (val) {
        .string => |s| s,
        .integer => |n| ctx.fmt("{d}", .{n}),
        .float => |f| ctx.fmt("{d:.2}", .{f}),
        .number_string => |s| s,
        else => "?",
    };
}
