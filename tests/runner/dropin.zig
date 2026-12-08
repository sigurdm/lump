const std = @import("std");
const util = @import("util.zig");
const Context = util.Context;
const Compiler = util.Compiler;

pub fn run(ctx: *const Context, args: []const []const u8) !void {
    const alloc = ctx.allocator;
    var cc_override: ?[]const u8 = null;
    var cxx_override: ?[]const u8 = null;
    var require_pkg_config = false;

    for (args) |arg| {
        if (util.parseFlagValue(arg, "--cc=")) |v| {
            cc_override = v;
        } else if (util.parseFlagValue(arg, "--cxx=")) |v| {
            cxx_override = v;
        } else if (std.mem.eql(u8, arg, "--require-pkg-config")) {
            require_pkg_config = true;
        } else {
            ctx.fail("Unknown argument: {s}\n", .{arg});
        }
    }

    const cc = Compiler.c(ctx, cc_override);
    const cxx = Compiler.cxx(ctx, cxx_override);

    const dest_dir = ctx.fmt("{s}/build/dropin", .{ctx.cwd});
    const prefix = "/usr/local";
    const staged_root = ctx.fmt("{s}{s}", .{ dest_dir, prefix });
    const static_root = ctx.fmt("{s}/static-reloc", .{dest_dir});

    ctx.out("Staging dual (shared+static) installation into {s}...\n", .{staged_root});
    ctx.runSilent(&.{
        ctx.zig, "build", "-Doptimize=ReleaseFast",
        "--prefix", staged_root,
        ctx.fmt("-Dpc-prefix={s}", .{prefix}),
    }, null, null, "zig build install (dual)");

    ctx.out("Staging relocatable static-only installation into {s}...\n", .{static_root});
    ctx.runSilent(&.{
        ctx.zig, "build", "-Doptimize=ReleaseFast", "-Dlinkage=static",
        "--prefix", static_root,
    }, null, null, "zig build install (static)");

    try verifyPcFiles(ctx, staged_root, prefix);
    try verifyPcFiles(ctx, static_root, "${pcfiledir}/../..");

    const c_dyn_bin = ctx.fmt("{s}/dropin_c_dynamic", .{dest_dir});
    const cxx_dyn_bin = ctx.fmt("{s}/dropin_cxx_dynamic", .{dest_dir});
    const c_stat_bin = ctx.fmt("{s}/dropin_c_static", .{dest_dir});
    const cxx_stat_bin = ctx.fmt("{s}/dropin_cxx_static", .{dest_dir});

    const pkg_config = ctx.which("pkg-config", null);
    if (pkg_config == null and require_pkg_config) {
        ctx.fail("FAIL: --require-pkg-config set, but pkg-config was not found on PATH\n", .{});
    }

    if (pkg_config) |pc_exe| {
        const dyn_env = try ctx.makeEnv(&.{
            .{ .key = "PKG_CONFIG_SYSROOT_DIR", .val = dest_dir },
            .{ .key = "PKG_CONFIG_PATH", .val = ctx.fmt("{s}/lib/pkgconfig", .{staged_root}) },
        });
        const static_env = try ctx.makeEnv(&.{
            .{ .key = "PKG_CONFIG_PATH", .val = ctx.fmt("{s}/lib/pkgconfig", .{static_root}) },
        });

        // Verify pkg-config metadata queries
        const gmp_ver = std.mem.trim(u8, ctx.runCapture(&.{ pc_exe, "--modversion", "gmp" }, null, &dyn_env, "pkg-config --modversion gmp"), " \t\r\n");
        const gmpxx_ver = std.mem.trim(u8, ctx.runCapture(&.{ pc_exe, "--modversion", "gmpxx" }, null, &dyn_env, "pkg-config --modversion gmpxx"), " \t\r\n");
        if (!std.mem.eql(u8, gmp_ver, "6.3.0") or !std.mem.eql(u8, gmpxx_ver, "6.3.0")) {
            ctx.fail("Unexpected pkg-config versions: gmp={s} gmpxx={s}\n", .{ gmp_ver, gmpxx_ver });
        }

        const dyn_c_flags = ctx.runCapture(&.{ pc_exe, "--cflags", "--libs", "gmp" }, null, &dyn_env, "pkg-config gmp dynamic");
        const dyn_cxx_flags = ctx.runCapture(&.{ pc_exe, "--cflags", "--libs", "gmpxx" }, null, &dyn_env, "pkg-config gmpxx dynamic");
        const stat_c_flags = ctx.runCapture(&.{ pc_exe, "--cflags", "--libs", "--static", "gmp" }, null, &static_env, "pkg-config gmp static");
        const stat_cxx_flags = ctx.runCapture(&.{ pc_exe, "--cflags", "--libs", "--static", "gmpxx" }, null, &static_env, "pkg-config gmpxx static");

        // Also validate --static query under sysroot dual staged prefix
        const sysroot_stat_c = ctx.runCapture(&.{ pc_exe, "--cflags", "--libs", "--static", "gmp" }, null, &dyn_env, "pkg-config gmp --static (sysroot)");
        const sysroot_stat_cxx = ctx.runCapture(&.{ pc_exe, "--cflags", "--libs", "--static", "gmpxx" }, null, &dyn_env, "pkg-config gmpxx --static (sysroot)");
        if (std.mem.indexOf(u8, sysroot_stat_c, "-lgmp") == null or
            std.mem.indexOf(u8, sysroot_stat_cxx, "-lgmpxx") == null or
            std.mem.indexOf(u8, sysroot_stat_cxx, "-lgmp") == null)
        {
            ctx.fail("Unexpected --static pkg-config flags: {s} | {s}\n", .{ sysroot_stat_c, sysroot_stat_cxx });
        }

        // Compile & link dynamic C + C++ binaries using pkg-config flags
        try compileWithFlags(ctx, cc, false, "tests/integration/dropin_c.c", dyn_c_flags, ctx.fmt("{s}/lib", .{staged_root}), c_dyn_bin, "C pkg-config dynamic compile");
        try compileWithFlags(ctx, cxx, true, "tests/integration/dropin_cxx.cpp", dyn_cxx_flags, ctx.fmt("{s}/lib", .{staged_root}), cxx_dyn_bin, "C++ pkg-config dynamic compile");

        // Compile & link static C + C++ binaries using pkg-config --static flags
        try compileWithFlags(ctx, cc, false, "tests/integration/dropin_c.c", stat_c_flags, null, c_stat_bin, "C pkg-config --static compile");
        try compileWithFlags(ctx, cxx, true, "tests/integration/dropin_cxx.cpp", stat_cxx_flags, null, cxx_stat_bin, "C++ pkg-config --static compile");

        ctx.out("  PASS  pkg-config --cflags --libs gmp/gmpxx (dynamic + --static)\n", .{});
    } else {
        ctx.out("Note: pkg-config not installed on host; verifying staged dynamic & static links directly.\n", .{});
        const dyn_inc = ctx.fmt("-I{s}/include", .{staged_root});
        const dyn_lib = ctx.fmt("-L{s}/lib", .{staged_root});
        const dyn_rpath = ctx.fmt("-Wl,-rpath,{s}/lib", .{staged_root});
        try compileDirect(ctx, cc, false, "tests/integration/dropin_c.c", &.{ dyn_inc, dyn_lib, dyn_rpath, "-lgmp", "-lm" }, c_dyn_bin, "C dynamic compile");
        try compileDirect(ctx, cxx, true, "tests/integration/dropin_cxx.cpp", &.{ dyn_inc, dyn_lib, dyn_rpath, "-lgmpxx", "-lgmp", "-lm" }, cxx_dyn_bin, "C++ dynamic compile");

        const stat_inc = ctx.fmt("-I{s}/include", .{static_root});
        const stat_lib = ctx.fmt("-L{s}/lib", .{static_root});
        try compileDirect(ctx, cc, false, "tests/integration/dropin_c.c", &.{ stat_inc, stat_lib, "-lgmp", "-lm" }, c_stat_bin, "C static compile");
        try compileDirect(ctx, cxx, true, "tests/integration/dropin_cxx.cpp", &.{ stat_inc, stat_lib, "-lgmpxx", "-lgmp", "-lm" }, cxx_stat_bin, "C++ static compile");
    }

    const staged_lib_dir = ctx.fmt("{s}/lib", .{staged_root});
    if (!ctx.fileExists(ctx.fmt("{s}/libgmpxx.a", .{staged_lib_dir}))) {
        ctx.fail("Missing static compatibility archive {s}/libgmpxx.a\n", .{staged_lib_dir});
    }
    if (ctx.fileExists(ctx.fmt("{s}/libgmpxx.so", .{staged_lib_dir})) or
        ctx.fileExists(ctx.fmt("{s}/libgmpxx.so.4", .{staged_lib_dir})) or
        ctx.fileExists(ctx.fmt("{s}/libgmpxx.dylib", .{staged_lib_dir})))
    {
        ctx.fail("Unexpected shared libgmpxx stub under {s}\n", .{staged_lib_dir});
    }

    if (ctx.which("ldd", null)) |ldd_exe| {
        const expected_gmp_so = ctx.fmt("{s}/lib/libgmp.so", .{staged_root});
        const ldd_c_dyn = ctx.runCapture(&.{ ldd_exe, c_dyn_bin }, null, null, "ldd C dynamic");
        const ldd_cxx_dyn = ctx.runCapture(&.{ ldd_exe, cxx_dyn_bin }, null, null, "ldd C++ dynamic");
        if (std.mem.indexOf(u8, ldd_c_dyn, expected_gmp_so) == null or
            std.mem.indexOf(u8, ldd_cxx_dyn, expected_gmp_so) == null)
        {
            ctx.fail("Dynamic binaries did not link staged shared {s}:\n{s}\n{s}\n", .{ expected_gmp_so, ldd_c_dyn, ldd_cxx_dyn });
        }
        const ldd_c_stat = ctx.runCapture(&.{ ldd_exe, c_stat_bin }, null, null, "ldd C static");
        const ldd_cxx_stat = ctx.runCapture(&.{ ldd_exe, cxx_stat_bin }, null, null, "ldd C++ static");
        if (std.mem.indexOf(u8, ldd_c_stat, "libgmp.so") != null or
            std.mem.indexOf(u8, ldd_cxx_stat, "libgmp.so") != null or
            std.mem.indexOf(u8, ldd_cxx_stat, "libgmpxx.so") != null)
        {
            ctx.fail("Static binaries unexpectedly linked shared libgmp/libgmpxx:\n{s}\n{s}\n", .{ ldd_c_stat, ldd_cxx_stat });
        }
    }

    // Verify outline C symbols (-D__GMP_NO_INLINE) and header-only C++ (-lgmp without -lgmpxx)
    const c_noinline_bin = ctx.fmt("{s}/dropin_c_noinline", .{dest_dir});
    const cxx_header_only_bin = ctx.fmt("{s}/dropin_cxx_header_only", .{dest_dir});
    const dyn_inc_extra = ctx.fmt("-I{s}/include", .{staged_root});
    const dyn_lib_extra = ctx.fmt("-L{s}", .{staged_lib_dir});
    const dyn_rpath_extra = ctx.fmt("-Wl,-rpath,{s}", .{staged_lib_dir});
    try compileDirect(ctx, cc, false, "tests/integration/dropin_c.c", &.{ "-D__GMP_NO_INLINE", dyn_inc_extra, dyn_lib_extra, dyn_rpath_extra, "-lgmp", "-lm" }, c_noinline_bin, "C integration compile (outline symbols)");
    try compileDirect(ctx, cxx, true, "tests/integration/dropin_cxx.cpp", &.{ dyn_inc_extra, dyn_lib_extra, dyn_rpath_extra, "-lgmp", "-lm" }, cxx_header_only_bin, "C++ integration compile (header-only -lgmp)");

    const c_dyn_out = ctx.runCapture(&.{c_dyn_bin}, null, null, "C dynamic integration binary");
    ctx.outRaw(c_dyn_out);
    _ = ctx.runCapture(&.{c_noinline_bin}, null, null, "C integration binary (outline symbols)");
    const cxx_dyn_out = ctx.runCapture(&.{cxx_dyn_bin}, null, null, "C++ dynamic integration binary");
    ctx.outRaw(cxx_dyn_out);
    _ = ctx.runCapture(&.{cxx_header_only_bin}, null, null, "C++ integration binary (header-only)");
    const c_stat_out = ctx.runCapture(&.{c_stat_bin}, null, null, "C static integration binary");
    ctx.outRaw(c_stat_out);
    const cxx_stat_out = ctx.runCapture(&.{cxx_stat_bin}, null, null, "C++ static integration binary");
    ctx.outRaw(cxx_stat_out);
    _ = alloc;
}

fn verifyPcFiles(ctx: *const Context, root: []const u8, expected_prefix: []const u8) !void {
    const gmp_pc = ctx.fmt("{s}/lib/pkgconfig/gmp.pc", .{root});
    const gmpxx_pc = ctx.fmt("{s}/lib/pkgconfig/gmpxx.pc", .{root});
    if (!ctx.fileExists(gmp_pc) or !ctx.fileExists(gmpxx_pc)) {
        ctx.fail("Missing staged .pc files under {s}/lib/pkgconfig\n", .{root});
    }
    const gmp_pc_text = ctx.readFile(gmp_pc);
    const gmpxx_pc_text = ctx.readFile(gmpxx_pc);
    const prefix_line = ctx.fmt("prefix={s}", .{expected_prefix});
    if (std.mem.indexOf(u8, gmp_pc_text, prefix_line) == null or
        std.mem.indexOf(u8, gmp_pc_text, "Name: lump\n") == null or
        std.mem.indexOf(u8, gmp_pc_text, "-lgmp") == null or
        std.mem.indexOf(u8, gmp_pc_text, "Libs.private: -lm") == null or
        std.mem.indexOf(u8, gmp_pc_text, "Version: 6.3.0") == null or
        std.mem.indexOf(u8, gmpxx_pc_text, prefix_line) == null or
        std.mem.indexOf(u8, gmpxx_pc_text, "Name: lump C++\n") == null or
        std.mem.indexOf(u8, gmpxx_pc_text, "Requires: gmp\n") == null or
        std.mem.indexOf(u8, gmpxx_pc_text, "-lgmpxx") == null)
    {
        ctx.fail("Unexpected pkg-config contents under {s}:\n{s}\n{s}\n", .{ root, gmp_pc_text, gmpxx_pc_text });
    }
}

fn compileWithFlags(
    ctx: *const Context,
    compiler: Compiler,
    is_cxx: bool,
    src: []const u8,
    pc_flags_raw: []const u8,
    rpath_dir: ?[]const u8,
    out_bin: []const u8,
    label: []const u8,
) !void {
    const alloc = ctx.allocator;
    var cmd: std.ArrayList([]const u8) = .empty;
    compiler.appendPrefix(alloc, &cmd);
    if (is_cxx) try cmd.append(alloc, "-std=c++17");
    try cmd.appendSlice(alloc, &.{ "-O2", "-Wall", "-Wextra", "-UNDEBUG", src });
    var tok = std.mem.tokenizeAny(u8, pc_flags_raw, " \t\r\n");
    while (tok.next()) |flag| {
        try cmd.append(alloc, flag);
    }
    if (rpath_dir) |rd| {
        try cmd.append(alloc, ctx.fmt("-Wl,-rpath,{s}", .{rd}));
        try cmd.append(alloc, "-lm");
    }
    try cmd.appendSlice(alloc, &.{ "-o", out_bin });
    ctx.runSilent(cmd.items, null, null, label);
}

fn compileDirect(
    ctx: *const Context,
    compiler: Compiler,
    is_cxx: bool,
    src: []const u8,
    extra_flags: []const []const u8,
    out_bin: []const u8,
    label: []const u8,
) !void {
    const alloc = ctx.allocator;
    var cmd: std.ArrayList([]const u8) = .empty;
    compiler.appendPrefix(alloc, &cmd);
    if (is_cxx) try cmd.append(alloc, "-std=c++17");
    try cmd.appendSlice(alloc, &.{ "-O2", "-Wall", "-Wextra", "-UNDEBUG", src });
    try cmd.appendSlice(alloc, extra_flags);
    try cmd.appendSlice(alloc, &.{ "-o", out_bin });
    ctx.runSilent(cmd.items, null, null, label);
}
