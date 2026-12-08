const std = @import("std");
const Io = std.Io;
const Dir = Io.Dir;
const File = Io.File;
const Allocator = std.mem.Allocator;
const Environ = std.process.Environ;

pub const EnvKV = struct {
    key: []const u8,
    val: []const u8,
};

pub const Context = struct {
    allocator: Allocator,
    io: Io,
    base_env: *const Environ.Map,
    home: ?[]const u8,
    local_bin: ?[]const u8,
    path_env: []const u8,
    zig: []const u8,
    cwd: []const u8,
    default_env: Environ.Map,

    pub fn init(init_args: std.process.Init) !Context {
        const alloc = init_args.arena.allocator();
        const io = init_args.io;
        const base_env = init_args.environ_map;

        const home: ?[]const u8 = blk: {
            if (base_env.get("HOME")) |h| {
                if (h.len > 0) break :blk h;
            }
            if (base_env.get("USERPROFILE")) |u| {
                if (u.len > 0) break :blk u;
            }
            break :blk null;
        };
        const local_bin: ?[]const u8 = if (home) |h|
            try std.fmt.allocPrint(alloc, "{s}/.local/bin", .{h})
        else
            null;
        const existing_path = base_env.get("PATH") orelse "/usr/bin:/bin";
        const path_env = if (local_bin) |lb|
            try std.fmt.allocPrint(alloc, "{s}:{s}", .{ lb, existing_path })
        else
            try alloc.dupe(u8, existing_path);

        const zig = base_env.get("ZIG") orelse blk: {
            if (local_bin) |lb| {
                const local_zig = try std.fmt.allocPrint(alloc, "{s}/zig", .{lb});
                if (fileExistsPath(io, local_zig)) break :blk local_zig;
            }
            break :blk "zig";
        };

        const cwd_z = try std.process.currentPathAlloc(io, alloc);

        var default_env = try base_env.clone(alloc);
        try default_env.put("PATH", path_env);

        return .{
            .allocator = alloc,
            .io = io,
            .base_env = base_env,
            .home = home,
            .local_bin = local_bin,
            .path_env = path_env,
            .zig = zig,
            .cwd = cwd_z,
            .default_env = default_env,
        };
    }

    pub fn makeEnv(self: *const Context, extras: []const EnvKV) !Environ.Map {
        var env = try self.default_env.clone(self.allocator);
        for (extras) |kv| {
            try env.put(kv.key, kv.val);
        }
        return env;
    }

    pub fn fmt(self: *const Context, comptime format: []const u8, args: anytype) []const u8 {
        return std.fmt.allocPrint(self.allocator, format, args) catch @panic("OOM");
    }

    pub fn out(self: *const Context, comptime format: []const u8, args: anytype) void {
        const msg = self.fmt(format, args);
        File.stdout().writeStreamingAll(self.io, msg) catch {};
    }

    pub fn outRaw(self: *const Context, bytes: []const u8) void {
        File.stdout().writeStreamingAll(self.io, bytes) catch {};
    }

    pub fn err(self: *const Context, comptime format: []const u8, args: anytype) void {
        const msg = self.fmt(format, args);
        File.stderr().writeStreamingAll(self.io, msg) catch {};
    }

    pub fn fail(self: *const Context, comptime format: []const u8, args: anytype) noreturn {
        self.err(format, args);
        std.process.exit(1);
    }

    pub fn fileExists(self: *const Context, path: []const u8) bool {
        return fileExistsPath(self.io, path);
    }

    pub fn dirExists(self: *const Context, path: []const u8) bool {
        var d = Dir.cwd().openDir(self.io, path, .{}) catch return false;
        d.close(self.io);
        return true;
    }

    pub fn fileNonEmpty(self: *const Context, path: []const u8) bool {
        const st = Dir.cwd().statFile(self.io, path, .{}) catch return false;
        return st.kind == .file and st.size > 0;
    }

    pub fn ensureDir(self: *const Context, path: []const u8) void {
        Dir.cwd().createDirPath(self.io, path) catch |e| {
            self.fail("Failed to create directory {s}: {}\n", .{ path, e });
        };
    }

    pub fn recreateDir(self: *const Context, path: []const u8) void {
        if (self.dirExists(path)) {
            Dir.cwd().deleteTree(self.io, path) catch |e| {
                self.fail("Failed to remove directory {s}: {}\n", .{ path, e });
            };
        }
        self.ensureDir(path);
    }

    pub fn readFile(self: *const Context, path: []const u8) []u8 {
        return Dir.cwd().readFileAlloc(self.io, path, self.allocator, .unlimited) catch |e| {
            self.fail("Failed to read file {s}: {}\n", .{ path, e });
        };
    }

    pub fn writeFile(self: *const Context, path: []const u8, data: []const u8) void {
        Dir.cwd().writeFile(self.io, .{ .sub_path = path, .data = data }) catch |e| {
            self.fail("Failed to write file {s}: {}\n", .{ path, e });
        };
    }

    pub fn writeExecShim(self: *const Context, path: []const u8, data: []const u8) void {
        var f = Dir.cwd().createFile(self.io, path, .{
            .truncate = true,
            .permissions = .executable_file,
        }) catch |e| {
            self.fail("Failed to create executable shim {s}: {}\n", .{ path, e });
        };
        defer f.close(self.io);
        f.writeStreamingAll(self.io, data) catch |e| {
            self.fail("Failed to write executable shim {s}: {}\n", .{ path, e });
        };
        f.setPermissions(self.io, .executable_file) catch {};
    }

    pub fn appendFile(self: *const Context, path: []const u8, data: []const u8) void {
        var f = Dir.cwd().createFile(self.io, path, .{ .truncate = false }) catch |e| {
            self.fail("Failed to open {s} for append: {}\n", .{ path, e });
        };
        defer f.close(self.io);
        const len = f.length(self.io) catch |e| {
            self.fail("Failed to stat {s} for append: {}\n", .{ path, e });
        };
        f.writePositionalAll(self.io, data, len) catch |e| {
            self.fail("Failed to append to {s}: {}\n", .{ path, e });
        };
    }

    pub fn copyFile(self: *const Context, src: []const u8, dst: []const u8) void {
        Dir.cwd().copyFile(src, Dir.cwd(), dst, self.io, .{}) catch |e| {
            self.fail("Failed to copy {s} -> {s}: {}\n", .{ src, dst, e });
        };
    }

    pub fn renameFile(self: *const Context, src: []const u8, dst: []const u8) void {
        Dir.cwd().rename(src, Dir.cwd(), dst, self.io) catch |e| {
            self.fail("Failed to rename {s} -> {s}: {}\n", .{ src, dst, e });
        };
    }

    pub fn which(self: *const Context, exe: []const u8, search_path: ?[]const u8) ?[]const u8 {
        if (std.mem.indexOfScalar(u8, exe, '/') != null) {
            return if (self.fileExists(exe)) exe else null;
        }
        const sp = search_path orelse self.path_env;
        var it = std.mem.splitScalar(u8, sp, ':');
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const candidate = self.fmt("{s}/{s}", .{ dir, exe });
            if (self.fileExists(candidate)) return candidate;
        }
        return null;
    }

    /// Resolve `argv[0]` using `env`'s `PATH` (when `argv[0]` has no `/`) so
    /// child spawning finds tools in `~/.local/bin` or shim directories even
    /// when the parent process's `PATH` did not include them.
    fn resolveArgv(self: *const Context, argv: []const []const u8, env: *const Environ.Map) []const []const u8 {
        if (argv.len == 0) return argv;
        const exe = argv[0];
        if (std.mem.indexOfScalar(u8, exe, '/') != null) return argv;
        const resolved = self.which(exe, env.get("PATH")) orelse return argv;
        const out_argv = self.allocator.alloc([]const u8, argv.len) catch @panic("OOM");
        out_argv[0] = resolved;
        @memcpy(out_argv[1..], argv[1..]);
        return out_argv;
    }

    pub fn runInherit(
        self: *const Context,
        argv: []const []const u8,
        cwd_path: ?[]const u8,
        env_override: ?*const Environ.Map,
        label: []const u8,
    ) void {
        const env_map = env_override orelse &self.default_env;
        const resolved = self.resolveArgv(argv, env_map);
        var child = std.process.spawn(self.io, .{
            .argv = resolved,
            .cwd = if (cwd_path) |p| .{ .path = p } else .inherit,
            .environ_map = env_map,
            .stdin = .inherit,
            .stdout = .inherit,
            .stderr = .inherit,
        }) catch |e| {
            self.fail("FAIL spawn [{s}] ({s}): {}\n", .{ label, resolved[0], e });
        };
        const term = child.wait(self.io) catch |e| {
            self.fail("FAIL wait [{s}]: {}\n", .{ label, e });
        };
        if (!term.success()) {
            self.fail("FAIL [{s}] {f}\n", .{ label, term });
        }
    }

    pub fn runCapture(
        self: *const Context,
        argv: []const []const u8,
        cwd_path: ?[]const u8,
        env_override: ?*const Environ.Map,
        label: []const u8,
    ) []const u8 {
        const env_map = env_override orelse &self.default_env;
        const resolved = self.resolveArgv(argv, env_map);
        const res = std.process.run(self.allocator, self.io, .{
            .argv = resolved,
            .cwd = if (cwd_path) |p| .{ .path = p } else .inherit,
            .environ_map = env_map,
        }) catch |e| {
            self.fail("FAIL run [{s}] ({s}): {}\n", .{ label, resolved[0], e });
        };
        if (!res.term.success()) {
            self.err("FAIL [{s}] {f}:\n", .{ label, res.term });
            if (res.stderr.len > 0) {
                File.stderr().writeStreamingAll(self.io, res.stderr) catch {};
                if (res.stderr[res.stderr.len - 1] != '\n') self.err("\n", .{});
            }
            std.process.exit(1);
        }
        return res.stdout;
    }

    pub fn runSilent(
        self: *const Context,
        argv: []const []const u8,
        cwd_path: ?[]const u8,
        env_override: ?*const Environ.Map,
        label: []const u8,
    ) void {
        _ = self.runCapture(argv, cwd_path, env_override, label);
    }

    pub fn listFilesSorted(self: *const Context, dir_path: []const u8) []const []const u8 {
        var dir = Dir.cwd().openDir(self.io, dir_path, .{ .iterate = true }) catch |e| {
            self.fail("Failed to open directory {s}: {}\n", .{ dir_path, e });
        };
        defer dir.close(self.io);

        var names: std.ArrayList([]const u8) = .empty;
        var it = dir.iterate();
        while (it.next(self.io) catch |e| {
            self.fail("Failed iterating {s}: {}\n", .{ dir_path, e });
        }) |entry| {
            if (entry.kind == .file) {
                const dup = self.allocator.dupe(u8, entry.name) catch @panic("OOM");
                names.append(self.allocator, dup) catch @panic("OOM");
            }
        }
        std.mem.sort([]const u8, names.items, {}, struct {
            fn lessThan(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lessThan);
        return names.items;
    }

    pub fn reportDiff(self: *const Context, name: []const u8, ours: []const u8, ref: []const u8, max_shown: usize) void {
        const o_lines = splitLines(self.allocator, ours);
        const r_lines = splitLines(self.allocator, ref);
        const max_len = @max(o_lines.len, r_lines.len);
        self.err("DIFF MISMATCH in {s} (ours={d} lines, ref={d} lines):\n", .{ name, o_lines.len, r_lines.len });
        var shown: usize = 0;
        for (0..max_len) |i| {
            if (shown >= max_shown) break;
            const o = if (i < o_lines.len) o_lines[i] else "<EOF>";
            const r = if (i < r_lines.len) r_lines[i] else "<EOF>";
            if (!std.mem.eql(u8, o, r)) {
                self.err("  line {d}:\n", .{i + 1});
                self.err("    ours: {s}\n", .{o});
                self.err("    ref : {s}\n", .{r});
                shown += 1;
            }
        }
    }
};

pub const Compiler = struct {
    exe: []const u8,
    subcmd: ?[]const u8,

    pub fn c(ctx: *const Context, override: ?[]const u8) Compiler {
        if (override) |cc| return .{ .exe = cc, .subcmd = null };
        return .{ .exe = ctx.zig, .subcmd = "cc" };
    }

    pub fn cxx(ctx: *const Context, override: ?[]const u8) Compiler {
        if (override) |cxx_exe| return .{ .exe = cxx_exe, .subcmd = null };
        return .{ .exe = ctx.zig, .subcmd = "c++" };
    }

    pub fn appendPrefix(self: Compiler, alloc: Allocator, list: *std.ArrayList([]const u8)) void {
        list.append(alloc, self.exe) catch @panic("OOM");
        if (self.subcmd) |sub| {
            list.append(alloc, sub) catch @panic("OOM");
        }
    }
};

pub const RefGmp = struct {
    include: []const u8,
    lib: []const u8,
    xx_lib: []const u8,
    home_missing: bool = false,

    pub fn init(ctx: *const Context) RefGmp {
        if (ctx.home) |h| {
            return .{
                .include = ctx.fmt("{s}/.local/opt/refgmp/include", .{h}),
                .lib = ctx.fmt("{s}/.local/opt/refgmp/lib/libgmp.a", .{h}),
                .xx_lib = ctx.fmt("{s}/.local/opt/refgmp/lib/libgmpxx.a", .{h}),
            };
        }
        return .{
            .include = "",
            .lib = "",
            .xx_lib = "",
            .home_missing = true,
        };
    }

    pub fn verify(self: RefGmp, ctx: *const Context) void {
        if (self.home_missing) {
            ctx.fail("HOME is unset; cannot locate ~/.local/opt/refgmp (set HOME or pass --system-ref).\n", .{});
        }
        const hdr = ctx.fmt("{s}/gmp.h", .{self.include});
        if (!ctx.fileExists(self.lib) or !ctx.fileExists(hdr)) {
            ctx.fail("Missing reference GMP at {s} / {s} (pass --system-ref to use system libgmp-dev).\n", .{ self.lib, hdr });
        }
    }
};

fn fileExistsPath(io: Io, path: []const u8) bool {
    const st = Dir.cwd().statFile(io, path, .{}) catch return false;
    return st.kind == .file;
}

pub fn splitLines(alloc: Allocator, text: []const u8) []const []const u8 {
    var lines: std.ArrayList([]const u8) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        const start = i;
        while (i < text.len and text[i] != '\n' and text[i] != '\r') : (i += 1) {}
        lines.append(alloc, text[start..i]) catch @panic("OOM");
        if (i < text.len) {
            if (text[i] == '\r' and i + 1 < text.len and text[i + 1] == '\n') {
                i += 2;
            } else {
                i += 1;
            }
        }
    }
    return lines.items;
}

pub fn countLines(alloc: Allocator, text: []const u8) usize {
    return splitLines(alloc, text).len;
}

pub fn parseFlagValue(arg: []const u8, prefix: []const u8) ?[]const u8 {
    if (std.mem.startsWith(u8, arg, prefix)) {
        return arg[prefix.len..];
    }
    return null;
}

pub fn argList(alloc: Allocator, items: []const []const u8) std.ArrayList([]const u8) {
    var list: std.ArrayList([]const u8) = .empty;
    list.appendSlice(alloc, items) catch @panic("OOM");
    return list;
}
