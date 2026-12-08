// SPDX-License-Identifier: MIT OR Apache-2.0
//! Two-tier memory management bridging Zig `std.mem.Allocator` and C memory hooks.
//!
//! Zig internals take explicit `std.mem.Allocator` parameters and propagate
//! `Allocator.Error`. The C-ABI layer passes `mpAllocator()`, which routes every
//! allocation, resize, and free through the global `mp_set_memory_functions`
//! hooks with exact byte-size reporting and aborts on out-of-memory.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("types.zig");

const Limb = types.Limb;
/// Re-exported `std.mem.Allocator` for internal modules.
pub const Allocator = std.mem.Allocator;

/// C-ABI allocator hook signature matching `mp_set_memory_functions`.
pub const AllocFn = *const fn (usize) callconv(.c) ?*anyopaque;
/// C-ABI reallocator hook signature receiving `(ptr, old_size_bytes, new_size_bytes)`.
pub const ReallocFn = *const fn (?*anyopaque, usize, usize) callconv(.c) ?*anyopaque;
/// C-ABI deallocator hook signature receiving `(ptr, old_size_bytes)`.
pub const FreeFn = *const fn (?*anyopaque, usize) callconv(.c) void;

// Clamp 0-byte requests to 1 byte so libc malloc(0)==NULL never triggers false OOM.
fn defaultAlloc(size: usize) callconv(.c) ?*anyopaque {
    const actual = if (size == 0) 1 else size;
    const ptr = std.c.malloc(actual);
    if (ptr == null) std.c.abort();
    return ptr;
}

fn defaultRealloc(ptr: ?*anyopaque, old_size: usize, new_size: usize) callconv(.c) ?*anyopaque {
    _ = old_size;
    const actual = if (new_size == 0) 1 else new_size;
    const new_ptr = std.c.realloc(ptr, actual);
    if (new_ptr == null) std.c.abort();
    return new_ptr;
}

fn defaultFree(ptr: ?*anyopaque, size: usize) callconv(.c) void {
    _ = size;
    std.c.free(ptr);
}

// Non-atomic hooks per the C-ABI contract: callers must configure custom
// memory hooks before creating live objects.
pub var alloc_fn: AllocFn = &defaultAlloc;
pub var realloc_fn: ReallocFn = &defaultRealloc;
pub var free_fn: FreeFn = &defaultFree;

/// Sets custom C-ABI allocation/reallocation/free callbacks (`null` restores libc defaults).
pub fn setMemoryFunctions(
    new_alloc: ?AllocFn,
    new_realloc: ?ReallocFn,
    new_free: ?FreeFn,
) callconv(.c) void {
    alloc_fn = new_alloc orelse &defaultAlloc;
    realloc_fn = new_realloc orelse &defaultRealloc;
    free_fn = new_free orelse &defaultFree;
}

/// Queries the currently active C-ABI allocation/reallocation/free callbacks.
pub fn getMemoryFunctions(
    out_alloc: ?*AllocFn,
    out_realloc: ?*ReallocFn,
    out_free: ?*FreeFn,
) callconv(.c) void {
    if (out_alloc) |p| p.* = alloc_fn;
    if (out_realloc) |p| p.* = realloc_fn;
    if (out_free) |p| p.* = free_fn;
}

fn mpAlloc(
    _: *anyopaque,
    len: usize,
    alignment: std.mem.Alignment,
    _: usize,
) ?[*]u8 {
    std.debug.assert(len > 0);
    // Custom C memory hooks only guarantee standard `max_align_t` alignment (<= 16 bytes).
    std.debug.assert(alignment.toByteUnits() <= 16);
    const p = alloc_fn(len) orelse std.c.abort();
    return @ptrCast(p);
}

// Zig's `resize` must succeed strictly in-place without moving the pointer, whereas
// C `realloc_fn` may relocate; returning `false` delegates resizing to `mpRemap`.
fn mpResize(
    _: *anyopaque,
    _: []u8,
    _: std.mem.Alignment,
    _: usize,
    _: usize,
) bool {
    return false;
}

fn mpRemap(
    _: *anyopaque,
    old_mem: []u8,
    alignment: std.mem.Alignment,
    new_len: usize,
    _: usize,
) ?[*]u8 {
    std.debug.assert(old_mem.len > 0 and new_len > 0);
    std.debug.assert(alignment.toByteUnits() <= 16);
    // Pass exact byte length `old_mem.len` as required by the `mp_set_memory_functions` contract.
    const p = realloc_fn(old_mem.ptr, old_mem.len, new_len) orelse std.c.abort();
    return @ptrCast(p);
}

fn mpFree(
    _: *anyopaque,
    old_mem: []u8,
    _: std.mem.Alignment,
    _: usize,
) void {
    if (old_mem.len == 0) return;
    free_fn(old_mem.ptr, old_mem.len);
}

const mp_vtable: Allocator.VTable = .{
    .alloc = mpAlloc,
    .resize = mpResize,
    .remap = mpRemap,
    .free = mpFree,
};

// Dummy non-zero-sized context pointer required by `std.mem.Allocator`.
var mp_allocator_ctx: u8 = 0;

/// Returns a `std.mem.Allocator` backed by the `mp_set_memory_functions` C memory hooks.
/// Intended for the C ABI layer; allocation failures abort via `std.c.abort()`.
pub fn mpAllocator() Allocator {
    return .{
        .ptr = @ptrCast(&mp_allocator_ctx),
        .vtable = &mp_vtable,
    };
}

/// Allocator for internal formatting paths that cannot accept a caller allocator
/// (avoids `std.heap.page_allocator` mmap syscalls while respecting C hooks when linked
/// and using `std.heap.wasm_allocator` on WebAssembly targets).
pub fn fallbackAllocator() Allocator {
    if (builtin.link_libc) return mpAllocator();
    if (builtin.cpu.arch.isWasm()) return std.heap.wasm_allocator;
    if (builtin.single_threaded) return std.heap.page_allocator;
    return std.heap.smp_allocator;
}

/// Aborts the process on out-of-memory in C-ABI entry points that cannot return errors.
pub fn abortOnOom(_: Allocator.Error) noreturn {
    std.c.abort();
}

/// Allocates a non-null raw byte buffer (`n == 0` allocates 1 byte so `freeBytes` matches).
pub fn allocBytes(allocator: Allocator, n: usize) Allocator.Error![*]u8 {
    const actual = if (n == 0) 1 else n;
    const buf = try allocator.alloc(u8, actual);
    return buf.ptr;
}

/// Frees a byte buffer previously allocated with `allocBytes` using the same `n`.
pub fn freeBytes(allocator: Allocator, ptr: [*]u8, n: usize) void {
    const actual = if (n == 0) 1 else n;
    allocator.free(ptr[0..actual]);
}

/// Allocates `n` `Limb`s (`n == 0` returns `&.{}` without calling `allocator`).
pub fn allocLimbs(allocator: Allocator, n: usize) Allocator.Error![]Limb {
    if (n == 0) return &.{};
    return allocator.alloc(Limb, n);
}

/// Resizes an existing `Limb` slice, treating empty slices as zero-allocation no-ops.
pub fn reallocLimbs(allocator: Allocator, old: []Limb, new_n: usize) Allocator.Error![]Limb {
    if (old.len == 0) return allocLimbs(allocator, new_n);
    if (new_n == 0) {
        allocator.free(old);
        return &.{};
    }
    return allocator.realloc(old, new_n);
}

/// Frees a `Limb` slice (`limbs.len == 0` is a no-op).
pub fn freeLimbs(allocator: Allocator, limbs: []Limb) void {
    if (limbs.len == 0) return;
    allocator.free(limbs);
}

/// Stack-first scratch buffer of `Limb`s with monotonic heap fallback.
/// Uses the inline `[stack_cap]Limb` array whenever `n <= stack_cap` (avoiding
/// heap allocations for common small sizes). Repeated `slice()` calls may
/// grow and invalidate previously returned heap slices; callers must `defer deinit()`.
pub fn ScratchBuffer(comptime stack_cap: usize) type {
    return struct {
        allocator: Allocator,
        stack: [stack_cap]Limb = undefined,
        heap: []Limb = &.{},

        const Self = @This();

        pub fn init(allocator: Allocator) Self {
            return .{ .allocator = allocator };
        }

        pub fn slice(self: *Self, n: usize) Allocator.Error![]Limb {
            if (n <= stack_cap) {
                return self.stack[0..n];
            }
            if (self.heap.len < n) {
                if (self.heap.len == 0) {
                    self.heap = try allocLimbs(self.allocator, n);
                } else {
                    self.heap = try reallocLimbs(self.allocator, self.heap, n);
                }
            }
            return self.heap[0..n];
        }

        pub fn deinit(self: *Self) void {
            if (self.heap.len > 0) {
                freeLimbs(self.allocator, self.heap);
                self.heap = &.{};
            }
        }

        /// Scrub both inline stack storage and any allocated heap slice with `std.crypto.secureZero`.
        pub fn scrub(self: *Self) void {
            std.crypto.secureZero(Limb, &self.stack);
            if (self.heap.len > 0) {
                std.crypto.secureZero(Limb, self.heap);
            }
        }

        /// Scrub both inline stack storage and any heap allocation with `std.crypto.secureZero`
        /// before releasing memory.
        pub fn deinitSecure(self: *Self) void {
            self.scrub();
            self.deinit();
        }
    };
}

/// Registers `mp_set_memory_functions` and `mp_get_memory_functions` C-ABI exports.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mp_set_memory_functions", "__gmp_set_memory_functions", setMemoryFunctions);
    types.exportDual("mp_get_memory_functions", "__gmp_get_memory_functions", getMemoryFunctions);
}

test "ScratchBuf with std.testing.allocator and OOM safety" {
    {
        var small: ScratchBuffer(8) = .init(std.testing.failing_allocator);
        defer small.deinit();
        const s = try small.slice(5);
        s[0] = 42;
        try std.testing.expectEqual(@as(Limb, 42), s[0]);
    }

    {
        var large: ScratchBuffer(4) = .init(std.testing.allocator);
        defer large.deinit();
        const s = try large.slice(10);
        s[9] = 99;
        const s2 = try large.slice(24);
        try std.testing.expectEqual(@as(Limb, 99), s2[9]);
    }
}

test "memory hooks set/get and mpAllocator contract" {
    if (!builtin.link_libc) return;

    var old_a: AllocFn = undefined;
    var old_r: ReallocFn = undefined;
    var old_f: FreeFn = undefined;
    getMemoryFunctions(&old_a, &old_r, &old_f);
    defer setMemoryFunctions(old_a, old_r, old_f);

    const State = struct {
        var alloc_count: usize = 0;
        var free_count: usize = 0;
        var last_freed_size: usize = 0;
        fn myAlloc(sz: usize) callconv(.c) ?*anyopaque {
            alloc_count += 1;
            return std.c.malloc(sz);
        }
        fn myRealloc(p: ?*anyopaque, old_sz: usize, new_sz: usize) callconv(.c) ?*anyopaque {
            _ = old_sz;
            return std.c.realloc(p, new_sz);
        }
        fn myFree(p: ?*anyopaque, sz: usize) callconv(.c) void {
            free_count += 1;
            last_freed_size = sz;
            std.c.free(p);
        }
    };

    setMemoryFunctions(&State.myAlloc, &State.myRealloc, &State.myFree);

    // Small ScratchBuf stays on stack
    {
        var small: ScratchBuffer(8) = .init(mpAllocator());
        defer small.deinit();
        const s = try small.slice(5);
        s[0] = 42;
        try std.testing.expectEqual(@as(usize, 0), State.alloc_count);
    }

    // Large ScratchBuf hits custom allocator and reports exact byte size on free
    {
        var large: ScratchBuffer(4) = .init(mpAllocator());
        defer large.deinit();
        const s = try large.slice(10);
        s[9] = 99;
        try std.testing.expectEqual(@as(usize, 1), State.alloc_count);
    }
    try std.testing.expectEqual(@as(usize, 1), State.free_count);
    try std.testing.expectEqual(@as(usize, 10 * @sizeOf(Limb)), State.last_freed_size);

    // NULL restores defaults
    setMemoryFunctions(null, null, null);
    var cur_a: AllocFn = undefined;
    getMemoryFunctions(&cur_a, null, null);
    try std.testing.expect(cur_a != &State.myAlloc);
}

test "ScratchBuf.deinitSecure zeroes stack and heap allocations" {
    {
        var sb: ScratchBuffer(8) = .init(std.testing.failing_allocator);
        const s = try sb.slice(6);
        for (s, 0..) |*w, i| w.* = 0xdeadbeef00000000 + @as(Limb, i);
        sb.deinitSecure();
        for (sb.stack) |w| {
            try std.testing.expectEqual(@as(Limb, 0), w);
        }
    }

    {
        var sb: ScratchBuffer(4) = .init(std.testing.allocator);
        const s = try sb.slice(12);
        for (s, 0..) |*w, i| w.* = 0xcafebabe00000001 + @as(Limb, i);
        sb.scrub();
        for (sb.heap) |w| {
            try std.testing.expectEqual(@as(Limb, 0), w);
        }
        for (sb.stack) |w| {
            try std.testing.expectEqual(@as(Limb, 0), w);
        }
        sb.deinitSecure();
        try std.testing.expectEqual(@as(usize, 0), sb.heap.len);
    }

    if (builtin.link_libc and (builtin.mode == .fast or builtin.mode == .small)) {
        var old_a: AllocFn = undefined;
        var old_r: ReallocFn = undefined;
        var old_f: FreeFn = undefined;
        getMemoryFunctions(&old_a, &old_r, &old_f);
        defer setMemoryFunctions(old_a, old_r, old_f);

        const ScrubProbe = struct {
            var all_zero_on_free: bool = false;
            fn myAlloc(sz: usize) callconv(.c) ?*anyopaque {
                return std.c.malloc(sz);
            }
            fn myRealloc(p: ?*anyopaque, _: usize, new_sz: usize) callconv(.c) ?*anyopaque {
                return std.c.realloc(p, new_sz);
            }
            fn myFree(p: ?*anyopaque, sz: usize) callconv(.c) void {
                if (p) |ptr| {
                    const bytes: [*]const u8 = @ptrCast(ptr);
                    var ok = true;
                    for (bytes[0..sz]) |b| {
                        if (b != 0) ok = false;
                    }
                    all_zero_on_free = ok;
                }
                std.c.free(p);
            }
        };

        setMemoryFunctions(&ScrubProbe.myAlloc, &ScrubProbe.myRealloc, &ScrubProbe.myFree);
        var sb: ScratchBuffer(4) = .init(mpAllocator());
        const s = try sb.slice(12);
        for (s, 0..) |*w, i| w.* = 0xcafebabe00000001 + @as(Limb, i);
        sb.deinitSecure();
        try std.testing.expect(ScrubProbe.all_zero_on_free);
        for (sb.stack) |w| {
            try std.testing.expectEqual(@as(Limb, 0), w);
        }
    }
}
