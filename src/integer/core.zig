// SPDX-License-Identifier: MIT OR Apache-2.0
//! Core `MpzStruct` invariants and limb-buffer lifecycle primitives.
//!
//! Representation model (compatible with public GNU MP `mpz_t` ABI):
//! - Signed-magnitude radix-`2^64` integer (`Limb = u64`), limbs in little-endian
//!   limb order (`_mp_d[0]` is least significant).
//! - Magnitude limb count is `|_mp_size|`, sign is `sgn(_mp_size)`.
//! - **Canonical uniqueness**: zero is uniquely represented by `_mp_size == 0`
//!   (never `-0` or non-zero length with all-zero limbs). Any non-zero value is
//!   normalized so `_mp_d[|_mp_size| - 1] != 0`.
//! - **Lazy & read-only initialization (`_mp_alloc == 0`)**:
//!   - `initEmpty` sets `_mp_alloc = 0, _mp_size = 0, _mp_d = null`, deferring heap
//!     allocation until the first write.
//!   - `roinitN` sets `_mp_alloc = 0` with `_mp_d` pointing to caller read-only storage;
//!     on first mutation, `ensureAlloc` allocates owned storage, copies existing limbs
//!     (copy-on-write promotion), and never frees or mutates the caller's read-only array.
//! - **Strong OOM safety**: `ensureAlloc` and `setMag` update struct fields only after
//!   allocation/reallocation succeeds.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");

pub const Limb = types.Limb;
pub const Size = types.Size;
pub const BitCount = types.BitCount;
pub const MpzStruct = types.MpzStruct;

/// Return magnitude limb count `|_mp_size|`, widening to `i64` before negation so
/// `INT32_MIN` (if ever formed) cannot trigger signed `c_int` overflow.
pub fn magnitudeLength(x: *const MpzStruct) usize {
    const s = x._mp_size;
    return @intCast(if (s < 0) -@as(i64, s) else @as(i64, s));
}

/// Return `true` iff `x < 0`.
pub fn isNegative(x: *const MpzStruct) bool {
    return x._mp_size < 0;
}

/// Return `true` iff `x == 0`.
pub fn isZero(x: *const MpzStruct) bool {
    return x._mp_size == 0;
}

/// Return immutable normalized magnitude slice (LSW-first, empty slice if `x == 0`).
pub fn limbsConst(x: *const MpzStruct) []const Limb {
    const n = magnitudeLength(x);
    if (n == 0) return &.{};
    return x._mp_d.?[0..n];
}

/// Return mutable normalized magnitude slice (LSW-first, empty slice if `x == 0`).
pub fn limbsMutable(x: *MpzStruct) []Limb {
    const n = magnitudeLength(x);
    if (n == 0) return &.{};
    return x._mp_d.?[0..n];
}

/// Lazy-initialize `x` to zero with `_mp_alloc == 0` and no heap allocation (`mpz_init` core).
pub fn initEmpty(x: *MpzStruct) void {
    x._mp_alloc = 0;
    x._mp_size = 0;
    x._mp_d = null;
}

/// Free owned limb storage if `_mp_alloc > 0` and reset `x` to empty zero state.
pub fn clear(allocator: memory.Allocator, x: *MpzStruct) void {
    if (x._mp_alloc > 0) {
        const cap: usize = @intCast(x._mp_alloc);
        memory.freeLimbs(allocator, x._mp_d.?[0..cap]);
    }
    x._mp_alloc = 0;
    x._mp_size = 0;
    x._mp_d = null;
}

/// Ensure `x` owns a writable buffer of at least `needed` limbs (allocating at least `1`
/// limb when `needed == 0` and `_mp_alloc == 0`), preserving existing contents.
/// Safe when `x._mp_alloc == 0` (promotes lazy init or `roinitN` via copy-on-write).
/// Leaves `x` unmodified on allocation failure.
pub fn ensureAllocation(allocator: memory.Allocator, x: *MpzStruct, needed: usize) memory.Allocator.Error![*]Limb {
    if (needed > std.math.maxInt(c_int)) return error.OutOfMemory;
    if (needed == 0) {
        if (x._mp_alloc > 0) return x._mp_d.?;
        const mem = try memory.allocLimbs(allocator, 1);
        x._mp_alloc = 1;
        x._mp_d = mem.ptr;
        return mem.ptr;
    }
    const old_alloc: usize = if (x._mp_alloc > 0) @intCast(x._mp_alloc) else 0;
    if (old_alloc >= needed) {
        return x._mp_d.?;
    }
    if (old_alloc == 0) {
        const mem = try memory.allocLimbs(allocator, needed);
        const cur_len = @min(magnitudeLength(x), needed);
        if (cur_len > 0 and x._mp_d != null) {
            @memcpy(mem[0..cur_len], x._mp_d.?[0..cur_len]);
        }
        x._mp_alloc = @intCast(needed);
        x._mp_d = mem.ptr;
        return mem.ptr;
    }
    const old_slice = x._mp_d.?[0..old_alloc];
    const new_slice = try memory.reallocLimbs(allocator, old_slice, needed);
    x._mp_alloc = @intCast(needed);
    x._mp_d = new_slice.ptr;
    return new_slice.ptr;
}

/// Strip leading zero limbs from `s` and return the normalized limb length (`0` if all zero).
pub fn normalizeLength(s: []const Limb) usize {
    var n = s.len;
    while (n > 0 and s[n - 1] == 0) {
        n -= 1;
    }
    return n;
}

/// Normalize `x._mp_size` after writing up to `raw_len` magnitude limbs into `x._mp_d`,
/// enforcing unique canonical zero (`_mp_size = 0`) if all written limbs are zero.
pub fn normalize(x: *MpzStruct, raw_len: usize, neg: bool) void {
    if (raw_len == 0 or x._mp_d == null) {
        x._mp_size = 0;
        return;
    }
    const n = normalizeLength(x._mp_d.?[0..raw_len]);
    if (n == 0) {
        x._mp_size = 0;
    } else {
        const sn: c_int = @intCast(n);
        x._mp_size = if (neg) -sn else sn;
    }
}

/// Set `x` to `(-1)^neg * src` (normalized). Skips copying only when `x._mp_d.? == src.ptr`
/// AND `x._mp_alloc > 0`; read-only (`_mp_alloc == 0`) buffers pointing at `src` are promoted
/// to owned writable storage first so later mutations never write into `roinitN` storage.
pub fn setMagnitude(allocator: memory.Allocator, x: *MpzStruct, src: []const Limb, neg: bool) memory.Allocator.Error!void {
    const n = normalizeLength(src);
    if (n == 0) {
        x._mp_size = 0;
        return;
    }
    if (x._mp_alloc == 0 or x._mp_d == null or x._mp_d.? != src.ptr) {
        const dst = try ensureAllocation(allocator, x, n);
        @memcpy(dst[0..n], src[0..n]);
    }
    const sn: c_int = @intCast(n);
    x._mp_size = if (neg) -sn else sn;
}

/// Exact bit length `ceil(log2(|x| + 1))` (`0` when `x == 0`, else `floor(log2(|x|)) + 1`).
pub fn bitLength(x: *const MpzStruct) usize {
    const n = magnitudeLength(x);
    if (n == 0) return 0;
    const d = x._mp_d.?;
    return (n - 1) * 64 + (64 - @as(usize, @clz(d[n - 1])));
}

/// Allocate a standalone temporary copy of `x` (caller must `clear(allocator, &tmp)`).
pub fn copyToTemporary(allocator: memory.Allocator, x: *const MpzStruct) memory.Allocator.Error!MpzStruct {
    var tmp: MpzStruct = undefined;
    initEmpty(&tmp);
    errdefer clear(allocator, &tmp);
    try setMagnitude(allocator, &tmp, limbsConst(x), isNegative(x));
    return tmp;
}
