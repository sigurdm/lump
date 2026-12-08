// SPDX-License-Identifier: MIT OR Apache-2.0
//! C-ABI primitive typedefs and struct layouts matching `include/gmp.h`.
//!
//! Uses a nail-free 64-bit little-endian limb model (`GMP_NAIL_BITS == 0`) with
//! `c_long`/`c_ulong` matching LP64 (64-bit Unix) and LLP64 (64-bit Windows) ABIs.

const std = @import("std");
const builtin = @import("builtin");

comptime {
    if (@bitSizeOf(usize) != 64 and builtin.cpu.arch != .wasm32) {
        @compileError("lump requires a 64-bit target or wasm32 (64-bit limbs)");
    }
    if (builtin.cpu.arch.endian() != .little) {
        @compileError("lump requires a little-endian target");
    }
    if (@sizeOf(c_int) != 4) {
        @compileError("lump C ABI requires 32-bit c_int (__mpz_struct layout)");
    }
    if (@sizeOf(c_long) != 4 and @sizeOf(c_long) != 8) {
        @compileError("lump C ABI requires 32-bit (LLP64) or 64-bit (LP64) c_long");
    }
}

/// 64-bit unsigned radix-$2^{64}$ digit (`mp_limb_t`), zero nail bits.
pub const Limb = u64;
/// 128-bit double-width unsigned integer used for widening multiply-accumulate steps.
pub const DoubleLimb = u128;
/// Signed 64-bit limb (`mp_limb_signed_t`).
pub const SignedLimb = i64;
/// Signed C limb-count type (`mp_size_t`, matches C `long`: 64-bit on LP64, 32-bit on Win64 LLP64).
pub const Size = c_long;
/// Signed floating-point limb exponent type (`mp_exp_t`, matches C `long`).
pub const Exponent = c_long;
/// Unsigned bit-count type (`mp_bitcnt_t`, matches C `unsigned long`).
pub const BitCount = c_ulong;

/// Number of value bits per `Limb` (`GMP_LIMB_BITS == GMP_NUMB_BITS == 64`).
pub const LIMB_BITS: comptime_int = 64;

/// C-ABI `mpz_t` element (`__mpz_struct` in `include/gmp.h`): sign-magnitude base-$2^{64}$.
/// `_mp_alloc == 0` marks either a lazily allocated zero or an unowned read-only view
/// (`MPZ_ROINIT_N`); `_mp_d` stores little-endian limbs with nonzero MSW when `_mp_size != 0`.
pub const MpzStruct = extern struct {
    _mp_alloc: c_int,
    _mp_size: c_int,
    _mp_d: ?[*]Limb,
};

/// C-ABI `mpq_t` element (`__mpq_struct` in `include/gmp.h`): numerator/denominator pair.
/// Canonical form maintains `_mp_den > 0`, `gcd(|_mp_num|, _mp_den) == 1`, and zero as `0/1`.
pub const MpqStruct = extern struct {
    _mp_num: MpzStruct,
    _mp_den: MpzStruct,
};

/// C-ABI `mpf_t` element (`__mpf_struct` in `include/gmp.h`): radix-$2^{64}$ float.
/// Buffers hold `_mp_prec + 1` allocated limbs with value `sgn(_mp_size) * mag * B^(_mp_exp - |_mp_size|)`.
pub const MpfStruct = extern struct {
    _mp_prec: c_int,
    _mp_size: c_int,
    _mp_exp: Exponent,
    _mp_d: ?[*]Limb,
};

/// ABI-compatible opaque storage matching `__gmp_randstate_struct` in `include/gmp.h`
/// (32 bytes / pointer-aligned on 64-bit targets; `_mp_state` points to `RandImpl`).
pub const RandStateStruct = extern struct {
    _mp_state: ?*anyopaque,
    _mp_reserved: [3]usize,
};

/// Export a C-ABI function under both its public symbol name (e.g. `"mpn_add_n"`)
/// and GMP's prefixed ABI symbol name (e.g. `"__gmpn_add_n"`) with zero wrapper overhead.
pub fn exportDual(comptime public_name: []const u8, comptime abi_name: []const u8, comptime func: anytype) void {
    @export(&func, .{ .name = public_name });
    @export(&func, .{ .name = abi_name });
}

/// Converts a non-negative C `mp_size_t` to `usize`, asserting `n >= 0`.
pub fn sizeToUsize(n: Size) usize {
    std.debug.assert(n >= 0);
    return @intCast(n);
}

/// Computes `ceil(bits / 64)` without overflowing `bits + 63` near `maxInt(usize)`.
pub inline fn bitsToLimbs(bits: usize) usize {
    if (bits == 0) return 0;
    return ((bits - 1) >> 6) + 1;
}

/// Saturates signed integer `val` into `[minInt(T), maxInt(T)]` without `@intCast` UB.
pub inline fn clampCast(comptime T: type, val: anytype) T {
    const lo = std.math.minInt(T);
    const hi = std.math.maxInt(T);
    if (val <= lo) return lo;
    if (val >= hi) return hi;
    return @intCast(val);
}

test "bitsToLimbs and clampCast handle overflow boundaries" {
    try std.testing.expectEqual(@as(usize, 0), bitsToLimbs(0));
    try std.testing.expectEqual(@as(usize, 1), bitsToLimbs(1));
    try std.testing.expectEqual(@as(usize, 1), bitsToLimbs(64));
    try std.testing.expectEqual(@as(usize, 2), bitsToLimbs(65));
    try std.testing.expectEqual(std.math.maxInt(usize) / 64 + 1, bitsToLimbs(std.math.maxInt(usize)));
    try std.testing.expectEqual(std.math.maxInt(i32), clampCast(i32, @as(i64, std.math.maxInt(i64))));
    try std.testing.expectEqual(std.math.minInt(i32), clampCast(i32, @as(i64, std.math.minInt(i64))));
}
