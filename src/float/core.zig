// SPDX-License-Identifier: MIT OR Apache-2.0
//! Core `MpfStruct` representation and normalization primitives.
//!
//! Mathematical representation (compatible with public GNU MP `mpf_t` ABI):
//! - Value equals `sgn(_mp_size) * sum_{i=0}^{n-1} _mp_d[i] * B^(i + _mp_exp - n)`,
//!   where `B = 2^64` and `n = |_mp_size|`.
//! - **Canonical invariants**:
//!   - Zero is represented strictly by `_mp_size == 0` and `_mp_exp == 0`.
//!   - Normalized non-zero numbers have `_mp_d[n - 1] != 0` (most significant limb non-zero)
//!     and trailing zero limbs stripped (`_mp_d[0] != 0`).
//!   - Precision `_mp_prec` stores the maximum significant limb count `>= 2`; physical buffer
//!     allocation is `_mp_prec + 1` limbs (`allocCount`) so an unaligned value with leading zeros in
//!     its top limb still holds at least `(prec_limbs - 1) * 64` bits of precision plus guard bits.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");

pub const Limb = types.Limb;
pub const Exponent = types.Exponent;
pub const BitCount = types.BitCount;
pub const MpfStruct = types.MpfStruct;

/// Process-wide default precision in bits (`mpf_set_default_prec`/`mpf_get_default_prec`), default `64`.
var default_prec_bits_atomic: std.atomic.Value(usize) = .init(64);

/// Atomically load the default precision in bits.
pub fn getDefaultPrecisionBits() usize {
    return default_prec_bits_atomic.load(.acquire);
}

/// Atomically store the default precision in bits.
pub fn setDefaultPrecisionBits(bits: usize) void {
    default_prec_bits_atomic.store(bits, .release);
}

/// Convert requested bit precision `bits` (`>= 64`) to `_mp_prec` limb count `ceil(max(64, bits)/64) + 1`.
/// Adding `+ 1` limb guarantees at least `bits` significant bits even when MSW has leading zeros.
pub fn precisionBitsToLimbs(bits: usize) c_int {
    const b: usize = @max(@as(usize, 64), bits);
    const limbs = types.bitsToLimbs(b) + 1;
    if (limbs > std.math.maxInt(c_int)) @panic("precision overflows c_int limb count");
    return @intCast(limbs);
}

/// Recover bit precision represented by stored `_mp_prec` limb count (`>= 64` bits).
pub fn limbsToPrecisionBits(prec_limbs: c_int) usize {
    if (prec_limbs <= 1) return 64;
    return @as(usize, @intCast(prec_limbs - 1)) * 64;
}

/// Return number of stored mantissa limbs `|_mp_size|` (widened to `i64` before negating).
pub fn magnitudeLength(x: *const MpfStruct) usize {
    const s = x._mp_size;
    return @intCast(if (s < 0) -@as(i64, s) else @as(i64, s));
}

/// Return `true` iff `x < 0`.
pub fn isNegative(x: *const MpfStruct) bool {
    return x._mp_size < 0;
}

/// Return `true` iff `x == 0`.
pub fn isZero(x: *const MpfStruct) bool {
    return x._mp_size == 0;
}

/// Return immutable mantissa slice `_mp_d[0 .. |_mp_size|]` (empty if `x == 0`).
pub fn limbsConst(x: *const MpfStruct) []const Limb {
    const n = magnitudeLength(x);
    if (n == 0) return &.{};
    return x._mp_d.?[0..n];
}

/// Total allocated capacity in limbs (`_mp_prec + 1`) owned by `x._mp_d`.
pub fn allocationCount(x: *const MpfStruct) usize {
    return @as(usize, @intCast(x._mp_prec)) + 1;
}

/// Normalize `mag[0..mag.len]` representing value `mag * B^(exp_in - mag.len)`
/// and store at `rop`'s precision (at most `rop._mp_prec` significant limbs, truncating excess
/// low limbs and stripping leading/trailing zeros). Safe even if `mag.ptr == rop._mp_d`.
pub fn setNormalizedLimbs(rop: *MpfStruct, mag: []const Limb, exp_in: Exponent, neg: bool) void {
    var hi = mag.len;
    var exp = exp_in;
    while (hi > 0 and mag[hi - 1] == 0) {
        hi -= 1;
        exp -= 1;
    }
    if (hi == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }

    const max_limbs: usize = @intCast(@max(@as(c_int, 1), rop._mp_prec));
    const start_trunc = if (hi > max_limbs) hi - max_limbs else 0;
    var lo = start_trunc;
    while (lo < hi and mag[lo] == 0) {
        lo += 1;
    }

    const out_len = hi - lo;
    const dst = rop._mp_d.?;
    if (dst != mag.ptr or lo != 0) {
        for (0..out_len) |i| {
            dst[i] = mag[lo + i];
        }
    }
    rop._mp_exp = exp;
    const sn: c_int = @intCast(out_len);
    rop._mp_size = if (neg) -sn else sn;
}

/// Exact radix-2 position `floor(log2(|x|)) + 1` (`_mp_exp * 64 - clz(msw)`), or `0` for `x == 0`.
pub fn bitLength(x: *const MpfStruct) i128 {
    const n = magnitudeLength(x);
    if (n == 0) return 0;
    const top = x._mp_d.?[n - 1];
    return @as(i128, x._mp_exp) * 64 - @as(i128, @clz(top));
}

/// Allocate an independent heap copy of `x` (caller must `init_set.clear(allocator, &tmp)`).
pub fn copyToTemporary(allocator: std.mem.Allocator, x: *const MpfStruct) std.mem.Allocator.Error!MpfStruct {
    const alloc_n = allocationCount(x);
    const mem = try memory.allocLimbs(allocator, alloc_n);
    const n = magnitudeLength(x);
    if (n > 0) {
        @memcpy(mem[0..n], x._mp_d.?[0..n]);
    }
    return .{
        ._mp_prec = x._mp_prec,
        ._mp_size = x._mp_size,
        ._mp_exp = x._mp_exp,
        ._mp_d = mem.ptr,
    };
}
