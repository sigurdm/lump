// SPDX-License-Identifier: MIT OR Apache-2.0
//! Low-level unsigned multi-limb (`[]Limb`) Zig slice interface to MPN arithmetic.
//!
//! Preconditions & aliasing contracts:
//! - Slices represent unsigned integers in little-endian limb order (LSW at index `0`).
//! - Functions taking asymmetrical operands (`add`, `sub`, `mul`, `divRem`) generally require
//!   `s1.len >= s2.len` (enforced at runtime via `@panic`) and sufficient output slice lengths (`rp.len >= ...`).
//! - In-place `rp == s1` / `rp == s2` exact aliasing is supported by elementwise/linear ops,
//!   while general partial overlaps are invalid EXCEPT where documented (`shiftLeft`, `shiftRight`,
//!   `copyIncreasing`, `copyDecreasing`).
//! - **Destructive / normalized inputs**:
//!   - `sqrtRem`, `gcd`, and `extendedGcd` require normalized operands with non-zero MSW; `gcd` also
//!     requires odd second operand `yp` with `xp.len >= yp.len`.
//!   - **`gcd` and `extendedGcd` clobber input slices `xp`/`yp` (`up`/`vp`) in place.**
//!   - **`formatRawDigits` clobbers `s1p` in place** for non-power-of-two bases below the DC threshold.
//!   - **`formatRawDigits` and `parseRawDigits` operate on raw numerical byte values `0..base-1` (NOT ASCII)**.

const std = @import("std");
const types = @import("../types.zig");
const limbs_add_sub = @import("../limbs/add_sub.zig");
const limbs_shift = @import("../limbs/shift_bit.zig");
const limbs_mul = @import("../limbs/multiplication.zig");
const limbs_div = @import("../limbs/division.zig");
const limbs_sqrt = @import("../limbs/square_root.zig");
const limbs_gcd = @import("../limbs/gcd.zig");
const limbs_radix = @import("../limbs/radix_conversion.zig");

const Allocator = std.mem.Allocator;
pub const Limb = types.Limb;

/// Result returned by `extendedGcd` (`gcd_length` normalized limbs, `cofactor_size` signed limb count).
pub const ExtendedGcdResult = struct {
    gcd_length: usize,
    cofactor_size: isize,
};

/// Add single limb `s2_limb` to `s1` (`rp = s1 + s2_limb`), returning carry-out `{0, 1}`.
pub fn addLimb(rp: []Limb, s1: []const Limb, s2_limb: Limb) Limb {
    if (s1.len == 0 or rp.len < s1.len) @panic("limbs.addLimb: invalid slice lengths");
    return limbs_add_sub.addLimb(rp[0..s1.len], s1, s2_limb);
}

/// Subtract single limb `s2_limb` from `s1` (`rp = s1 - s2_limb`), returning borrow-out `{0, 1}`.
pub fn subLimb(rp: []Limb, s1: []const Limb, s2_limb: Limb) Limb {
    if (s1.len == 0 or rp.len < s1.len) @panic("limbs.subLimb: invalid slice lengths");
    return limbs_add_sub.subLimb(rp[0..s1.len], s1, s2_limb);
}

/// Multi-limb addition `rp = s1 + s2` (`s1.len >= s2.len`), returning carry-out `{0, 1}`.
pub fn add(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    if (s2.len == 0 or s1.len < s2.len or rp.len < s1.len) @panic("limbs.add: invalid slice lengths");
    return limbs_add_sub.add(rp[0..s1.len], s1, s2);
}

/// Multi-limb subtraction `rp = s1 - s2` (`s1.len >= s2.len`), returning borrow-out `{0, 1}`.
pub fn sub(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    if (s2.len == 0 or s1.len < s2.len or rp.len < s1.len) @panic("limbs.sub: invalid slice lengths");
    return limbs_add_sub.sub(rp[0..s1.len], s1, s2);
}

/// Equal-length addition `rp = s1 + s2` (`rp.len == s1.len == s2.len`), returning carry-out.
pub fn addEqual(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    if (s1.len == 0 or rp.len != s1.len or s2.len != s1.len) @panic("limbs.addEqual: slice length mismatch");
    return limbs_add_sub.addEqual(rp, s1, s2);
}

/// Equal-length subtraction `rp = s1 - s2` (`rp.len == s1.len == s2.len`), returning borrow-out.
pub fn subEqual(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    if (s1.len == 0 or rp.len != s1.len or s2.len != s1.len) @panic("limbs.subEqual: slice length mismatch");
    return limbs_add_sub.subEqual(rp, s1, s2);
}

/// Two's-complement negation `rp = -sp mod 2^(64*n)`, returning borrow (`0` iff `sp == 0`).
pub fn neg(rp: []Limb, sp: []const Limb) Limb {
    if (sp.len == 0 or rp.len < sp.len) @panic("limbs.neg: invalid slice lengths");
    return limbs_add_sub.neg(rp[0..sp.len], sp);
}

/// Single-limb multiplication `rp = s1 * v`, returning high carry limb.
pub fn mulLimb(rp: []Limb, s1: []const Limb, v: Limb) Limb {
    if (s1.len == 0 or rp.len < s1.len) @panic("limbs.mulLimb: invalid slice lengths");
    return limbs_mul.mulLimb(rp[0..s1.len], s1, v);
}

/// Multiply-accumulate `rp += s1 * v`, returning high carry limb.
pub fn addMulLimb(rp: []Limb, s1: []const Limb, v: Limb) Limb {
    if (s1.len == 0 or rp.len < s1.len) @panic("limbs.addMulLimb: invalid slice lengths");
    return limbs_mul.addMulLimb(rp[0..s1.len], s1, v);
}

/// Multiply-subtract `rp -= s1 * v`, returning high borrow limb.
pub fn subMulLimb(rp: []Limb, s1: []const Limb, v: Limb) Limb {
    if (s1.len == 0 or rp.len < s1.len) @panic("limbs.subMulLimb: invalid slice lengths");
    return limbs_mul.subMulLimb(rp[0..s1.len], s1, v);
}

/// Unbalanced product `rp[0 .. s1.len + s2.len] = s1 * s2` (`s1.len >= s2.len`), returning top limb.
pub fn mul(allocator: Allocator, rp: []Limb, s1: []const Limb, s2: []const Limb) Allocator.Error!Limb {
    if (s2.len == 0 or s1.len < s2.len) @panic("limbs.mul: invalid operand lengths");
    const need = std.math.add(usize, s1.len, s2.len) catch @panic("limbs.mul: output length overflow");
    if (rp.len < need) @panic("limbs.mul: destination slice too short");
    return limbs_mul.mul(allocator, rp[0..need], s1, s2);
}

/// Balanced `n x n` product `rp[0 .. 2*s1.len] = s1 * s2`. Disjoint output required.
pub fn mulEqual(allocator: Allocator, rp: []Limb, s1: []const Limb, s2: []const Limb) Allocator.Error!void {
    if (s1.len == 0 or s2.len != s1.len) @panic("limbs.mulEqual: invalid operand lengths");
    const need = std.math.mul(usize, 2, s1.len) catch @panic("limbs.mulEqual: output length overflow");
    if (rp.len < need) @panic("limbs.mulEqual: destination slice too short");
    return limbs_mul.mulEqual(allocator, rp[0..need], s1, s2);
}

/// Square `rp[0 .. 2*s1.len] = s1^2`. Disjoint output required.
pub fn square(allocator: Allocator, rp: []Limb, s1: []const Limb) Allocator.Error!void {
    if (s1.len == 0) @panic("limbs.square: empty operand");
    const need = std.math.mul(usize, 2, s1.len) catch @panic("limbs.square: output length overflow");
    if (rp.len < need) @panic("limbs.square: destination slice too short");
    return limbs_mul.square(allocator, rp[0..need], s1);
}

/// Single-limb division `s2 / d` with `qxn` fractional limbs, writing quotient to `qp` and returning remainder.
pub fn divRemLimb(qp: []Limb, qxn: usize, s2: []const Limb, d: Limb) Limb {
    if (d == 0) @panic("limbs.divRemLimb: division by zero");
    const need = std.math.add(usize, s2.len, qxn) catch @panic("limbs.divRemLimb: quotient length overflow");
    if (qp.len < need) @panic("limbs.divRemLimb: quotient slice too short");
    return limbs_div.divRemLimb(qp.ptr, qxn, s2, d);
}

/// Single-limb remainder `s1 mod d` (`d != 0`).
pub fn modLimb(s1: []const Limb, d: Limb) Limb {
    if (d == 0) @panic("limbs.modLimb: division by zero");
    return limbs_div.modLimb(s1, d);
}

/// Exact division `dst = src / d` assuming `d | src` (`d != 0`; Jebelean Hensel lift).
pub fn divExactLimb(dst: []Limb, src: []const Limb, d: Limb) void {
    if (d == 0) @panic("limbs.divExactLimb: division by zero");
    if (src.len == 0 or dst.len < src.len) @panic("limbs.divExactLimb: invalid slice lengths");
    limbs_div.divExactLimb(dst[0..src.len], src, d);
}

/// Euclidean quotient-remainder `np / dp` (`np.len >= dp.len >= 1`, `dp[last] != 0`, `qxn == 0` required).
/// Writes `np.len - dp.len + 1` quotient limbs to `qp` and `dp.len` remainder limbs to `rp`.
pub fn divRem(allocator: Allocator, qp: []Limb, rp: []Limb, qxn: usize, np: []const Limb, dp: []const Limb) Allocator.Error!void {
    if (qxn != 0) @panic("limbs.divRem: qxn must be 0");
    if (dp.len == 0 or np.len < dp.len) @panic("limbs.divRem: invalid dividend/divisor lengths");
    if (dp[dp.len - 1] == 0) @panic("limbs.divRem: divisor most significant limb must be non-zero");
    if (qp.len < np.len - dp.len + 1) @panic("limbs.divRem: quotient slice too short");
    if (rp.len < dp.len) @panic("limbs.divRem: remainder slice too short");
    return limbs_div.divRem(allocator, qp.ptr, rp.ptr, qxn, np, dp);
}

/// Left shift `sp` by `count` (`1 <= count <= 63` bits; returns shifted-out MSW bits).
/// Aliasing: safe for `rp.ptr >= sp.ptr` or in-place (`rp.ptr == sp.ptr`).
pub fn shiftLeft(rp: []Limb, sp: []const Limb, count: u6) Limb {
    if (count == 0 or sp.len == 0 or rp.len < sp.len) @panic("limbs.shiftLeft: invalid count or slice lengths");
    return limbs_shift.shiftLeft(rp[0..sp.len], sp, count);
}

/// Right shift `sp` by `count` (`1 <= count <= 63` bits; returns shifted-out LSW bits left-aligned).
/// Aliasing: safe for `rp.ptr <= sp.ptr` or in-place (`rp.ptr == sp.ptr`).
pub fn shiftRight(rp: []Limb, sp: []const Limb, count: u6) Limb {
    if (count == 0 or sp.len == 0 or rp.len < sp.len) @panic("limbs.shiftRight: invalid count or slice lengths");
    return limbs_shift.shiftRight(rp[0..sp.len], sp, count);
}

/// Equal-length lexicographic magnitude comparison (`s1.len == s2.len`).
pub fn order(s1: []const Limb, s2: []const Limb) std.math.Order {
    if (s1.len != s2.len) @panic("limbs.order: slice length mismatch");
    const c = limbs_shift.compare(s1, s2);
    if (c < 0) return .lt;
    if (c > 0) return .gt;
    return .eq;
}

/// Return `true` iff every limb of `sp` is `0`.
pub fn isZero(sp: []const Limb) bool {
    return limbs_shift.isZero(sp) != 0;
}

/// Copy `src` to `dst` in increasing index order (safe when `dst.ptr <= src.ptr`).
pub fn copyIncreasing(dst: []Limb, src: []const Limb) void {
    if (dst.len < src.len) @panic("limbs.copyIncreasing: destination slice too short");
    limbs_shift.copyIncreasing(dst[0..src.len], src);
}

/// Copy `src` to `dst` in decreasing index order (safe when `dst.ptr >= src.ptr`).
pub fn copyDecreasing(dst: []Limb, src: []const Limb) void {
    if (dst.len < src.len) @panic("limbs.copyDecreasing: destination slice too short");
    limbs_shift.copyDecreasing(dst[0..src.len], src);
}

/// Fill `rp` with zero limbs.
pub fn zero(rp: []Limb) void {
    limbs_shift.zero(rp);
}

/// Bitwise NOT (`rp[i] = ~sp[i]`).
pub fn bitNot(rp: []Limb, sp: []const Limb) void {
    if (rp.len < sp.len) @panic("limbs.bitNot: destination slice too short");
    limbs_shift.bitNot(rp[0..sp.len], sp);
}

/// Count set bits in `sp`.
pub fn popCount(sp: []const Limb) usize {
    return @intCast(limbs_shift.popCount(sp));
}

/// Hamming distance (differing bits) between equal-length `s1` and `s2`.
pub fn hammingDistance(s1: []const Limb, s2: []const Limb) usize {
    if (s1.len != s2.len) @panic("limbs.hammingDistance: slice length mismatch");
    return @intCast(limbs_shift.hammingDistance(s1, s2));
}

/// Bounded scan for first `0` bit at index `>= starting_bit` inside `s`, or `null` if none in slice.
pub fn scan0(s: []const Limb, starting_bit: usize) ?usize {
    const total_bits = s.len * 64;
    if (starting_bit >= total_bits) return null;
    var idx = starting_bit / 64;
    const off: u6 = @intCast(starting_bit % 64);
    var w: Limb = (~s[idx]) & (@as(Limb, std.math.maxInt(Limb)) << off);
    while (w == 0) {
        idx += 1;
        if (idx >= s.len) return null;
        w = ~s[idx];
    }
    return idx * 64 + @as(usize, @ctz(w));
}

/// Bounded scan for first `1` bit at index `>= starting_bit` inside `s`, or `null` if none in slice.
pub fn scan1(s: []const Limb, starting_bit: usize) ?usize {
    const total_bits = s.len * 64;
    if (starting_bit >= total_bits) return null;
    var idx = starting_bit / 64;
    const off: u6 = @intCast(starting_bit % 64);
    var w: Limb = s[idx] & (@as(Limb, std.math.maxInt(Limb)) << off);
    while (w == 0) {
        idx += 1;
        if (idx >= s.len) return null;
        w = s[idx];
    }
    return idx * 64 + @as(usize, @ctz(w));
}

/// Integer square root `r1p = floor(sqrt(sp))` and optional remainder `r2p = sp - r1p^2` (returns rem len).
pub fn sqrtRem(allocator: Allocator, r1p: []Limb, r2p_opt: ?[]Limb, sp: []const Limb) Allocator.Error!usize {
    if (sp.len == 0 or sp[sp.len - 1] == 0) @panic("limbs.sqrtRem: operand must be non-empty and normalized");
    if (r1p.len < (sp.len + 1) / 2) @panic("limbs.sqrtRem: root slice too short");
    if (r2p_opt) |r2p| {
        if (r2p.len < sp.len) @panic("limbs.sqrtRem: remainder slice too short");
    }
    return limbs_sqrt.sqrtRem(allocator, r1p.ptr, if (r2p_opt) |r| r.ptr else null, sp);
}

/// Exact perfect-square predicate.
pub fn isPerfectSquare(allocator: Allocator, sp: []const Limb) Allocator.Error!bool {
    return (try limbs_sqrt.isPerfectSquare(allocator, sp)) != 0;
}

/// Single-limb GCD `gcd(xp, ylimb)` (`ylimb != 0`, `xp.len >= 1`). Does not clobber `xp`.
pub fn gcdLimb(xp: []const Limb, ylimb: Limb) Limb {
    if (xp.len == 0 or ylimb == 0) @panic("limbs.gcdLimb: empty operand or zero divisor");
    return limbs_gcd.gcdLimb(xp, ylimb);
}

/// Multi-limb GCD `gp = gcd(xp, yp)` (`xp.len >= yp.len >= 1`, `yp` odd, MSW non-zero).
/// **Clobbers both `xp` and `yp` in place.**
pub fn gcd(allocator: Allocator, gp: []Limb, xp: []Limb, yp: []Limb) Allocator.Error!usize {
    if (yp.len == 0 or xp.len < yp.len) @panic("limbs.gcd: invalid operand lengths");
    if ((yp[0] & 1) == 0) @panic("limbs.gcd: second operand must be odd");
    if (xp[xp.len - 1] == 0 or yp[yp.len - 1] == 0) @panic("limbs.gcd: operands must be normalized");
    if (gp.len < yp.len) @panic("limbs.gcd: output slice gp too short");
    return limbs_gcd.gcd(allocator, gp.ptr, xp, yp);
}

/// Extended GCD returning `{ gcd_length, cofactor_size }` (`cofactor_size` signed limb count). **Clobbers `up` and `vp`.**
pub fn extendedGcd(allocator: Allocator, gp: []Limb, sp: []Limb, up: []Limb, vp: []Limb) Allocator.Error!ExtendedGcdResult {
    if (vp.len == 0 or up.len < vp.len) @panic("limbs.extendedGcd: invalid operand lengths");
    if (up[up.len - 1] == 0 or vp[vp.len - 1] == 0) @panic("limbs.extendedGcd: operands must be normalized");
    if (gp.len < vp.len) @panic("limbs.extendedGcd: output slice gp too short");
    if (sp.len < vp.len + 1) @panic("limbs.extendedGcd: cofactor slice sp too short");
    var sn: types.Size = 0;
    const gn = try limbs_gcd.extendedGcd(allocator, gp.ptr, sp.ptr, &sn, up, vp);
    return .{ .gcd_length = gn, .cofactor_size = @intCast(sn) };
}

/// Exact or `+1` digit length upper bound of `xp` in radix `base in 2..=256`.
pub fn sizeInBase(xp: []const Limb, base: u16) usize {
    if (base < 2 or base > 256) @panic("limbs.sizeInBase: base must be in 2..=256");
    return limbs_radix.sizeInBase(xp, @intCast(base));
}

/// Format `s1p` into big-endian **raw digit bytes `0..base-1` (NOT ASCII)** in `base in 2..=256`;
/// **clobbers `s1p`** for non-power-of-two bases below `str_get_dc_min`. Traps cleanly if `out_digits` is too small.
pub fn formatRawDigits(allocator: Allocator, out_digits: []u8, base: u16, s1p: []Limb) Allocator.Error!usize {
    if (base < 2 or base > 256) @panic("limbs.formatRawDigits: base must be in 2..=256");
    const need = limbs_radix.sizeInBase(s1p, @intCast(base));
    if (out_digits.len >= need) {
        return limbs_radix.formatDigits(allocator, out_digits.ptr, @intCast(base), s1p);
    }
    var stack_tmp: [256]u8 = undefined;
    const heap_tmp = if (need > stack_tmp.len) try allocator.alloc(u8, need) else null;
    defer if (heap_tmp) |h| allocator.free(h);
    const buf = if (heap_tmp) |h| h else stack_tmp[0..need];
    const nd = try limbs_radix.formatDigits(allocator, buf.ptr, @intCast(base), s1p);
    if (nd > out_digits.len) @panic("limbs.formatRawDigits: out_digits buffer too small");
    @memcpy(out_digits[0..nd], buf[0..nd]);
    return nd;
}

/// Parse big-endian **raw digit bytes `0..base-1` (NOT ASCII)** in `base in 2..=256` into `rp`,
/// returning normalized limb length (`0` for all-zero input). Traps cleanly if `rp` cannot hold the result.
pub fn parseRawDigits(allocator: Allocator, rp: []Limb, in_digits: []const u8, base: u16) Allocator.Error!usize {
    if (base < 2 or base > 256) @panic("limbs.parseRawDigits: base must be in 2..=256");
    var start: usize = 0;
    while (start < in_digits.len and in_digits[start] == 0) : (start += 1) {}
    const digits = in_digits[start..];
    if (digits.len == 0) return 0;

    for (digits) |d| {
        if (d >= base) @panic("limbs.parseRawDigits: digit >= base");
    }

    const max_bits: u128 = if (std.math.isPowerOfTwo(base))
        @as(u128, digits.len) * @ctz(base)
    else
        @intFromFloat(@ceil(@as(f64, @floatFromInt(digits.len)) * @log2(@as(f64, @floatFromInt(base)))));
    const max_limbs: usize = @intCast((max_bits - 1) / 64 + 1);
    if (rp.len >= max_limbs) {
        return limbs_radix.parseDigits(allocator, rp.ptr, digits.ptr, digits.len, @intCast(base));
    }
    const tmp = try allocator.alloc(Limb, max_limbs);
    defer allocator.free(tmp);
    const rn = try limbs_radix.parseDigits(allocator, tmp.ptr, digits.ptr, digits.len, @intCast(base));
    if (rn > rp.len) @panic("limbs.parseRawDigits: destination slice rp too small");
    @memcpy(rp[0..rn], tmp[0..rn]);
    return rn;
}
