// SPDX-License-Identifier: MIT OR Apache-2.0
//! Single-limb and multi-limb Euclidean GCD and extended GCD dispatchers.
//!
//! Algorithms and literature:
//! - Single-limb binary GCD (`gcd1`): Josef Stein, "Computational problems associated
//!   with Racah algebra", J. Computational Physics 1(3), 1967, pp. 397–405.
//! - Multi-limb extended Lehmer / Half-GCD (`gcd`, `gcdext`) and sub-quadratic Jacobi
//!   symbol (`jacobiFast`): delegates multi-limb cases to `gcd_fast` (Lehmer 1938;
//!   Schönhage 1971; Möller 2008 & 2010).
//! - Single-limb signed extended Euclidean (`gcdext1`): Knuth, *TAOCP* Vol. 2, §4.5.2.
//!
//! C ABI contracts follow the public GNU MP manual (`mpn_gcd_1`, `mpn_gcd`, `mpn_gcdext`);
//! downstream-interoperability shims `mpn_gcd_11` (link-only) and `mpn_gcdext_1`
//! (header-declared) are governed by `CLEANROOM.md`.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const div = @import("division.zig");
const gcd_fast = @import("gcd_fast.zig");

const Limb = types.Limb;
const SignedLimb = types.SignedLimb;
const Size = types.Size;

/// Single-limb extended Euclidean algorithm (`mpn_gcdext_1` semantics).
/// Returns `g = gcd(u, v)` and sets `*s_out`, `*t_out` such that `u * s + v * t = g`
/// with minimal cofactor bounds (`|s| <= v / (2g)` and `|t| <= u / (2g)` when both non-zero).
pub fn extendedGcd1(s_out: *SignedLimb, t_out: *SignedLimb, u: Limb, v: Limb) Limb {
    if (v == 0) {
        s_out.* = if (u == 0) 0 else 1;
        t_out.* = 0;
        return u;
    }
    if (u == 0) {
        s_out.* = 0;
        t_out.* = 1;
        return v;
    }

    var r0: Limb = u;
    var r1: Limb = v;
    var s0: i128 = 1;
    var s1: i128 = 0;
    var t0: i128 = 0;
    var t1: i128 = 1;

    while (r1 != 0) {
        const q: i128 = @intCast(r0 / r1);
        const r2: Limb = r0 % r1;
        const s2: i128 = s0 - q * s1;
        const t2: i128 = t0 - q * t1;
        r0 = r1;
        r1 = r2;
        s0 = s1;
        s1 = s2;
        t0 = t1;
        t1 = t2;
    }

    s_out.* = @intCast(s0);
    t_out.* = @intCast(t0);
    return r0;
}

/// Single-by-single limb binary GCD (`mpn_gcd_11` semantics, Stein 1967).
/// Computes `gcd(u_in, v_in)` for any two limbs (returns the other operand if one is 0).
pub fn gcdSingleLimbs(u_in: Limb, v_in: Limb) Limb {
    if (u_in == 0) return v_in;
    if (v_in == 0) return u_in;
    const Shift = std.math.Log2Int(Limb);
    const shift: Shift = @intCast(@ctz(u_in | v_in));
    var u = u_in >> @intCast(@ctz(u_in));
    var v = v_in >> @intCast(@ctz(v_in));
    while (u != v) {
        if (u > v) {
            u -= v;
            u >>= @intCast(@ctz(u));
        } else {
            v -= u;
            v >>= @intCast(@ctz(v));
        }
    }
    return u << shift;
}

/// Multi-by-single limb GCD (`mpn_gcd_1` semantics): returns `gcd(xp, ylimb)` using
/// `div.mod1` reduction (when `xp.len > 1`) followed by single-limb Stein binary GCD (`gcd11`).
/// Preconditions: `xp.len >= 1`, `ylimb != 0`. Does not clobber `xp`.
pub fn gcdLimb(xp: []const Limb, ylimb: Limb) Limb {
    std.debug.assert(xp.len >= 1 and ylimb != 0);
    const a = div.modLimb(xp, ylimb);
    return gcdSingleLimbs(a, ylimb);
}

/// Multi-limb GCD (`mpn_gcd` semantics): computes `gcd(xp, yp)` into `gp`, returning its length.
/// Preconditions (public GNU MP manual): `xp.len >= yp.len >= 1`, `yp[0] & 1 == 1` (odd),
/// and top limbs non-zero. **Both `xp` and `yp` are destroyed (clobbered) during reduction.**
pub fn gcd(allocator: memory.Allocator, gp: [*]Limb, xp: []Limb, yp: []Limb) memory.Allocator.Error!usize {
    return gcd_fast.gcdFast(allocator, gp, xp, yp);
}

/// Multi-limb extended GCD (`mpn_gcdext` semantics): computes `g = gcd(up, vp)` into `gp`
/// and minimal cofactor `s` into `sp` (`*sn_out` carries signed limb count) satisfying
/// `s * U + t * V = g` (only `s` is computed; `t` is uniquely determined as `(g - s * U) / V`).
/// Preconditions: `up.len >= vp.len >= 1`, top limbs non-zero; **both `up` and `vp` are clobbered.**
pub fn extendedGcd(
    allocator: memory.Allocator,
    gp: [*]Limb,
    sp: [*]Limb,
    sn_out: *Size,
    up: []Limb,
    vp: []Limb,
) memory.Allocator.Error!usize {
    return gcd_fast.extendedGcdFast(allocator, gp, sp, sn_out, up, vp);
}

/// Multi-limb extended GCD returning the cofactor of the second operand `vp` (`t * vp == g mod up`).
/// Does not clobber `up` or `vp`.
pub fn extendedGcdSecondCofactor(
    allocator: memory.Allocator,
    gp: [*]Limb,
    tp: [*]Limb,
    tn_out: *Size,
    up: []const Limb,
    vp: []const Limb,
) memory.Allocator.Error!usize {
    return gcd_fast.extendedGcdSecondCofactor(allocator, gp, tp, tn_out, up, vp);
}

/// Sub-quadratic Jacobi symbol `(a / b) in {-1, 0, +1}` for positive `a` and odd positive `b`.
pub fn jacobiFast(allocator: memory.Allocator, a: []const Limb, b: []const Limb) memory.Allocator.Error!c_int {
    return gcd_fast.jacobiFast(allocator, a, b);
}

// C ABI wrappers

fn c_mpn_gcd_11(u: Limb, v: Limb) callconv(.c) Limb {
    return gcdSingleLimbs(u, v);
}

fn c_mpn_gcd_1(xp: [*]const Limb, xsize: Size, ylimb: Limb) callconv(.c) Limb {
    const len = types.sizeToUsize(xsize);
    if (len == 0 or ylimb == 0) return 0;
    return gcdLimb(xp[0..len], ylimb);
}

fn c_mpn_gcdext_1(s: *SignedLimb, t: *SignedLimb, u: Limb, v: Limb) callconv(.c) Limb {
    return extendedGcd1(s, t, u, v);
}

fn c_mpn_gcd(gp: [*]Limb, xp: [*]Limb, xsize: Size, yp: [*]Limb, ysize: Size) callconv(.c) Size {
    const xl = types.sizeToUsize(xsize);
    const yl = types.sizeToUsize(ysize);
    const res = gcd(memory.mpAllocator(), gp, xp[0..xl], yp[0..yl]) catch |e| memory.abortOnOom(e);
    return @intCast(res);
}

fn c_mpn_gcdext(
    gp: [*]Limb,
    sp: [*]Limb,
    sn: *Size,
    up: [*]Limb,
    un: Size,
    vp: [*]Limb,
    vn: Size,
) callconv(.c) Size {
    const ul = types.sizeToUsize(un);
    const vl = types.sizeToUsize(vn);
    const res = extendedGcd(memory.mpAllocator(), gp, sp, sn, up[0..ul], vp[0..vl]) catch |e| memory.abortOnOom(e);
    return @intCast(res);
}

/// Export C ABI `mpn_gcd_11`, `mpn_gcdext_1`, `mpn_gcd_1`, `mpn_gcd`, and `mpn_gcdext` symbols.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpn_gcd_11", "__gmpn_gcd_11", c_mpn_gcd_11);
    types.exportDual("mpn_gcd_1", "__gmpn_gcd_1", c_mpn_gcd_1);
    types.exportDual("mpn_gcdext_1", "__gmpn_gcdext_1", c_mpn_gcdext_1);
    types.exportDual("mpn_gcd", "__gmpn_gcd", c_mpn_gcd);
    types.exportDual("mpn_gcdext", "__gmpn_gcdext", c_mpn_gcdext);
}

test "gcd_1 gcd and gcdext Bezout verification" {
    const add_sub = @import("add_sub.zig");
    const mul = @import("multiplication.zig");
    const x = [_]Limb{ 1071 };
    try std.testing.expectEqual(@as(Limb, 21), gcdLimb(&x, 462));

    // Verify gcdext1 on small, equal, divisible, and near-u64::MAX pairs.
    const pairs = [_][2]Limb{
        .{ 1071, 462 },
        .{ 462, 1071 },
        .{ 17, 17 },
        .{ 1, 1 },
        .{ 6, 3 },
        .{ 3, 6 },
        .{ 2, std.math.maxInt(Limb) },
        .{ std.math.maxInt(Limb), 2 },
        .{ std.math.maxInt(Limb), std.math.maxInt(Limb) - 2 },
        .{ std.math.maxInt(Limb) - 1, std.math.maxInt(Limb) - 2 },
        .{ 0x9e3779b97f4a7c15, 0xbf58476d1ce4e5b9 },
    };
    for (pairs) |p| {
        var s_val: SignedLimb = 0;
        var t_val: SignedLimb = 0;
        const g_val = extendedGcd1(&s_val, &t_val, p[0], p[1]);
        const lhs = @as(i128, s_val) * @as(i128, p[0]) + @as(i128, t_val) * @as(i128, p[1]);
        try std.testing.expectEqual(@as(i128, g_val), lhs);
        try std.testing.expectEqual(@as(Limb, 0), p[0] % g_val);
        try std.testing.expectEqual(@as(Limb, 0), p[1] % g_val);
    }

    var u = [_]Limb{ 0x123456789abcdef1, 0x0fedcba987654321 };
    var v = [_]Limb{ 0x1111111111111111, 0x0000000000000003 };
    const u_orig = u;
    const v_orig = v;
    var g: [2]Limb = undefined;
    var s: [3]Limb = undefined;
    var sn: Size = 0;
    const gn = try extendedGcd(std.testing.allocator, &g, &s, &sn, &u, &v);
    try std.testing.expect(gn >= 1);

    // Also verify gcd matches gcdext
    var ug2 = u_orig;
    var vg2 = v_orig;
    var g2: [2]Limb = undefined;
    const gn2 = try gcd(std.testing.allocator, &g2, &ug2, &vg2);
    try std.testing.expectEqual(gn, gn2);
    try std.testing.expectEqualSlices(Limb, g[0..gn], g2[0..gn2]);

    // Check U * S == G (mod V)
    const slen: usize = @intCast(if (sn < 0) -sn else sn);
    var us: [4]Limb = .{ 0, 0, 0, 0 };
    if (slen > 0) {
        _ = try mul.mul(std.testing.allocator, us[0 .. 2 + slen], &u_orig, s[0..slen]);
    }
    var q: [4]Limb = undefined;
    var rem: [2]Limb = undefined;
    if (sn >= 0) {
        try div.divRem(std.testing.allocator, &q, &rem, 0, us[0 .. 2 + slen], &v_orig);
        try std.testing.expectEqualSlices(Limb, g[0..gn], rem[0..gn]);
    } else {
        // (-us) mod v == v - (us mod v)
        try div.divRem(std.testing.allocator, &q, &rem, 0, us[0 .. 2 + slen], &v_orig);
        var diff: [2]Limb = undefined;
        _ = add_sub.subEqual(&diff, &v_orig, &rem);
        try std.testing.expectEqualSlices(Limb, g[0..gn], diff[0..gn]);
    }
}

test "gcd11 single-limb binary GCD" {
    const max = std.math.maxInt(Limb);
    const msb: Limb = @as(Limb, 1) << (@bitSizeOf(Limb) - 1);

    try std.testing.expectEqual(@as(Limb, 0), gcdSingleLimbs(0, 0));
    try std.testing.expectEqual(@as(Limb, 42), gcdSingleLimbs(0, 42));
    try std.testing.expectEqual(@as(Limb, 42), gcdSingleLimbs(42, 0));
    try std.testing.expectEqual(@as(Limb, 1), gcdSingleLimbs(1, 1));
    try std.testing.expectEqual(msb, gcdSingleLimbs(msb, msb));
    try std.testing.expectEqual(max, gcdSingleLimbs(max, max));
    try std.testing.expectEqual(@as(Limb, 1), gcdSingleLimbs(max, max - 1));
    try std.testing.expectEqual(@as(Limb, 2), gcdSingleLimbs(max - 1, max - 3));
    try std.testing.expectEqual(@as(Limb, 21), gcdSingleLimbs(1071, 462));
    try std.testing.expectEqual(@as(Limb, 21), gcdSingleLimbs(462, 1071));
    try std.testing.expectEqual(@as(Limb, 1) << 12, gcdSingleLimbs(@as(Limb, 3) << 12, @as(Limb, 5) << 16));

    const pairs = [_][2]Limb{
        .{ 1, max },
        .{ 3, max },
        .{ 15, max },
        .{ msb + 1, msb - 1 },
        .{ 0x9e3779b97f4a7c15, 0xbf58476d1ce4e5b9 },
        .{ 0xfedcba9876543210, 0x0123456789abcdef },
        .{ 3 * 5 * 17 * 257 * 65537, 3 * 5 * 19 * 65537 },
    };
    for (pairs) |p| {
        var s: SignedLimb = 0;
        var t: SignedLimb = 0;
        const expected = extendedGcd1(&s, &t, p[0], p[1]);
        try std.testing.expectEqual(expected, gcdSingleLimbs(p[0], p[1]));
        try std.testing.expectEqual(expected, c_mpn_gcd_11(p[0], p[1]));
    }
}
