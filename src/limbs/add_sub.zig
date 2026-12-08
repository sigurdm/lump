// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-limb unsigned addition, subtraction, and two's-complement negation (`mpn`).
//!
//! Operates on radix-$B = 2^{64}$ little-endian limb slices matching the public
//! GNU MP manual semantics. Pay close attention to overlap rules: `addN`/`subN`
//! allow `rp <= s1`/`s2`, whereas `add1`/`sub1`/`add`/`sub` only allow `rp` to be
//! disjoint from or identical to `s1` (`rp.ptr == s1.ptr`) due to `@memcpy` tail copies.

const std = @import("std");
const types = @import("../types.zig");
const kernels = @import("kernels.zig");

const Limb = types.Limb;
const Size = types.Size;

/// Equal-length limb addition `rp = s1 + s2`, returning carry (`0` or `1`).
/// Requires `rp.len == s1.len == s2.len`. Safe for disjoint, `rp == s1`, `rp == s2`, or `rp <= s1`/`s2`.
pub inline fn addEqual(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    return kernels.addEqual(rp, s1, s2);
}

/// Equal-length limb subtraction `rp = s1 - s2`, returning borrow (`0` or `1`).
/// Requires `rp.len == s1.len == s2.len`. Safe for disjoint, `rp == s1`, `rp == s2`, or `rp <= s1`/`s2`.
pub inline fn subEqual(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    return kernels.subEqual(rp, s1, s2);
}

/// Single-limb addition `rp = s1 + s2limb` with early carry-stop.
/// Requires `rp.len == s1.len`. Returns `s2limb` when `s1.len == 0`, else `0` or `1`.
/// CRITICAL OVERLAP RULE: `rp` and `s1` must be either disjoint or identical (`rp.ptr == s1.ptr`);
/// partial overlap (`rp < s1`) is unsafe because the early-exit tail uses `@memcpy`.
pub fn addLimb(rp: []Limb, s1: []const Limb, s2limb: Limb) Limb {
    std.debug.assert(rp.len == s1.len);
    var carry: Limb = s2limb;
    var i: usize = 0;
    while (i < s1.len and carry != 0) : (i += 1) {
        const res = @addWithOverflow(s1[i], carry);
        rp[i] = res[0];
        carry = res[1];
    }
    if (i < s1.len and rp.ptr != s1.ptr) {
        @memcpy(rp[i..s1.len], s1[i..s1.len]);
    }
    return carry;
}

/// Single-limb subtraction `rp = s1 - s2limb` with early borrow-stop.
/// Requires `rp.len == s1.len`. Returns `s2limb` when `s1.len == 0`, else `0` or `1`.
/// CRITICAL OVERLAP RULE: `rp` and `s1` must be either disjoint or identical (`rp.ptr == s1.ptr`);
/// partial overlap (`rp < s1`) is unsafe because the early-exit tail uses `@memcpy`.
pub fn subLimb(rp: []Limb, s1: []const Limb, s2limb: Limb) Limb {
    std.debug.assert(rp.len == s1.len);
    var borrow: Limb = s2limb;
    var i: usize = 0;
    while (i < s1.len and borrow != 0) : (i += 1) {
        const res = @subWithOverflow(s1[i], borrow);
        rp[i] = res[0];
        borrow = res[1];
    }
    if (i < s1.len and rp.ptr != s1.ptr) {
        @memcpy(rp[i..s1.len], s1[i..s1.len]);
    }
    return borrow;
}

/// Unequal-length addition `rp = s1 + s2`, returning carry (`0` or `1`, or `0` if empty).
/// Requires `s1.len >= s2.len` and `rp.len == s1.len`. Same overlap constraint as `add1`:
/// `rp` must be disjoint from or identical to `s1` (`rp.ptr == s1.ptr`).
pub fn add(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    std.debug.assert(s1.len >= s2.len and rp.len == s1.len);
    const carry = addEqual(rp[0..s2.len], s1[0..s2.len], s2);
    return addLimb(rp[s2.len..s1.len], s1[s2.len..s1.len], carry);
}

/// Unequal-length subtraction `rp = s1 - s2`, returning borrow (`0` or `1`, or `0` if empty).
/// Requires `s1.len >= s2.len` and `rp.len == s1.len`. Same overlap constraint as `sub1`:
/// `rp` must be disjoint from or identical to `s1` (`rp.ptr == s1.ptr`).
pub fn sub(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    std.debug.assert(s1.len >= s2.len and rp.len == s1.len);
    const borrow = subEqual(rp[0..s2.len], s1[0..s2.len], s2);
    return subLimb(rp[s2.len..s1.len], s1[s2.len..s1.len], borrow);
}

/// Two's-complement negation mod $B^n$: `rp = (B^n - sp) mod B^n`.
/// Trailing zero limbs stay `0`, the first nonzero limb $s_k$ becomes `0 -% s_k`
/// ($B - s_k$, no carry), and all higher limbs become `~s_j` ($B - 1 - s_j$).
/// Returns `1` iff `sp != 0` (`0` iff all limbs are zero). Forward scan is safe for
/// disjoint `rp`/`sp`, `rp == sp`, or `rp <= sp`.
pub fn neg(rp: []Limb, sp: []const Limb) Limb {
    std.debug.assert(rp.len == sp.len);
    var i: usize = 0;
    while (i < sp.len and sp[i] == 0) : (i += 1) {
        rp[i] = 0;
    }
    if (i == sp.len) return 0;
    rp[i] = 0 -% sp[i];
    i += 1;
    while (i < sp.len) : (i += 1) {
        rp[i] = ~sp[i];
    }
    return 1;
}

// C ABI wrappers

fn c_mpn_add_n(rp: [*]Limb, s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    if (len == 0) return 0;
    return addEqual(rp[0..len], s1p[0..len], s2p[0..len]);
}

fn c_mpn_add_1(rp: [*]Limb, s1p: [*]const Limb, n: Size, s2limb: Limb) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    if (len == 0) return s2limb;
    return addLimb(rp[0..len], s1p[0..len], s2limb);
}

fn c_mpn_add(rp: [*]Limb, s1p: [*]const Limb, s1n: Size, s2p: [*]const Limb, s2n: Size) callconv(.c) Limb {
    const l1 = types.sizeToUsize(s1n);
    const l2 = types.sizeToUsize(s2n);
    return add(rp[0..l1], s1p[0..l1], s2p[0..l2]);
}

fn c_mpn_sub_n(rp: [*]Limb, s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    if (len == 0) return 0;
    return subEqual(rp[0..len], s1p[0..len], s2p[0..len]);
}

fn c_mpn_sub_1(rp: [*]Limb, s1p: [*]const Limb, n: Size, s2limb: Limb) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    if (len == 0) return s2limb;
    return subLimb(rp[0..len], s1p[0..len], s2limb);
}

fn c_mpn_sub(rp: [*]Limb, s1p: [*]const Limb, s1n: Size, s2p: [*]const Limb, s2n: Size) callconv(.c) Limb {
    const l1 = types.sizeToUsize(s1n);
    const l2 = types.sizeToUsize(s2n);
    return sub(rp[0..l1], s1p[0..l1], s2p[0..l2]);
}

fn c_mpn_neg(rp: [*]Limb, sp: [*]const Limb, n: Size) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    if (len == 0) return 0;
    return neg(rp[0..len], sp[0..len]);
}

/// Registers `mpn_{add,sub}_{n,1}`, `mpn_{add,sub}`, and `mpn_neg` dual C-ABI exports.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpn_add_n", "__gmpn_add_n", c_mpn_add_n);
    types.exportDual("mpn_add_1", "__gmpn_add_1", c_mpn_add_1);
    types.exportDual("mpn_add", "__gmpn_add", c_mpn_add);
    types.exportDual("mpn_sub_n", "__gmpn_sub_n", c_mpn_sub_n);
    types.exportDual("mpn_sub_1", "__gmpn_sub_1", c_mpn_sub_1);
    types.exportDual("mpn_sub", "__gmpn_sub", c_mpn_sub);
    types.exportDual("mpn_neg", "__gmpn_neg", c_mpn_neg);
}

test "add_n sub_n add_1 sub_1 neg basic" {
    const max = std.math.maxInt(Limb);
    var r: [3]Limb = undefined;
    const a = [_]Limb{ max, max, 1 };
    const b = [_]Limb{ 1, 0, max };
    try std.testing.expectEqual(@as(Limb, 1), addEqual(&r, &a, &b));
    try std.testing.expectEqualSlices(Limb, &[_]Limb{ 0, 0, 1 }, &r);

    var back: [3]Limb = undefined;
    try std.testing.expectEqual(@as(Limb, 1), subEqual(&back, &r, &b));
    try std.testing.expectEqualSlices(Limb, &a, &back);

    var n_out: [3]Limb = undefined;
    const z = [_]Limb{ 0, 0, 0 };
    try std.testing.expectEqual(@as(Limb, 0), neg(&n_out, &z));
    try std.testing.expectEqualSlices(Limb, &z, &n_out);

    const v = [_]Limb{ 0, 5, max };
    try std.testing.expectEqual(@as(Limb, 1), neg(&n_out, &v));
    try std.testing.expectEqualSlices(Limb, &[_]Limb{ 0, 0 -% @as(Limb, 5), 0 }, &n_out);
}
