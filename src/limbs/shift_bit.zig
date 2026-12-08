// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bitwise shifts, comparisons, directional copies, bitwise Boolean ops,
//! population count / Hamming distance, and bit scanning (`mpn`).
//!
//! Follows public GNU MP manual contracts for `mpn_lshift`, `mpn_rshift`,
//! `mpn_copyi`/`mpn_copyd`, bitwise operations, and unbounded `mpn_scan{0,1}`.

const std = @import("std");
const types = @import("../types.zig");

const Limb = types.Limb;
const Size = types.Size;
const BitCnt = types.BitCount;

/// Left-shifts `sp` by `1 <= count <= 63` bits into `rp` (`rp.len == sp.len`).
/// Returns the `count` bits shifted out of `sp[n-1]` aligned into the **low** `count`
/// bits of the return limb (`0` when `n == 0`).
/// Overlap proof: each 4-limb downward step reads `sp[i-4..i]` before writing `rp[i-3..i]`;
/// for `rp = sp + d` (`d >= 0`), the lowest overwritten `sp` index is `i - 3 + d > i - 4`,
/// leaving future reads intact. Safe for disjoint `rp`/`sp` or any `rp >= sp`; unsafe for `rp < sp`.
pub fn shiftLeft(rp: []Limb, sp: []const Limb, count: u6) Limb {
    std.debug.assert(rp.len == sp.len and count >= 1);
    const n = sp.len;
    if (n == 0) return 0;
    // Widen to u7 so `64 - count` does not overflow u6.
    const rcount: u6 = @intCast(64 - @as(u7, count));
    const ret = sp[n - 1] >> rcount;
    var i: usize = n - 1;
    // 4x-unrolled downward loop (safe for disjoint or legal mpn_lshift overlap rp >= sp).
    while (i >= 4) : (i -= 4) {
        const s0 = sp[i];
        const s1 = sp[i - 1];
        const s2 = sp[i - 2];
        const s3 = sp[i - 3];
        const s4 = sp[i - 4];
        rp[i] = (s0 << count) | (s1 >> rcount);
        rp[i - 1] = (s1 << count) | (s2 >> rcount);
        rp[i - 2] = (s2 << count) | (s3 >> rcount);
        rp[i - 3] = (s3 << count) | (s4 >> rcount);
    }
    while (i > 0) : (i -= 1) {
        rp[i] = (sp[i] << count) | (sp[i - 1] >> rcount);
    }
    rp[0] = sp[0] << count;
    return ret;
}

/// Right-shifts `sp` by `1 <= count <= 63` bits into `rp` (`rp.len == sp.len`).
/// Returns the `count` bits shifted out of `sp[0]` aligned into the **high** `count`
/// bits (`sp[0] << (64 - count)`), matching the MPN fractional-limb convention (`0` if `n == 0`).
/// Overlap proof: each 4-limb upward step reads `sp[i..i+4]` before writing `rp[i..i+3]`;
/// for `rp = sp - d` (`d >= 0`), the highest overwritten `sp` index is `i + 3 - d < i + 4`,
/// leaving future reads intact. Safe for disjoint `rp`/`sp` or any `rp <= sp`; unsafe for `rp > sp`.
pub fn shiftRight(rp: []Limb, sp: []const Limb, count: u6) Limb {
    std.debug.assert(rp.len == sp.len and count >= 1);
    const n = sp.len;
    if (n == 0) return 0;
    const lcount: u6 = @intCast(64 - @as(u7, count));
    const ret = sp[0] << lcount;
    var i: usize = 0;
    // 4x-unrolled upward loop (safe for disjoint or legal mpn_rshift overlap rp <= sp).
    while (i + 4 < n) : (i += 4) {
        const s0 = sp[i];
        const s1 = sp[i + 1];
        const s2 = sp[i + 2];
        const s3 = sp[i + 3];
        const s4 = sp[i + 4];
        rp[i] = (s0 >> count) | (s1 << lcount);
        rp[i + 1] = (s1 >> count) | (s2 << lcount);
        rp[i + 2] = (s2 >> count) | (s3 << lcount);
        rp[i + 3] = (s3 >> count) | (s4 << lcount);
    }
    while (i + 1 < n) : (i += 1) {
        rp[i] = (sp[i] >> count) | (sp[i + 1] << lcount);
    }
    rp[n - 1] = sp[n - 1] >> count;
    return ret;
}

/// Lexicographic MSW-to-LSW comparison of equal-length slices: returns `1`, `-1`, or `0`.
pub fn compare(s1: []const Limb, s2: []const Limb) c_int {
    std.debug.assert(s1.len == s2.len);
    var i: usize = s1.len;
    while (i > 0) {
        i -= 1;
        if (s1[i] > s2[i]) return 1;
        if (s1[i] < s2[i]) return -1;
    }
    return 0;
}

/// Returns `1` iff every limb in `sp` is `0` (including `sp.len == 0`), else `0`.
pub fn isZero(sp: []const Limb) c_int {
    for (sp) |x| {
        if (x != 0) return 0;
    }
    return 1;
}

/// Copies `s` to `d` (`d.len == s.len`) in increasing index order (safe for disjoint or `d <= s`).
pub fn copyIncreasing(d: []Limb, s: []const Limb) void {
    std.debug.assert(d.len == s.len);
    for (0..s.len) |i| {
        d[i] = s[i];
    }
}

/// Copies `s` to `d` (`d.len == s.len`) in decreasing index order (safe for disjoint or `d >= s`).
pub fn copyDecreasing(d: []Limb, s: []const Limb) void {
    std.debug.assert(d.len == s.len);
    var i: usize = s.len;
    while (i > 0) {
        i -= 1;
        d[i] = s[i];
    }
}

/// Zeroes all limbs in `rp`.
pub fn zero(rp: []Limb) void {
    @memset(rp, 0);
}

/// Computes ones'-complement `rp[i] = ~sp[i]` (`rp.len == sp.len`; safe for `rp <= sp`).
pub fn bitNot(rp: []Limb, sp: []const Limb) void {
    std.debug.assert(rp.len == sp.len);
    for (0..sp.len) |i| {
        rp[i] = ~sp[i];
    }
}

/// Two-operand bitwise Boolean operations (`mpn_{and,andn,nand,ior,iorn,nior,xor,xnor}_n`).
const BitOp = enum {
    and_n,
    andn_n,
    nand_n,
    ior_n,
    iorn_n,
    nior_n,
    xor_n,
    xnor_n,
};

// Forward limbwise Boolean evaluation (safe for disjoint `rp`, `rp == s1`, `rp == s2`, or `rp <= s1`/`s2`).
fn bitOpSlice(comptime op: BitOp, rp: []Limb, s1: []const Limb, s2: []const Limb) void {
    std.debug.assert(rp.len == s1.len and s1.len == s2.len);
    for (0..s1.len) |i| {
        const a = s1[i];
        const b = s2[i];
        rp[i] = switch (op) {
            .and_n => a & b,
            .andn_n => a & ~b,
            .nand_n => ~(a & b),
            .ior_n => a | b,
            .iorn_n => a | ~b,
            .nior_n => ~(a | b),
            .xor_n => a ^ b,
            .xnor_n => ~(a ^ b),
        };
    }
}

/// Counts total set (`1`) bits across `sp` (clamping to `maxInt(BitCnt)` on overflow).
pub fn popCount(sp: []const Limb) BitCnt {
    var total: usize = 0;
    for (sp) |x| {
        total +|= @popCount(x);
    }
    return types.clampCast(BitCnt, total);
}

/// Computes the Hamming distance (number of differing bits) between `s1` and `s2` (`s1.len == s2.len`).
pub fn hammingDistance(s1: []const Limb, s2: []const Limb) BitCnt {
    std.debug.assert(s1.len == s2.len);
    var total: usize = 0;
    for (0..s1.len) |i| {
        total +|= @popCount(s1[i] ^ s2[i]);
    }
    return types.clampCast(BitCnt, total);
}

/// Scans `s1p` upward from bit index `bit` for the first `0` bit and returns its bit index.
/// CRITICAL SENTINEL PRECONDITION (per GMP `mpn_scan0`): `scan0` is unbounded and assumes
/// a `0` bit exists at or above `bit` within valid memory; otherwise it reads out of bounds.
pub fn scan0(s1p: [*]const Limb, bit: BitCnt) BitCnt {
    var limb_idx: usize = @intCast(bit >> 6);
    const bit_off: u6 = @truncate(bit);
    // Invert before masking so cleared bits below `bit_off` stay 0 and are skipped by @ctz.
    var w: Limb = (~s1p[limb_idx]) & (@as(Limb, std.math.maxInt(Limb)) << bit_off);
    while (w == 0) {
        limb_idx += 1;
        w = ~s1p[limb_idx];
    }
    const res_u128 = @as(u128, limb_idx) * 64 + @as(u128, @ctz(w));
    return types.clampCast(BitCnt, res_u128);
}

/// Scans `s1p` upward from bit index `bit` for the first `1` bit and returns its bit index.
/// CRITICAL SENTINEL PRECONDITION (per GMP `mpn_scan1`): `scan1` is unbounded and assumes
/// a `1` bit exists at or above `bit` within valid memory; otherwise it reads out of bounds.
pub fn scan1(s1p: [*]const Limb, bit: BitCnt) BitCnt {
    var limb_idx: usize = @intCast(bit >> 6);
    const bit_off: u6 = @truncate(bit);
    var w: Limb = s1p[limb_idx] & (@as(Limb, std.math.maxInt(Limb)) << bit_off);
    while (w == 0) {
        limb_idx += 1;
        w = s1p[limb_idx];
    }
    const res_u128 = @as(u128, limb_idx) * 64 + @as(u128, @ctz(w));
    return types.clampCast(BitCnt, res_u128);
}

// C ABI wrappers

fn c_mpn_lshift(rp: [*]Limb, sp: [*]const Limb, n: Size, count: c_uint) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    std.debug.assert(count >= 1 and count < 64);
    if (len == 0) return 0;
    return shiftLeft(rp[0..len], sp[0..len], @intCast(count));
}

fn c_mpn_rshift(rp: [*]Limb, sp: [*]const Limb, n: Size, count: c_uint) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    std.debug.assert(count >= 1 and count < 64);
    if (len == 0) return 0;
    return shiftRight(rp[0..len], sp[0..len], @intCast(count));
}

fn c_mpn_cmp(s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) c_int {
    const len = types.sizeToUsize(n);
    return compare(s1p[0..len], s2p[0..len]);
}

fn c_mpn_zero_p(sp: [*]const Limb, n: Size) callconv(.c) c_int {
    const len = types.sizeToUsize(n);
    return isZero(sp[0..len]);
}

fn c_mpn_copyi(d: [*]Limb, s: [*]const Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    copyIncreasing(d[0..len], s[0..len]);
}

fn c_mpn_copyd(d: [*]Limb, s: [*]const Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    copyDecreasing(d[0..len], s[0..len]);
}

fn c_mpn_zero(rp: [*]Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    zero(rp[0..len]);
}

fn c_mpn_com(rp: [*]Limb, sp: [*]const Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    bitNot(rp[0..len], sp[0..len]);
}

fn c_mpn_and_n(rp: [*]Limb, s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    bitOpSlice(.and_n, rp[0..len], s1p[0..len], s2p[0..len]);
}
fn c_mpn_andn_n(rp: [*]Limb, s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    bitOpSlice(.andn_n, rp[0..len], s1p[0..len], s2p[0..len]);
}
fn c_mpn_nand_n(rp: [*]Limb, s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    bitOpSlice(.nand_n, rp[0..len], s1p[0..len], s2p[0..len]);
}
fn c_mpn_ior_n(rp: [*]Limb, s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    bitOpSlice(.ior_n, rp[0..len], s1p[0..len], s2p[0..len]);
}
fn c_mpn_iorn_n(rp: [*]Limb, s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    bitOpSlice(.iorn_n, rp[0..len], s1p[0..len], s2p[0..len]);
}
fn c_mpn_nior_n(rp: [*]Limb, s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    bitOpSlice(.nior_n, rp[0..len], s1p[0..len], s2p[0..len]);
}
fn c_mpn_xor_n(rp: [*]Limb, s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    bitOpSlice(.xor_n, rp[0..len], s1p[0..len], s2p[0..len]);
}
fn c_mpn_xnor_n(rp: [*]Limb, s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    bitOpSlice(.xnor_n, rp[0..len], s1p[0..len], s2p[0..len]);
}

fn c_mpn_popcount(s1p: [*]const Limb, n: Size) callconv(.c) BitCnt {
    const len = types.sizeToUsize(n);
    return popCount(s1p[0..len]);
}

fn c_mpn_hamdist(s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) BitCnt {
    const len = types.sizeToUsize(n);
    return hammingDistance(s1p[0..len], s2p[0..len]);
}

fn c_mpn_scan0(s1p: [*]const Limb, bit: BitCnt) callconv(.c) BitCnt {
    return scan0(s1p, bit);
}

fn c_mpn_scan1(s1p: [*]const Limb, bit: BitCnt) callconv(.c) BitCnt {
    return scan1(s1p, bit);
}

/// Registers shifts, comparisons, copies, bitwise ops, `popcount`/`hamdist`, and `scan{0,1}` C-ABI exports.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpn_lshift", "__gmpn_lshift", c_mpn_lshift);
    types.exportDual("mpn_rshift", "__gmpn_rshift", c_mpn_rshift);
    types.exportDual("mpn_cmp", "__gmpn_cmp", c_mpn_cmp);
    types.exportDual("mpn_zero_p", "__gmpn_zero_p", c_mpn_zero_p);
    types.exportDual("mpn_copyi", "__gmpn_copyi", c_mpn_copyi);
    types.exportDual("mpn_copyd", "__gmpn_copyd", c_mpn_copyd);
    types.exportDual("mpn_zero", "__gmpn_zero", c_mpn_zero);
    types.exportDual("mpn_com", "__gmpn_com", c_mpn_com);
    types.exportDual("mpn_and_n", "__gmpn_and_n", c_mpn_and_n);
    types.exportDual("mpn_andn_n", "__gmpn_andn_n", c_mpn_andn_n);
    types.exportDual("mpn_nand_n", "__gmpn_nand_n", c_mpn_nand_n);
    types.exportDual("mpn_ior_n", "__gmpn_ior_n", c_mpn_ior_n);
    types.exportDual("mpn_iorn_n", "__gmpn_iorn_n", c_mpn_iorn_n);
    types.exportDual("mpn_nior_n", "__gmpn_nior_n", c_mpn_nior_n);
    types.exportDual("mpn_xor_n", "__gmpn_xor_n", c_mpn_xor_n);
    types.exportDual("mpn_xnor_n", "__gmpn_xnor_n", c_mpn_xnor_n);
    types.exportDual("mpn_popcount", "__gmpn_popcount", c_mpn_popcount);
    types.exportDual("mpn_hamdist", "__gmpn_hamdist", c_mpn_hamdist);
    types.exportDual("mpn_scan0", "__gmpn_scan0", c_mpn_scan0);
    types.exportDual("mpn_scan1", "__gmpn_scan1", c_mpn_scan1);
}

test "shifts overlap and scan0/scan1" {
    var buf = [_]Limb{ 0, 0x00000000_80000001, 0xffffffff_ffffffff, 0 };
    try std.testing.expectEqual(@as(BitCnt, 64), scan1(&buf, 0));
    try std.testing.expectEqual(@as(BitCnt, 95), scan1(&buf, 65));
    try std.testing.expectEqual(@as(BitCnt, 65), scan0(&buf, 64));
    try std.testing.expectEqual(@as(BitCnt, 192), scan0(&buf, 128));

    // In-place lshift and rshift roundtrip
    var sh = [_]Limb{ 0x123456789abcdef0, 0x0fedcba987654321 };
    const orig = sh;
    const out_hi = shiftLeft(&sh, &sh, 13);
    _ = shiftRight(&sh, &sh, 13);
    sh[1] |= out_hi << (64 - 13);
    try std.testing.expectEqualSlices(Limb, &orig, &sh);
}
