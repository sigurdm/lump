// SPDX-License-Identifier: MIT OR Apache-2.0
//! Differential property-based fuzz tests (`std.testing.fuzz`) across MPN kernels,
//! subquadratic multiplication/NTT, Burnikel–Ziegler division, Lehmer/HGCD GCD,
//! divide-and-conquer radix conversions, and `mpz`/`mpq`/`mpf` algebraic invariants.

const std = @import("std");
const types = @import("types.zig");
const memory = @import("memory.zig");
const thresholds = @import("limbs/thresholds.zig");
const add_sub = @import("limbs/add_sub.zig");
const shift_bit = @import("limbs/shift_bit.zig");
const mul = @import("limbs/multiplication.zig");
const mul_fast = @import("limbs/multiplication_fast.zig");
const ntt = @import("limbs/number_theoretic_transform.zig");
const ssa = @import("limbs/schonhage_strassen.zig");
const div = @import("limbs/division.zig");
const div_dc = @import("limbs/division_divide_and_conquer.zig");
const gcd = @import("limbs/gcd.zig");
const gcd_fast = @import("limbs/gcd_fast.zig");
const str = @import("limbs/radix_conversion.zig");
const kernels = @import("limbs/kernels.zig");

const integer_core = @import("integer/core.zig");
const integer_init = @import("integer/init_set.zig");
const integer_arith = @import("integer/arithmetic.zig");
const integer_div = @import("integer/division.zig");
const integer_nt = @import("integer/number_theory.zig");
const integer_pow = @import("integer/power_root.zig");

const rational_mod = @import("rational/rational.zig");
const float_core = @import("float/core.zig");
const float_init = @import("float/init_set.zig");
const float_arith = @import("float/arithmetic.zig");

const Limb = types.Limb;
const DoubleLimb = types.DoubleLimb;
const MpzStruct = types.MpzStruct;
const MpqStruct = types.MpqStruct;
const MpfStruct = types.MpfStruct;

/// Strip leading zero limbs and return normalized length (`0` if all zero).
fn normLen(s: []const Limb) usize {
    var l = s.len;
    while (l > 0 and s[l - 1] == 0) l -= 1;
    return l;
}

/// Generate 8 distinct adversarial limb patterns from fuzz input `smith`:
/// 0: uniform random limbs, 1: all-ones (`2^64 - 1`) with optional sparse perturbation,
/// 2: sparse MSB + LSW only, 3: `0xaaaa...` / `0x5555...` checkerboard,
/// 4: alternating `1..24`-bit runs (mimicking `random2`), 5: division add-back heavy top (`0` below MSW),
/// 6–7: random choices from `{0, max, 1, 2^63, rand}`.
/// Forces `out[out.len - 1] != 0` when `nonzero_top == true`.
fn fillAdversarialLimbs(smith: *std.testing.Smith, out: []Limb, nonzero_top: bool) void {
    if (out.len == 0) return;
    const max = std.math.maxInt(Limb);
    const mode = smith.valueRangeAtMost(u8, 0, 7);
    switch (mode) {
        0 => {
            for (out) |*w| w.* = smith.value(u64);
        },
        1 => {
            @memset(out, max);
            if (smith.value(bool) and out.len > 1) {
                const idx = smith.valueRangeAtMost(u8, 0, @as(u8, @intCast(@min(out.len - 1, 255))));
                out[idx] = smith.value(u64);
            }
        },
        2 => {
            @memset(out, 0);
            out[0] = if (smith.value(bool)) 1 else smith.value(u64);
            out[out.len - 1] = (@as(Limb, 1) << 63) + @as(Limb, smith.value(u8));
        },
        3 => {
            const pat: Limb = if (smith.value(bool)) 0xaaaaaaaaaaaaaaaa else 0x5555555555555555;
            @memset(out, pat);
            if (out.len >= 2) out[0] ^= smith.value(u64);
        },
        4 => {
            // Alternating bit-runs mimicking random2
            var bit_val: u64 = 1;
            var rem: u8 = smith.valueRangeAtMost(u8, 1, 24);
            for (out) |*w| {
                var val: u64 = 0;
                for (0..64) |b| {
                    if (rem == 0) {
                        bit_val ^= 1;
                        rem = smith.valueRangeAtMost(u8, 1, 24);
                    }
                    val |= bit_val << @intCast(b);
                    rem -= 1;
                }
                w.* = val;
            }
        },
        5 => {
            // 2^k - 1 top heavy with 0 middle (division add-back trigger shape)
            @memset(out, max);
            if (out.len >= 2) {
                out[out.len - 1] = (@as(Limb, 1) << 63) + @as(Limb, smith.valueRangeAtMost(u8, 0, 3));
                out[out.len - 2] = 0;
            }
        },
        else => {
            for (out) |*w| {
                const kind = smith.valueRangeAtMost(u8, 0, 4);
                w.* = switch (kind) {
                    0 => 0,
                    1 => max,
                    2 => 1,
                    3 => @as(Limb, 1) << 63,
                    else => smith.value(u64),
                };
            }
        },
    }
    if (nonzero_top and out[out.len - 1] == 0) {
        out[out.len - 1] = 1 | @as(Limb, smith.value(u16));
    }
}

/// Bias fuzzed limb lengths toward small sizes, reachable algorithmic crossover
/// thresholds (`mul_karatsuba_min`, `sqr_karatsuba_min`, `mont_redc_n_min`,
/// `div_bz_min`, `mul_toom3_min`, `gcd_half_min`, `mul_toom4_min`), and uniform ranges.
fn pickThresholdLen(smith: *std.testing.Smith, max_len: usize) usize {
    if (max_len <= 1) return 1;
    const all_thresholds = [_]usize{
        thresholds.format_digits_divide_and_conquer_min,
        thresholds.mul_karatsuba_min,
        thresholds.square_karatsuba_min,
        thresholds.montgomery_reduce_n_min,
        thresholds.div_burnikel_ziegler_min,
        thresholds.mul_toom3_min,
        thresholds.parse_digits_divide_and_conquer_min,
        thresholds.gcd_half_min,
        thresholds.mul_toom4_min,
        thresholds.mul_toom6_min,
        thresholds.square_toom6_min,
        thresholds.div_barrett_min,
    };
    const hi: u16 = @intCast(@min(max_len, 4096));
    const bucket = smith.valueRangeAtMost(u8, 0, 9);
    const chosen: usize = switch (bucket) {
        0 => smith.valueRangeAtMost(u8, 1, @as(u8, @intCast(@min(max_len, 6)))),
        1...6 => blk: {
            var count: usize = 0;
            for (all_thresholds) |t| {
                if (t - 1 <= max_len) count += 1;
            }
            if (count == 0) break :blk smith.valueRangeAtMost(u16, 1, hi);
            const idx = smith.valueRangeAtMost(u8, 0, @as(u8, @intCast(count - 1)));
            var cur: usize = 0;
            for (all_thresholds) |t| {
                if (t - 1 <= max_len) {
                    if (cur == idx) {
                        const lo: u16 = @intCast(t - 1);
                        const thi: u16 = @intCast(@min(max_len, t + 4));
                        break :blk smith.valueRangeAtMost(u16, lo, thi);
                    }
                    cur += 1;
                }
            }
            break :blk hi;
        },
        7, 8 => if (hi >= 7) smith.valueRangeAtMost(u16, 7, @min(hi, 64)) else smith.valueRangeAtMost(u16, 1, hi),
        else => smith.valueRangeAtMost(u16, 1, hi),
    };
    return @max(@as(usize, 1), @min(max_len, chosen));
}

/// Fuzz oracle: `mul`/`sqr` dispatch and `ntt.mulNtt`/`sqrNtt` must exactly match quadratic schoolbook.
fn fuzzMulSqr(_: void, smith: *std.testing.Smith) !void {
    const allocator = std.testing.allocator;
    const n1 = pickThresholdLen(smith, 112);
    const n2 = pickThresholdLen(smith, @min(n1, 112));

    var a: [112]Limb = undefined;
    var b: [112]Limb = undefined;
    var rp_fast: [224]Limb = undefined;
    var rp_ref: [224]Limb = undefined;

    fillAdversarialLimbs(smith, a[0..n1], false);
    fillAdversarialLimbs(smith, b[0..n2], false);

    _ = try mul.mul(allocator, rp_fast[0 .. n1 + n2], a[0..n1], b[0..n2]);
    _ = mul.mulBasecase(rp_ref[0 .. n1 + n2], a[0..n1], b[0..n2]);
    try std.testing.expectEqualSlices(Limb, rp_ref[0 .. n1 + n2], rp_fast[0 .. n1 + n2]);

    // Squaring invariance
    var sq_fast: [224]Limb = undefined;
    var sq_ref: [224]Limb = undefined;
    try mul.square(allocator, sq_fast[0 .. 2 * n1], a[0..n1]);
    mul.squareBasecase(sq_ref[0 .. 2 * n1], a[0..n1]);
    try std.testing.expectEqualSlices(Limb, sq_ref[0 .. 2 * n1], sq_fast[0 .. 2 * n1]);

    // Direct 2-prime NTT verification up to 32 limbs (keeps --fuzz=20K fast)
    const nn1: usize = @min(n1, 32);
    const nn2: usize = @min(n2, 32);
    try ntt.mulNumberTheoreticTransform(allocator, rp_fast[0 .. nn1 + nn2], a[0..nn1], b[0..nn2]);
    _ = mul.mulBasecase(rp_ref[0 .. nn1 + nn2], a[0..nn1], b[0..nn2]);
    try std.testing.expectEqualSlices(Limb, rp_ref[0 .. nn1 + nn2], rp_fast[0 .. nn1 + nn2]);

    try ntt.squareNumberTheoreticTransform(allocator, sq_fast[0 .. 2 * nn1], a[0..nn1]);
    mul.squareBasecase(sq_ref[0 .. 2 * nn1], a[0..nn1]);
    try std.testing.expectEqualSlices(Limb, sq_ref[0 .. 2 * nn1], sq_fast[0 .. 2 * nn1]);
}

/// Fuzz oracle: `tdivQr`, `div_dc.divDcNorm` vs `divBasecaseNorm`, `divrem`, `divexact1`, and `divexactBy3c`.
fn fuzzDiv(_: void, smith: *std.testing.Smith) !void {
    const allocator = std.testing.allocator;
    const dn = pickThresholdLen(smith, 72);
    const extra = smith.valueRangeAtMost(u8, 0, 48);
    const nn = dn + extra;

    var np: [120]Limb = undefined;
    var dp: [72]Limb = undefined;
    var qp: [128]Limb = undefined;
    var rp: [72]Limb = undefined;
    var check: [192]Limb = undefined;

    fillAdversarialLimbs(smith, np[0..nn], false);
    fillAdversarialLimbs(smith, dp[0..dn], true);

    const ql = nn - dn + 1;
    try div.divRem(allocator, &qp, &rp, 0, np[0..nn], dp[0..dn]);

    // Check r < d
    try std.testing.expect(shift_bit.compare(rp[0..dn], dp[0..dn]) < 0);

    // Check q * d + r == n
    const prod_len = ql + dn;
    @memset(check[0..prod_len], 0);
    if (ql >= dn) {
        _ = try mul.mul(allocator, check[0..prod_len], qp[0..ql], dp[0..dn]);
    } else {
        _ = try mul.mul(allocator, check[0..prod_len], dp[0..dn], qp[0..ql]);
    }
    const c_add = add_sub.add(check[0..prod_len], check[0..prod_len], rp[0..dn]);
    try std.testing.expectEqual(@as(Limb, 0), c_add);
    try std.testing.expectEqualSlices(Limb, np[0..nn], check[0..nn]);
    for (check[nn..prod_len]) |hi| try std.testing.expectEqual(@as(Limb, 0), hi);

    // Check normalized Burnikel-Ziegler matches Knuth Algorithm D directly when dn >= 2
    if (dn >= 2) {
        var u_dc: [121]Limb = undefined;
        var u_kn: [121]Limb = undefined;
        var d_norm: [72]Limb = undefined;
        var q_dc: [120]Limb = undefined;
        var q_kn: [120]Limb = undefined;

        const sh: u6 = @intCast(@clz(dp[dn - 1]));
        if (sh > 0) {
            _ = shift_bit.shiftLeft(d_norm[0..dn], dp[0..dn], sh);
            u_dc[nn] = shift_bit.shiftLeft(u_dc[0..nn], np[0..nn], sh);
        } else {
            @memcpy(d_norm[0..dn], dp[0..dn]);
            @memcpy(u_dc[0..nn], np[0..nn]);
            u_dc[nn] = 0;
        }
        @memcpy(u_kn[0 .. nn + 1], u_dc[0 .. nn + 1]);

        try div_dc.divDivideAndConquerNormalized(allocator, q_dc[0..ql], u_dc[0 .. nn + 1], d_norm[0..dn]);
        div.divBasecaseNormalized(q_kn[0..ql], u_kn[0 .. nn + 1], d_norm[0..dn]);
        try std.testing.expectEqualSlices(Limb, q_kn[0..ql], q_dc[0..ql]);
        try std.testing.expectEqualSlices(Limb, u_kn[0..dn], u_dc[0..dn]);

        // Test mpn_divrem with qxn in 0..3 using normalized divisor
        const qxn = smith.valueRangeAtMost(u8, 0, 3);
        var dr_n: [120]Limb = undefined;
        var dr_q: [128]Limb = undefined;
        @memcpy(dr_n[0..nn], np[0..nn]);
        const qh = try div.divRemFractional(allocator, &dr_q, qxn, &dr_n, nn, d_norm[0..dn]);
        try std.testing.expect(qh <= 1);
    }

    // divexact1 (both odd and even divisors) and divexactBy3c roundtrip on q * d_limb
    const sh1: u6 = smith.valueRangeAtMost(u6, 0, 12);
    const d1 = (smith.value(u64) | 1) << sh1;
    const ql1: usize = @min(nn, 32);
    var p1: [33]Limb = undefined;
    var q_back: [33]Limb = undefined;
    p1[ql1] = mul.mulLimb(p1[0..ql1], np[0..ql1], d1);
    div.divExactLimb(q_back[0 .. ql1 + 1], p1[0 .. ql1 + 1], d1);
    try std.testing.expectEqualSlices(Limb, np[0..ql1], q_back[0..ql1]);
    try std.testing.expectEqual(@as(Limb, 0), q_back[ql1]);

    const c3: Limb = smith.valueRangeAtMost(u8, 0, 2);
    p1[ql1] = mul.mulLimb(p1[0..ql1], np[0..ql1], 3);
    const c_add3 = add_sub.addLimb(p1[0..ql1], p1[0..ql1], c3);
    p1[ql1] += c_add3;
    const b3 = div.divExactBy3Carry(q_back[0..ql1], p1[0..ql1], c3);
    try std.testing.expectEqual(p1[ql1], b3);
    try std.testing.expectEqualSlices(Limb, np[0..ql1], q_back[0..ql1]);
}

/// Fuzz oracle: `gcd` and `gcdext` divisibility, MSW non-zero invariant, and Bézout identity modulo `b`.
fn fuzzGcd(_: void, smith: *std.testing.Smith) !void {
    const allocator = std.testing.allocator;
    const n1 = pickThresholdLen(smith, 90);
    const n2 = pickThresholdLen(smith, @min(n1, 90));

    var a_orig: [90]Limb = undefined;
    var b_orig: [90]Limb = undefined;
    var u: [90]Limb = undefined;
    var v: [90]Limb = undefined;
    var g: [90]Limb = undefined;
    var g2: [90]Limb = undefined;
    var s: [92]Limb = undefined;

    fillAdversarialLimbs(smith, a_orig[0..n1], true);
    fillAdversarialLimbs(smith, b_orig[0..n2], true);

    @memcpy(u[0..n1], a_orig[0..n1]);
    @memcpy(v[0..n2], b_orig[0..n2]);
    const gn = try gcd.gcd(allocator, &g, u[0..n1], v[0..n2]);
    try std.testing.expect(gn >= 1 and g[gn - 1] != 0);

    @memcpy(u[0..n1], a_orig[0..n1]);
    @memcpy(v[0..n2], b_orig[0..n2]);
    var sn: types.Size = 0;
    const gn2 = try gcd.extendedGcd(allocator, &g2, &s, &sn, u[0..n1], v[0..n2]);
    try std.testing.expectEqual(gn, gn2);
    try std.testing.expectEqualSlices(Limb, g[0..gn], g2[0..gn2]);

    // Check g divides a_orig and g divides b_orig
    var q_tmp: [92]Limb = undefined;
    var r_tmp: [90]Limb = undefined;
    try div.divRem(allocator, &q_tmp, &r_tmp, 0, a_orig[0..n1], g[0..gn]);
    for (r_tmp[0..gn]) |w| try std.testing.expectEqual(@as(Limb, 0), w);
    try div.divRem(allocator, &q_tmp, &r_tmp, 0, b_orig[0..n2], g[0..gn]);
    for (r_tmp[0..gn]) |w| try std.testing.expectEqual(@as(Limb, 0), w);

    // Check Bezout congruence: a * s == g (mod b)
    const slen: usize = @intCast(if (sn < 0) -sn else sn);
    var us: [184]Limb = undefined;
    const us_len = if (slen == 0) @as(usize, 0) else blk: {
        const plen = n1 + slen;
        if (n1 >= slen) {
            _ = try mul.mul(allocator, us[0..plen], a_orig[0..n1], s[0..slen]);
        } else {
            _ = try mul.mul(allocator, us[0..plen], s[0..slen], a_orig[0..n1]);
        }
        break :blk normLen(us[0..plen]);
    };

    var rem_mod_b: [90]Limb = undefined;
    @memset(rem_mod_b[0..n2], 0);
    if (us_len >= n2) {
        var qb: [185]Limb = undefined;
        try div.divRem(allocator, &qb, &rem_mod_b, 0, us[0..us_len], b_orig[0..n2]);
    } else if (us_len > 0) {
        @memcpy(rem_mod_b[0..us_len], us[0..us_len]);
    }
    if (sn < 0 and normLen(rem_mod_b[0..n2]) > 0) {
        _ = add_sub.subEqual(rem_mod_b[0..n2], b_orig[0..n2], rem_mod_b[0..n2]);
    }
    var g_mod_b: [90]Limb = undefined;
    @memset(g_mod_b[0..n2], 0);
    if (gn >= n2) {
        var qgb: [92]Limb = undefined;
        try div.divRem(allocator, &qgb, &g_mod_b, 0, g[0..gn], b_orig[0..n2]);
    } else {
        @memcpy(g_mod_b[0..gn], g[0..gn]);
    }
    try std.testing.expectEqualSlices(Limb, g_mod_b[0..n2], rem_mod_b[0..n2]);
}

/// Fuzz oracle: `getStr` + `setStr` exact roundtrip across non-pow2/pow2 bases
/// well past `str_get_dc_min`/`str_set_dc_min` (multi-level divide-and-conquer).
fn fuzzStr(_: void, smith: *std.testing.Smith) !void {
    const allocator = std.testing.allocator;
    const n = pickThresholdLen(smith, thresholds.parse_digits_divide_and_conquer_min + 48);
    const bases = [_]c_int{ 2, 3, 7, 8, 10, 16, 27, 36, 62, 256 };
    const b_idx = smith.valueRangeAtMost(u8, 0, bases.len - 1);
    const base = bases[b_idx];

    const orig = try allocator.alloc(Limb, n);
    defer allocator.free(orig);
    const work = try allocator.alloc(Limb, n);
    defer allocator.free(work);
    const back = try allocator.alloc(Limb, n + 2);
    defer allocator.free(back);

    fillAdversarialLimbs(smith, orig, true);
    @memcpy(work, orig);

    const est = str.sizeInBase(work, base);
    const digit_buf = try memory.allocBytes(allocator, est + 4);
    defer memory.freeBytes(allocator, digit_buf, est + 4);

    const ndigits = try str.formatDigits(allocator, digit_buf, base, work);
    try std.testing.expect(ndigits >= 1 and ndigits <= est);

    const rn = try str.parseDigits(allocator, back.ptr, digit_buf, ndigits, base);
    try std.testing.expectEqual(n, rn);
    try std.testing.expectEqualSlices(Limb, orig, back[0..rn]);
}

/// Fuzz oracle: `mpz` identities (`+`/`-`, `tdivQr`, `sqrtrem`, `powm == powmSec`), `mpq.canonicalize`,
/// and `mpf` `_mp_prec` limb-count upper bound across operations.
fn fuzzMpzMpqMpf(_: void, smith: *std.testing.Smith) !void {
    const allocator = std.testing.allocator;
    var a: MpzStruct = undefined;
    var b: MpzStruct = undefined;
    var c: MpzStruct = undefined;
    var m: MpzStruct = undefined;
    var q: MpzStruct = undefined;
    var r: MpzStruct = undefined;
    integer_init.init(&a);
    defer integer_init.clear(allocator, &a);
    integer_init.init(&b);
    defer integer_init.clear(allocator, &b);
    integer_init.init(&c);
    defer integer_init.clear(allocator, &c);
    integer_init.init(&m);
    defer integer_init.clear(allocator, &m);
    integer_init.init(&q);
    defer integer_init.clear(allocator, &q);
    integer_init.init(&r);
    defer integer_init.clear(allocator, &r);

    const la = smith.valueRangeAtMost(u8, 1, 16);
    const lb = smith.valueRangeAtMost(u8, 1, 16);
    var ba: [16]Limb = undefined;
    var bb: [16]Limb = undefined;
    fillAdversarialLimbs(smith, ba[0..la], false);
    fillAdversarialLimbs(smith, bb[0..lb], true);
    try integer_core.setMagnitude(allocator, &a, ba[0..la], smith.value(bool));
    try integer_core.setMagnitude(allocator, &b, bb[0..lb], smith.value(bool));

    // (a + b) - b == a
    try integer_arith.add(allocator, &c, &a, &b);
    try integer_arith.sub(allocator, &c, &c, &b);
    try std.testing.expectEqual(@as(c_int, 0), integer_arith.compare(&c, &a));

    // Division identity tdivQr
    try integer_div.divRemTruncating(allocator, &q, &r, &a, &b);
    try integer_arith.mul(allocator, &c, &q, &b);
    try integer_arith.add(allocator, &c, &c, &r);
    try std.testing.expectEqual(@as(c_int, 0), integer_arith.compare(&c, &a));

    // sqrtrem identity on |a|
    try integer_arith.abs(allocator, &c, &a);
    try integer_pow.sqrtRem(allocator, &q, &r, &c);
    try integer_arith.mul(allocator, &m, &q, &q);
    try integer_arith.add(allocator, &m, &m, &r);
    try std.testing.expectEqual(@as(c_int, 0), integer_arith.compare(&m, &c));

    // powm vs powmSec on odd modulus and positive exp
    const lm = smith.valueRangeAtMost(u8, 1, 6);
    var bm: [6]Limb = undefined;
    fillAdversarialLimbs(smith, bm[0..lm], true);
    bm[0] |= 1;
    try integer_core.setMagnitude(allocator, &m, bm[0..lm], false);

    const e_limb = smith.value(u64) | 1;
    var exp_z: MpzStruct = undefined;
    try integer_init.initSetU64(allocator, &exp_z, e_limb);
    defer integer_init.clear(allocator, &exp_z);
    _ = try integer_pow.powMod(allocator, &c, &a, &exp_z, &m);
    try integer_pow.powModConstantTime(allocator, &r, &a, &exp_z, &m);
    try std.testing.expectEqual(@as(c_int, 0), integer_arith.compare(&c, &r));

    // mpq canonical invariant
    var q1: MpqStruct = undefined;
    try rational_mod.init(allocator, &q1);
    defer rational_mod.clear(allocator, &q1);
    try rational_mod.setNumerator(allocator, &q1, &a);
    try rational_mod.setDenominator(allocator, &q1, &b);
    try rational_mod.canonicalize(allocator, &q1);
    try std.testing.expect(integer_arith.sign(&q1._mp_den) > 0);
    try integer_arith.abs(allocator, &m, &b);
    var g_chk: MpzStruct = undefined;
    integer_init.init(&g_chk);
    defer integer_init.clear(allocator, &g_chk);
    try @import("integer/number_theory.zig").gcd(allocator, &g_chk, &q1._mp_num, &q1._mp_den);
    try std.testing.expect(integer_arith.compareU64(&g_chk, 1) == 0 or q1._mp_num._mp_size == 0);

    // mpf _mp_prec invariant across add/mul/div
    var f1: MpfStruct = undefined;
    var f2: MpfStruct = undefined;
    var f3: MpfStruct = undefined;
    try float_init.initPrecision(allocator, &f1, 64);
    defer float_init.clear(allocator, &f1);
    try float_init.initPrecision(allocator, &f2, 128);
    defer float_init.clear(allocator, &f2);
    try float_init.initPrecision(allocator, &f3, 64);
    defer float_init.clear(allocator, &f3);
    float_init.setInteger(&f1, &a);
    float_init.setInteger(&f2, &b);
    try float_arith.add(allocator, &f3, &f1, &f2);
    try std.testing.expect(float_core.magnitudeLength(&f3) <= @as(usize, @intCast(f3._mp_prec)));
    try float_arith.mul(allocator, &f3, &f1, &f2);
    try std.testing.expect(float_core.magnitudeLength(&f3) <= @as(usize, @intCast(f3._mp_prec)));
    if (f2._mp_size != 0) {
        try float_arith.div(allocator, &f3, &f1, &f2);
        try std.testing.expect(float_core.magnitudeLength(&f3) <= @as(usize, @intCast(f3._mp_prec)));
    }
}

fn refAddN(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    var c: Limb = 0;
    for (0..s1.len) |i| {
        const x = @addWithOverflow(s1[i], s2[i]);
        const y = @addWithOverflow(x[0], c);
        rp[i] = y[0];
        c = @as(Limb, x[1]) | @as(Limb, y[1]);
    }
    return c;
}

fn refSubN(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    var b: Limb = 0;
    for (0..s1.len) |i| {
        const x = @subWithOverflow(s1[i], s2[i]);
        const y = @subWithOverflow(x[0], b);
        rp[i] = y[0];
        b = @as(Limb, x[1]) | @as(Limb, y[1]);
    }
    return b;
}

fn refMul1(rp: []Limb, s1: []const Limb, v: Limb) Limb {
    var c: Limb = 0;
    for (0..s1.len) |i| {
        const p: DoubleLimb = @as(DoubleLimb, s1[i]) * v + c;
        rp[i] = @truncate(p);
        c = @truncate(p >> 64);
    }
    return c;
}

fn refAddmul1(rp: []Limb, s1: []const Limb, v: Limb) Limb {
    var c: Limb = 0;
    for (0..s1.len) |i| {
        const p: DoubleLimb = @as(DoubleLimb, s1[i]) * v + rp[i] + c;
        rp[i] = @truncate(p);
        c = @truncate(p >> 64);
    }
    return c;
}

fn refSubmul1(rp: []Limb, s1: []const Limb, v: Limb) Limb {
    var b: Limb = 0;
    for (0..s1.len) |i| {
        const p: DoubleLimb = @as(DoubleLimb, s1[i]) * v + b;
        const lo: Limb = @truncate(p);
        const hi: Limb = @truncate(p >> 64);
        const sr = @subWithOverflow(rp[i], lo);
        rp[i] = sr[0];
        b = hi + sr[1];
    }
    return b;
}

/// Fuzz oracle: verify all SIMD/BMI2/ADX `kernels.*` (both disjoint and aliased) against pure-scalar references.
fn fuzzKernels(_: void, smith: *std.testing.Smith) !void {
    const n = smith.valueRangeAtMost(u8, 0, 70);
    var s1: [70]Limb = undefined;
    var s2: [70]Limb = undefined;
    var r_init: [70]Limb = undefined;
    var r_ker: [70]Limb = undefined;
    var r_ref: [70]Limb = undefined;

    fillAdversarialLimbs(smith, s1[0..n], false);
    fillAdversarialLimbs(smith, s2[0..n], false);
    fillAdversarialLimbs(smith, r_init[0..n], false);
    const v = if (smith.value(bool)) std.math.maxInt(Limb) else smith.value(u64);

    // addN disjoint & aliased
    try std.testing.expectEqual(refAddN(r_ref[0..n], s1[0..n], s2[0..n]), kernels.addEqual(r_ker[0..n], s1[0..n], s2[0..n]));
    try std.testing.expectEqualSlices(Limb, r_ref[0..n], r_ker[0..n]);

    @memcpy(r_ker[0..n], s1[0..n]);
    try std.testing.expectEqual(refAddN(r_ref[0..n], s1[0..n], s2[0..n]), kernels.addEqual(r_ker[0..n], r_ker[0..n], s2[0..n]));
    try std.testing.expectEqualSlices(Limb, r_ref[0..n], r_ker[0..n]);

    // subN disjoint & aliased
    try std.testing.expectEqual(refSubN(r_ref[0..n], s1[0..n], s2[0..n]), kernels.subEqual(r_ker[0..n], s1[0..n], s2[0..n]));
    try std.testing.expectEqualSlices(Limb, r_ref[0..n], r_ker[0..n]);

    // mul1 disjoint & aliased
    try std.testing.expectEqual(refMul1(r_ref[0..n], s1[0..n], v), kernels.mulLimb(r_ker[0..n], s1[0..n], v));
    try std.testing.expectEqualSlices(Limb, r_ref[0..n], r_ker[0..n]);
    @memcpy(r_ker[0..n], s1[0..n]);
    try std.testing.expectEqual(refMul1(r_ref[0..n], s1[0..n], v), kernels.mulLimb(r_ker[0..n], r_ker[0..n], v));
    try std.testing.expectEqualSlices(Limb, r_ref[0..n], r_ker[0..n]);

    // addmul1 / submul1
    @memcpy(r_ref[0..n], r_init[0..n]);
    @memcpy(r_ker[0..n], r_init[0..n]);
    try std.testing.expectEqual(refAddmul1(r_ref[0..n], s1[0..n], v), kernels.addMulLimb(r_ker[0..n], s1[0..n], v));
    try std.testing.expectEqualSlices(Limb, r_ref[0..n], r_ker[0..n]);

    @memcpy(r_ref[0..n], r_init[0..n]);
    @memcpy(r_ker[0..n], r_init[0..n]);
    try std.testing.expectEqual(refSubmul1(r_ref[0..n], s1[0..n], v), kernels.subMulLimb(r_ker[0..n], s1[0..n], v));
    try std.testing.expectEqualSlices(Limb, r_ref[0..n], r_ker[0..n]);
}

/// Fuzz oracle: large subquadratic multiplication & squaring tiers:
/// Toom-33 (`>= 128`), Toom-44 (`>= 384`), unbalanced Toom-32/42 (`mulDispatch`),
/// and Schönhage–Strassen FFT (`sqr >= 2048`, `mul >= 3072`) cross-checked against Toom-22/44.
fn fuzzSubquadraticMulSqr(_: void, smith: *std.testing.Smith) !void {
    const allocator = std.testing.allocator;
    const tier = smith.valueRangeAtMost(u8, 0, 3);
    const ssa_gate = smith.value(u8);

    switch (tier) {
        0 => {
            // Toom-33 (`>= mul_toom3_min=128`) vs Toom-22 oracle
            const n = thresholds.mul_toom3_min + smith.valueRangeAtMost(u8, 0, 24);
            const a = try allocator.alloc(Limb, n);
            defer allocator.free(a);
            const b = try allocator.alloc(Limb, n);
            defer allocator.free(b);
            const r_fast = try allocator.alloc(Limb, 2 * n);
            defer allocator.free(r_fast);
            const r_ref = try allocator.alloc(Limb, 2 * n);
            defer allocator.free(r_ref);

            fillAdversarialLimbs(smith, a, false);
            fillAdversarialLimbs(smith, b, false);

            if (smith.value(bool)) {
                try mul_fast.mulToom33(allocator, r_fast, a, b);
                try mul_fast.mulToom22(allocator, r_ref, a, b);
                try std.testing.expectEqualSlices(Limb, r_ref, r_fast);

                _ = try mul.mul(allocator, r_fast, a, b);
                try std.testing.expectEqualSlices(Limb, r_ref, r_fast);
            } else {
                try mul_fast.squareToom3(allocator, r_fast, a);
                try mul_fast.squareToom2(allocator, r_ref, a);
                try std.testing.expectEqualSlices(Limb, r_ref, r_fast);

                try mul.square(allocator, r_fast, a);
                try std.testing.expectEqualSlices(Limb, r_ref, r_fast);
            }
        },
        1 => {
            // Toom-44 (`>= mul_toom4_min=384`) vs Toom-22 oracle (gated ~1/8 in Debug for throughput)
            if ((ssa_gate & 7) != 0) {
                const n: usize = thresholds.mul_toom3_min + smith.valueRangeAtMost(u8, 0, 16);
                const a = try allocator.alloc(Limb, n);
                defer allocator.free(a);
                const b = try allocator.alloc(Limb, n);
                defer allocator.free(b);
                const r_fast = try allocator.alloc(Limb, 2 * n);
                defer allocator.free(r_fast);
                const r_ref = try allocator.alloc(Limb, 2 * n);
                defer allocator.free(r_ref);
                fillAdversarialLimbs(smith, a, false);
                fillAdversarialLimbs(smith, b, false);
                _ = try mul.mul(allocator, r_fast, a, b);
                try mul_fast.mulToom22(allocator, r_ref, a, b);
                try std.testing.expectEqualSlices(Limb, r_ref, r_fast);
                return;
            }
            const n: usize = thresholds.mul_toom4_min + smith.valueRangeAtMost(u8, 0, 16);
            const a = try allocator.alloc(Limb, n);
            defer allocator.free(a);
            const b = try allocator.alloc(Limb, n);
            defer allocator.free(b);
            const r_fast = try allocator.alloc(Limb, 2 * n);
            defer allocator.free(r_fast);
            const r_ref = try allocator.alloc(Limb, 2 * n);
            defer allocator.free(r_ref);

            fillAdversarialLimbs(smith, a, false);
            fillAdversarialLimbs(smith, b, false);

            if (smith.value(bool)) {
                try mul_fast.mulToom44(allocator, r_fast, a, b);
                try mul_fast.mulToom22(allocator, r_ref, a, b);
                try std.testing.expectEqualSlices(Limb, r_ref, r_fast);

                _ = try mul.mul(allocator, r_fast, a, b);
                try std.testing.expectEqualSlices(Limb, r_ref, r_fast);
            } else {
                try mul_fast.squareToom4(allocator, r_fast, a);
                try mul_fast.squareToom2(allocator, r_ref, a);
                try std.testing.expectEqualSlices(Limb, r_ref, r_fast);

                try mul.square(allocator, r_fast, a);
                try std.testing.expectEqualSlices(Limb, r_ref, r_fast);
            }
        },
        2 => {
            // Unbalanced subquadratic dispatch (Toom-32/Toom-42/chunking) vs basecase
            const n2: usize = @as(usize, 40) + smith.valueRangeAtMost(u8, 0, 56);
            const n1: usize = n2 + 48 + smith.valueRangeAtMost(u8, 0, 96);
            const a = try allocator.alloc(Limb, n1);
            defer allocator.free(a);
            const b = try allocator.alloc(Limb, n2);
            defer allocator.free(b);
            const r_fast = try allocator.alloc(Limb, n1 + n2);
            defer allocator.free(r_fast);
            const r_ref = try allocator.alloc(Limb, n1 + n2);
            defer allocator.free(r_ref);

            fillAdversarialLimbs(smith, a, false);
            fillAdversarialLimbs(smith, b, false);

            _ = try mul.mul(allocator, r_fast, a, b);
            _ = mul.mulBasecase(r_ref, a, b);
            try std.testing.expectEqualSlices(Limb, r_ref, r_fast);
        },
        else => {
            // Schönhage–Strassen FFT & Toom-6h (`>= mul_toom6_min` / `sqr_ssa_min` / `mul_ssa_min`) vs Toom-44 oracle.
            // Gate large runs so `--fuzz=10K` stays fast while covering Toom-6h and SSA.
            if ((ssa_gate & 31) != 0) {
                const n = thresholds.mul_toom3_min + smith.valueRangeAtMost(u8, 0, 32);
                const a = try allocator.alloc(Limb, n);
                defer allocator.free(a);
                const r_fast = try allocator.alloc(Limb, 2 * n);
                defer allocator.free(r_fast);
                const r_ref = try allocator.alloc(Limb, 2 * n);
                defer allocator.free(r_ref);
                fillAdversarialLimbs(smith, a, false);
                try mul.square(allocator, r_fast, a);
                try mul_fast.squareToom2(allocator, r_ref, a);
                try std.testing.expectEqualSlices(Limb, r_ref, r_fast);
                return;
            }

            if ((ssa_gate & 32) == 0) {
                // Toom-6h (`mul_toom6_min` / `sqr_toom6_min`) vs Toom-44 oracle
                if (smith.value(bool)) {
                    const n = thresholds.square_toom6_min + smith.valueRangeAtMost(u8, 0, 24);
                    const a = try allocator.alloc(Limb, n);
                    defer allocator.free(a);
                    const r_fast = try allocator.alloc(Limb, 2 * n);
                    defer allocator.free(r_fast);
                    const r_ref = try allocator.alloc(Limb, 2 * n);
                    defer allocator.free(r_ref);

                    fillAdversarialLimbs(smith, a, false);
                    try mul.square(allocator, r_fast, a);
                    try mul_fast.squareToom4(allocator, r_ref, a);
                    try std.testing.expectEqualSlices(Limb, r_ref, r_fast);
                } else {
                    const n = thresholds.mul_toom6_min + smith.valueRangeAtMost(u8, 0, 24);
                    const a = try allocator.alloc(Limb, n);
                    defer allocator.free(a);
                    const b = try allocator.alloc(Limb, n);
                    defer allocator.free(b);
                    const r_fast = try allocator.alloc(Limb, 2 * n);
                    defer allocator.free(r_fast);
                    const r_ref = try allocator.alloc(Limb, 2 * n);
                    defer allocator.free(r_ref);

                    fillAdversarialLimbs(smith, a, false);
                    fillAdversarialLimbs(smith, b, false);
                    _ = try mul.mul(allocator, r_fast, a, b);
                    try mul_fast.mulToom44(allocator, r_ref, a, b);
                    try std.testing.expectEqualSlices(Limb, r_ref, r_fast);
                }
                return;
            }

            if (smith.value(bool)) {
                const n = thresholds.square_schonhage_strassen_min + smith.valueRangeAtMost(u8, 0, 24);
                const a = try allocator.alloc(Limb, n);
                defer allocator.free(a);
                const r_fast = try allocator.alloc(Limb, 2 * n);
                defer allocator.free(r_fast);
                const r_ref = try allocator.alloc(Limb, 2 * n);
                defer allocator.free(r_ref);

                fillAdversarialLimbs(smith, a, false);
                try mul.square(allocator, r_fast, a);
                try mul_fast.squareToom4(allocator, r_ref, a);
                try std.testing.expectEqualSlices(Limb, r_ref, r_fast);
            } else {
                const n = thresholds.mul_schonhage_strassen_min + smith.valueRangeAtMost(u8, 0, 24);
                const a = try allocator.alloc(Limb, n);
                defer allocator.free(a);
                const b = try allocator.alloc(Limb, n);
                defer allocator.free(b);
                const r_fast = try allocator.alloc(Limb, 2 * n);
                defer allocator.free(r_fast);
                const r_ref = try allocator.alloc(Limb, 2 * n);
                defer allocator.free(r_ref);

                fillAdversarialLimbs(smith, a, false);
                fillAdversarialLimbs(smith, b, false);
                _ = try mul.mul(allocator, r_fast, a, b);
                try mul_fast.mulToom44(allocator, r_ref, a, b);
                try std.testing.expectEqualSlices(Limb, r_ref, r_fast);
            }
        },
    }
}

/// Fuzz oracle: Burnikel–Ziegler division (`dn >= div_bz_min=128`, `qn >= 128`)
/// exercising the recursive DC path AND the `div_bz_min <= rem_q < dn` tail,
/// including `u_top == d_hi` and multi-step `wrap_neg` add-back.
fn fuzzDivBz(_: void, smith: *std.testing.Smith) !void {
    const allocator = std.testing.allocator;
    const barrett_gate = smith.value(u8);
    const is_barrett = (barrett_gate & 63) == 0;
    const dn = if (is_barrett)
        thresholds.div_barrett_min + smith.valueRangeAtMost(u8, 0, 32)
    else
        thresholds.div_burnikel_ziegler_min + smith.valueRangeAtMost(u8, 4, 36);
    const shape = smith.valueRangeAtMost(u8, 0, 2);
    const rem_q = if (is_barrett)
        3 * dn + smith.valueRangeAtMost(u8, 1, 32)
    else switch (shape) {
        0 => thresholds.div_burnikel_ziegler_min + smith.valueRangeAtMost(u8, 0, @as(u8, @intCast(dn - thresholds.div_burnikel_ziegler_min - 1))),
        1 => dn + thresholds.div_burnikel_ziegler_min + smith.valueRangeAtMost(u8, 0, 16),
        else => thresholds.div_burnikel_ziegler_min + smith.valueRangeAtMost(u8, 0, 32),
    };
    const ql = rem_q;
    const nn = dn + ql - 1;

    const np = try allocator.alloc(Limb, nn);
    defer allocator.free(np);
    const dp = try allocator.alloc(Limb, dn);
    defer allocator.free(dp);
    const qp = try allocator.alloc(Limb, ql + 1);
    defer allocator.free(qp);
    const rp = try allocator.alloc(Limb, dn);
    defer allocator.free(rp);
    const check = try allocator.alloc(Limb, ql + dn);
    defer allocator.free(check);

    fillAdversarialLimbs(smith, np, false);
    fillAdversarialLimbs(smith, dp, true);

    // Optional adversarial `u_top == d_hi` / 2-step add-back shaping on normalized view
    const adv_mode = smith.valueRangeAtMost(u8, 0, 2);
    if (adv_mode == 1) {
        dp[dn - 1] |= @as(Limb, 1) << 63;
        np[nn - 1] = dp[dn - 1];
        if (nn >= 3 and dn >= 2) {
            np[nn - 2] = dp[dn - 2] & 1;
        }
    } else if (adv_mode == 2 and dn >= 4 and nn > dn) {
        dp[dn - 1] = (@as(Limb, 1) << 63) + 1;
        dp[dn - 2] = std.math.maxInt(Limb);
        np[nn - 1] = (@as(Limb, 1) << 63);
        np[nn - 2] = 0;
    }

    try div.divRem(allocator, qp.ptr, rp.ptr, 0, np, dp);
    try std.testing.expect(shift_bit.compare(rp, dp) < 0);

    @memset(check, 0);
    if (ql >= dn) {
        _ = try mul.mul(allocator, check, qp[0..ql], dp);
    } else {
        _ = try mul.mul(allocator, check, dp, qp[0..ql]);
    }
    const c_add = add_sub.add(check, check, rp);
    try std.testing.expectEqual(@as(Limb, 0), c_add);
    try std.testing.expectEqualSlices(Limb, np, check[0..nn]);
    for (check[nn..]) |hi| try std.testing.expectEqual(@as(Limb, 0), hi);

    // Directly compare `divDcNorm` vs Knuth `divBasecaseNorm` on ~1/32 of BZ sizes
    const knuth_gate = smith.value(u8);
    if ((knuth_gate & 31) == 0 and dn <= 170 and nn <= 340) {
        const u_dc = try allocator.alloc(Limb, nn + 1);
        defer allocator.free(u_dc);
        const u_kn = try allocator.alloc(Limb, nn + 1);
        defer allocator.free(u_kn);
        const d_norm = try allocator.alloc(Limb, dn);
        defer allocator.free(d_norm);
        const q_dc = try allocator.alloc(Limb, ql);
        defer allocator.free(q_dc);
        const q_kn = try allocator.alloc(Limb, ql);
        defer allocator.free(q_kn);

        const sh: u6 = @intCast(@clz(dp[dn - 1]));
        if (sh > 0) {
            _ = shift_bit.shiftLeft(d_norm, dp, sh);
            u_dc[nn] = shift_bit.shiftLeft(u_dc[0..nn], np, sh);
        } else {
            @memcpy(d_norm, dp);
            @memcpy(u_dc[0..nn], np);
            u_dc[nn] = 0;
        }
        @memcpy(u_kn, u_dc);

        try div_dc.divDivideAndConquerNormalized(allocator, q_dc, u_dc, d_norm);
        div.divBasecaseNormalized(q_kn, u_kn, d_norm);
        try std.testing.expectEqualSlices(Limb, q_kn, q_dc);
        try std.testing.expectEqualSlices(Limb, u_kn[0..dn], u_dc[0..dn]);
    }
}

/// Fuzz oracle: Half-GCD (`>= gcd_half_min=160`) divisibility, Bézout identity,
/// and Jacobi symbol multiplicativity `jacobi(a*c, b) == jacobi(a, b) * jacobi(c, b)`.
fn fuzzHalfGcd(_: void, smith: *std.testing.Smith) !void {
    const allocator = std.testing.allocator;
    const n1 = thresholds.gcd_half_min + smith.valueRangeAtMost(u8, 0, 24);
    const n2 = thresholds.gcd_half_min + smith.valueRangeAtMost(u8, 0, @as(u8, @intCast(n1 - thresholds.gcd_half_min)));
    const do_gcd_path = smith.value(bool);

    const a_orig = try allocator.alloc(Limb, n1);
    defer allocator.free(a_orig);
    const b_orig = try allocator.alloc(Limb, n2);
    defer allocator.free(b_orig);
    const c_mul = try allocator.alloc(Limb, 8);
    defer allocator.free(c_mul);
    const u = try allocator.alloc(Limb, n1);
    defer allocator.free(u);
    const v = try allocator.alloc(Limb, n2);
    defer allocator.free(v);
    const g = try allocator.alloc(Limb, n1);
    defer allocator.free(g);
    const g2 = try allocator.alloc(Limb, n1);
    defer allocator.free(g2);
    const s = try allocator.alloc(Limb, n2 + 2);
    defer allocator.free(s);

    fillAdversarialLimbs(smith, a_orig, true);
    fillAdversarialLimbs(smith, b_orig, true);
    fillAdversarialLimbs(smith, c_mul, true);

    if (do_gcd_path) {
        @memcpy(u, a_orig);
        @memcpy(v, b_orig);
        const gn = try gcd.gcd(allocator, g.ptr, u, v);
        try std.testing.expect(gn >= 1 and g[gn - 1] != 0);

        @memcpy(u, a_orig);
        @memcpy(v, b_orig);
        var sn: types.Size = 0;
        const gn2 = try gcd.extendedGcd(allocator, g2.ptr, s.ptr, &sn, u, v);
        try std.testing.expectEqual(gn, gn2);
        try std.testing.expectEqualSlices(Limb, g[0..gn], g2[0..gn2]);

        const slen: usize = @intCast(if (sn < 0) -sn else sn);
        const us_cap = n1 + slen + 2;
        const us = try allocator.alloc(Limb, us_cap);
        defer allocator.free(us);
        const us_len = if (slen == 0) @as(usize, 0) else blk: {
            const plen = n1 + slen;
            if (n1 >= slen) {
                _ = try mul.mul(allocator, us[0..plen], a_orig, s[0..slen]);
            } else {
                _ = try mul.mul(allocator, us[0..plen], s[0..slen], a_orig);
            }
            break :blk normLen(us[0..plen]);
        };

        const q_tmp = try allocator.alloc(Limb, @max(us_len, n1) + 2);
        defer allocator.free(q_tmp);
        const rem_mod_b = try allocator.alloc(Limb, n2);
        defer allocator.free(rem_mod_b);
        @memset(rem_mod_b, 0);
        if (us_len >= n2) {
            try div.divRem(allocator, q_tmp.ptr, rem_mod_b.ptr, 0, us[0..us_len], b_orig);
        } else if (us_len > 0) {
            @memcpy(rem_mod_b[0..us_len], us[0..us_len]);
        }
        if (sn < 0 and normLen(rem_mod_b) > 0) {
            _ = add_sub.subEqual(rem_mod_b, b_orig, rem_mod_b);
        }
        const g_mod_b = try allocator.alloc(Limb, n2);
        defer allocator.free(g_mod_b);
        @memset(g_mod_b, 0);
        if (gn >= n2) {
            try div.divRem(allocator, q_tmp.ptr, g_mod_b.ptr, 0, g[0..gn], b_orig);
        } else {
            @memcpy(g_mod_b[0..gn], g[0..gn]);
        }
        try std.testing.expectEqualSlices(Limb, g_mod_b, rem_mod_b);
    } else {
        // Jacobi symbol multiplicativity on >= 160-limb odd modulus
        b_orig[0] |= 1;
        const ac = try allocator.alloc(Limb, n1 + c_mul.len);
        defer allocator.free(ac);
        _ = try mul.mul(allocator, ac, a_orig, c_mul);
        const ac_len = normLen(ac);
        const ja = try gcd_fast.jacobiFast(allocator, a_orig, b_orig);
        const jc = try gcd_fast.jacobiFast(allocator, c_mul, b_orig);
        const jac = try gcd_fast.jacobiFast(allocator, ac[0..ac_len], b_orig);
        try std.testing.expectEqual(ja * jc, jac);
    }
}

/// Fuzz oracle: `powm` & multi-limb Montgomery `redcN` (`>= mont_redc_n_min=96`)
/// algebraic law `a^(e1 + e2) mod m == (a^e1 mod m) * (a^e2 mod m) mod m`.
fn fuzzPowmRedcN(_: void, smith: *std.testing.Smith) !void {
    const allocator = std.testing.allocator;
    const lm = thresholds.montgomery_reduce_n_min + smith.valueRangeAtMost(u8, 0, 12);
    const la = smith.valueRangeAtMost(u8, 4, @as(u8, @intCast(lm)));

    const bm = try allocator.alloc(Limb, lm);
    defer allocator.free(bm);
    const ba = try allocator.alloc(Limb, la);
    defer allocator.free(ba);
    fillAdversarialLimbs(smith, bm, true);
    fillAdversarialLimbs(smith, ba, false);
    bm[0] |= 1; // Odd modulus required for Montgomery REDC path

    var a: MpzStruct = undefined;
    var m: MpzStruct = undefined;
    var e1: MpzStruct = undefined;
    var e2: MpzStruct = undefined;
    var e_sum: MpzStruct = undefined;
    var p1: MpzStruct = undefined;
    var p2: MpzStruct = undefined;
    var p_sum: MpzStruct = undefined;
    var p_prod: MpzStruct = undefined;
    integer_init.init(&a);
    defer integer_init.clear(allocator, &a);
    integer_init.init(&m);
    defer integer_init.clear(allocator, &m);
    integer_init.init(&e1);
    defer integer_init.clear(allocator, &e1);
    integer_init.init(&e2);
    defer integer_init.clear(allocator, &e2);
    integer_init.init(&e_sum);
    defer integer_init.clear(allocator, &e_sum);
    integer_init.init(&p1);
    defer integer_init.clear(allocator, &p1);
    integer_init.init(&p2);
    defer integer_init.clear(allocator, &p2);
    integer_init.init(&p_sum);
    defer integer_init.clear(allocator, &p_sum);
    integer_init.init(&p_prod);
    defer integer_init.clear(allocator, &p_prod);

    try integer_core.setMagnitude(allocator, &m, bm, false);
    try integer_core.setMagnitude(allocator, &a, ba, smith.value(bool));

    const gate = smith.value(u8);
    const w1: Limb = (@as(Limb, smith.valueRangeAtMost(u8, 1, 7)) << 1) | 1;
    const w2: Limb = @as(Limb, smith.valueRangeAtMost(u8, 2, 14));
    try integer_core.setMagnitude(allocator, &e1, &.{w1}, false);
    try integer_core.setMagnitude(allocator, &e2, &.{w2}, false);
    try integer_arith.add(allocator, &e_sum, &e1, &e2);

    _ = try integer_pow.powMod(allocator, &p1, &a, &e1, &m);
    _ = try integer_pow.powMod(allocator, &p2, &a, &e2, &m);
    _ = try integer_pow.powMod(allocator, &p_sum, &a, &e_sum, &m);

    try integer_arith.mul(allocator, &p_prod, &p1, &p2);
    try integer_div.divRemTruncating(allocator, &e1, &p1, &p_prod, &m);
    try std.testing.expectEqual(@as(c_int, 0), integer_arith.compare(&p_sum, &p1));

    // Also cross-check small-exponent `powmSec` at >= 96 limbs (~1/16 of runs for speed)
    if ((gate & 15) == 0) {
        const esec_val: Limb = smith.valueRangeAtMost(u8, 3, 9);
        try integer_core.setMagnitude(allocator, &e2, &.{esec_val}, false);
        _ = try integer_pow.powMod(allocator, &p1, &a, &e2, &m);
        try integer_pow.powModConstantTime(allocator, &p2, &a, &e2, &m);
        try std.testing.expectEqual(@as(c_int, 0), integer_arith.compare(&p1, &p2));
    }
}

const seed_a = "\x00\x01\xff\xff\xff\xff\xff\xff\xff\xff\x80\x00\x00\x00\x00\x00\x12\x34\x56\x78\x9a\xbc\xde\xf0";
const seed_b = "\x05\x05\x00\x00\x00\x00\x00\x00\x00\x01\xaa\xaa\xaa\xaa\x55\x55\x55\x55\x7f\xff\xff\xff\xff\xff";
const seed_c = "\x04\x03\x1d\x24\x30\x50\x5f\x61\xff\x00\xff\x00\xff\x00\xff\x00\xde\xad\xbe\xef\xca\xfe\xba\xbe";
const seed_t0 = "\x00\x00\x00\x01\x02\x03\x04\x05\xff\xff\xff\xff\xff\xff\xff\xff\x80\x00\x00\x00\x00\x00\x00\x01";
const seed_t1 = "\x01\x01\x02\x00\x04\x05\x06\x07\xaa\x55\xaa\x55\xaa\x55\xaa\x55\x7f\xff\xff\xff\xff\xff\xff\xff";
const seed_t2 = "\x02\x02\x01\x02\x03\x04\x05\x06\xde\xad\xbe\xef\xca\xfe\xba\xbe\x00\x00\x00\x00\x00\x00\x00\x01";
const seed_t3_ssa = "\x03\x00\x00\x03\x01\x02\x03\x04\x11\x22\x33\x44\x55\x66\x77\x88\xff\xee\xdd\xcc\xbb\xaa\x99\x88";

test "fuzz: mpn mul/sqr fast and NTT vs schoolbook" {
    try std.testing.fuzz({}, fuzzMulSqr, .{ .corpus = &.{ seed_a, seed_b, seed_c } });
}

test "fuzz: mpn subquadratic Toom-33/Toom-44/SSA vs lower tiers" {
    try std.testing.fuzz({}, fuzzSubquadraticMulSqr, .{ .corpus = &.{ seed_t0, seed_t1, seed_t2, seed_t3_ssa, seed_a, seed_b } });
}

test "fuzz: mpn div_dc, divrem, and divexact vs Knuth D" {
    try std.testing.fuzz({}, fuzzDiv, .{ .corpus = &.{ seed_a, seed_b, seed_c } });
}

test "fuzz: mpn div_dc Burnikel-Ziegler large tail" {
    try std.testing.fuzz({}, fuzzDivBz, .{ .corpus = &.{ seed_t0, seed_t1, seed_t2, seed_a, seed_b } });
}

test "fuzz: mpn gcd and gcdext Lehmer/HGCD invariants" {
    try std.testing.fuzz({}, fuzzGcd, .{ .corpus = &.{ seed_a, seed_b, seed_c } });
}

test "fuzz: mpn Half-GCD and Jacobi large-limb invariants" {
    try std.testing.fuzz({}, fuzzHalfGcd, .{ .corpus = &.{ seed_t0, seed_t1, seed_a, seed_b } });
}

test "fuzz: mpn str_dc get_str/set_str roundtrip across bases" {
    try std.testing.fuzz({}, fuzzStr, .{ .corpus = &.{ seed_t1, seed_a, seed_b, seed_c } });
}

test "fuzz: mpz, mpq, and mpf invariants" {
    try std.testing.fuzz({}, fuzzMpzMpqMpf, .{ .corpus = &.{ seed_a, seed_b, seed_c } });
}

test "fuzz: mpz powm/powmSec multi-limb Montgomery REDC" {
    try std.testing.fuzz({}, fuzzPowmRedcN, .{ .corpus = &.{ seed_t0, seed_t1, seed_a, seed_b } });
}

test "fuzz: wide-integer kernels and aliasing vs scalar reference" {
    try std.testing.fuzz({}, fuzzKernels, .{ .corpus = &.{ seed_a, seed_b, seed_c } });
}
