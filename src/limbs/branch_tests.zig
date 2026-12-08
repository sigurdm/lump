// SPDX-License-Identifier: MIT OR Apache-2.0
//! Targeted branch-coverage tests exercising edge conditions and subquadratic thresholds in `src/limbs/*`:
//! Knuth Algorithm D Step D6 add-back (Knuth *TAOCP* Vol. 2 §4.3.1), `divexactBy3c` carry-ins,
//! Burnikel–Ziegler `div2n1n`/`div3n2n`/`divDcNorm` tail splits, Karatsuba/Toom-22/Toom-33 sign combos,
//! 2-prime NTT CRT reconstruction and `mul_ssa_min`, Fibonacci worst-case Lehmer/HGCD,
//! divide-and-conquer radix conversions, and modular `sqrtrem` edge cases.

const std = @import("std");
const types = @import("../types.zig");
const thresholds = @import("thresholds.zig");
const add_sub = @import("add_sub.zig");
const shift_bit = @import("shift_bit.zig");
const mul = @import("multiplication.zig");
const mul_fast = @import("multiplication_fast.zig");
const ntt = @import("number_theoretic_transform.zig");
const div = @import("division.zig");
const div_dc = @import("division_divide_and_conquer.zig");
const gcd_fast = @import("gcd_fast.zig");
const str = @import("radix_conversion.zig");
const sqrt = @import("square_root.zig");

const Limb = types.Limb;
const Size = types.Size;

fn trimLen(s: []const Limb) usize {
    var l = s.len;
    while (l > 0 and s[l - 1] == 0) l -= 1;
    return l;
}

test "branch edges: div Knuth D clamp, decrements, add-back, divrem, divexact1, divexactBy3c" {
    const alloc = std.testing.allocator;
    const max = std.math.maxInt(Limb);
    const msb: Limb = @as(Limb, 1) << 63;

    // 1. divBasecaseNorm: trigger uj2 >= d1, qhat decrements, and Step D6 add-back across crafted patterns
    {
        var d = [_]Limb{ max, 1, msb };
        var u = [_]Limb{ max, max, max - 3, msb + 5, msb - 1 };
        var u_orig = u;
        var q: [u.len - d.len]Limb = undefined;
        div.divBasecaseNormalized(&q, &u, &d);

        // Reconstruct q * d + r and verify equality with u_orig and r < d
        var check: [u_orig.len]Limb = undefined;
        _ = mul.mulBasecase(&check, &d, &q);
        const c = add_sub.add(&check, &check, u[0..d.len]);
        try std.testing.expectEqual(@as(Limb, 0), c);
        try std.testing.expectEqualSlices(Limb, &u_orig, &check);
        try std.testing.expect(shift_bit.compare(u[0..d.len], &d) < 0);

        // Adversarial uj2 == d1 / high-qhat pattern that hits Step D6 add-back (dn = 3)
        var d_ab = [_]Limb{ max, 0, msb };
        var q_true = [_]Limb{ max - 1, max };
        var u_ab: [5]Limb = undefined;
        _ = mul.mulBasecase(&u_ab, &d_ab, &q_true);
        // Set remainder = max possible just below d_ab - 1
        var rem_in = [_]Limb{ max - 5, 0, msb - 1 };
        const co = add_sub.add(&u_ab, &u_ab, &rem_in);
        try std.testing.expectEqual(@as(Limb, 0), co);
        var u_ab_copy = u_ab;
        var q_ab: [2]Limb = undefined;
        div.divBasecaseNormalized(&q_ab, &u_ab_copy, &d_ab);
        try std.testing.expectEqualSlices(Limb, &q_true, &q_ab);
        try std.testing.expectEqualSlices(Limb, &rem_in, u_ab_copy[0..3]);
    }

    // 2. divexactBy3c with c_in = 0, 1, 2 verifying 3 * rp + c_in == sp + borrow_out * 2^(64n)
    {
        const sp = [_]Limb{ 0x1111111111111111, 0xffffffffffffffff, 0x8000000000000000, 3 };
        var rp: [4]Limb = undefined;
        for ([_]Limb{ 0, 1, 2 }) |c_in| {
            const b_out = div.divExactBy3Carry(&rp, &sp, c_in);
            var prod: [5]Limb = undefined;
            prod[4] = mul.mulLimb(prod[0..4], &rp, 3);
            const c_add = add_sub.addLimb(prod[0..4], prod[0..4], c_in);
            prod[4] += c_add;
            try std.testing.expectEqual(b_out, prod[4]);
            try std.testing.expectEqualSlices(Limb, &sp, prod[0..4]);
        }
    }

    // 3. divexact1 for d = 1, power-of-2, odd, and even non-power-of-2
    {
        const q_expected = [_]Limb{ 0x123456789abcdef1, 0xfedcba9876543210, 0x0011223344556677 };
        for ([_]Limb{ 1, 1 << 63, 0x9e3779b97f4a7c15, 0x123456789abcdef0 }) |divisor| {
            var prod: [4]Limb = undefined;
            prod[3] = mul.mulLimb(prod[0..3], &q_expected, divisor);
            var got: [4]Limb = undefined;
            div.divExactLimb(&got, &prod, divisor);
            try std.testing.expectEqual(@as(Limb, 0), got[3]);
            try std.testing.expectEqualSlices(Limb, &q_expected, got[0..3]);
        }
    }

    // 4. divrem across s3n = 1, basecase s3n = 4, and DC s3n = 48 with qxn = 0 and qxn > 0
    {
        // s3n = 1, qxn = 2
        var rs2_1 = [_]Limb{ 0xaaaaaaaaaaaaaaa1, 0xbbbbbbbbbbbbbbbb, 0xcccc000000000001 };
        const s3_1 = [_]Limb{msb | 7};
        var r1_1: [4]Limb = undefined; // low_q_len = 2 + 3 - 1 = 4
        const qhi_1 = try div.divRemFractional(alloc, &r1_1, 2, &rs2_1, 3, &s3_1);
        try std.testing.expect(rs2_1[0] < s3_1[0]);
        var full_q1 = [_]Limb{ r1_1[0], r1_1[1], r1_1[2], r1_1[3], qhi_1 };
        var chk1: [6]Limb = undefined;
        chk1[5] = mul.mulLimb(chk1[0..5], &full_q1, s3_1[0]);
        const c1 = add_sub.add(&chk1, &chk1, &.{rs2_1[0]});
        try std.testing.expectEqual(@as(Limb, 0), c1);
        try std.testing.expectEqual(@as(Limb, 0), chk1[0]);
        try std.testing.expectEqual(@as(Limb, 0), chk1[1]);
        try std.testing.expectEqualSlices(Limb, &.{ 0xaaaaaaaaaaaaaaa1, 0xbbbbbbbbbbbbbbbb, 0xcccc000000000001 }, chk1[2..5]);

        // Stress-test divrem when divisor length s3n = 48 (historical DC test shape; current div_bz_min = 128)
        var s3_dc: [48]Limb = undefined;
        var rs2_dc: [60]Limb = undefined;
        for (0..48) |i| s3_dc[i] = 0x13579bdf02468ace +% (@as(Limb, i) *% 17);
        s3_dc[47] |= msb;
        for (0..60) |i| rs2_dc[i] = 0xfedcba9876543210 -% (@as(Limb, i) *% 31);
        var rs2_orig = rs2_dc;
        const qxn: usize = 50;
        const low_q_len = qxn + rs2_dc.len - s3_dc.len;
        var q_low: [low_q_len]Limb = undefined;
        const q_top = try div.divRemFractional(alloc, &q_low, qxn, &rs2_dc, rs2_dc.len, &s3_dc);
        var q_full: [low_q_len + 1]Limb = undefined;
        @memcpy(q_full[0..low_q_len], &q_low);
        q_full[low_q_len] = q_top;
        // Check q_full * s3_dc + rem == rs2_orig * B^qxn
        var chk_dc: [low_q_len + 1 + 48]Limb = undefined;
        _ = try mul.mul(alloc, &chk_dc, &q_full, &s3_dc);
        const carry_dc = add_sub.add(&chk_dc, &chk_dc, rs2_dc[0..48]);
        try std.testing.expectEqual(@as(Limb, 0), carry_dc);
        for (0..qxn) |i| try std.testing.expectEqual(@as(Limb, 0), chk_dc[i]);
        try std.testing.expectEqualSlices(Limb, &rs2_orig, chk_dc[qxn .. qxn + 60]);
    }
}

test "branch edges: div_dc div2n1n, div3n2n add-back, and all divDcNorm tail paths" {
    const alloc = std.testing.allocator;
    const max = std.math.maxInt(Limb);
    const msb: Limb = @as(Limb, 1) << 63;

    // 1. div2n1n direct for n = 1 (basecase), n = 10, n = 48 (even), n = 49 (odd)
    inline for (.{ 1, 10, 48, 49 }) |n| {
        var b: [n]Limb = undefined;
        var a: [2 * n]Limb = undefined;
        for (0..n) |i| b[i] = 0x2468ace013579bdf +% (@as(Limb, i) *% 11);
        b[n - 1] |= msb;
        for (0..2 * n) |i| a[i] = 0x1111222233334444 +% (@as(Limb, i) *% 29);
        a[2 * n - 1] &= msb - 1; // ensure a[n..2n] < b

        var q_dc: [n]Limb = undefined;
        var r_dc: [n]Limb = undefined;
        try div_dc.div2nBy1n(alloc, &q_dc, &r_dc, &a, &b);

        var q_ref: [n + 1]Limb = undefined;
        var u_ref: [2 * n + 1]Limb = undefined;
        @memcpy(u_ref[0 .. 2 * n], &a);
        u_ref[2 * n] = 0;
        if (n == 1) {
            var q1_ref: [2]Limb = undefined;
            const r1 = div.divRemLimb(&q1_ref, 0, u_ref[0..2], b[0]);
            try std.testing.expectEqual(q1_ref[0], q_dc[0]);
            try std.testing.expectEqual(r1, r_dc[0]);
        } else {
            div.divBasecaseNormalized(&q_ref, &u_ref, &b);
            try std.testing.expectEqualSlices(Limb, q_ref[0..n], &q_dc);
            try std.testing.expectEqualSlices(Limb, u_ref[0..n], &r_dc);
        }
    }

    // 2. div3n2n with a2 >= b1 and add-back steps
    {
        const k: usize = 50;
        var b: [2 * k]Limb = undefined;
        var a: [3 * k]Limb = undefined;
        @memset(&b, max);
        b[2 * k - 1] = msb;
        b[k] = msb; // b1 top >= a2 >= b1 case when a2 == b1 - 1 or == b1
        @memset(&a, max);
        // Set top a[2k..3k] == b[k..2k] while a[k..2k] < b[0..k] -> triggers a2 >= b1!
        @memcpy(a[2 * k .. 3 * k], b[k .. 2 * k]);
        a[k] = 0;

        var q: [k]Limb = undefined;
        var r: [2 * k]Limb = undefined;
        try div_dc.div3nBy2n(alloc, &q, &r, &a, &b);

        var chk: [3 * k]Limb = undefined;
        _ = try mul.mul(alloc, &chk, &b, &q);
        const co = add_sub.add(&chk, &chk, &r);
        try std.testing.expectEqual(@as(Limb, 0), co);
        try std.testing.expectEqualSlices(Limb, &a, &chk);
        try std.testing.expect(shift_bit.compare(&r, &b) < 0);
    }

    // 3. divDcNorm hitting qn=1, rem_q==dn loop -> 0, rem_q<div_bz_min, and large tail rem_q>=div_bz_min (128)
    //    covering rem_q>=k, rem_q<k, u_top==d_hi (0xFF..FF fill), and 2-step tail add-back.
    const dc_shapes = [_]struct { dn: usize, qn: usize, mode: enum { rand, eq_fill, lt_addback2 } }{
        .{ .dn = 50, .qn = 1, .mode = .rand }, // rem_q == 0 immediately
        .{ .dn = 50, .qn = 51, .mode = .rand }, // rem_q == dn loop -> rem_q == 0
        .{ .dn = 60, .qn = 11, .mode = .rand }, // rem_q == 10 < div_bz_min basecase tail
        .{ .dn = 160, .qn = 129, .mode = .rand }, // rem_q = 128 >= div_bz_min, k = 32 -> rem_q >= k
        .{ .dn = 280, .qn = 131, .mode = .rand }, // rem_q = 130 >= div_bz_min, k = 150 -> rem_q < k
        .{ .dn = 200, .qn = 141, .mode = .eq_fill }, // rem_q = 140 >= div_bz_min, u_top == d_hi + add-back
        .{ .dn = 300, .qn = 136, .mode = .lt_addback2 }, // rem_q = 135 >= div_bz_min, u_top < d_hi + 2-step add-back
    };
    for (dc_shapes) |sc| {
        const u_buf_dc = try alloc.alloc(Limb, sc.dn + sc.qn);
        defer alloc.free(u_buf_dc);
        const u_buf_ref = try alloc.alloc(Limb, sc.dn + sc.qn);
        defer alloc.free(u_buf_ref);
        const d = try alloc.alloc(Limb, sc.dn);
        defer alloc.free(d);
        const q_dc = try alloc.alloc(Limb, sc.qn);
        defer alloc.free(q_dc);
        const q_ref = try alloc.alloc(Limb, sc.qn);
        defer alloc.free(q_ref);

        const rem_q = sc.qn - 1;
        const k = if (sc.dn > rem_q) sc.dn - rem_q else 0;
        switch (sc.mode) {
            .eq_fill => {
                @memset(d, max);
                d[sc.dn - 1] = msb;
                for (k..sc.dn - 1) |i| d[i] = 0;
                @memset(u_buf_dc, 0);
                @memcpy(u_buf_dc[sc.dn .. sc.dn + rem_q], d[k..sc.dn]);
            },
            .lt_addback2 => {
                @memset(d, max);
                d[sc.dn - 1] = msb;
                for (k..sc.dn - 1) |i| d[i] = 0;
                @memset(u_buf_dc, 0);
                u_buf_dc[k + rem_q - 1] = msb;
                @memset(u_buf_dc[k + rem_q .. sc.dn + rem_q - 1], max);
                u_buf_dc[sc.dn + rem_q - 1] = msb - 1;
            },
            .rand => {
                for (0..sc.dn) |i| d[i] = 0x1020304050607080 +% (@as(Limb, i) *% 37);
                d[sc.dn - 1] |= msb;
                for (0..u_buf_dc.len) |i| u_buf_dc[i] = 0xdeadbeefcafebabe ^ (@as(Limb, i) *% 0x9e3779b97f4a7c15);
                u_buf_dc[u_buf_dc.len - 1] &= msb - 1;
            },
        }
        @memcpy(u_buf_ref, u_buf_dc);

        div.divBasecaseNormalized(q_ref, u_buf_ref, d);
        try div_dc.divDivideAndConquerNormalized(alloc, q_dc, u_buf_dc, d);
        try std.testing.expectEqualSlices(Limb, q_ref, q_dc);
        try std.testing.expectEqualSlices(Limb, u_buf_ref[0..sc.dn], u_buf_dc[0..sc.dn]);
    }
}

test "branch edges: mul_fast Toom-22/Toom-33 sign combos, absDiffZext, and unbalanced mulDispatch" {
    const alloc = std.testing.allocator;
    const max = std.math.maxInt(Limb);

    // 1. Toom-22 / sqrToom2 at n = 37 (above mul_karatsuba_min=30, below sqr_karatsuba_min=66)
    //    exercising equal hi (zero diff), sign_a != sign_b, sign_a == sign_b
    {
        const n = 37;
        const lo = (n + 1) / 2; // 19
        var a: [n]Limb = undefined;
        var b: [n]Limb = undefined;

        // Case A: a1 has top limb == 0 while a0 > a1, b1 > b0 -> opposite signs + zero top in absDiffZext
        for (0..lo) |i| a[i] = 0x5555555555555555 +% @as(Limb, i);
        for (lo..n) |i| a[i] = 0;
        a[lo] = 1; // so x[n-1] == 0 in x[y.len..x.len] loop of absDiffZext!
        for (0..lo) |i| b[i] = 1;
        for (lo..n) |i| b[i] = max;

        var rp_fast: [2 * n]Limb = undefined;
        var rp_ref: [2 * n]Limb = undefined;
        try mul_fast.mulToom22(alloc, &rp_fast, &a, &b);
        _ = mul.mulBasecase(&rp_ref, &a, &b);
        try std.testing.expectEqualSlices(Limb, &rp_ref, &rp_fast);

        try mul_fast.squareToom2(alloc, &rp_fast, &a);
        mul.squareBasecase(&rp_ref, &a);
        try std.testing.expectEqualSlices(Limb, &rp_ref, &rp_fast);
    }

    // 2. Toom-33 / sqrToom3 at n = 101 and n = 128 (mul_toom3_min = sqr_toom3_min = 128) with P(-1) < 0, P(-2) < 0
    inline for (.{ 101, 128 }) |n| {
        const k = (n + 2) / 3;
        var a: [n]Limb = undefined;
        var b: [n]Limb = undefined;
        var rp_fast: [2 * n]Limb = undefined;
        var rp_ref: [2 * n]Limb = undefined;

        // Make x0 small, x1 maximal (so P(-1) < 0, P(-2) < 0), x2 small -> exercises negative SignedNum paths + shl1 carry
        @memset(a[0..k], 1);
        @memset(a[k .. 2 * k], max);
        @memset(a[2 * k .. n], 2);

        @memset(b[0..k], max - 1);
        @memset(b[k .. 2 * k], 3);
        @memset(b[2 * k .. n], max);

        try mul_fast.mulToom33(alloc, &rp_fast, &a, &b);
        _ = mul.mulBasecase(&rp_ref, &a, &b);
        try std.testing.expectEqualSlices(Limb, &rp_ref, &rp_fast);

        try mul_fast.squareToom3(alloc, &rp_fast, &a);
        mul.squareBasecase(&rp_ref, &a);
        try std.testing.expectEqualSlices(Limb, &rp_ref, &rp_fast);
    }

    // 3. Unbalanced mulDispatch with rem == 0 (60 x 30) and rem > 0 (75 x 30)
    inline for (.{ 60, 75 }) |s1n| {
        const s2n = 30;
        var s1: [s1n]Limb = undefined;
        var s2: [s2n]Limb = undefined;
        for (0..s1n) |i| s1[i] = 0x1122334455667788 +% (@as(Limb, i) *% 13);
        for (0..s2n) |i| s2[i] = 0x99aabbccddeeff01 -% (@as(Limb, i) *% 7);
        var rp_fast: [s1n + s2n]Limb = undefined;
        var rp_ref: [s1n + s2n]Limb = undefined;
        const hi_fast = try mul_fast.mulDispatch(alloc, &rp_fast, &s1, &s2);
        const hi_ref = mul.mulBasecase(&rp_ref, &s1, &s2);
        try std.testing.expectEqual(hi_ref, hi_fast);
        try std.testing.expectEqualSlices(Limb, &rp_ref, &rp_fast);
    }
}

test "branch edges: ntt CRT branches and 8192-limb FFT threshold dispatch" {
    const alloc = std.testing.allocator;
    const max = std.math.maxInt(Limb);

    // Direct mulNtt / sqrNtt at n = 256 (hits reconstructCrt both r2 >= r1_mod_p2 and r2 < r1_mod_p2)
    {
        const n = 256;
        var a: [n]Limb = undefined;
        var b: [n]Limb = undefined;
        for (0..n) |i| {
            a[i] = if ((i & 1) == 0) max else 0x0001000200030004 +% @as(Limb, i);
            b[i] = 0x5555666677778888 ^ (@as(Limb, i) *% 0x9e3779b97f4a7c15);
        }
        var rp_ntt: [2 * n]Limb = undefined;
        var rp_ref: [2 * n]Limb = undefined;
        try ntt.mulNumberTheoreticTransform(alloc, &rp_ntt, &a, &b);
        _ = mul.mulBasecase(&rp_ref, &a, &b);
        try std.testing.expectEqualSlices(Limb, &rp_ref, &rp_ntt);

        try ntt.squareNumberTheoreticTransform(alloc, &rp_ntt, &a);
        mul.squareBasecase(&rp_ref, &a);
        try std.testing.expectEqualSlices(Limb, &rp_ref, &rp_ntt);
    }

    // FFT threshold dispatch verification at mul_ssa_min (3072 limbs) via exact analytical identity:
    // (B^n - 1)^2 = B^(2n) - 2*B^n + 1 (low n limbs: [1, 0..0], top n limbs: [B-2, B-1..B-1])
    {
        const n = thresholds.mul_schonhage_strassen_min; // 3072
        const a = try alloc.alloc(Limb, n);
        defer alloc.free(a);
        const b = try alloc.alloc(Limb, n);
        defer alloc.free(b);
        const rp = try alloc.alloc(Limb, 2 * n);
        defer alloc.free(rp);

        @memset(a, max);
        @memset(b, max);

        // Exercises sqrDispatch -> sqrSsa threshold (3072 >= sqr_ssa_min)
        try mul_fast.squareDispatch(alloc, rp, a);
        try std.testing.expectEqual(@as(Limb, 1), rp[0]);
        for (1..n) |i| try std.testing.expectEqual(@as(Limb, 0), rp[i]);
        try std.testing.expectEqual(max - 1, rp[n]);
        for (n + 1 .. 2 * n) |i| try std.testing.expectEqual(max, rp[i]);

        // Exercises mulNDispatch -> mulSsa threshold with distinct pointers a.ptr != b.ptr
        @memset(rp, 0);
        try mul_fast.mulEqualDispatch(alloc, rp, a, b);
        try std.testing.expectEqual(@as(Limb, 1), rp[0]);
        try std.testing.expectEqual(max - 1, rp[n]);
        try std.testing.expectEqual(max, rp[2 * n - 1]);

        // Exercises unbalanced mulDispatch -> mulSsa branch (s1.len = n + 8 <= 2 * s2.len)
        const s1_u = try alloc.alloc(Limb, n + 8);
        defer alloc.free(s1_u);
        const rp_u = try alloc.alloc(Limb, 2 * n + 8);
        defer alloc.free(rp_u);
        @memset(s1_u, max);
        // (B^m - 1)*(B^n - 1) with m = n + 8: [0]=1, [1..n]=0, [n..m]=max, [m]=max-1, [m+1..m+n]=max
        _ = try mul_fast.mulDispatch(alloc, rp_u, s1_u, b);
        try std.testing.expectEqual(@as(Limb, 1), rp_u[0]);
        try std.testing.expectEqual(@as(Limb, 0), rp_u[n - 1]);
        try std.testing.expectEqual(max, rp_u[n]);
        try std.testing.expectEqual(max - 1, rp_u[n + 8]);
        try std.testing.expectEqual(max, rp_u[2 * n + 7]);
    }
}

test "branch edges: gcd_fast lehmerMatrix, HGCD Fibonacci worst case, and gcdextFast" {
    const alloc = std.testing.allocator;

    // 1. lehmerMatrix direct edge cases (u_hi < v_hi, q=1..3, large q)
    const m_lt = gcd_fast.lehmerMatrix(10, 20);
    try std.testing.expectEqual(@as(u32, 0), m_lt.steps);
    const m_fib = gcd_fast.lehmerMatrix((@as(u64, 1) << 62) | 0x55555555, (@as(u64, 1) << 61) | 0x33333333);
    try std.testing.expect(m_fib.steps > 0);
    const m_bigq = gcd_fast.lehmerMatrix((@as(u64, 1) << 62) + 100_000, @as(u64, 1) << 50);
    try std.testing.expect(m_bigq.steps >= 1);
    const m_fallback = gcd_fast.lehmerMatrix(@as(u64, 1) << 62, 17);
    try std.testing.expectEqual(@as(u32, 0), m_fallback.steps);

    // 2. gcdFast: equal inputs, Lehmer (12 limbs), and HGCD (>= gcd_half_min = 160) consecutive Fibonacci-like inputs
    //    (maximal quotient-1 chains stress-testing step counts and matrix progress)
    {
        const n = thresholds.gcd_half_min + 24;
        const fib_a = try alloc.alloc(Limb, n);
        defer alloc.free(fib_a);
        const fib_b = try alloc.alloc(Limb, n);
        defer alloc.free(fib_b);
        const sum_buf = try alloc.alloc(Limb, n + 1);
        defer alloc.free(sum_buf);
        @memset(fib_a, 0);
        @memset(fib_b, 0);
        fib_b[0] = 1;
        fib_a[0] = 2;

        // Grow Fibonacci pair to ~n limbs cleanly
        var cur_len: usize = 1;
        while (cur_len < n or fib_a[n - 1] == 0) {
            const c = add_sub.add(sum_buf[0..cur_len], fib_a[0..cur_len], fib_b[0..cur_len]);
            sum_buf[cur_len] = c;
            const next_len = cur_len + @as(usize, @intFromBool(c != 0));
            @memcpy(fib_b[0..cur_len], fib_a[0..cur_len]);
            @memcpy(fib_a[0..next_len], sum_buf[0..next_len]);
            cur_len = next_len;
        }
        const ua_len = trimLen(fib_a);
        const vb_len = trimLen(fib_b);
        try std.testing.expect(ua_len >= thresholds.gcd_half_min and vb_len >= thresholds.gcd_half_min);

        // Save copies before in-place gcdFast / gcdextFast
        const ua_orig = try alloc.dupe(Limb, fib_a[0..ua_len]);
        defer alloc.free(ua_orig);
        const vb_orig = try alloc.dupe(Limb, fib_b[0..vb_len]);
        defer alloc.free(vb_orig);

        const g_out = try alloc.alloc(Limb, vb_len);
        defer alloc.free(g_out);
        const gn = try gcd_fast.gcdFast(alloc, g_out.ptr, fib_a[0..ua_len], fib_b[0..vb_len]);
        try std.testing.expectEqual(@as(usize, 1), gn);
        try std.testing.expectEqual(@as(Limb, 1), g_out[0]); // consecutive Fibonacci numbers are coprime

        // Equal multi-limb inputs
        const eq1 = try alloc.dupe(Limb, ua_orig);
        defer alloc.free(eq1);
        const eq2 = try alloc.dupe(Limb, ua_orig);
        defer alloc.free(eq2);
        const g_eq = try alloc.alloc(Limb, ua_orig.len);
        defer alloc.free(g_eq);
        const g_eq_n = try gcd_fast.gcdFast(alloc, g_eq.ptr, eq1, eq2);
        try std.testing.expectEqualSlices(Limb, ua_orig, g_eq[0..g_eq_n]);

        // gcdextFast on ~n-limb Fibonacci pair: |u * s| mod v == 1 (since g == 1)
        const ux = try alloc.dupe(Limb, ua_orig);
        defer alloc.free(ux);
        const vx = try alloc.dupe(Limb, vb_orig);
        defer alloc.free(vx);
        const gx = try alloc.alloc(Limb, vb_len);
        defer alloc.free(gx);
        const sx = try alloc.alloc(Limb, vb_len + 2);
        defer alloc.free(sx);
        var sn: Size = 0;
        const gxn = try gcd_fast.extendedGcdFast(alloc, gx.ptr, sx.ptr, &sn, ux, vx);
        try std.testing.expectEqual(@as(usize, 1), gxn);
        try std.testing.expectEqual(@as(Limb, 1), gx[0]);

        const slen: usize = @intCast(if (sn < 0) -sn else sn);
        const prod = try alloc.alloc(Limb, ua_orig.len + slen);
        defer alloc.free(prod);
        if (slen > 0) {
            if (ua_orig.len >= slen) {
                _ = try mul.mul(alloc, prod, ua_orig, sx[0..slen]);
            } else {
                _ = try mul.mul(alloc, prod, sx[0..slen], ua_orig);
            }
            const q_tmp = try alloc.alloc(Limb, prod.len - vb_orig.len + 1);
            defer alloc.free(q_tmp);
            const r_tmp = try alloc.alloc(Limb, vb_orig.len);
            defer alloc.free(r_tmp);
            try div.divRem(alloc, q_tmp.ptr, r_tmp.ptr, 0, prod, vb_orig);
            const rn = trimLen(r_tmp);
            try std.testing.expectEqual(@as(usize, 1), rn);
            if (sn >= 0) {
                try std.testing.expectEqual(@as(Limb, 1), r_tmp[0]);
            } else {
                // (-r_tmp) mod v == 1 => r_tmp == v - 1
                try std.testing.expectEqual(vb_orig[0] - 1, r_tmp[0]);
            }
        }
    }
}

test "branch edges: str and str_dc bases 2..62 across DC thresholds and sqrtrem edges" {
    const alloc = std.testing.allocator;

    // 1. str / str_dc roundtrips across bases 2, 8, 10, 16, 36, 62 both below and above str_get/set_dc_min
    const str_sizes = [_]usize{ 12, @max(60, thresholds.format_digits_divide_and_conquer_min + 20), thresholds.parse_digits_divide_and_conquer_min + 32 };
    for ([_]c_int{ 2, 8, 10, 16, 36, 62 }) |base| {
        for (str_sizes) |n| {
            const x = try alloc.alloc(Limb, n);
            defer alloc.free(x);
            const x_work = try alloc.alloc(Limb, n);
            defer alloc.free(x_work);
            // Leave low limbs sparse zeros for n=60 so getStrDcRec cmpSlices(.lt) & zero_hi are exercised
            @memset(x, 0);
            for (n - 10 .. n) |i| {
                x[i] = 0x123456789abcdef0 +% (@as(Limb, i) *% 0x9e3779b97f4a7c15);
            }
            x[0] = 0x7;
            @memcpy(x_work, x);

            const est = str.sizeInBase(x, base);
            const digits = try alloc.alloc(u8, est + 8);
            defer alloc.free(digits);
            const actual_len = try str.formatDigits(alloc, digits.ptr, base, x_work);
            try std.testing.expect(actual_len > 0 and actual_len <= est + 4);

            const back = try alloc.alloc(Limb, n + 4);
            defer alloc.free(back);
            const back_n = try str.parseDigits(alloc, back.ptr, digits.ptr, actual_len, base);
            try std.testing.expectEqual(n, back_n);
            try std.testing.expectEqualSlices(Limb, x, back[0..n]);
        }
    }

    // 2. sqrtrem with null & non-null r2p_opt across exact squares, k^2 - 1, k^2 + 1, and perfectSquareP
    var r1: [1]Limb = undefined;
    var r2: [1]Limb = undefined;
    try std.testing.expectEqual(@as(usize, 0), try sqrt.sqrtRem(alloc, &r1, null, &.{144}));
    try std.testing.expectEqual(@as(Limb, 12), r1[0]);
    try std.testing.expectEqual(@as(usize, 1), try sqrt.sqrtRem(alloc, &r1, null, &.{143}));
    try std.testing.expectEqual(@as(Limb, 11), r1[0]);
    try std.testing.expectEqual(@as(usize, 1), try sqrt.sqrtRem(alloc, &r1, &r2, &.{145}));
    try std.testing.expectEqual(@as(Limb, 12), r1[0]);
    try std.testing.expectEqual(@as(Limb, 1), r2[0]);

    // Multi-limb sqrtrem exact square & non-square
    const root_in = [_]Limb{ 0x123456789abcdef1, 0xfedcba9876543210, 0x0011223344556677 };
    var sq: [6]Limb = undefined;
    mul.squareBasecase(&sq, &root_in);
    try std.testing.expectEqual(@as(c_int, 1), try sqrt.isPerfectSquare(alloc, &sq));

    var r_m: [3]Limb = undefined;
    var rem_m: [6]Limb = undefined;
    try std.testing.expectEqual(@as(usize, 0), try sqrt.sqrtRem(alloc, &r_m, &rem_m, &sq));
    try std.testing.expectEqualSlices(Limb, &root_in, &r_m);

    // sq - 1 => non-square, root == root_in - 1, remainder non-zero
    var sq_m1 = sq;
    _ = add_sub.subLimb(&sq_m1, &sq_m1, 1);
    try std.testing.expectEqual(@as(c_int, 0), try sqrt.isPerfectSquare(alloc, &sq_m1));
    const rem_len = try sqrt.sqrtRem(alloc, &r_m, null, &sq_m1);
    try std.testing.expect(rem_len > 0);
    var root_m1 = root_in;
    _ = add_sub.subLimb(&root_m1, &root_m1, 1);
    try std.testing.expectEqualSlices(Limb, &root_m1, &r_m);
}
