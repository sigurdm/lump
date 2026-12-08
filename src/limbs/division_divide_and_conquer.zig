// SPDX-License-Identifier: MIT OR Apache-2.0
//! Subquadratic divide-and-conquer multi-limb division (Burnikel–Ziegler).
//!
//! Algorithms and literature:
//! - Christoph Burnikel and Joachim Ziegler, "Fast Recursive Division",
//!   Max-Planck-Institut für Informatik Research Report MPI-I-98-1-022, 1998.
//! - Richard P. Brent and Paul Zimmermann, *Modern Computer Arithmetic*,
//!   Cambridge University Press, 2010, §1.4 (Algorithms `DivThreeHalvesByTwo` and `RecursiveDivRem`).
//!
//! Structure:
//! - `div2n1n`: divides `2n` normalized limbs by `n` limbs via two `div3n2n` half-steps
//!   (falling back to `div.divBasecaseNorm` below `thresholds.div_bz_min`).
//! - `div3n2n`: divides `3k` limbs by `2k` normalized limbs using recursive `div2n1n` on top
//!   halves plus `k * k` multiplication and at most 2 corrective divisor additions.
//! - `divDcNorm`: unbalanced top-level block loop breaking `(nn+1) / dn` into `div2n1n` blocks.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const thresholds = @import("thresholds.zig");
const add_sub = @import("add_sub.zig");
const mul = @import("multiplication.zig");
const ssa = @import("schonhage_strassen.zig");
const shift_bit = @import("shift_bit.zig");
const div = @import("division.zig");

const Limb = types.Limb;

/// Burnikel–Ziegler (1998) `Div2n1n`: compute `(q[0..n], r[0..n]) = a[0..2*n] / b[0..n]`.
/// When `n >= 2` is odd, scales both `a` and `b` by `B = 2^64` (prepending one zero low limb,
/// `n1 = n + 1`), recurses into even `div2n1n`, and drops the trailing zero limb `r1[0]`
/// (and leading zero `q1[n]`). When `n` is even, runs two `div3n2n` calls on top/bottom halves.
/// Preconditions: `b[n-1] >= 2^63`, `a[n..2*n] < b[0..n]`, output slices disjoint from inputs.
pub fn div2nBy1n(allocator: memory.Allocator, q: []Limb, r: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    const n = b.len;
    std.debug.assert(n >= 1 and q.len == n and r.len == n and a.len == 2 * n);
    std.debug.assert(b[n - 1] >= (@as(Limb, 1) << 63));
    std.debug.assert(shift_bit.compare(a[n .. 2 * n], b) < 0);

    if (n < thresholds.div_burnikel_ziegler_min or n == 1) {
        var scratch: memory.ScratchBuffer(256) = .init(allocator);
        defer scratch.deinit();
        const mem = try scratch.slice(3 * n + 2);
        const u_tmp = mem[0 .. 2 * n + 1];
        const q_tmp = mem[2 * n + 1 .. 3 * n + 2];
        @memcpy(u_tmp[0 .. 2 * n], a);
        u_tmp[2 * n] = 0;
        if (n == 1) {
            u_tmp[0] = div.divRemLimb(q_tmp.ptr, 0, u_tmp[0..2], b[0]);
            q_tmp[1] = 0;
        } else {
            div.divBasecaseNormalized(q_tmp, u_tmp, b);
        }
        std.debug.assert(q_tmp[n] == 0);
        @memcpy(q, q_tmp[0..n]);
        @memcpy(r, u_tmp[0..n]);
        return;
    }

    if ((n & 1) == 1) {
        // Odd n: multiply numerator and divisor by B (1 zero limb at low end)
        const n1 = n + 1;
        var scratch: memory.ScratchBuffer(512) = .init(allocator);
        defer scratch.deinit();
        const mem = try scratch.slice(5 * n1);
        const a1 = mem[0 .. 2 * n1];
        const b1 = mem[2 * n1 .. 3 * n1];
        const q1 = mem[3 * n1 .. 4 * n1];
        const r1 = mem[4 * n1 .. 5 * n1];

        a1[0] = 0;
        @memcpy(a1[1 .. 2 * n + 1], a);
        a1[2 * n + 1] = 0;
        b1[0] = 0;
        @memcpy(b1[1..n1], b);

        try div2nBy1n(allocator, q1, r1, a1, b1);
        std.debug.assert(q1[n] == 0 and r1[0] == 0);
        @memcpy(q, q1[0..n]);
        @memcpy(r, r1[1..n1]);
        return;
    }

    const k = n / 2;
    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();

    // In the FFT regime (n >= 4096), recursive Burnikel-Ziegler suffers an extra O(log n)
    // factor because M(n) ~ n log n. Inverting only the top half b[k..n] ONCE and computing
    // each half-step remainder via cyclic wrap-around SSA mod (B^W - 1) keeps cost at ~2.5*M(n).
    if (n >= 4096) {
        const mem = try scratch.slice(6 * k);
        const r_mid = mem[0 .. 2 * k];
        const a_low = mem[2 * k .. 5 * k];
        const inv_b1 = mem[5 * k .. 6 * k];
        try invertApproximateNormalized(allocator, inv_b1, b[k..n]);
        try div3nBy2nWrapPreinv(allocator, q[k..n], r_mid, a[k .. 4 * k], b, inv_b1);
        @memcpy(a_low[0..k], a[0..k]);
        @memcpy(a_low[k .. 3 * k], r_mid);
        try div3nBy2nWrapPreinv(allocator, q[0..k], r, a_low, b, inv_b1);
        return;
    }

    const mem = try scratch.slice(5 * k);
    const r_mid = mem[0 .. 2 * k];
    const a_low = mem[2 * k .. 5 * k];

    try div3nBy2n(allocator, q[k..n], r_mid, a[k .. 4 * k], b);
    @memcpy(a_low[0..k], a[0..k]);
    @memcpy(a_low[k .. 3 * k], r_mid);
    try div3nBy2n(allocator, q[0..k], r, a_low, b);
}

/// Half-reciprocal wrap-around `Div3n2n`: compute `(q[0..k], r[0..2*k]) = a[0..3*k] / b[0..2*k]`
/// using precomputed `k`-limb reciprocal `inv_b1` of `b[k..2*k]` and cyclic SSA wrap-around
/// multiplication `q * b mod (B^W - 1)` (eliminating separate `q*b1` and `q*b0` products).
fn div3nBy2nWrapPreinv(
    allocator: memory.Allocator,
    q: []Limb,
    r: []Limb,
    a: []const Limb,
    b: []const Limb,
    inv_b1: []const Limb,
) memory.Allocator.Error!void {
    const k = q.len;
    const n = 2 * k;
    std.debug.assert(k >= 1 and r.len == n and a.len == 3 * k and b.len == n and inv_b1.len == k);
    std.debug.assert(b[n - 1] >= (@as(Limb, 1) << 63));
    std.debug.assert(shift_bit.compare(a[k .. 3 * k], b) < 0);

    const a_top = a[n .. 3 * k];
    const b_hi = b[k..n];
    const W = ssa.chooseWrapWidth(n + 2);
    std.debug.assert(W >= n + 2);

    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    const mem = try scratch.slice(k + 2 * W);
    const q_tmp = mem[0..k];
    const p_mod = mem[k .. k + W];
    const diff = mem[k + W .. k + 2 * W];

    // 1. Estimate q = floor((B^k + inv_b1) * a_top / B^k), clamped to B^k - 1 if a_top >= b_hi.
    if (shift_bit.compare(a_top, b_hi) >= 0) {
        @memset(q, std.math.maxInt(Limb));
    } else {
        try mul.mulHigh(allocator, q_tmp, a_top, inv_b1);
        const qc = add_sub.addEqual(q, a_top, q_tmp);
        std.debug.assert(qc == 0);
    }

    // 2. Compute p_mod = (q * b) mod (B^W - 1) in [0, B^W - 2].
    try ssa.mulModBpowMinus1(allocator, p_mod, q, b);

    // 3. Fold a[0..3*k] mod (B^W - 1) into diff[0..W] (strictly < B^W - 1).
    if (a.len <= W) {
        @memcpy(diff[0..a.len], a);
        if (a.len < W) @memset(diff[a.len..W], 0);
    } else {
        @memcpy(diff, a[0..W]);
        var rem_a = a[W..];
        while (rem_a.len > 0) {
            const take = @min(rem_a.len, W);
            var c = add_sub.add(diff, diff, rem_a[0..take]);
            while (c != 0) c = add_sub.addLimb(diff, diff, c);
            rem_a = rem_a[take..];
        }
    }

    // 4. diff = (a - q * b) mod (B^W - 1).
    const br = add_sub.subEqual(diff, diff, p_mod);
    if (br != 0) {
        const br2 = add_sub.subLimb(diff, diff, 1);
        std.debug.assert(br2 == 0);
    }
    var all_max = true;
    for (diff) |v| {
        if (v != std.math.maxInt(Limb)) {
            all_max = false;
            break;
        }
    }
    if (all_max) @memset(diff, 0);

    // 5a. Overshoot repair (at most 2 steps): diff_true < 0 wraps near B^W - 1 so diff[W - 1] != 0.
    var steps: usize = 0;
    while (diff[W - 1] != 0) {
        steps += 1;
        std.debug.assert(steps <= 2);
        const qb = add_sub.subLimb(q, q, 1);
        std.debug.assert(qb == 0);
        const ac = add_sub.add(diff, diff, b);
        if (ac != 0) {
            var c2 = add_sub.addLimb(diff, diff, ac);
            while (c2 != 0) c2 = add_sub.addLimb(diff, diff, c2);
        } else if (diff[W - 1] == std.math.maxInt(Limb)) {
            var is_zero_mod = true;
            for (diff) |v| {
                if (v != std.math.maxInt(Limb)) {
                    is_zero_mod = false;
                    break;
                }
            }
            if (is_zero_mod) @memset(diff, 0);
        }
    }

    // 5b. Undershoot repair: 0 <= diff < (4*k + 6)*b < B^(n + 1).
    for (diff[n + 1 .. W]) |v| std.debug.assert(v == 0);
    var r_hi: Limb = diff[n];
    while (r_hi != 0 or shift_bit.compare(diff[0..n], b) >= 0) {
        const sb = add_sub.subEqual(diff[0..n], diff[0..n], b);
        r_hi -= sb;
        const qa = add_sub.addLimb(q, q, 1);
        std.debug.assert(qa == 0);
    }
    @memcpy(r, diff[0..n]);
}

/// Burnikel–Ziegler (1998) `Div3n2n`: compute `(q[0..k], r[0..2*k]) = a[0..3*k] / b[0..2*k]`.
/// Estimates `q = floor(a_hi / b_hi)` via `div2n1n` (capped at `B^k - 1` when `a_hi == b_hi`),
/// subtracts `q * b_lo`, and repairs any negative remainder with at most two additions of `b`.
/// Preconditions: `b[2*k-1] >= 2^63`, `a[k..3*k] < b[0..2*k]`.
pub fn div3nBy2n(allocator: memory.Allocator, q: []Limb, r: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    const k = q.len;
    std.debug.assert(k >= 1 and r.len == 2 * k and a.len == 3 * k and b.len == 2 * k);
    std.debug.assert(b[2 * k - 1] >= (@as(Limb, 1) << 63));
    std.debug.assert(shift_bit.compare(a[k .. 3 * k], b) < 0);

    const a0 = a[0..k];
    const a1 = a[k .. 2 * k];
    const a2 = a[2 * k .. 3 * k];
    const b0 = b[0..k];
    const b1 = b[k .. 2 * k];

    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    const mem = try scratch.slice(5 * k + 2);
    const c_buf = mem[0..k];
    const d_prod = mem[k .. 3 * k];
    const rem = mem[3 * k .. 5 * k + 1];

    var c_hi: Limb = 0;
    if (shift_bit.compare(a2, b1) < 0) {
        try div2nBy1n(allocator, q, c_buf, a[k .. 3 * k], b1);
        c_hi = 0;
    } else {
        @memset(q, std.math.maxInt(Limb));
        c_hi = add_sub.addEqual(c_buf, a1, b1);
    }

    if (k >= b0.len) {
        try mul.mulEqual(allocator, d_prod, q, b0);
    }

    @memcpy(rem[0..k], a0);
    @memcpy(rem[k .. 2 * k], c_buf);
    rem[2 * k] = c_hi;

    // By Burnikel–Ziegler Theorem 1, q_hat can overshoot the true quotient by at most 2,
    // so adding back b[0..2*k] while remainder < 0 terminates in <= 2 steps.
    var wrap_neg = add_sub.sub(rem, rem, d_prod);
    var steps: usize = 0;
    while (wrap_neg != 0) {
        steps += 1;
        std.debug.assert(steps <= 2);
        const qb = add_sub.subLimb(q, q, 1);
        std.debug.assert(qb == 0);
        const add_c = add_sub.add(rem, rem, b);
        wrap_neg = 1 - add_c;
    }
    std.debug.assert(rem[2 * k] == 0);
    @memcpy(r, rem[0 .. 2 * k]);
}

/// Divide normalized `u[0..nn+1]` by normalized `d_norm[0..dn]` via block Burnikel–Ziegler.
/// Steps down from MSW in `dn`-limb chunks (starting with `div2n1n`, then sliding one `dn`-limb
/// block at a time via `div2n1n`), finishing with basecase if `rem` < `div_bz_min`.
/// Preconditions: `d_norm[dn-1] >= 2^63`, `u.len == qp.len + dn`, `u[u.len-1] == 0` when top < `d_norm`.
/// Writes quotient into `qp` and leaves the normalized remainder in `u[0..dn]`.
pub fn divDivideAndConquerNormalized(allocator: memory.Allocator, qp: []Limb, u: []Limb, d_norm: []const Limb) memory.Allocator.Error!void {
    const dn = d_norm.len;
    const qn = qp.len;
    std.debug.assert(dn >= 2 and qn >= 1 and u.len == qn + dn);
    std.debug.assert(d_norm[dn - 1] >= (@as(Limb, 1) << 63));
    std.debug.assert(u[u.len - 1] < d_norm[dn - 1]);

    // Step 1: reduce top window by computing qp[qn - 1], ensuring u[qn - 1 .. qn - 1 + dn] < d_norm.
    div.divBasecaseNormalized(qp[qn - 1 .. qn], u[qn - 1 .. u.len], d_norm);
    std.debug.assert(u[u.len - 1] == 0);

    var rem_q = qn - 1;
    if (rem_q == 0) return;

    // Multi-block large divisor: amortize one approximate reciprocal across repeated blocks
    // (>= 2 full blocks at dn >= 1536, or >= 3 full blocks at dn >= div_barrett_min).
    if ((dn >= 1536 and rem_q >= 2 * dn) or (dn >= thresholds.div_barrett_min and rem_q >= 3 * dn)) {
        var inv_sc: memory.ScratchBuffer(512) = .init(allocator);
        defer inv_sc.deinit();
        const inv_mem = try inv_sc.slice(2 * dn);
        const inv = inv_mem[0..dn];
        const r_tmp = inv_mem[dn .. 2 * dn];
        try invertApproximateNormalized(allocator, inv, d_norm);

        while (rem_q >= dn) {
            rem_q -= dn;
            try divBarrettPreinverted(allocator, qp[rem_q .. rem_q + dn], r_tmp, u[rem_q .. rem_q + 2 * dn], d_norm, inv);
            @memcpy(u[rem_q .. rem_q + dn], r_tmp);
        }
        if (rem_q == 0) return;
        if (rem_q < thresholds.div_burnikel_ziegler_min) {
            div.divBasecaseNormalized(qp[0..rem_q], u[0 .. rem_q + dn], d_norm);
        } else {
            try divBarrettPreinverted(allocator, qp[0..rem_q], r_tmp, u[0 .. rem_q + dn], d_norm, inv);
            @memcpy(u[0..dn], r_tmp);
        }
        return;
    }

    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();

    if (rem_q >= dn) {
        const r_tmp = try scratch.slice(dn);
        while (rem_q >= dn) {
            rem_q -= dn;
            try div2nBy1n(allocator, qp[rem_q .. rem_q + dn], r_tmp, u[rem_q .. rem_q + 2 * dn], d_norm);
            @memcpy(u[rem_q .. rem_q + dn], r_tmp);
        }
    }

    if (rem_q == 0) return;

    if (rem_q < thresholds.div_burnikel_ziegler_min) {
        div.divBasecaseNormalized(qp[0..rem_q], u[0 .. rem_q + dn], d_norm);
        return;
    }

    // Large tail `rem_q` (`div_bz_min <= rem_q < dn`): split d_norm at k = dn - rem_q.
    const k = dn - rem_q;
    const d_lo = d_norm[0..k];
    const d_hi = d_norm[k..dn]; // length rem_q, normalized!
    const tail_mem = try scratch.slice(rem_q + dn);
    const r_hi = tail_mem[0..rem_q];
    const q_dlo = tail_mem[rem_q .. rem_q + dn]; // rem_q + k == dn

    const u_top = u[dn .. dn + rem_q];
    const u_mid = u[k..dn];
    var c_hi: Limb = 0;
    if (shift_bit.compare(u_top, d_hi) < 0) {
        try div2nBy1n(allocator, qp[0..rem_q], r_hi, u[k .. dn + rem_q], d_hi);
        @memcpy(u_mid, r_hi);
        c_hi = 0;
    } else {
        @memset(qp[0..rem_q], std.math.maxInt(Limb));
        c_hi = add_sub.addEqual(r_hi, u_mid, d_hi);
        @memcpy(u_mid, r_hi);
    }
    u[dn] = c_hi;
    @memset(u[dn + 1 .. dn + rem_q], 0);

    if (rem_q >= k) {
        _ = try mul.mul(allocator, q_dlo, qp[0..rem_q], d_lo);
    } else {
        _ = try mul.mul(allocator, q_dlo, d_lo, qp[0..rem_q]);
    }

    var wrap_neg = add_sub.sub(u[0 .. dn + 1], u[0 .. dn + 1], q_dlo);
    var steps: usize = 0;
    while (wrap_neg != 0) {
        steps += 1;
        std.debug.assert(steps <= 2);
        const qb = add_sub.subLimb(qp[0..rem_q], qp[0..rem_q], 1);
        std.debug.assert(qb == 0);
        const add_c = add_sub.add(u[0 .. dn + 1], u[0 .. dn + 1], d_norm);
        wrap_neg = 1 - add_c;
    }
    std.debug.assert(u[dn] == 0);
}

/// Basecase threshold for `invertApprNorm`: below this limb count, compute the exact
/// reciprocal directly via `div.divBasecaseNorm`.
const INVERT_BASE_MIN: usize = 32;

/// Compute normalized multi-limb approximate reciprocal `inv[0..n]` for `d[0..n]`
/// (`d[n-1] >= 2^63`) via quadratic Newton-Raphson lifting (Brent & Zimmermann 2010 §2.4;
/// Möller & Granlund 2010).
///
/// Represents `V = B^n + inv` satisfying the strict non-overshooting invariant:
///   `V * d <= B^(2*n) - 1`  and  `floor((B^(2*n) - 1) / d) - V <= 3`.
pub fn invertApproximateNormalized(allocator: memory.Allocator, inv: []Limb, d: []const Limb) memory.Allocator.Error!void {
    const n = d.len;
    std.debug.assert(n >= 1 and inv.len == n and d[n - 1] >= (@as(Limb, 1) << 63));

    if (n == 1) {
        inv[0] = div.invertLimb(d[0]);
        return;
    }

    if (n < INVERT_BASE_MIN) {
        // Compute exact floor((B^(2*n) - 1 - B^n * d) / d):
        // numerator = [0xFFFF...; n] ++ [~d[0..n]] (guaranteed u[n..2*n] < d since d[n-1] >= 2^63).
        var scratch: memory.ScratchBuffer(256) = .init(allocator);
        defer scratch.deinit();
        const mem = try scratch.slice(3 * n + 2);
        const u_buf = mem[0 .. 2 * n + 1];
        const q_buf = mem[2 * n + 1 .. 3 * n + 2];
        @memset(u_buf[0..n], std.math.maxInt(Limb));
        for (0..n) |i| u_buf[n + i] = ~d[i];
        u_buf[2 * n] = 0;
        div.divBasecaseNormalized(q_buf, u_buf, d);
        std.debug.assert(q_buf[n] == 0);
        @memcpy(inv, q_buf[0..n]);
        return;
    }

    const h = (n + 1) / 2; // ceil(n / 2), so 2*h >= n and l = n - h <= h
    const l = n - h;

    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    // Workspace: v_h (h) + t_buf (n + h) + e_buf (n + h) + prod (h + l = n)
    const mem = try scratch.slice(h + 2 * (n + h) + n);
    const v_h = mem[0..h];
    const t_buf = mem[h .. h + n + h];
    const e_buf = mem[h + n + h .. h + 2 * (n + h)];
    const prod = mem[h + 2 * (n + h) ..];

    // 1. Recursive reciprocal on top h limbs d[l..n]
    try invertApproximateNormalized(allocator, v_h, d[l..n]);

    // 2. Compute T = (B^h + v_h) * d = v_h * d + d * B^h (n + h limbs + carry t_hi in {0, 1})
    _ = try mul.mul(allocator, t_buf, d, v_h);
    var t_hi: Limb = add_sub.addEqual(t_buf[h .. h + n], t_buf[h .. h + n], d);

    // Ensure T < B^(n + h) by decrementing V_h at most 3 times
    while (t_hi != 0) {
        const vb = add_sub.subLimb(v_h, v_h, 1);
        std.debug.assert(vb == 0);
        const tb = add_sub.sub(t_buf, t_buf, d);
        t_hi -= tb;
    }

    // 3. Positive residual E = B^(n + h) - T = (~T) + 1 (exact mod B^(n + h), guaranteed > 0)
    var carry: Limb = 1;
    for (0 .. n + h) |i| {
        const s = @addWithOverflow(~t_buf[i], carry);
        e_buf[i] = s[0];
        carry = s[1];
    }
    std.debug.assert(carry == 0);

    // Tighten V_h until 1 <= E <= d (at most 3 steps since V_h was within 3 of exact)
    while (true) {
        var gt_d = false;
        for (n .. n + h) |i| {
            if (e_buf[i] != 0) {
                gt_d = true;
                break;
            }
        }
        if (!gt_d and shift_bit.compare(e_buf[0..n], d) > 0) gt_d = true;
        if (!gt_d) break;

        const vc = add_sub.addLimb(v_h, v_h, 1);
        std.debug.assert(vc == 0);
        const eb = add_sub.sub(e_buf, e_buf, d);
        std.debug.assert(eb == 0);
    }

    // 4. Newton correction delta = floor(E[h..n] * (B^h + v_h) / B^h) = E_hi + (E_hi * v_h)[h..n]
    // Since E <= d < B^n, delta <= B^l - 1 strictly (no carry into v_h).
    const e_hi = e_buf[h..n]; // length l <= h
    _ = try mul.mul(allocator, prod, v_h, e_hi); // length h + l == n
    const dc = add_sub.addEqual(inv[0..l], e_hi, prod[h..n]);
    std.debug.assert(dc == 0);
    @memcpy(inv[l..n], v_h);
}

/// Precomputed-reciprocal Barrett division: compute `(q[0..qn], r[0..dn]) = a[0..qn+dn] / d[0..dn]`
/// using normalized approximate reciprocal `inv[0..dn]` produced by `invertApprNorm`.
///
/// Preconditions: `1 <= qn <= dn`, `d[dn-1] >= 2^63`, `a.len == qn + dn`,
/// `a[qn .. qn + dn] < d[0..dn]`, and `q`, `r` disjoint from inputs.
pub fn divBarrettPreinverted(
    allocator: memory.Allocator,
    q: []Limb,
    r: []Limb,
    a: []const Limb,
    d: []const Limb,
    inv: []const Limb,
) memory.Allocator.Error!void {
    const dn = d.len;
    const qn = q.len;
    std.debug.assert(dn >= 1 and qn >= 1 and qn <= dn);
    std.debug.assert(r.len == dn and a.len == qn + dn and inv.len == dn);
    std.debug.assert(d[dn - 1] >= (@as(Limb, 1) << 63));
    std.debug.assert(shift_bit.compare(a[qn .. qn + dn], d) < 0);

    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();

    // 1. Estimate q_est = u_hi + mulHigh(u_hi, v_hi) <= q_true (never overshoots, < B^qn)
    const u_hi = a[dn .. dn + qn];
    const v_hi = inv[dn - qn .. dn];
    const use_mul_low = (qn * 2 > dn) and (dn >= thresholds.mul_karatsuba_min);
    const need = if (use_mul_low) (dn + 1) * 3 else @max(qn, dn + qn);
    const mem = try scratch.slice(need);

    try mul.mulHigh(allocator, mem[0..qn], u_hi, v_hi);
    const qc = add_sub.addEqual(q, u_hi, mem[0..qn]);
    std.debug.assert(qc == 0);

    // 2. Remainder r_ext = a[0..dn+1] - (q_est * d)[0..dn+1].
    // Since 0 <= q_true - q_est <= O(qn^0.63) << B, r_ext fits strictly in dn + 1 limbs.
    if (use_mul_low) {
        const q_pad = mem[0 .. dn + 1];
        const d_pad = mem[dn + 1 .. 2 * (dn + 1)];
        const prod_lo = mem[2 * (dn + 1) .. 3 * (dn + 1)];
        @memcpy(q_pad[0..qn], q);
        @memset(q_pad[qn .. dn + 1], 0);
        @memcpy(d_pad[0..dn], d);
        d_pad[dn] = 0;
        try mul.mulLow(allocator, prod_lo, q_pad, d_pad);
        const b_lo = add_sub.subEqual(r, a[0..dn], prod_lo[0..dn]);
        var r_hi: Limb = a[dn] -% prod_lo[dn] -% b_lo;

        while (r_hi != 0 or shift_bit.compare(r, d) >= 0) {
            const sb = add_sub.subEqual(r, r, d);
            r_hi -= sb;
            const ac = add_sub.addLimb(q, q, 1);
            std.debug.assert(ac == 0);
        }
    } else {
        const prod = mem[0 .. dn + qn];
        if (dn == qn) {
            try mul.mulEqual(allocator, prod, q, d);
        } else {
            _ = try mul.mul(allocator, prod, d, q);
        }
        const b_lo = add_sub.subEqual(r, a[0..dn], prod[0..dn]);
        var r_hi: Limb = a[dn] -% prod[dn] -% b_lo;

        while (r_hi != 0 or shift_bit.compare(r, d) >= 0) {
            const sb = add_sub.subEqual(r, r, d);
            r_hi -= sb;
            const ac = add_sub.addLimb(q, q, 1);
            std.debug.assert(ac == 0);
        }
    }
}

/// Precomputed-reciprocal normalized division helper for arbitrary `a[0..an] / d[0..dn]`
/// (`an >= dn >= 2`, `d[dn-1] >= 2^63`, `a` may be `> d * B^(an-dn)` if caller passes an extra
/// zero limb at `a[an]`). Writes `q[0..an-dn+1]` and `r[0..dn]`.
pub fn divBarrettFullPreinverted(
    allocator: memory.Allocator,
    q: []Limb,
    r: []Limb,
    a_in: []const Limb,
    d_norm: []const Limb,
    inv: []const Limb,
) memory.Allocator.Error!void {
    const an = a_in.len;
    const dn = d_norm.len;
    const qn = an - dn + 1;
    std.debug.assert(an >= dn and dn >= 2 and q.len == qn and r.len == dn and inv.len == dn);
    std.debug.assert(d_norm[dn - 1] >= (@as(Limb, 1) << 63));

    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    const mem = try scratch.slice(an + 1 + dn);
    const u = mem[0 .. an + 1];
    const r_tmp = mem[an + 1 ..];
    @memcpy(u[0..an], a_in);
    u[an] = 0;

    // Step 1: reduce top window so u[qn - 1 .. qn - 1 + dn] < d_norm
    div.divBasecaseNormalized(q[qn - 1 .. qn], u[qn - 1 .. an + 1], d_norm);
    std.debug.assert(u[an] == 0);

    var rem_q = qn - 1;
    while (rem_q >= dn) {
        rem_q -= dn;
        try divBarrettPreinverted(allocator, q[rem_q .. rem_q + dn], r_tmp, u[rem_q .. rem_q + 2 * dn], d_norm, inv);
        @memcpy(u[rem_q .. rem_q + dn], r_tmp);
    }
    if (rem_q > 0) {
        if (rem_q < 32) {
            div.divBasecaseNormalized(q[0..rem_q], u[0 .. rem_q + dn], d_norm);
        } else {
            try divBarrettPreinverted(allocator, q[0..rem_q], r_tmp, u[0 .. rem_q + dn], d_norm, inv);
            @memcpy(u[0..dn], r_tmp);
        }
    }
    @memcpy(r, u[0..dn]);
}

test "Burnikel-Ziegler div2n1n and divDcNorm match Knuth D" {
    var prng = std.Random.DefaultPrng.init(0xdeadbeefcafe1234);
    const rnd = prng.random();
    const high_bit: Limb = @as(Limb, 1) << 63;

    // Test various divisor/quotient shapes including odd/even dn and tail cases
    const cases = [_]struct { nn: usize, dn: usize }{
        .{ .nn = 120, .dn = 50 },
        .{ .nn = 123, .dn = 51 },
        .{ .nn = 180, .dn = 60 },
        .{ .nn = 220, .dn = 100 },
        .{ .nn = 250, .dn = 120 },
        .{ .nn = 340, .dn = 140 },
        .{ .nn = 410, .dn = 165 },
    };

    for (cases) |tc| {
        const nn = tc.nn;
        const dn = tc.dn;
        const qn = nn - dn + 1;

        var u_dc: [420]Limb = undefined;
        var u_ref: [420]Limb = undefined;
        var d: [180]Limb = undefined;
        var q_dc: [260]Limb = undefined;
        var q_ref: [260]Limb = undefined;

        for (0..nn) |i| u_dc[i] = rnd.int(Limb);
        u_dc[nn] = rnd.int(Limb) & (high_bit - 1);
        for (0..dn) |i| d[i] = rnd.int(Limb);
        d[dn - 1] |= high_bit;

        @memcpy(u_ref[0 .. nn + 1], u_dc[0 .. nn + 1]);
        div.divBasecaseNormalized(q_ref[0..qn], u_ref[0 .. nn + 1], d[0..dn]);
        try divDivideAndConquerNormalized(std.testing.allocator, q_dc[0..qn], u_dc[0 .. nn + 1], d[0..dn]);

        try std.testing.expectEqualSlices(Limb, q_ref[0..qn], q_dc[0..qn]);
        try std.testing.expectEqualSlices(Limb, u_ref[0..dn], u_dc[0..dn]);
    }

    // Test div3n2n add-back path specifically (d_norm with high top limb, zero mid)
    {
        const dn = 60;
        const nn = 150;
        const qn = nn - dn + 1;
        var u_dc: [nn + 1]Limb = undefined;
        var u_ref: [nn + 1]Limb = undefined;
        var d: [dn]Limb = undefined;
        var q_dc: [qn]Limb = undefined;
        var q_ref: [qn]Limb = undefined;

        @memset(&d, std.math.maxInt(Limb));
        d[dn - 1] = (@as(Limb, 1) << 63);
        d[dn - 2] = 0;
        for (&u_dc) |*v| v.* = std.math.maxInt(Limb);
        u_dc[nn] = (@as(Limb, 1) << 63) - 1;
        u_ref = u_dc;

        div.divBasecaseNormalized(&q_ref, &u_ref, &d);
        try divDivideAndConquerNormalized(std.testing.allocator, &q_dc, &u_dc, &d);
        try std.testing.expectEqualSlices(Limb, &q_ref, &q_dc);
        try std.testing.expectEqualSlices(Limb, u_ref[0..dn], u_dc[0..dn]);
    }
}

test "Burnikel-Ziegler large tail (rem_q >= div_bz_min) covers u_top < d_hi, u_top == d_hi, and add-back" {
    const alloc = std.testing.allocator;
    const max = std.math.maxInt(Limb);
    const high_bit: Limb = @as(Limb, 1) << 63;
    var prng = std.Random.DefaultPrng.init(0x9182736455667788);
    const rnd = prng.random();

    // 1. Random large-tail shapes with thresholds.div_bz_min <= rem_q < dn:
    //    - rem_q >= k (dn = bz + 72, rem_q = bz + 12)
    //    - rem_q < k  (dn = bz + 172, rem_q = bz + 2)
    //    - loop + large tail (dn = bz + 62, qn = dn + bz + 33)
    const bz = thresholds.div_burnikel_ziegler_min;
    const tail_cases = [_]struct { nn: usize, dn: usize }{
        .{ .nn = 2 * bz + 83, .dn = bz + 72 },
        .{ .nn = 2 * bz + 173, .dn = bz + 172 },
        .{ .nn = 3 * bz + 155, .dn = bz + 62 },
    };
    for (tail_cases) |tc| {
        const nn = tc.nn;
        const dn = tc.dn;
        const qn = nn - dn + 1;
        const u_dc = try alloc.alloc(Limb, nn + 1);
        defer alloc.free(u_dc);
        const u_ref = try alloc.alloc(Limb, nn + 1);
        defer alloc.free(u_ref);
        const d = try alloc.alloc(Limb, dn);
        defer alloc.free(d);
        const q_dc = try alloc.alloc(Limb, qn);
        defer alloc.free(q_dc);
        const q_ref = try alloc.alloc(Limb, qn);
        defer alloc.free(q_ref);

        for (u_dc[0..nn]) |*w| w.* = rnd.int(Limb);
        u_dc[nn] = rnd.int(Limb) & (high_bit - 1);
        for (d) |*w| w.* = rnd.int(Limb);
        d[dn - 1] |= high_bit;
        @memcpy(u_ref, u_dc);

        div.divBasecaseNormalized(q_ref, u_ref, d);
        try divDivideAndConquerNormalized(alloc, q_dc, u_dc, d);
        try std.testing.expectEqualSlices(Limb, q_ref, q_dc);
        try std.testing.expectEqualSlices(Limb, u_ref[0..dn], u_dc[0..dn]);
    }

    // 2. Crafted large-tail cases (rem_q >= thresholds.div_bz_min) hitting:
    //    (a) u_top == d_hi (0xFF..FF fill) with c_hi == 0 and 1-step add-back (rem_q >= k)
    //    (b) u_top == d_hi (0xFF..FF fill) with c_hi == 1 and 0 add-back steps
    //    (c) u_top < d_hi with rem_q < k and 2-step add-back (steps == 2)
    const CraftedMode = enum { eq_addback1, eq_chi1, lt_addback2 };
    const crafted = [_]struct { dn: usize, rem_q: usize, mode: CraftedMode }{
        .{ .dn = bz + 72, .rem_q = bz + 12, .mode = .eq_addback1 },
        .{ .dn = bz + 72, .rem_q = bz + 12, .mode = .eq_chi1 },
        .{ .dn = bz + 172, .rem_q = bz + 7, .mode = .lt_addback2 },
    };
    for (crafted) |tc| {
        const dn = tc.dn;
        const rem_q = tc.rem_q;
        const k = dn - rem_q;
        const qn = rem_q + 1;
        const nn = dn + rem_q;

        const u_dc = try alloc.alloc(Limb, nn + 1);
        defer alloc.free(u_dc);
        const u_ref = try alloc.alloc(Limb, nn + 1);
        defer alloc.free(u_ref);
        const d = try alloc.alloc(Limb, dn);
        defer alloc.free(d);
        const q_dc = try alloc.alloc(Limb, qn);
        defer alloc.free(q_dc);
        const q_ref = try alloc.alloc(Limb, qn);
        defer alloc.free(q_ref);

        @memset(u_dc, 0);
        switch (tc.mode) {
            .eq_addback1 => {
                @memset(d[0..k], max);
                @memset(d[k..dn], 0);
                d[dn - 1] = high_bit;
                @memcpy(u_dc[dn .. dn + rem_q], d[k..dn]);
            },
            .eq_chi1 => {
                @memset(d[0..k], 0);
                d[0] = 5;
                @memset(d[k..dn], max);
                d[dn - 1] = high_bit;
                @memset(u_dc[k..dn], max);
                @memset(u_dc[dn - k .. dn], 0);
                @memcpy(u_dc[dn .. dn + rem_q], d[k..dn]);
            },
            .lt_addback2 => {
                @memset(d[0..k], max);
                @memset(d[k..dn], 0);
                d[dn - 1] = high_bit;
                // Set u[k .. dn + rem_q] = (B^rem_q - 1) * d_hi so div2n1n yields r_hi = 0, q = max
                u_dc[k + rem_q - 1] = high_bit;
                @memset(u_dc[k + rem_q .. dn + rem_q - 1], max);
                u_dc[dn + rem_q - 1] = high_bit - 1;
            },
        }
        @memcpy(u_ref, u_dc);

        div.divBasecaseNormalized(q_ref, u_ref, d);
        try divDivideAndConquerNormalized(alloc, q_dc, u_dc, d);
        try std.testing.expectEqualSlices(Limb, q_ref, q_dc);
        try std.testing.expectEqualSlices(Limb, u_ref[0..dn], u_dc[0..dn]);
    }
}

test "invertApprNorm and divBarrettPreinv match Knuth D across sizes and extremes" {
    var prng = std.Random.DefaultPrng.init(0x1122334455667788);
    const rnd = prng.random();
    const high_bit: Limb = @as(Limb, 1) << 63;

    // Test both basecase (<32) and recursive Newton (>=32), even/odd, balanced & unbalanced
    const cases = [_]struct { dn: usize, qn: usize }{
        .{ .dn = 1, .qn = 1 },
        .{ .dn = 7, .qn = 7 },
        .{ .dn = 31, .qn = 31 },
        .{ .dn = 32, .qn = 32 },
        .{ .dn = 33, .qn = 19 },
        .{ .dn = 64, .qn = 64 },
        .{ .dn = 65, .qn = 40 },
        .{ .dn = 127, .qn = 127 },
        .{ .dn = 128, .qn = 95 },
        .{ .dn = 257, .qn = 257 },
    };

    for (cases) |tc| {
        const dn = tc.dn;
        const qn = tc.qn;
        const d = try std.testing.allocator.alloc(Limb, dn);
        defer std.testing.allocator.free(d);
        const inv = try std.testing.allocator.alloc(Limb, dn);
        defer std.testing.allocator.free(inv);
        const a = try std.testing.allocator.alloc(Limb, qn + dn);
        defer std.testing.allocator.free(a);
        const u_ref = try std.testing.allocator.alloc(Limb, qn + dn + 1);
        defer std.testing.allocator.free(u_ref);
        const q_ref = try std.testing.allocator.alloc(Limb, qn + 1);
        defer std.testing.allocator.free(q_ref);
        const q_bar = try std.testing.allocator.alloc(Limb, qn);
        defer std.testing.allocator.free(q_bar);
        const r_bar = try std.testing.allocator.alloc(Limb, dn);
        defer std.testing.allocator.free(r_bar);

        // Random + 2 extreme divisors (min normalized B^n/2 and max B^n - 1)
        for (0..3) |mode| {
            if (mode == 0) {
                for (d) |*v| v.* = rnd.int(Limb);
                d[dn - 1] |= high_bit;
            } else if (mode == 1) {
                @memset(d, 0);
                d[dn - 1] = high_bit;
            } else {
                @memset(d, std.math.maxInt(Limb));
            }

            try invertApproximateNormalized(std.testing.allocator, inv, d);

            // Generate a with a[qn .. qn+dn] < d
            for (0 .. qn + dn) |i| a[i] = rnd.int(Limb);
            if (mode == 1) {
                @memset(a[0..qn], std.math.maxInt(Limb));
                @memset(a[qn .. qn + dn], std.math.maxInt(Limb));
                a[qn + dn - 1] = high_bit - 1;
            } else if (shift_bit.compare(a[qn .. qn + dn], d) >= 0) {
                a[qn + dn - 1] = d[dn - 1] - 1;
            }

            try divBarrettPreinverted(std.testing.allocator, q_bar, r_bar, a, d, inv);

            @memcpy(u_ref[0 .. qn + dn], a);
            u_ref[qn + dn] = 0;
            if (dn == 1) {
                u_ref[0] = div.divRemLimb(q_ref.ptr, 0, u_ref[0 .. qn + 1], d[0]);
                q_ref[qn] = 0;
            } else {
                div.divBasecaseNormalized(q_ref, u_ref, d);
            }
            try std.testing.expectEqual(@as(Limb, 0), q_ref[qn]);
            try std.testing.expectEqualSlices(Limb, q_ref[0..qn], q_bar);
            try std.testing.expectEqualSlices(Limb, u_ref[0..dn], r_bar);
        }
    }

    // Exercise divBarrettFullPreinv across multi-block + both small (<32) and large (>=32) tails
    const full_cases = [_]struct { an: usize, dn: usize }{
        .{ .an = 160, .dn = 45 }, // 2 full blocks + rem_q=25 (< 32 tail)
        .{ .an = 185, .dn = 50 }, // 2 full blocks + rem_q=35 (>= 32 tail)
    };
    for (full_cases) |fc| {
        const an = fc.an;
        const dn = fc.dn;
        const qn = an - dn + 1;
        const a = try std.testing.allocator.alloc(Limb, an);
        defer std.testing.allocator.free(a);
        const d = try std.testing.allocator.alloc(Limb, dn);
        defer std.testing.allocator.free(d);
        const inv = try std.testing.allocator.alloc(Limb, dn);
        defer std.testing.allocator.free(inv);
        const q_bar = try std.testing.allocator.alloc(Limb, qn);
        defer std.testing.allocator.free(q_bar);
        const r_bar = try std.testing.allocator.alloc(Limb, dn);
        defer std.testing.allocator.free(r_bar);
        const u_ref = try std.testing.allocator.alloc(Limb, an + 1);
        defer std.testing.allocator.free(u_ref);
        const q_ref = try std.testing.allocator.alloc(Limb, qn);
        defer std.testing.allocator.free(q_ref);

        for (a) |*v| v.* = rnd.int(Limb);
        for (d) |*v| v.* = rnd.int(Limb);
        d[dn - 1] |= high_bit;
        try invertApproximateNormalized(std.testing.allocator, inv, d);
        try divBarrettFullPreinverted(std.testing.allocator, q_bar, r_bar, a, d, inv);

        @memcpy(u_ref[0..an], a);
        u_ref[an] = 0;
        div.divBasecaseNormalized(q_ref, u_ref, d);
        try std.testing.expectEqualSlices(Limb, q_ref, q_bar);
        try std.testing.expectEqualSlices(Limb, u_ref[0..dn], r_bar);
    }

    // Exercise divDcNorm multi-block Barrett branch (dn >= div_barrett_min, rem_q >= 3*dn)
    // and verify exact identity q * d + r == u with 0 <= r < d.
    {
        const dn = thresholds.div_barrett_min;
        const qn = 3 * dn + thresholds.div_burnikel_ziegler_min + 5;
        const u_orig = try std.testing.allocator.alloc(Limb, qn + dn);
        defer std.testing.allocator.free(u_orig);
        const u_dc = try std.testing.allocator.alloc(Limb, qn + dn);
        defer std.testing.allocator.free(u_dc);
        const d = try std.testing.allocator.alloc(Limb, dn);
        defer std.testing.allocator.free(d);
        const q = try std.testing.allocator.alloc(Limb, qn);
        defer std.testing.allocator.free(q);
        const check = try std.testing.allocator.alloc(Limb, qn + dn);
        defer std.testing.allocator.free(check);

        for (u_orig) |*v| v.* = rnd.int(Limb);
        for (d) |*v| v.* = rnd.int(Limb);
        d[dn - 1] |= high_bit;
        u_orig[qn + dn - 1] &= (high_bit - 1);
        @memcpy(u_dc, u_orig);

        try divDivideAndConquerNormalized(std.testing.allocator, q, u_dc, d);
        try std.testing.expect(shift_bit.compare(u_dc[0..dn], d) < 0);
        _ = try mul.mul(std.testing.allocator, check, q, d);
        const c = add_sub.add(check, check, u_dc[0..dn]);
        try std.testing.expectEqual(@as(Limb, 0), c);
        try std.testing.expectEqualSlices(Limb, u_orig, check);
    }

    // Exercise half-reciprocal wrap-around div2nBy1n (n = 4096, div3nBy2nWrapPreinv)
    // including random and overshoot (a_top == b_hi) cases.
    {
        const n: usize = 4096;
        const a = try std.testing.allocator.alloc(Limb, 2 * n);
        defer std.testing.allocator.free(a);
        const b = try std.testing.allocator.alloc(Limb, n);
        defer std.testing.allocator.free(b);
        const q = try std.testing.allocator.alloc(Limb, n);
        defer std.testing.allocator.free(q);
        const r = try std.testing.allocator.alloc(Limb, n);
        defer std.testing.allocator.free(r);
        const check = try std.testing.allocator.alloc(Limb, 2 * n);
        defer std.testing.allocator.free(check);

        for (0..2) |mode| {
            for (b) |*v| v.* = rnd.int(Limb);
            b[n - 1] |= high_bit;
            for (a) |*v| v.* = rnd.int(Limb);
            if (mode == 1) {
                // Force a_top == b_hi while keeping a[n..2*n] < b (exercises overshoot clamp + repair)
                @memcpy(a[n + n / 2 .. 2 * n], b[n / 2 .. n]);
                @memset(a[n .. n + n / 2], 0);
                @memset(b[0 .. n / 2], std.math.maxInt(Limb));
            } else if (shift_bit.compare(a[n .. 2 * n], b) >= 0) {
                a[2 * n - 1] = b[n - 1] - 1;
            }
            try div2nBy1n(std.testing.allocator, q, r, a, b);
            try std.testing.expect(shift_bit.compare(r, b) < 0);
            try mul.mulEqual(std.testing.allocator, check, q, b);
            const c = add_sub.add(check, check, r);
            try std.testing.expectEqual(@as(Limb, 0), c);
            try std.testing.expectEqualSlices(Limb, a, check);
        }
    }
}
