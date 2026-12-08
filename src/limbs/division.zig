// SPDX-License-Identifier: MIT OR Apache-2.0
//! MPN multi-precision division, remainder, and exact division primitives.
//!
//! Algorithms and literature:
//! - Single-limb reciprocal and 2-by-1 division: Niels Möller and Torbjörn Granlund,
//!   "Improved Division by Invariant Integers", IEEE Trans. Computers 60(2), 2011
//!   (Algorithms 2 & 4).
//! - Basecase normalized multi-limb division (`divBasecaseNorm`): Donald E. Knuth,
//!   *The Art of Computer Programming*, Vol. 2, 3rd ed., §4.3.1, Algorithm D
//!   (with Möller–Granlund precomputed 2-by-1 reciprocal for quotient digit estimation).
//! - Exact division by `3` and general odd divisors (`divexact1` / Hensel lift):
//!   Tudor Jebelean, "An Algorithm for Exact Division", J. Symbolic Computation 15(2), 1993.
//! - Multi-limb 2-adic Hensel exact division (`bdivQ`, `bdivQOddMod`):
//!   Jebelean (1993); Brent & Zimmermann (2010, §1.4.4).
//! - Normalized 2-limb dividing remainder (`divrem2`, `divrem2Step`):
//!   Möller & Granlund (2011) 3-by-2 step; Knuth *TAOCP* Vol. 2, §4.3.1.
//! - Subquadratic fallback: delegates normalized multi-limb division above
//!   `thresholds.div_bz_min` to `div_dc.divDcNorm`.
//!
//! C ABI contracts follow the public GNU MP manual for `mpn_divrem`, `mpn_divrem_1`,
//! `mpn_divmod_1`, `mpn_mod_1`, `mpn_divexact_by3`, `mpn_divexact_by3c`, and `mpn_tdiv_qr`;
//! downstream-interoperability shims `mpn_divrem_2`, `mpn_divexact_1`, and link-only `mpn_div_q`
//! are governed by `CLEANROOM.md`.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const add_sub = @import("add_sub.zig");
const mul = @import("multiplication.zig");
const shift_bit = @import("shift_bit.zig");
const thresholds = @import("thresholds.zig");
const div_dc = @import("division_divide_and_conquer.zig");

const Limb = types.Limb;
const DoubleLimb = types.DoubleLimb;
const Size = types.Size;

const INV_TABLE: [256]u16 = blk: {
    @setEvalBranchQuota(2000);
    var tbl: [256]u16 = undefined;
    for (0..256) |i| {
        // Centered 11-bit initial approximation: floor(2^20 / (2 * (256 + i) + 1))
        // yields values in [1025, 2044] with ~9 bits of relative precision for d_9 = 256 + i.
        tbl[i] = @intCast((@as(u32, 1) << 20) / @as(u32, @intCast(2 * (256 + i) + 1)));
    }
    break :blk tbl;
};

/// Möller–Granlund (2011, Algorithm 2) normalized single-limb reciprocal:
/// Given `d_norm >= 2^63` (MSB set), returns `v = floor((2^128 - 1) / d_norm) - 2^64`.
///
/// Three refinement stages double precision via `INV_TABLE` (`d_9 = d_norm >> 55`,
/// `v_0 ~= 2^74 / d_norm`), Newton–Raphson step, and final exactness check modulo `2^128`
/// without exceeding single-/double-limb bounds.
pub fn invertLimb(d_norm: Limb) Limb {
    std.debug.assert((d_norm >> 63) == 1);
    // Step 0: 9-bit table lookup (~9 bits precision, v0 ~= 2^74 / d_norm)
    const idx: usize = @intCast((d_norm >> 55) - 256);
    const v0: u64 = INV_TABLE[idx];

    // Step 1: Newton iteration (~18 bits precision, v1 ~= 2^85 / d_norm)
    const d_top: u64 = (d_norm >> 40) + 1;
    const v1: u64 = (v0 << 12) - ((v0 * v0 * d_top) >> 23);

    // Step 2: Newton iteration (~34 bits precision, v2 ~= 2^98 / d_norm)
    const d_40: u64 = (d_norm >> 24) + 1;
    const e1: u64 = (@as(u64, 1) << 62) - v1 * d_40;
    const v2: u64 = @truncate((@as(DoubleLimb, v1) * e1) >> 48);

    // Step 3: Final Newton lift to >64 bits (~2^128 / d_norm, within +-1)
    const p2: DoubleLimb = @as(DoubleLimb, v2) * d_norm;
    const r2: i128 = (@as(i128, 1) << 98) - @as(i128, @intCast(p2));
    const r2_hi: i64 = @intCast(r2 >> 4);
    const corr: i128 = (@as(i128, r2_hi) * @as(i128, v2)) >> 64;
    const v_full: DoubleLimb = @intCast(@as(i128, @intCast(@as(DoubleLimb, v2) << 30)) + corr);

    var v: Limb = if (v_full >= (@as(DoubleLimb, 1) << 65))
        std.math.maxInt(Limb)
    else if (v_full <= (@as(DoubleLimb, 1) << 64))
        1
    else
        @truncate(v_full);

    // Exact refinement against rem_limit = 2^128 - 1 - d_norm * 2^64
    const rem_limit: DoubleLimb = (@as(DoubleLimb, ~d_norm) << 64) | std.math.maxInt(Limb);
    var prod: DoubleLimb = @as(DoubleLimb, v) * d_norm;
    while (prod > rem_limit) {
        v -= 1;
        prod -= d_norm;
    }
    while (rem_limit - prod >= d_norm) {
        v += 1;
        prod += d_norm;
    }
    return v;
}

/// Möller–Granlund (2011, Algorithm 4) exact 2-by-1 division using precomputed reciprocal.
/// Computes `(q, r)` such that `u_hi * 2^64 + u_lo = q * d_norm + r` with `0 <= r < d_norm`.
/// Preconditions: `d_norm >= 2^63`, `u_hi < d_norm`, and `inv == invertLimb(d_norm)`.
pub inline fn div2By1(u_hi: Limb, u_lo: Limb, d_norm: Limb, inv: Limb) struct { q: Limb, r: Limb } {
    std.debug.assert((d_norm >> 63) == 1 and u_hi < d_norm);
    const q_full: DoubleLimb = @as(DoubleLimb, inv) * u_hi + ((@as(DoubleLimb, u_hi) << 64) | u_lo);
    const q1_orig: Limb = @truncate(q_full >> 64);
    const q0: Limb = @truncate(q_full);

    // Precompute r_orig = u_lo - q1*d_norm and r_sub = r_orig - d_norm so the ~50% adjustment
    // is a single parallel cmov pair instead of serialized mask+add on the critical dependency chain.
    const r_orig: Limb = u_lo -% (q1_orig *% d_norm);
    const r_sub: Limb = r_orig -% d_norm;
    const use_orig = r_sub > q0;
    var q1: Limb = if (use_orig) q1_orig else q1_orig +% 1;
    var r: Limb = if (use_orig) r_orig else r_sub;
    if (r >= d_norm) {
        @branchHint(.unlikely);
        q1 += 1;
        r -= d_norm;
    }
    return .{ .q = q1, .r = r };
}

/// Möller–Granlund (2011, Algorithm 6) normalized 2-limb reciprocal from precomputed `inv1 = invertLimb(d1)`:
/// Given `d1 >= 2^63` (MSB set), `d0`, and `inv1`, returns `v = floor((B^3 - 1) / (d1*B + d0)) - B`.
pub inline fn invertTwoLimbsFromInv1(d1: Limb, d0: Limb, inv1: Limb) Limb {
    std.debug.assert((d1 >> 63) == 1);
    var v: Limb = inv1;
    const p: Limb = ~(v *% d1); // p = (B^2 - 1) - (B + v) * d1 in [0, d1)
    const t1: DoubleLimb = @as(DoubleLimb, v) * d0;
    // Exact remainder R = B^3 - 1 - (B + v)*(d1*B + d0) = r_hi * B + r_lo, with 0 <= r_lo < B.
    var r_lo: Limb = ~@as(Limb, @truncate(t1));
    var r_hi: i128 = @as(i128, p) - @as(i128, d0) - @as(i128, @as(Limb, @truncate(t1 >> 64)));
    while (r_hi < 0) {
        v -= 1;
        const s = @addWithOverflow(r_lo, d0);
        r_lo = s[0];
        r_hi += @as(i128, d1) + s[1];
    }
    return v;
}

/// Möller–Granlund (2011, Algorithm 6) normalized 2-limb reciprocal:
/// Given `d1 >= 2^63` (MSB set) and `d0`, returns `v = floor((B^3 - 1) / (d1*B + d0)) - B`.
pub inline fn invertTwoLimbs(d1: Limb, d0: Limb) Limb {
    return invertTwoLimbsFromInv1(d1, d0, invertLimb(d1));
}

/// Möller–Granlund (2011, Algorithm 5) exact 3-by-2 division using precomputed 2-limb reciprocal.
/// Computes `(q, r1, r0)` such that `n2*B^2 + n1*B + n0 = q*(d1*B + d0) + (r1*B + r0)`
/// with `0 <= r1*B + r0 < d1*B + d0`.
/// Preconditions: `d1 >= 2^63`, `(n2, n1) < (d1, d0)`, and `inv2 == invertLimb2(d1, d0)`.
pub inline fn div3By2(n2: Limb, n1: Limb, n0: Limb, d1: Limb, d0: Limb, inv2: Limb) struct { q: Limb, r1: Limb, r0: Limb } {
    std.debug.assert((d1 >> 63) == 1 and (n2 < d1 or (n2 == d1 and n1 < d0)));
    const d_full: DoubleLimb = (@as(DoubleLimb, d1) << 64) | d0;
    const q_full: DoubleLimb = @as(DoubleLimb, inv2) * n2 + ((@as(DoubleLimb, n2) << 64) | n1);
    const q1_orig: Limb = @truncate(q_full >> 64);
    const q0: Limb = @truncate(q_full);

    // r_orig = u - q1 * D; r_sub = u - (q1 + 1) * D. Selecting r_orig via cmov avoids 128-bit mask+add.
    const r1_init: Limb = n1 -% (q1_orig *% d1);
    const r_orig: DoubleLimb = ((@as(DoubleLimb, r1_init) << 64) | n0) -% (@as(DoubleLimb, q1_orig) * d0);
    const r_sub: DoubleLimb = r_orig -% d_full;

    const use_orig = @as(Limb, @truncate(r_sub >> 64)) >= q0;
    var q1: Limb = if (use_orig) q1_orig else q1_orig +% 1;
    var r: DoubleLimb = if (use_orig) r_orig else r_sub;
    if (r >= d_full) {
        @branchHint(.unlikely);
        q1 += 1;
        r -= d_full;
    }
    return .{ .q = q1, .r1 = @truncate(r >> 64), .r0 = @truncate(r) };
}

/// Divide `s2` by pre-normalized single-limb divisor `d_norm = d << shift` using
/// `inv = invertLimb(d_norm)`. Writes `s2.len + qxn` quotient limbs to `r1p`
/// (with `qxn` fractional limbs below `s2`) and returns the unnormalized remainder (`>> shift`).
/// Aliasing: safe for in-place `r1p == s2.ptr` when `qxn == 0`.
pub fn divRemLimbPreinverted(r1p: [*]Limb, qxn: usize, s2: []const Limb, d_norm: Limb, shift: u6, inv: Limb) Limb {
    std.debug.assert((d_norm >> 63) == 1);
    var rem: Limb = 0;
    if (shift == 0) {
        if (s2.len > 0) {
            var i: usize = s2.len - 1;
            const top = s2[i];
            if (top >= d_norm) {
                r1p[qxn + i] = 1;
                rem = top - d_norm;
            } else {
                r1p[qxn + i] = 0;
                rem = top;
            }
            while (i > 0) {
                i -= 1;
                const qr = div2By1(rem, s2[i], d_norm, inv);
                r1p[qxn + i] = qr.q;
                rem = qr.r;
            }
        }
        var j: usize = qxn;
        while (j > 0) {
            j -= 1;
            const qr = div2By1(rem, 0, d_norm, inv);
            r1p[j] = qr.q;
            rem = qr.r;
        }
        return rem;
    }

    const rshift: u6 = @intCast(64 - @as(u7, shift));
    if (s2.len > 0) {
        var prev_s = s2[s2.len - 1];
        rem = prev_s >> rshift;
        var i: usize = s2.len - 1;
        while (i > 0) {
            const cur_s = s2[i - 1];
            const u_lo = (prev_s << shift) | (cur_s >> rshift);
            const qr = div2By1(rem, u_lo, d_norm, inv);
            r1p[qxn + i] = qr.q;
            rem = qr.r;
            prev_s = cur_s;
            i -= 1;
        }
        const qr0 = div2By1(rem, prev_s << shift, d_norm, inv);
        r1p[qxn] = qr0.q;
        rem = qr0.r;
    }
    var j: usize = qxn;
    while (j > 0) {
        j -= 1;
        const qr = div2By1(rem, 0, d_norm, inv);
        r1p[j] = qr.q;
        rem = qr.r;
    }
    return rem >> shift;
}

/// Single-limb division with `qxn` extra fractional limbs (`mpn_divrem_1` semantics).
/// Normalizes `d != 0`, writes `s2.len + qxn` quotient limbs to `r1p`, and returns
/// the remainder in `[0, d)`. Safe for in-place `r1p == s2.ptr` when `qxn == 0`.
pub fn divRemLimb(r1p: [*]Limb, qxn: usize, s2: []const Limb, d: Limb) Limb {
    std.debug.assert(d != 0);
    if (s2.len == 0 and qxn == 0) return 0;
    if (s2.len == 1 and qxn == 0) {
        const s0 = s2[0];
        r1p[0] = s0 / d;
        return s0 % d;
    }
    const shift: u6 = @intCast(@clz(d));
    const d_norm = d << shift;
    const inv = invertLimb(d_norm);
    return divRemLimbPreinverted(r1p, qxn, s2, d_norm, shift, inv);
}

/// Single-limb remainder `s1 mod d` (`mpn_mod_1` semantics) without writing quotient limbs.
/// Uses Möller–Granlund precomputed inverse reduction from MSW to LSW. Precondition: `d != 0`.
pub fn modLimb(s1: []const Limb, d: Limb) Limb {
    std.debug.assert(d != 0);
    if (s1.len == 0) return 0;
    if (s1.len == 1) return s1[0] % d;
    const shift: u6 = @intCast(@clz(d));
    const d_norm = d << shift;
    const inv = invertLimb(d_norm);

    if (shift == 0) {
        var i: usize = s1.len - 1;
        var rem: Limb = if (s1[i] >= d_norm) s1[i] - d_norm else s1[i];
        while (i > 0) {
            i -= 1;
            rem = div2By1(rem, s1[i], d_norm, inv).r;
        }
        return rem;
    }

    const rshift: u6 = @intCast(64 - @as(u7, shift));
    var prev_s = s1[s1.len - 1];
    var rem: Limb = prev_s >> rshift;
    var i: usize = s1.len - 1;
    while (i > 0) {
        const cur_s = s1[i - 1];
        const u_lo = (prev_s << shift) | (cur_s >> rshift);
        rem = div2By1(rem, u_lo, d_norm, inv).r;
        prev_s = cur_s;
        i -= 1;
    }
    rem = div2By1(rem, prev_s << shift, d_norm, inv).r;
    return rem >> shift;
}

/// Exact division by `3` with incoming borrow (`mpn_divexact_by3c` semantics).
/// Solves `3 * rp + c_in = sp + borrow * 2^(64*n)` (equivalently
/// `3 * rp = sp - c_in + borrow * 2^(64*n)`) via Hensel multiplication modulo `2^64`
/// using `3^(-1) mod 2^64 = 0xaaaaaaaaaaaaaaab` (Jebelean 1993).
/// Returns borrow-out `c_out in {0, 1, 2}` such that `sp` is divisible by `3` (with `c_in == 0`)
/// iff `c_out == 0`. Supports in-place `rp.ptr == sp.ptr`.
pub fn divExactBy3Carry(rp: []Limb, sp: []const Limb, c_in: Limb) Limb {
    std.debug.assert(rp.len == sp.len);
    const inv3: Limb = 0xaaaaaaaaaaaaaaab;
    var borrow: Limb = c_in;
    for (0..sp.len) |i| {
        const sub = @subWithOverflow(sp[i], borrow);
        const q = sub[0] *% inv3;
        rp[i] = q;
        const k: Limb = @truncate((@as(DoubleLimb, q) * 3) >> 64);
        borrow = @as(Limb, sub[1]) + k;
    }
    return borrow;
}

/// Exact division by `3` (`mpn_divexact_by3` semantics): equivalent to `divexactBy3c(rp, sp, 0)`.
pub fn divExactBy3(rp: []Limb, sp: []const Limb) Limb {
    return divExactBy3Carry(rp, sp, 0);
}

/// General single-limb exact division (`mpn_divexact_1` semantics) assuming `d | src`.
/// Factors `d = 2^k * d_odd` (`d != 0`) and applies Hensel lifting via Newton–Raphson
/// inverse `d_odd^(-1) mod 2^64` combined with bit shifts by `k`.
/// Preconditions: `dst.len == src.len`, `d != 0`. Supports in-place `dst.ptr == src.ptr`.
pub fn divExactLimb(dst: []Limb, src: []const Limb, d: Limb) void {
    std.debug.assert(dst.len == src.len and d != 0);
    const n = src.len;
    if (n == 0) return;

    const shift: u6 = @intCast(@ctz(d));
    const d_odd: Limb = d >> shift;

    var inv: Limb = d_odd;
    for (0..6) |_| {
        inv *%= 2 -% (d_odd *% inv);
    }

    var borrow: Limb = 0;
    if (shift == 0) {
        for (0..n) |i| {
            const sub = @subWithOverflow(src[i], borrow);
            const q = sub[0] *% inv;
            dst[i] = q;
            const hi: Limb = @truncate((@as(DoubleLimb, q) * d_odd) >> 64);
            borrow = hi + sub[1];
        }
    } else {
        const lshift_amt: u6 = @intCast(64 - @as(u7, shift));
        for (0..n) |i| {
            const hi_bits: Limb = if (i + 1 < n) (src[i + 1] << lshift_amt) else 0;
            const s_shifted = (src[i] >> shift) | hi_bits;
            const sub = @subWithOverflow(s_shifted, borrow);
            const q = sub[0] *% inv;
            dst[i] = q;
            const hi: Limb = @truncate((@as(DoubleLimb, q) * d_odd) >> 64);
            borrow = hi + sub[1];
        }
    }
}

/// In-place triangular quotient-only approximate division for a normalized divisor `d`
/// (`d[dn - 1] >= 2^63`, `dn >= 4`, `qp.len >= 1`, `u.len == dn + qp.len`, `u[u.len - 1] < d[dn - 1]`).
/// Uses `G = 2` guard limbs below quotient limb 0 (`~qp.len^2 / 2` multiply-subtracts, zero remainder).
/// Clobbers `u`; quotient error is `<= 1` ULP in `qp[0]`.
pub fn divQuotientNormalizedApprox(qp: []Limb, u: []Limb, d: []const Limb) void {
    const dn = d.len;
    const qn = qp.len;
    const G: usize = 2;
    std.debug.assert(dn >= 4 and qn >= 1 and u.len == dn + qn and u[dn + qn - 1] < d[dn - 1]);

    const d1 = d[dn - 1];
    const d0 = d[dn - 2];
    const inv2 = invertTwoLimbs(d1, d0);
    const low_idx = dn - G - 1;

    var j: usize = qn;
    while (j > 0) {
        j -= 1;
        const hi = dn + j;
        const avail = hi - low_idx;
        const sub_n = @min(dn, avail);
        const u_off = hi - sub_n;
        const d_sub = d[dn - sub_n .. dn];

        if (u[hi] > d1 or (u[hi] == d1 and u[hi - 1] >= d0)) {
            @branchHint(.unlikely);
            if (j + 1 < qn and shift_bit.compare(u[u_off + 1 .. hi + 1], d_sub) >= 0) {
                _ = add_sub.subEqual(u[u_off + 1 .. hi + 1], u[u_off + 1 .. hi + 1], d_sub);
                _ = add_sub.addLimb(qp[j + 1 .. qn], qp[j + 1 .. qn], 1);
            }
        }

        const uj2 = u[hi];
        const uj1 = u[hi - 1];
        const uj0 = u[hi - 2];

        if (uj2 == 0 and uj1 < d1) {
            qp[j] = 0;
            continue;
        }

        var qhat: Limb = undefined;
        if (uj2 == d1 and uj1 >= d0) {
            @branchHint(.unlikely);
            qhat = std.math.maxInt(Limb);
            const borrow = mul.subMulLimb(u[u_off..hi], d_sub, qhat);
            if (u[hi] < borrow) {
                qhat -= 1;
                _ = add_sub.addEqual(u[u_off..hi], u[u_off..hi], d_sub);
                u[hi] = 0;
            } else {
                u[hi] -= borrow;
            }
        } else {
            const qr = div3By2(uj2, uj1, uj0, d1, d0, inv2);
            qhat = qr.q;
            if (sub_n > 2) {
                const br = mul.subMulLimb(u[u_off .. hi - 2], d_sub[0 .. sub_n - 2], qhat);
                const s0 = @subWithOverflow(qr.r0, br);
                const s1 = @subWithOverflow(qr.r1, @as(Limb, s0[1]));
                u[hi - 2] = s0[0];
                u[hi - 1] = s1[0];
                u[hi] = 0;
                if (s1[1] != 0) {
                    @branchHint(.unlikely);
                    qhat -= 1;
                    _ = add_sub.addEqual(u[u_off..hi], u[u_off..hi], d_sub);
                }
            } else {
                u[u_off] = qr.r0;
                u[u_off + 1] = qr.r1;
                u[hi] = 0;
            }
        }
        qp[j] = qhat;
    }
}

/// Register-resident streaming 2-limb division (`mpn_tdiv_qr` with `dn == 2`, `nn >= 2`).
/// Keeps the 2-limb normalized remainder `(r1, r0)` strictly in registers while streaming
/// `np` from MSW to LSW, eliminating the scratch copy, `malloc`, and store-forwarding stalls.
fn divRemTwoLimbs(qp: [*]Limb, rp: [*]Limb, np: []const Limb, d_lo: Limb, d_hi: Limb) void {
    const nn = np.len;
    std.debug.assert(nn >= 2 and d_hi != 0);
    const shift: u6 = @intCast(@clz(d_hi));

    if (shift == 0) {
        const d1 = d_hi;
        const d0 = d_lo;
        const inv2 = invertTwoLimbs(d1, d0);
        var r1 = np[nn - 1];
        var r0 = np[nn - 2];
        if (r1 > d1 or (r1 == d1 and r0 >= d0)) {
            qp[nn - 2] = 1;
            const sub0 = @subWithOverflow(r0, d0);
            r0 = sub0[0];
            r1 = r1 - d1 - sub0[1];
        } else {
            qp[nn - 2] = 0;
        }
        var j: usize = nn - 2;
        while (j > 0) {
            j -= 1;
            const qr = div3By2(r1, r0, np[j], d1, d0, inv2);
            qp[j] = qr.q;
            r1 = qr.r1;
            r0 = qr.r0;
        }
        rp[0] = r0;
        rp[1] = r1;
        return;
    }

    const rshift: u6 = @intCast(64 - @as(u7, shift));
    const d1: Limb = (d_hi << shift) | (d_lo >> rshift);
    const d0: Limb = d_lo << shift;
    const inv2 = invertTwoLimbs(d1, d0);

    var prev = np[nn - 1];
    var r1: Limb = prev >> rshift;
    const cur_top = np[nn - 2];
    var r0: Limb = (prev << shift) | (cur_top >> rshift);
    prev = cur_top;

    var j: usize = nn - 2;
    while (j > 0) {
        const next_limb = np[j - 1];
        const u_lo: Limb = (prev << shift) | (next_limb >> rshift);
        const qr = div3By2(r1, r0, u_lo, d1, d0, inv2);
        qp[j] = qr.q;
        r1 = qr.r1;
        r0 = qr.r0;
        prev = next_limb;
        j -= 1;
    }
    const qr0 = div3By2(r1, r0, prev << shift, d1, d0, inv2);
    qp[0] = qr0.q;
    rp[0] = (qr0.r0 >> shift) | (qr0.r1 << rshift);
    rp[1] = qr0.r1 >> shift;
}

inline fn subMul2Wide(u_ptr: *[2]Limb, d0: Limb, d1: Limb, qhat: Limb, init_borrow: Limb) Limb {
    const p0: DoubleLimb = @as(DoubleLimb, d0) * qhat;
    const p1: DoubleLimb = @as(DoubleLimb, d1) * qhat;
    const plo: u128 = @bitCast([2]Limb{ @truncate(p0), @truncate(p1) });
    const phi: u128 = @bitCast([2]Limb{ init_borrow, @truncate(p0 >> 64) });
    const psum = @addWithOverflow(plo, phi);
    const cur: u128 = @bitCast(u_ptr.*);
    const diff = @subWithOverflow(cur, psum[0]);
    u_ptr.* = @bitCast(diff[0]);
    return @as(Limb, @truncate(p1 >> 64)) + psum[1] + diff[1];
}

inline fn subMul4Wide(u_ptr: *[4]Limb, d0: Limb, d1: Limb, d2: Limb, d3: Limb, qhat: Limb) Limb {
    const p0: DoubleLimb = @as(DoubleLimb, d0) * qhat;
    const p1: DoubleLimb = @as(DoubleLimb, d1) * qhat;
    const p2: DoubleLimb = @as(DoubleLimb, d2) * qhat;
    const p3: DoubleLimb = @as(DoubleLimb, d3) * qhat;
    const plo: u256 = @bitCast([4]Limb{ @truncate(p0), @truncate(p1), @truncate(p2), @truncate(p3) });
    const phi: u256 = @bitCast([4]Limb{ 0, @truncate(p0 >> 64), @truncate(p1 >> 64), @truncate(p2 >> 64) });
    const psum = @addWithOverflow(plo, phi);
    const cur: u256 = @bitCast(u_ptr.*);
    const diff = @subWithOverflow(cur, psum[0]);
    u_ptr.* = @bitCast(diff[0]);
    return @as(Limb, @truncate(p3 >> 64)) + psum[1] + diff[1];
}

/// Register-resident `dn == 8` normalized division (`div_8` / 512-bit divisor):
/// keeps all 8 divisor limbs in registers and runs an unrolled `u256` + `u128` wide-integer
/// `subMul` carry chain per quotient limb with zero `subMulLimb` call overhead.
noinline fn divBasecaseNorm8(qp: []Limb, u: []Limb, d_norm: *const [8]Limb) void {
    const dd0 = d_norm[0];
    const dd1 = d_norm[1];
    const dd2 = d_norm[2];
    const dd3 = d_norm[3];
    const dd4 = d_norm[4];
    const dd5 = d_norm[5];
    const d0 = d_norm[6];
    const d1 = d_norm[7];
    const inv2 = invertTwoLimbs(d1, d0);

    var j: usize = qp.len;
    while (j > 0) {
        j -= 1;
        const uj2 = u[j + 8];
        const uj1 = u[j + 7];
        const uj0 = u[j + 6];

        if (uj2 == 0 and uj1 < d1) {
            qp[j] = 0;
            continue;
        }

        var qhat: Limb = undefined;
        if (uj2 == d1 and uj1 >= d0) {
            @branchHint(.unlikely);
            qhat = std.math.maxInt(Limb);
            const borrow = mul.subMulLimb(u[j .. j + 8], d_norm, qhat);
            if (u[j + 8] < borrow) {
                qhat -= 1;
                const c = add_sub.addEqual(u[j .. j + 8], u[j .. j + 8], d_norm);
                std.debug.assert(u[j + 8] + c == borrow);
                u[j + 8] = 0;
            } else {
                u[j + 8] -= borrow;
            }
        } else {
            const qr = div3By2(uj2, uj1, uj0, d1, d0, inv2);
            qhat = qr.q;
            const br4 = subMul4Wide(u[j..][0..4], dd0, dd1, dd2, dd3, qhat);
            const br = subMul2Wide(u[j + 4 ..][0..2], dd4, dd5, qhat, br4);
            const s0 = @subWithOverflow(qr.r0, br);
            const s1 = @subWithOverflow(qr.r1, @as(Limb, s0[1]));
            u[j + 6] = s0[0];
            u[j + 7] = s1[0];
            u[j + 8] = 0;
            if (s1[1] != 0) {
                @branchHint(.unlikely);
                qhat -= 1;
                const c = add_sub.addEqual(u[j .. j + 8], u[j .. j + 8], d_norm);
                std.debug.assert(c == 1);
            }
        }
        qp[j] = qhat;
    }
}

inline fn subMulSmallInline(u_slice: []Limb, d_slice: []const Limb, qhat: Limb) Limb {
    if (d_slice.len == 2) {
        return subMul2Wide(u_slice[0..2], d_slice[0], d_slice[1], qhat, 0);
    }
    var borrow: Limb = 0;
    for (0..d_slice.len) |i| {
        const prod: DoubleLimb = @as(DoubleLimb, d_slice[i]) * qhat + borrow;
        const plo: Limb = @truncate(prod);
        const phi: Limb = @truncate(prod >> 64);
        const sub = @subWithOverflow(u_slice[i], plo);
        u_slice[i] = sub[0];
        borrow = phi + sub[1];
    }
    return borrow;
}

/// Normalized Knuth TAOCP Vol. 2 §4.3.1 Algorithm D multi-limb division inner loop with
/// Möller–Granlund (2011, Algorithms 5 & 6) 3-by-2 reciprocal quotient estimation (`udiv3by2`).
/// Each quotient limb `q_hat` is exact for the top 3-by-2 limbs (eliminating the `qhat * d2`
/// refinement loop and shrinking `submul1` from `dn` to `dn - 2` limbs; add-back probability < 2^-63).
/// Preconditions: `d_norm[dn-1] >= 2^63`, `dn >= 2`, `u.len == qp.len + dn`, `u[u.len-1] < d_norm[dn-1]`.
/// Writes quotient into `qp` and leaves the normalized remainder in `u[0..dn]`.
pub fn divBasecaseNormalized(qp: []Limb, u: []Limb, d_norm: []const Limb) void {
    const dn = d_norm.len;
    std.debug.assert(dn >= 2 and u.len == qp.len + dn);
    if (dn == 8) {
        divBasecaseNorm8(qp, u, d_norm[0..8]);
        return;
    }
    const d1 = d_norm[dn - 1];
    const d0 = d_norm[dn - 2];
    const inv2 = invertTwoLimbs(d1, d0);

    var j: usize = qp.len;
    while (j > 0) {
        j -= 1;
        const uj2 = u[j + dn];
        const uj1 = u[j + dn - 1];
        const uj0 = u[j + dn - 2];

        if (uj2 == 0 and uj1 < d1) {
            qp[j] = 0;
            continue;
        }

        var qhat: Limb = undefined;
        if (uj2 == d1 and uj1 >= d0) {
            @branchHint(.unlikely);
            qhat = std.math.maxInt(Limb);
            const borrow = mul.subMulLimb(u[j .. j + dn], d_norm, qhat);
            if (u[j + dn] < borrow) {
                qhat -= 1;
                const c = add_sub.addEqual(u[j .. j + dn], u[j .. j + dn], d_norm);
                std.debug.assert(u[j + dn] + c == borrow);
                u[j + dn] = 0;
            } else {
                u[j + dn] -= borrow;
            }
        } else {
            const qr = div3By2(uj2, uj1, uj0, d1, d0, inv2);
            qhat = qr.q;
            if (dn > 2) {
                const br = if (dn <= 4)
                    subMulSmallInline(u[j .. j + dn - 2], d_norm[0 .. dn - 2], qhat)
                else
                    mul.subMulLimb(u[j .. j + dn - 2], d_norm[0 .. dn - 2], qhat);
                const s0 = @subWithOverflow(qr.r0, br);
                const s1 = @subWithOverflow(qr.r1, @as(Limb, s0[1]));
                u[j + dn - 2] = s0[0];
                u[j + dn - 1] = s1[0];
                u[j + dn] = 0;
                if (s1[1] != 0) {
                    @branchHint(.unlikely);
                    qhat -= 1;
                    const c = add_sub.addEqual(u[j .. j + dn], u[j .. j + dn], d_norm);
                    std.debug.assert(c == 1);
                }
            } else {
                u[j] = qr.r0;
                u[j + 1] = qr.r1;
                u[j + 2] = 0;
            }
        }
        qp[j] = qhat;
    }
}

/// Euclidean dividing quotient-remainder `np / dp` (`mpn_tdiv_qr` semantics).
/// Requires `qxn == 0` (asserted per the public GNU MP `mpn_tdiv_qr` contract) and writes
/// `np.len - dp.len + 1` quotient limbs to `qp` and `dp.len` remainder limbs to `rp`.
/// Dispatches to basecase Knuth D or `div_dc.divDcNorm`.
/// Preconditions: `np.len >= dp.len >= 1`, `dp[dp.len-1] != 0`, `qxn == 0`, `qp`/`rp` disjoint from inputs.
pub fn divRem(allocator: memory.Allocator, qp: [*]Limb, rp: [*]Limb, qxn: usize, np: []const Limb, dp: []const Limb) memory.Allocator.Error!void {
    std.debug.assert(qxn == 0);
    std.debug.assert(np.len >= dp.len and dp.len >= 1);
    std.debug.assert(dp[dp.len - 1] != 0);

    const nn = np.len;
    const dn = dp.len;

    if (dn == 1) {
        rp[0] = divRemLimb(qp, 0, np, dp[0]);
        return;
    }
    if (dn == 2) {
        divRemTwoLimbs(qp, rp, np, dp[0], dp[1]);
        return;
    }

    var scratch: memory.ScratchBuffer(128) = .init(allocator);
    defer scratch.deinit();
    const buf = try scratch.slice(dn + nn + 1);
    const d_norm = buf[0..dn];
    const u = buf[dn .. dn + nn + 1];

    const shift: u6 = @intCast(@clz(dp[dn - 1]));
    if (shift > 0) {
        _ = shift_bit.shiftLeft(d_norm, dp, shift);
        u[nn] = shift_bit.shiftLeft(u[0..nn], np, shift);
    } else {
        @memcpy(d_norm, dp);
        @memcpy(u[0..nn], np);
        u[nn] = 0;
    }

    const q_len = nn - dn + 1;
    if (dn >= thresholds.div_burnikel_ziegler_min and q_len >= thresholds.div_burnikel_ziegler_min) {
        try div_dc.divDivideAndConquerNormalized(allocator, qp[0..q_len], u, d_norm);
    } else {
        divBasecaseNormalized(qp[0..q_len], u, d_norm);
    }

    if (shift > 0) {
        _ = shift_bit.shiftRight(rp[0..dn], u[0..dn], shift);
    } else {
        shift_bit.copyIncreasing(rp[0..dn], u[0..dn]);
    }
}

/// Normalized/general dividing remainder entry point (`mpn_divrem` semantics).
/// Writes integer quotient limbs into `r1p` and overwrites `rs2p[0..s3p.len]` with the remainder;
/// returns the high quotient carry limb `q_hi in {0, 1}` when `rs2n >= s3p.len` and top limbs align.
/// Allocates temporary normalization buffers only when `s3p[s3p.len-1]` is unnormalized or `qxn > 0`.
pub fn divRemFractional(
    allocator: memory.Allocator,
    r1p: [*]Limb,
    qxn: usize,
    rs2p: [*]Limb,
    rs2n: usize,
    s3p: []const Limb,
) memory.Allocator.Error!Limb {
    const s3n = s3p.len;
    std.debug.assert(s3n >= 1 and rs2n >= s3n);
    std.debug.assert((s3p[s3n - 1] >> 63) == 1);

    const low_q_len = qxn + rs2n - s3n;
    const total_q_len = low_q_len + 1;

    var scratch: memory.ScratchBuffer(128) = .init(allocator);
    defer scratch.deinit();

    if (s3n == 1) {
        const q_all = try scratch.slice(total_q_len);
        const rem = divRemLimb(q_all.ptr, qxn, rs2p[0..rs2n], s3p[0]);
        rs2p[0] = rem;
        if (low_q_len > 0) {
            @memcpy(r1p[0..low_q_len], q_all[0..low_q_len]);
        }
        return q_all[low_q_len];
    }

    const u_len = qxn + rs2n + 1;
    const buf = try scratch.slice(u_len + total_q_len);
    const u = buf[0..u_len];
    const q_all = buf[u_len .. u_len + total_q_len];

    if (qxn > 0) @memset(u[0..qxn], 0);
    @memcpy(u[qxn .. qxn + rs2n], rs2p[0..rs2n]);
    u[qxn + rs2n] = 0;

    if (s3n >= thresholds.div_burnikel_ziegler_min and total_q_len >= thresholds.div_burnikel_ziegler_min) {
        try div_dc.divDivideAndConquerNormalized(allocator, q_all, u, s3p);
    } else {
        divBasecaseNormalized(q_all, u, s3p);
    }

    @memcpy(rs2p[0..s3n], u[0..s3n]);
    if (low_q_len > 0) {
        @memcpy(r1p[0..low_q_len], q_all[0..low_q_len]);
    }
    return q_all[low_q_len];
}

/// Exact odd-divisor Hensel division modulo B^qn: computes `qp[0..qn] = n_odd * d_odd^(-1) mod B^qn`.
/// Preconditions: `(d_odd[0] & 1) == 1`, `n_odd.len >= qn`, `d_odd.len >= 1`, `qp` disjoint from inputs.
fn bdivQOddMod(allocator: memory.Allocator, qp: []Limb, n_odd: []const Limb, d_odd: []const Limb) memory.Allocator.Error!void {
    const qn = qp.len;
    const dn_odd = d_odd.len;
    std.debug.assert(qn >= 1 and n_odd.len >= qn and dn_odd >= 1 and (d_odd[0] & 1) == 1);

    // Basecase Hensel/Jebelean exact division (triangular submul1 loop)
    if (qn < thresholds.exact_div_divide_and_conquer_min or dn_odd < 24) {
        var d_inv: Limb = d_odd[0];
        for (0..6) |_| d_inv *%= 2 -% (d_odd[0] *% d_inv);

        var sc: memory.ScratchBuffer(256) = .init(allocator);
        defer sc.deinit();
        const rem = try sc.slice(qn);
        @memcpy(rem, n_odd[0..qn]);

        for (0..qn) |i| {
            const qi = rem[i] *% d_inv;
            qp[i] = qi;
            const len = @min(dn_odd, qn - i);
            if (len > 1) {
                const br = mul.subMulLimb(rem[i .. i + len], d_odd[0..len], qi);
                if (br != 0 and i + len < qn) {
                    _ = add_sub.subLimb(rem[i + len .. qn], rem[i + len .. qn], br);
                }
            }
        }
        return;
    }

    // Sub-quadratic 2-block Hensel when qn <= dn_odd (only needs a ceil(qn/2)-limb inverse!)
    if (qn <= dn_odd) {
        const b = (qn + 1) / 2;
        const h = qn - b; // 1 <= h <= b
        var sc: memory.ScratchBuffer(512) = .init(allocator);
        defer sc.deinit();
        const mem = try sc.slice(b + 2 * b + h + h);
        const inv_d = mem[0..b];
        const prod = mem[b .. 3 * b];
        const hi_lo = mem[3 * b .. 3 * b + h];
        const rem_hi = mem[3 * b + h .. 3 * b + 2 * h];

        try mul.invertModBasePower(allocator, inv_d, d_odd[0..b]);
        try mul.mulLow(allocator, qp[0..b], n_odd[0..b], inv_d);

        // Compute rem_hi = ((n_odd - qp[0..b] * d_odd[0..qn]) / B^b) mod B^h:
        // qp[0..b] * d_odd[0..b] matches n_odd[0..b] identically in low b limbs (0 borrow).
        try mul.mulEqual(allocator, prod, qp[0..b], d_odd[0..b]);
        for (0..b) |i| {
            std.debug.assert(prod[i] == n_odd[i]);
        }
        try mul.mulLow(allocator, hi_lo, qp[0..h], d_odd[b..qn]);
        _ = add_sub.addEqual(hi_lo, hi_lo, prod[b .. b + h]);
        _ = add_sub.subEqual(rem_hi, n_odd[b..qn], hi_lo);

        try mul.mulLow(allocator, qp[b..qn], rem_hi, inv_d[0..h]);
        return;
    }

    // Sub-quadratic multi-block Hensel when qn > dn_odd: one dn_odd-limb inverse
    const b = dn_odd;
    var sc: memory.ScratchBuffer(512) = .init(allocator);
    defer sc.deinit();
    const mem = try sc.slice(b + qn + 2 * b);
    const inv_d = mem[0..b];
    const rem = mem[b .. b + qn];
    const prod = mem[b + qn .. b + qn + 2 * b];

    try mul.invertModBasePower(allocator, inv_d, d_odd);
    @memcpy(rem, n_odd[0..qn]);

    var pos: usize = 0;
    while (pos < qn) {
        const blk = @min(b, qn - pos);
        try mul.mulLow(allocator, qp[pos .. pos + blk], rem[pos .. pos + blk], inv_d[0..blk]);
        pos += blk;
        if (pos < qn) {
            const q_blk = qp[pos - blk .. pos];
            if (blk == b) {
                try mul.mulEqual(allocator, prod[0 .. 2 * b], q_blk, d_odd);
            } else {
                _ = try mul.mul(allocator, prod[0 .. b + blk], d_odd, q_blk);
            }
            for (0..blk) |i| {
                std.debug.assert(prod[i] == rem[pos - blk + i]);
            }
            const sub_len = @min(b, qn - pos);
            _ = add_sub.sub(rem[pos..qn], rem[pos..qn], prod[blk .. blk + sub_len]);
        }
    }
}

/// Exact multi-limb Hensel/Jebelean division: computes `qp[0..q_len] = np / dp` given `dp | np`.
/// Uses triangular basecase `submul1` for small quotients, Jebelean bidirectional exact division
/// (half-size Hensel bottom + half-size truncated top `tdivQr` with 1-limb overlap reconciliation)
/// for balanced large quotients, and block Hensel for unbalanced quotients.
/// Preconditions: `np.len >= dp.len >= 1`, `dp[dp.len - 1] != 0`, `dp` divides `np` exactly,
/// `qp` is disjoint from `np` and `dp`, `qp.len >= np.len - dp.len + 1`.
/// Returns exact normalized limb length of the quotient.
pub fn exactDivQuotient(allocator: memory.Allocator, qp: []Limb, np: []const Limb, dp: []const Limb) memory.Allocator.Error!usize {
    const nn = np.len;
    const dn = dp.len;
    std.debug.assert(nn >= dn and dn >= 1 and dp[dn - 1] != 0 and qp.len >= nn - dn + 1);

    // Strip common trailing zero limbs and bits so divisor is odd.
    var tz_limbs: usize = 0;
    while (tz_limbs < dn and dp[tz_limbs] == 0) : (tz_limbs += 1) {}
    std.debug.assert(tz_limbs < dn);
    for (0..tz_limbs) |i| {
        std.debug.assert(np[i] == 0);
    }
    const tz_bits: u6 = @intCast(@ctz(dp[tz_limbs]));

    var shift_sc: memory.ScratchBuffer(256) = .init(allocator);
    defer shift_sc.deinit();

    var n_odd: []const Limb = undefined;
    var d_odd: []const Limb = undefined;
    if (tz_bits == 0) {
        n_odd = np[tz_limbs..nn];
        d_odd = dp[tz_limbs..dn];
    } else {
        const n_rem = nn - tz_limbs;
        const d_rem = dn - tz_limbs;
        const smem = try shift_sc.slice(n_rem + d_rem);
        const n_buf = smem[0..n_rem];
        const d_buf = smem[n_rem .. n_rem + d_rem];
        const n_out = shift_bit.shiftRight(n_buf, np[tz_limbs..nn], tz_bits);
        const d_out = shift_bit.shiftRight(d_buf, dp[tz_limbs..dn], tz_bits);
        std.debug.assert(n_out == 0 and d_out == 0);
        var nl = n_rem;
        while (nl > 0 and n_buf[nl - 1] == 0) : (nl -= 1) {}
        var dl = d_rem;
        while (dl > 0 and d_buf[dl - 1] == 0) : (dl -= 1) {}
        n_odd = n_buf[0..nl];
        d_odd = d_buf[0..dl];
    }

    const nn_odd = n_odd.len;
    const dn_odd = d_odd.len;
    std.debug.assert(nn_odd >= dn_odd and dn_odd >= 1 and (d_odd[0] & 1) == 1);

    // Exact upper bound on quotient limb length (0 < q < B^qn strictly):
    var qn: usize = nn_odd - dn_odd + 1;
    if (nn_odd > dn_odd and shift_bit.compare(n_odd[nn_odd - dn_odd .. nn_odd], d_odd) < 0) {
        qn = nn_odd - dn_odd;
    }
    std.debug.assert(qn >= 1 and qn <= qp.len);

    if (dn_odd == 1) {
        divExactLimb(qp[0..qn], n_odd[0..qn], d_odd[0]);
        var qlen = qn;
        while (qlen > 0 and qp[qlen - 1] == 0) : (qlen -= 1) {}
        return qlen;
    }

    // Jebelean bidirectional exact division for large balanced quotients:
    // Splits q into bottom ql limbs (exact Hensel mod B^(ql+1)) + top qh limbs (truncated tdivQr
    // on top (qh + 2) limbs of d_odd, exact within {0, +1}, reconciled by the 1 overlap limb).
    if (qn >= 64 and qn <= dn_odd + 1 and (qn - qn / 2) + 2 <= dn_odd) {
        const ql = qn / 2;
        const qh = qn - ql;
        const k = qh + 2; // <= qn <= dn_odd since ql >= 32 >= 2
        const s = dn_odd - k;

        var sc: memory.ScratchBuffer(512) = .init(allocator);
        defer sc.deinit();
        const q_lo_len = ql + 1;
        const n_top_off = s + ql;
        const n_top_len = if (nn_odd > n_top_off) nn_odd - n_top_off else 0;
        const q_est_cap = if (n_top_len >= k) n_top_len - k + 1 else 1;
        const mem = try sc.slice(q_lo_len + q_est_cap + k);
        const q_lo = mem[0..q_lo_len];
        const q_est = mem[q_lo_len .. q_lo_len + q_est_cap];
        const r_est = mem[q_lo_len + q_est_cap .. q_lo_len + q_est_cap + k];

        // Bottom half + 1 overlap limb (exact)
        try bdivQOddMod(allocator, q_lo, n_odd, d_odd);
        @memcpy(qp[0..ql], q_lo[0..ql]);

        if (n_top_len < k) {
            std.debug.assert(q_lo[ql] == 0);
            @memset(qp[ql..qn], 0);
        } else {
            try divRem(allocator, q_est.ptr, r_est.ptr, 0, n_odd[n_top_off..nn_odd], d_odd[s..dn_odd]);
            var qe_len = q_est_cap;
            while (qe_len > 0 and q_est[qe_len - 1] == 0) : (qe_len -= 1) {}
            const qe0: Limb = if (qe_len > 0) q_est[0] else 0;
            if (qe0 != q_lo[ql]) {
                std.debug.assert(qe_len > 0 and qe0 == (q_lo[ql] +% 1));
                const br = add_sub.subLimb(q_est[0..qe_len], q_est[0..qe_len], 1);
                std.debug.assert(br == 0);
                while (qe_len > 0 and q_est[qe_len - 1] == 0) : (qe_len -= 1) {}
            }
            std.debug.assert(qe_len <= qh);
            std.debug.assert((if (qe_len > 0) q_est[0] else 0) == q_lo[ql]);
            if (qe_len > 0) @memcpy(qp[ql .. ql + qe_len], q_est[0..qe_len]);
            if (qe_len < qh) @memset(qp[ql + qe_len .. qn], 0);
        }

        var qlen = qn;
        while (qlen > 0 and qp[qlen - 1] == 0) : (qlen -= 1) {}
        return qlen;
    }

    try bdivQOddMod(allocator, qp[0..qn], n_odd, d_odd);
    var qlen = qn;
    while (qlen > 0 and qp[qlen - 1] == 0) : (qlen -= 1) {}
    return qlen;
}

/// Zero-allocation, aliasing-safe normalized 2-limb dividing remainder entry point (`mpn_divrem_2`).
/// Writes `nn - 2 + qxn` low quotient limbs into `r1p`, overwrites `np[0..2]` with the
/// 2-limb remainder, and returns the most significant quotient limb (`0` or `1`).
/// Preconditions: `nn >= 2`, `dp[1]` normalized (MSB set). Aliasing `r1p == np + 2` is safe.
pub fn divRem2(
    r1p: [*]Limb,
    qxn: usize,
    np: [*]Limb,
    nn: usize,
    dp: *const [2]Limb,
) Limb {
    std.debug.assert(nn >= 2 and (dp[1] >> 63) == 1);
    const d0 = dp[0];
    const d1 = dp[1];
    const d_full: DoubleLimb = (@as(DoubleLimb, d1) << 64) | d0;

    var r_pair: DoubleLimb = (@as(DoubleLimb, np[nn - 1]) << 64) | np[nn - 2];
    var most_sig_q: Limb = 0;
    if (r_pair >= d_full) {
        r_pair -= d_full;
        most_sig_q = 1;
    }

    if (nn == 2 and qxn == 0) {
        np[0] = @truncate(r_pair);
        np[1] = @truncate(r_pair >> 64);
        return most_sig_q;
    }

    const inv2 = invertTwoLimbs(d1, d0);
    var r1: Limb = @truncate(r_pair >> 64);
    var r0: Limb = @truncate(r_pair);

    var i: usize = nn - 2;
    while (i > 0) {
        i -= 1;
        const step = div3By2(r1, r0, np[i], d1, d0, inv2);
        r1p[qxn + i] = step.q;
        r1 = step.r1;
        r0 = step.r0;
    }

    var j: usize = qxn;
    while (j > 0) {
        j -= 1;
        const step = div3By2(r1, r0, 0, d1, d0, inv2);
        r1p[j] = step.q;
        r1 = step.r1;
        r0 = step.r0;
    }

    np[0] = r0;
    np[1] = r1;
    return most_sig_q;
}

// C ABI wrappers

fn c_mpn_tdiv_qr(
    qp: [*]Limb,
    rp: [*]Limb,
    qxn: Size,
    np: [*]const Limb,
    nn: Size,
    dp: [*]const Limb,
    dn: Size,
) callconv(.c) void {
    const qx = types.sizeToUsize(qxn);
    const nl = types.sizeToUsize(nn);
    const dl = types.sizeToUsize(dn);
    divRem(memory.mpAllocator(), qp, rp, qx, np[0..nl], dp[0..dl]) catch |e| memory.abortOnOom(e);
}

/// Link-only downstream C ABI shim for `mpn_div_q` (`CLEANROOM.md`): quotient-only Euclidean
/// division of `np[0..nn]` by `dp[0..dn]`. Writes `qp[0 .. nn - dn + 1]`, passes caller-supplied
/// `scratch` (at least `nn + 1 >= dn` limbs) as the temporary remainder buffer to `tdivQr`, and
/// allocates internal division temporaries via `memory.mpAllocator()`. Preconditions: `nn >= dn >= 1`, `dp[dn-1] != 0`.
fn c_mpn_div_q(
    qp: [*]Limb,
    np: [*]const Limb,
    nn: Size,
    dp: [*]const Limb,
    dn: Size,
    scratch: [*]Limb,
) callconv(.c) void {
    const nl = types.sizeToUsize(nn);
    const dl = types.sizeToUsize(dn);
    divRem(memory.mpAllocator(), qp, scratch, 0, np[0..nl], dp[0..dl]) catch |e| memory.abortOnOom(e);
}

fn c_mpn_divrem_1(
    r1p: [*]Limb,
    qxn: Size,
    s2p: [*]const Limb,
    s2n: Size,
    s3limb: Limb,
) callconv(.c) Limb {
    const qx = types.sizeToUsize(qxn);
    const l2 = types.sizeToUsize(s2n);
    return divRemLimb(r1p, qx, s2p[0..l2], s3limb);
}

fn c_mpn_divmod_1(
    r1p: [*]Limb,
    s2p: [*]const Limb,
    s2n: Size,
    s3limb: Limb,
) callconv(.c) Limb {
    const l2 = types.sizeToUsize(s2n);
    return divRemLimb(r1p, 0, s2p[0..l2], s3limb);
}

fn c_mpn_mod_1(s1p: [*]const Limb, s1n: Size, s2limb: Limb) callconv(.c) Limb {
    const l1 = types.sizeToUsize(s1n);
    if (l1 == 0) return 0;
    return modLimb(s1p[0..l1], s2limb);
}

fn c_mpn_divexact_by3(rp: [*]Limb, sp: [*]const Limb, n: Size) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    if (len == 0) return 0;
    return divExactBy3(rp[0..len], sp[0..len]);
}

fn c_mpn_divexact_by3c(rp: [*]Limb, sp: [*]const Limb, n: Size, c: Limb) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    if (len == 0) return c;
    return divExactBy3Carry(rp[0..len], sp[0..len], c);
}

fn c_mpn_divexact_1(dst: [*]Limb, src: [*]const Limb, size: Size, divisor: Limb) callconv(.c) void {
    const len = types.sizeToUsize(size);
    if (len == 0) return;
    divExactLimb(dst[0..len], src[0..len], divisor);
}

fn c_mpn_divrem(
    r1p: [*]Limb,
    qxn: Size,
    rs2p: [*]Limb,
    rs2n: Size,
    s3p: [*]const Limb,
    s3n: Size,
) callconv(.c) Limb {
    const qx = types.sizeToUsize(qxn);
    const nl = types.sizeToUsize(rs2n);
    const dl = types.sizeToUsize(s3n);
    return divRemFractional(memory.mpAllocator(), r1p, qx, rs2p, nl, s3p[0..dl]) catch |e| memory.abortOnOom(e);
}

fn c_mpn_divrem_2(
    r1p: [*]Limb,
    qxn: Size,
    np: [*]Limb,
    nn: Size,
    dp: [*]const Limb,
) callconv(.c) Limb {
    const qx = types.sizeToUsize(qxn);
    const nl = types.sizeToUsize(nn);
    return divRem2(r1p, qx, np, nl, dp[0..2]);
}

/// Export C ABI `mpn_div*`, `mpn_mod_1`, and `mpn_tdiv_qr` symbols into the link unit.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpn_tdiv_qr", "__gmpn_tdiv_qr", c_mpn_tdiv_qr);
    types.exportDual("mpn_div_q", "__gmpn_div_q", c_mpn_div_q);
    types.exportDual("mpn_divrem", "__gmpn_divrem", c_mpn_divrem);
    types.exportDual("mpn_divrem_1", "__gmpn_divrem_1", c_mpn_divrem_1);
    types.exportDual("mpn_divrem_2", "__gmpn_divrem_2", c_mpn_divrem_2);
    types.exportDual("mpn_divmod_1", "__gmpn_divmod_1", c_mpn_divmod_1);
    types.exportDual("mpn_mod_1", "__gmpn_mod_1", c_mpn_mod_1);
    types.exportDual("mpn_divexact_by3", "__gmpn_divexact_by3", c_mpn_divexact_by3);
    types.exportDual("mpn_divexact_by3c", "__gmpn_divexact_by3c", c_mpn_divexact_by3c);
    types.exportDual("mpn_divexact_1", "__gmpn_divexact_1", c_mpn_divexact_1);
}

test "Knuth D add-back and roundtrip" {
    const max = std.math.maxInt(Limb);
    // Triggers Knuth Algorithm D add-back step: d = [B-1, 0, (1<<63)+1], u = [B-1, B-3, (1<<63)-1, 1<<63]
    const d = [_]Limb{ max, 0, (@as(Limb, 1) << 63) + 1 };
    const n_arr = [_]Limb{ max, max - 2, (@as(Limb, 1) << 63) - 1, @as(Limb, 1) << 63 };
    var q: [2]Limb = undefined;
    var r: [3]Limb = undefined;
    try divRem(std.testing.allocator, &q, &r, 0, &n_arr, &d);
    try std.testing.expectEqualSlices(Limb, &[_]Limb{ max - 1, 0 }, &q);
    try std.testing.expectEqualSlices(Limb, &[_]Limb{ max - 2, 0, (@as(Limb, 1) << 63) + 1 }, &r);

    // Exact division by 1-limb
    const x = [_]Limb{ 0x1122334455667788, 0x99aabbccddeeff00, 0x0123456789abcdef };
    const divisor: Limb = 0x123456789abcdef0;
    var prod: [4]Limb = undefined;
    prod[3] = mul.mulLimb(prod[0..3], &x, divisor);
    var quot: [4]Limb = undefined;
    divExactLimb(&quot, &prod, divisor);
    try std.testing.expectEqualSlices(Limb, &x, quot[0..3]);
    try std.testing.expectEqual(@as(Limb, 0), quot[3]);

    // mpn_divrem with qxn == 0 and qxn == 2 (normalized divisor)
    var np_buf = [_]Limb{ 0x1111111111111111, 0x2222222222222222, 0x9000000000000000 };
    const norm_d = [_]Limb{ 0x3333333333333333, 0x8000000000000000 };
    var q_dr: [4]Limb = undefined;
    const qh0 = try divRemFractional(std.testing.allocator, &q_dr, 0, &np_buf, 3, &norm_d);
    try std.testing.expectEqual(@as(Limb, 1), qh0);

    var np_buf2 = [_]Limb{ 0xfedcba9876543210, 0x0123456789abcdef };
    const norm_d1 = [_]Limb{0x8000000000000001};
    var q_dr2: [3]Limb = undefined;
    const qh1 = try divRemFractional(std.testing.allocator, &q_dr2, 2, &np_buf2, 2, &norm_d1);
    try std.testing.expect(qh1 <= 1);
}

test "Möller-Granlund invertLimb, udiv2by1, divrem1, mod1" {
    const max = std.math.maxInt(Limb);
    const hi_bit: Limb = @as(Limb, 1) << 63;

    const edge_ds = [_]Limb{
        hi_bit,
        hi_bit + 1,
        hi_bit + 2,
        hi_bit + (@as(Limb, 1) << 30),
        hi_bit + 0x00000000b504f333,
        0xaaaaaaaaaaaaaaab,
        0xc000000000000000,
        max - 2,
        max - 1,
        max,
    };

    for (edge_ds) |d| {
        const expected: Limb = @intCast((@as(DoubleLimb, std.math.maxInt(DoubleLimb)) / @as(DoubleLimb, d)) - (@as(DoubleLimb, 1) << 64));
        const got = invertLimb(d);
        try std.testing.expectEqual(expected, got);

        const test_u_hi = [_]Limb{ 0, 1, d / 2, d - 2, d - 1 };
        const test_u_lo = [_]Limb{ 0, 1, hi_bit, max - 1, max };
        for (test_u_hi) |uh| {
            for (test_u_lo) |ul| {
                const qr = div2By1(uh, ul, d, got);
                const full: DoubleLimb = (@as(DoubleLimb, uh) << 64) | ul;
                try std.testing.expectEqual(@as(Limb, @intCast(full / d)), qr.q);
                try std.testing.expectEqual(@as(Limb, @intCast(full % d)), qr.r);
            }
        }
    }

    var prng = std.Random.DefaultPrng.init(0x2011_9876_5432_10ef);
    const rnd = prng.random();
    for (0..2000) |_| {
        const d: Limb = rnd.int(Limb) | hi_bit;
        const expected: Limb = @intCast((@as(DoubleLimb, std.math.maxInt(DoubleLimb)) / @as(DoubleLimb, d)) - (@as(DoubleLimb, 1) << 64));
        const inv = invertLimb(d);
        try std.testing.expectEqual(expected, inv);

        const uh: Limb = rnd.int(Limb) % d;
        const ul: Limb = rnd.int(Limb);
        const qr = div2By1(uh, ul, d, inv);
        const full: DoubleLimb = (@as(DoubleLimb, uh) << 64) | ul;
        try std.testing.expectEqual(@as(Limb, @intCast(full / d)), qr.q);
        try std.testing.expectEqual(@as(Limb, @intCast(full % d)), qr.r);
    }

    // Verify divrem1 (including in-place aliasing & qxn > 0) and mod1 across unnormalized and normalized divisors
    var src: [12]Limb = undefined;
    for (&src) |*v| v.* = rnd.int(Limb);
    const divisors = [_]Limb{ 1, 2, 3, 10, 10_000_000_000_000_000_000, 0x0000123456789abc, hi_bit, hi_bit + 7, max };
    for (divisors) |d| {
        var q_out: [15]Limb = undefined;
        var q_inplace: [12]Limb = src;

        // Reference via u128 division
        var q_ref: [15]Limb = undefined;
        var rem_ref: Limb = 0;
        var i: usize = src.len;
        while (i > 0) {
            i -= 1;
            const num = (@as(DoubleLimb, rem_ref) << 64) | src[i];
            q_ref[3 + i] = @intCast(num / d);
            rem_ref = @intCast(num % d);
        }
        const rem_qxn0_ref = rem_ref;
        var j: usize = 3;
        while (j > 0) {
            j -= 1;
            const num = @as(DoubleLimb, rem_ref) << 64;
            q_ref[j] = @intCast(num / d);
            rem_ref = @intCast(num % d);
        }

        const rem_out = divRemLimb(&q_out, 3, &src, d);
        try std.testing.expectEqual(rem_ref, rem_out);
        try std.testing.expectEqualSlices(Limb, &q_ref, &q_out);

        const rem_ip = divRemLimb(&q_inplace, 0, &q_inplace, d);
        try std.testing.expectEqual(rem_qxn0_ref, rem_ip);
        try std.testing.expectEqualSlices(Limb, q_ref[3..15], &q_inplace);

        const rem_mod = modLimb(&src, d);
        try std.testing.expectEqual(rem_qxn0_ref, rem_mod);
    }
}

test "bdivQ Hensel exact division across basecase, balanced, multi-block, and even divisors" {
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xabcdef0123456789);
    const rnd = prng.random();

    const cases = [_]struct { qn: usize, dn: usize, tz_limbs: usize, tz_bits: u6 }{
        .{ .qn = 1, .dn = 2, .tz_limbs = 0, .tz_bits = 0 },
        .{ .qn = 5, .dn = 5, .tz_limbs = 0, .tz_bits = 0 },
        .{ .qn = 17, .dn = 8, .tz_limbs = 1, .tz_bits = 7 },
        .{ .qn = 32, .dn = 32, .tz_limbs = 0, .tz_bits = 1 },
        .{ .qn = 48, .dn = 48, .tz_limbs = 0, .tz_bits = 0 }, // Case A threshold
        .{ .qn = 64, .dn = 80, .tz_limbs = 2, .tz_bits = 31 }, // Case A even
        .{ .qn = 100, .dn = 100, .tz_limbs = 0, .tz_bits = 0 }, // Case A balanced
        .{ .qn = 150, .dn = 48, .tz_limbs = 0, .tz_bits = 13 }, // Case B multi-block
        .{ .qn = 200, .dn = 64, .tz_limbs = 1, .tz_bits = 63 }, // Case B multi-block + max bit shift
        .{ .qn = 8, .dn = 2, .tz_limbs = 0, .tz_bits = 63 }, // Regression: dn_odd shrinks to 1 while nn_odd > qp.len
    };

    for (cases) |tc| {
        const q_exp = try alloc.alloc(Limb, tc.qn);
        defer alloc.free(q_exp);
        const d = try alloc.alloc(Limb, tc.dn);
        defer alloc.free(d);

        for (q_exp) |*v| v.* = rnd.int(Limb);
        q_exp[tc.qn - 1] |= 1;

        for (d) |*v| v.* = rnd.int(Limb);
        d[tc.dn - 1] |= (@as(Limb, 1) << 62);
        for (0..tc.tz_limbs) |i| {
            if (i < tc.dn - 1) d[i] = 0;
        }
        if (tc.tz_limbs < tc.dn - 1 and tc.tz_bits > 0) {
            d[tc.tz_limbs] = (d[tc.tz_limbs] | 1) << tc.tz_bits;
            if (d[tc.tz_limbs] == 0) d[tc.tz_limbs] = @as(Limb, 1) << tc.tz_bits;
        }

        const prod = try alloc.alloc(Limb, tc.qn + tc.dn);
        defer alloc.free(prod);
        if (tc.qn >= tc.dn) {
            _ = try mul.mul(alloc, prod, q_exp, d);
        } else {
            _ = try mul.mul(alloc, prod, d, q_exp);
        }
        var nn = prod.len;
        while (nn > 0 and prod[nn - 1] == 0) : (nn -= 1) {}

        const q_got = try alloc.alloc(Limb, nn - tc.dn + 1);
        defer alloc.free(q_got);
        const got_len = try exactDivQuotient(alloc, q_got, prod[0..nn], d);
        try std.testing.expectEqual(tc.qn, got_len);
        try std.testing.expectEqualSlices(Limb, q_exp, q_got[0..got_len]);
    }
}

test "divrem2 edge cases, aliasing, and parity with divrem" {
    const max = std.math.maxInt(Limb);
    const hi_bit: Limb = @as(Limb, 1) << 63;

    // 1. nn == 2, qxn == 0: both np < dp and np >= dp
    {
        const d = [_]Limb{ 10, hi_bit + 5 };
        var n_lt = [_]Limb{ 9, hi_bit + 5 };
        var q_dummy: [1]Limb = undefined;
        try std.testing.expectEqual(@as(Limb, 0), divRem2(&q_dummy, 0, &n_lt, 2, &d));
        try std.testing.expectEqualSlices(Limb, &[_]Limb{ 9, hi_bit + 5 }, &n_lt);

        var n_ge = [_]Limb{ 17, hi_bit + 6 };
        try std.testing.expectEqual(@as(Limb, 1), divRem2(&q_dummy, 0, &n_ge, 2, &d));
        try std.testing.expectEqualSlices(Limb, &[_]Limb{ 7, 1 }, &n_ge);
    }

    // 2. r1 == d1 forcing q = max and q = max - 1
    {
        // d = [max, max]; top 2 limbs = [max - 1, max] < d -> r1 == d1
        const d = [_]Limb{ max, max };
        // N = max * d + r with r < d -> deficit = max*B - ((max-1)*B + u_lo) = B - u_lo <= d_full -> q = max
        var n1 = [_]Limb{ 123, max - 1, max };
        var q1: [1]Limb = undefined;
        const qhi1 = divRem2(&q1, 0, &n1, 3, &d);
        try std.testing.expectEqual(@as(Limb, 0), qhi1);
        try std.testing.expectEqual(max, q1[0]);
        var q_ref1: [2]Limb = undefined;
        var ref1 = [_]Limb{ 123, max - 1, max };
        try std.testing.expectEqual(qhi1, try divRemFractional(std.testing.allocator, &q_ref1, 0, &ref1, 3, &d));
        try std.testing.expectEqual(q_ref1[0], q1[0]);
        try std.testing.expectEqualSlices(Limb, ref1[0..2], n1[0..2]);

        // Force deficit > d_full: d = [max, hi_bit], top 2 limbs = [0, hi_bit], u_lo = 0 ->
        // deficit = d0 * B - 0 = (B - 1) * B > d_full = (B/2 + 1)*B - 1 -> q = max - 1
        const d2 = [_]Limb{ max, hi_bit };
        var n2 = [_]Limb{ 0, 0, hi_bit };
        var q2: [1]Limb = undefined;
        const qhi2 = divRem2(&q2, 0, &n2, 3, &d2);
        try std.testing.expectEqual(@as(Limb, 0), qhi2);
        try std.testing.expectEqual(max - 1, q2[0]);
        var q_ref2: [2]Limb = undefined;
        var ref2 = [_]Limb{ 0, 0, hi_bit };
        try std.testing.expectEqual(qhi2, try divRemFractional(std.testing.allocator, &q_ref2, 0, &ref2, 3, &d2));
        try std.testing.expectEqual(q_ref2[0], q2[0]);
        try std.testing.expectEqualSlices(Limb, ref2[0..2], n2[0..2]);
    }

    // 3. r1 < d1 forcing 0, 1, and 2 Knuth corrections with d = [max, hi_bit]
    {
        const d = [_]Limb{ max, hi_bit };
        // r1 = hi_bit - 1, r0 = max, u_lo = 0 => qr.q = max, sub_prod = max^2, rem_hi_lo = d1*B - ... => triggers 2 corrections
        const test_cases = [_][3]Limb{
            .{ 0, 0, 0 },
            .{ 0, max, hi_bit - 1 },
            .{ max, max, hi_bit - 1 },
            .{ 1, 0, hi_bit - 1 },
        };
        for (test_cases) |tc| {
            var n_a = tc;
            var n_b = tc;
            var q_a: [1]Limb = undefined;
            var q_b: [1]Limb = undefined;
            const hi_a = divRem2(&q_a, 0, &n_a, 3, &d);
            const hi_b = try divRemFractional(std.testing.allocator, &q_b, 0, &n_b, 3, &d);
            try std.testing.expectEqual(hi_b, hi_a);
            try std.testing.expectEqual(q_b[0], q_a[0]);
            try std.testing.expectEqualSlices(Limb, n_b[0..2], n_a[0..2]);
        }
    }

    // 4. Exact FLINT mpn_mod/ring.c aliasing pattern: r1p = r + 2, qxn = 0, and qxn = 1..3
    {
        const d = [_]Limb{ 0x123456789abcdef1, hi_bit | 0x0fedcba987654321 };
        const n_orig = [_]Limb{ 0xffffffffffffffff, 0xdeadbeefcafebabe, 0x0123456789abcdef, 0xfedcba9876543210, 0x9988776655443322 };

        var buf = n_orig;
        var ref = n_orig;
        var q_ref: [3]Limb = undefined;
        const hi_ref = try divRemFractional(std.testing.allocator, &q_ref, 0, &ref, ref.len, &d);
        const hi_alias = divRem2(buf[2..].ptr, 0, &buf, buf.len, &d);
        try std.testing.expectEqual(hi_ref, hi_alias);
        try std.testing.expectEqualSlices(Limb, &q_ref, buf[2..5]);
        try std.testing.expectEqualSlices(Limb, ref[0..2], buf[0..2]);

        for ([_]usize{ 1, 2, 3 }) |qx| {
            var buf_qx = n_orig;
            var ref_qx = n_orig;
            var q_out: [6]Limb = undefined;
            var q_ref_out: [6]Limb = undefined;
            const hi_a = divRem2(&q_out, qx, &buf_qx, n_orig.len, &d);
            const hi_b = try divRemFractional(std.testing.allocator, &q_ref_out, qx, &ref_qx, n_orig.len, &d);
            try std.testing.expectEqual(hi_b, hi_a);
            try std.testing.expectEqualSlices(Limb, q_ref_out[0 .. n_orig.len - 2 + qx], q_out[0 .. n_orig.len - 2 + qx]);
            try std.testing.expectEqualSlices(Limb, ref_qx[0..2], buf_qx[0..2]);
        }
    }

    // 5. Randomized parity check against divrem across nn = 2..10 and qxn = 0..3
    var prng = std.Random.DefaultPrng.init(0x5eed20261205);
    const rnd = prng.random();
    var iter: usize = 0;
    while (iter < 100) : (iter += 1) {
        const nn: usize = 2 + (iter % 9);
        const qxn: usize = (iter / 9) % 4;
        const d = [_]Limb{ rnd.int(Limb), rnd.int(Limb) | hi_bit };

        var n_a: [10]Limb = undefined;
        var n_b: [10]Limb = undefined;
        for (0..nn) |k| {
            const v = rnd.int(Limb);
            n_a[k] = v;
            n_b[k] = v;
        }
        var q_a: [12]Limb = undefined;
        var q_b: [12]Limb = undefined;
        const hi_a = divRem2(&q_a, qxn, &n_a, nn, &d);
        const hi_b = try divRemFractional(std.testing.allocator, &q_b, qxn, &n_b, nn, &d);
        const qlen = nn - 2 + qxn;
        try std.testing.expectEqual(hi_b, hi_a);
        try std.testing.expectEqualSlices(Limb, q_b[0..qlen], q_a[0..qlen]);
        try std.testing.expectEqualSlices(Limb, n_b[0..2], n_a[0..2]);
    }
}

test "C ABI downstream division shims (c_mpn_div_q, c_mpn_divexact_1, c_mpn_divrem_2)" {
    if (!builtin.link_libc) return;
    const hi_bit: Limb = @as(Limb, 1) << 63;

    // 1. c_mpn_div_q: quotient matches tdivQr and scratch receives remainder
    const n_arr = [_]Limb{ 0x1122334455667788, 0x99aabbccddeeff00, 0x0fedcba987654321, 0x0011223344556677 };
    const d_arr = [_]Limb{ 0x0123456789abcdef, 0x0000000012345678 };
    var q_shim: [3]Limb = undefined;
    var scratch: [5]Limb = undefined;
    c_mpn_div_q(&q_shim, &n_arr, 4, &d_arr, 2, &scratch);

    var q_ref: [3]Limb = undefined;
    var r_ref: [2]Limb = undefined;
    try divRem(std.testing.allocator, &q_ref, &r_ref, 0, &n_arr, &d_arr);
    try std.testing.expectEqualSlices(Limb, &q_ref, &q_shim);
    try std.testing.expectEqualSlices(Limb, &r_ref, scratch[0..2]);

    // 2. c_mpn_divexact_1: exact division and zero-length guard
    const q_exact = [_]Limb{ 0x2468ace013579bdf, 0xfedcba9876543210 };
    const divisor: Limb = 0x123456789abcdef3;
    var prod_exact: [3]Limb = undefined;
    prod_exact[2] = mul.mulLimb(prod_exact[0..2], &q_exact, divisor);
    var out_exact: [3]Limb = .{ 0, 0, 0 };
    c_mpn_divexact_1(&out_exact, &prod_exact, 3, divisor);
    try std.testing.expectEqualSlices(Limb, &q_exact, out_exact[0..2]);
    try std.testing.expectEqual(@as(Limb, 0), out_exact[2]);

    var untouched = [_]Limb{ 0xdeadbeefcafebabe };
    c_mpn_divexact_1(&untouched, &untouched, 0, divisor);
    try std.testing.expectEqual(@as(Limb, 0xdeadbeefcafebabe), untouched[0]);

    // 3. c_mpn_divrem_2: matches divrem on normalized 2-limb divisor
    const d2 = [_]Limb{ 0x5555555555555555, hi_bit | 0x2222222222222222 };
    var n2 = [_]Limb{ 0x0102030405060708, 0x1122334455667788, 0x99aabbccddeeff00, 0xfedcba9876543210 };
    var n2_ref = n2;
    var q2_shim: [3]Limb = undefined;
    var q2_ref: [3]Limb = undefined;
    const qhi_shim = c_mpn_divrem_2(&q2_shim, 1, &n2, 4, &d2);
    const qhi_ref = try divRemFractional(std.testing.allocator, &q2_ref, 1, &n2_ref, 4, &d2);
    try std.testing.expectEqual(qhi_ref, qhi_shim);
    try std.testing.expectEqualSlices(Limb, &q2_ref, &q2_shim);
    try std.testing.expectEqualSlices(Limb, n2_ref[0..2], n2[0..2]);
}

test "Möller-Granlund invertLimb2 and udiv3by2 exactness across boundaries and 50K random cases" {
    const hi_bit: Limb = @as(Limb, 1) << 63;
    const max: Limb = std.math.maxInt(Limb);

    // 1. Boundary divisors: B/2, B/2+1, max-1, max with d0 in {0, 1, max-1, max}
    const d1_vals = [_]Limb{ hi_bit, hi_bit + 1, hi_bit | 0x5555555555555555, max - 1, max };
    const d0_vals = [_]Limb{ 0, 1, 2, hi_bit, max - 1, max };
    const b3_m1: u192 = std.math.maxInt(u192);

    for (d1_vals) |d1| {
        for (d0_vals) |d0| {
            const d_full: u192 = (@as(u192, d1) << 64) | d0;
            const v = invertTwoLimbs(d1, d0);
            const expected_v: u192 = (b3_m1 / d_full) - (@as(u192, 1) << 64);
            try std.testing.expectEqual(@as(Limb, @intCast(expected_v)), v);

            // Corner u values: (0,0,0), (0,0,max), (d1-1, max, max), (d1, d0-1, max) when d0>0
            const corners = [_][3]Limb{
                .{ 0, 0, 0 },
                .{ 0, 0, max },
                .{ d1 - 1, max, 0 },
                .{ d1 - 1, max, max },
                .{ d1, if (d0 > 0) d0 - 1 else 0, max },
                .{ d1, if (d0 > 0) d0 - 1 else 0, 0 },
            };
            for (corners) |u_arr| {
                if (u_arr[0] == d1 and d0 == 0) continue;
                const qr = div3By2(u_arr[0], u_arr[1], u_arr[2], d1, d0, v);
                const num_192: u192 = (@as(u192, u_arr[0]) << 128) | (@as(u192, u_arr[1]) << 64) | u_arr[2];
                const rem_192: u192 = (@as(u192, qr.r1) << 64) | qr.r0;
                try std.testing.expect(rem_192 < d_full);
                try std.testing.expectEqual(num_192, @as(u192, qr.q) * d_full + rem_192);
            }
        }
    }

    // 2. 50K randomized 3-by-2 trials including near-boundary (n2 == d1) and random divisors
    var prng = std.Random.DefaultPrng.init(0x3141592653589793);
    const rnd = prng.random();
    for (0..50_000) |t| {
        const d1: Limb = rnd.int(Limb) | hi_bit;
        const d0: Limb = rnd.int(Limb);
        const d_full: u192 = (@as(u192, d1) << 64) | d0;
        const v = invertTwoLimbs(d1, d0);
        try std.testing.expectEqual(@as(Limb, @intCast((b3_m1 / d_full) - (@as(u192, 1) << 64))), v);

        var n2: Limb = undefined;
        var n1: Limb = undefined;
        if ((t & 7) == 0 and d0 > 0) {
            n2 = d1;
            n1 = rnd.uintLessThan(Limb, d0);
        } else {
            n2 = rnd.uintLessThan(Limb, d1);
            n1 = rnd.int(Limb);
        }
        const n0: Limb = rnd.int(Limb);
        const qr = div3By2(n2, n1, n0, d1, d0, v);
        const num_192: u192 = (@as(u192, n2) << 128) | (@as(u192, n1) << 64) | n0;
        const rem_192: u192 = (@as(u192, qr.r1) << 64) | qr.r0;
        try std.testing.expect(rem_192 < d_full);
        try std.testing.expectEqual(num_192, @as(u192, qr.q) * d_full + rem_192);
    }

    // 3. Exercise divBasecaseNorm rare (uj2 == d1 and uj1 == d0) equality path and add-back path
    {
        const d_norm = [_]Limb{ max, max, hi_bit };
        var u_buf = [_]Limb{ 0, 0, max, hi_bit, 0 }; // (u[3],u[2]) == (d1,d0) on first step? Set u[4] < hi_bit:
        u_buf = [_]Limb{ 0, 0, 0, max, hi_bit - 1 };
        var q_buf = [_]Limb{ 0, 0 };
        divBasecaseNormalized(&q_buf, &u_buf, &d_norm);
        // Verify u_orig == q * d + r
        const orig = [_]Limb{ 0, 0, 0, max, hi_bit - 1 };
        var prod: [5]Limb = .{ 0, 0, 0, 0, 0 };
        _ = mul.mulBasecase(&prod, &d_norm, &q_buf);
        const c = add_sub.add(&prod, &prod, u_buf[0..3]);
        try std.testing.expectEqual(@as(Limb, 0), c);
        try std.testing.expectEqualSlices(Limb, &orig, &prod);

        // Exact (uj2 == d1 and uj1 == d0) on step j=0 via u[0..4] = {0, 0, d0, d1}
        const d_eq = [_]Limb{ max, 5, hi_bit };
        var u_eq = [_]Limb{ 0, 0, 5, hi_bit };
        var q_eq = [_]Limb{0};
        // Note: u_eq[3] == hi_bit == d1, u_eq[2] == 5 == d0 (valid since u_eq[0..3] < d_eq * B)
        divBasecaseNormalized(&q_eq, &u_eq, &d_eq);
        var prod_eq: [4]Limb = .{ 0, 0, 0, 0 };
        prod_eq[3] = mul.mulLimb(prod_eq[0..3], &d_eq, q_eq[0]);
        const c_eq = add_sub.add(&prod_eq, &prod_eq, u_eq[0..3]);
        try std.testing.expectEqual(@as(Limb, 0), c_eq);
        try std.testing.expectEqualSlices(Limb, &[_]Limb{ 0, 0, 5, hi_bit }, &prod_eq);
    }
}

test "divQuotientNormalizedApprox matches exact divBasecaseNormalized within 1 ULP" {
    const alloc = std.testing.allocator;
    const max = std.math.maxInt(Limb);
    const hi_bit: Limb = @as(Limb, 1) << 63;
    var prng = std.Random.DefaultPrng.init(0x3141592653589793);
    const rnd = prng.random();

    const shapes = [_][2]usize{ .{ 4, 4 }, .{ 6, 6 }, .{ 8, 12 }, .{ 16, 16 }, .{ 33, 32 } };
    for (shapes) |sh| {
        const dn = sh[0];
        const qn = sh[1];
        const d = try alloc.alloc(Limb, dn);
        defer alloc.free(d);
        const u_orig = try alloc.alloc(Limb, dn + qn);
        defer alloc.free(u_orig);
        const u_exact = try alloc.alloc(Limb, dn + qn);
        defer alloc.free(u_exact);
        const u_approx = try alloc.alloc(Limb, dn + qn);
        defer alloc.free(u_approx);
        const q_exact = try alloc.alloc(Limb, qn);
        defer alloc.free(q_exact);
        const q_approx = try alloc.alloc(Limb, qn);
        defer alloc.free(q_approx);

        // Case 1: random normalized inputs
        for (d) |*v| v.* = rnd.int(Limb);
        d[dn - 1] |= hi_bit;
        for (u_orig) |*v| v.* = rnd.int(Limb);
        u_orig[dn + qn - 1] = rnd.int(Limb) % d[dn - 1];
        @memcpy(u_exact, u_orig);
        @memcpy(u_approx, u_orig);
        divBasecaseNormalized(q_exact, u_exact, d);
        divQuotientNormalizedApprox(q_approx, u_approx, d);
        var diff = try alloc.alloc(Limb, qn);
        defer alloc.free(diff);
        if (shift_bit.compare(q_approx, q_exact) >= 0) {
            _ = add_sub.subEqual(diff, q_approx, q_exact);
        } else {
            _ = add_sub.subEqual(diff, q_exact, q_approx);
        }
        try std.testing.expect(diff[0] <= 1);
        for (diff[1..]) |w| try std.testing.expectEqual(@as(Limb, 0), w);

        // Case 2: adversarial near-equal top limbs (triggers truncated-divisor carry & uj2 == d1 branches)
        @memset(d, max);
        d[dn - 1] = hi_bit;
        d[dn - 2] = 0;
        @memset(u_orig, max);
        u_orig[dn + qn - 1] = hi_bit - 1;
        @memcpy(u_exact, u_orig);
        @memcpy(u_approx, u_orig);
        divBasecaseNormalized(q_exact, u_exact, d);
        divQuotientNormalizedApprox(q_approx, u_approx, d);
        if (shift_bit.compare(q_approx, q_exact) >= 0) {
            _ = add_sub.subEqual(diff, q_approx, q_exact);
        } else {
            _ = add_sub.subEqual(diff, q_exact, q_approx);
        }
        try std.testing.expect(diff[0] <= 2);
        for (diff[1..]) |w| try std.testing.expectEqual(@as(Limb, 0), w);
    }
}

test "divRemTwoLimbs streaming fast path exactness across normalized/unnormalized shifts and sizes" {
    const alloc = std.testing.allocator;
    const max = std.math.maxInt(Limb);
    const hi_bit: Limb = @as(Limb, 1) << 63;
    var prng = std.Random.DefaultPrng.init(0x2b4d6f8a0c1e3579);
    const rnd = prng.random();

    const sizes = [_]usize{ 2, 3, 4, 9, 64, 256 };
    const divisors = [_][2]Limb{
        .{ 0, 1 }, // shift = 63
        .{ max, 1 }, // shift = 63, carry into d1
        .{ 1, hi_bit }, // shift = 0
        .{ max, max }, // shift = 0, max
        .{ 0x123456789abcdef1, 0x0000000000004001 }, // mid shift
        .{ 0xfedcba9876543210, 0x4000000000000001 }, // shift = 1 (bench_div_shape pattern)
    };
    for (sizes) |nn| {
        const np = try alloc.alloc(Limb, nn);
        defer alloc.free(np);
        const qp = try alloc.alloc(Limb, nn - 1);
        defer alloc.free(qp);
        const prod = try alloc.alloc(Limb, nn + 1);
        defer alloc.free(prod);
        var rp: [2]Limb = undefined;

        for (divisors) |d| {
            for (0..3) |pat| {
                if (pat == 0) {
                    @memset(np, max);
                } else if (pat == 1) {
                    @memset(np, 0);
                    np[nn - 1] = d[1];
                    np[nn - 2] = d[0];
                } else {
                    for (np) |*v| v.* = rnd.int(Limb);
                }
                try divRem(alloc, qp.ptr, &rp, 0, np, &d);
                // Verify rp < d and qp * d + rp == np
                try std.testing.expect(shift_bit.compare(&rp, &d) < 0);
                if (qp.len >= 2) {
                    _ = mul.mulBasecase(prod, qp, &d);
                } else {
                    _ = mul.mulBasecase(prod, &d, qp);
                }
                const c = add_sub.add(prod[0..nn], prod[0..nn], &rp);
                try std.testing.expectEqual(@as(Limb, 0), c);
                try std.testing.expectEqual(@as(Limb, 0), prod[nn]);
                try std.testing.expectEqualSlices(Limb, np, prod[0..nn]);
            }
        }
    }
}
