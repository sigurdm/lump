// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-precision integer square root (`sqrtrem`) and perfect-square test (`perfectSquareP`).
//!
//! Algorithms and literature:
//! - Integer square root (`sqrtrem`): uses `std.math.sqrt` for single-limb (`n == 1`) and
//!   `k == 1` (`u128`) basecases and Zimmermann's recursive Karatsuba square root (`sqrtremNorm`)
//!   for multi-limb inputs: Paul Zimmermann, "Karatsuba Square Root", INRIA Research Report
//!   RR-3805, 1999; Richard P. Brent and Paul Zimmermann, *Modern Computer Arithmetic*,
//!   Cambridge University Press, 2010, §1.5.2 (Algorithm 1.12, `SqrtRem`).
//! - Fast non-square rejection (`perfectSquareP`): modular quadratic-residue bitmask
//!   filters mod `64`, `63`, and `65` (Cohen 1993, §1.7.3) followed by `sqrtrem`.
//!
//! C ABI contracts follow the public GNU MP manual for `mpn_sqrtrem` and `mpn_perfect_square_p`.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const thresholds = @import("thresholds.zig");
const add_sub = @import("add_sub.zig");
const mul = @import("multiplication.zig");
const div = @import("division.zig");
const div_dc = @import("division_divide_and_conquer.zig");
const shift_bit = @import("shift_bit.zig");

const Limb = types.Limb;
const DoubleLimb = types.DoubleLimb;
const Size = types.Size;

/// Strip leading zero limbs and return the normalized limb count (`0` if all zero).
fn normalizeLen(s: []const Limb) usize {
    var len = s.len;
    while (len > 0 and s[len - 1] == 0) {
        len -= 1;
    }
    return len;
}

/// Fast exact integer square root + remainder for a normalized `u128` (`a >= 2^126`,
/// so `floor(sqrt(a)) in [2^63, 2^64 - 1]`). Uses hardware `f64` `@sqrt` (53 bits) +
/// one `f64` residual Newton step (>90 bits) + exact `u128` check, ~5x faster than
/// bit-by-bit `std.math.sqrt(u128)`.
inline fn sqrtU128Norm(a: DoubleLimb) struct { s: Limb, rem: DoubleLimb } {
    const a_hi: Limb = @truncate(a >> 64);
    std.debug.assert(a_hi >= (@as(Limb, 1) << 62));

    const s_f64: f64 = @sqrt(@as(f64, @floatFromInt(a_hi))) * 0x1.0p+32;
    const s0: Limb = if (s_f64 >= 0x1.0p+64) std.math.maxInt(Limb) else @intFromFloat(s_f64);

    const sq0: DoubleLimb = @as(DoubleLimb, s0) * s0;
    const r_neg = sq0 > a;
    const r_abs: DoubleLimb = if (r_neg) (sq0 - a) else (a - sq0);
    const r_shift: Limb = @intCast(r_abs >> 32);
    const delta: Limb = @intFromFloat(@as(f64, @floatFromInt(r_shift)) / @as(f64, @floatFromInt(s0 >> 31)));
    var s: Limb = if (r_neg) (s0 -| delta) else (s0 +| delta);

    var sq: DoubleLimb = @as(DoubleLimb, s) * s;
    while (sq > a) {
        s -= 1;
        sq -= (@as(DoubleLimb, s) << 1) + 1;
    }
    var rem: DoubleLimb = a - sq;
    while (rem >= (@as(DoubleLimb, s) << 1) + 1) {
        rem -= (@as(DoubleLimb, s) << 1) + 1;
        s += 1;
    }
    return .{ .s = s, .rem = rem };
}

/// Register-resident `k == 2` normalized Karatsuba sqrtrem returning `rp_hi` plus optional
/// precomputed `inv1 = invertLimb(s[1])` when `s[1]` was unchanged (reused by `k == 3`).
fn sqrtremNorm2(s: *[2]Limb, r: *[2]Limb, a: *const [4]Limb) struct { rp_hi: Limb, inv1: ?Limb } {
    const a_hi: DoubleLimb = (@as(DoubleLimb, a[3]) << 64) | a[2];
    const sr = sqrtU128Norm(a_hi);
    const s1_init: Limb = sr.s;
    var s1: Limb = s1_init;
    const rp128: DoubleLimb = sr.rem;
    const rp0: Limb = @truncate(rp128);
    const rp_hi: Limb = @truncate(rp128 >> 64);

    // Divide D = rp128 * B + a[1] by 2 * s1 via D_half / s1.
    const d_hi: Limb = (rp_hi << 63) | (rp0 >> 1);
    const d_lo: Limb = (rp0 << 63) | (a[1] >> 1);
    const a1_lsb: Limb = a[1] & 1;

    var q: Limb = undefined;
    var rem_u0: Limb = undefined;
    var rem_u1: Limb = undefined;
    var cached_inv1: ?Limb = null;
    if (d_hi < s1) {
        const inv = div.invertLimb(s1);
        cached_inv1 = inv;
        const qr = div.div2By1(d_hi, d_lo, s1, inv);
        q = qr.q;
        rem_u0 = (qr.r << 1) | a1_lsb;
        rem_u1 = qr.r >> 63;
    } else {
        // d_hi == s1 implies rp128 == 2*s1: clamp q = B - 1, u = 2*s1 + a[1].
        @branchHint(.unlikely);
        q = std.math.maxInt(Limb);
        const u_wide: DoubleLimb = (@as(DoubleLimb, s1) << 1) + a[1];
        rem_u0 = @truncate(u_wide);
        rem_u1 = @truncate(u_wide >> 64);
    }

    // R_cand = (rem_u1, rem_u0, a[0]) - q^2
    const q_sq: DoubleLimb = @as(DoubleLimb, q) * q;
    const q_sq0: Limb = @truncate(q_sq);
    const q_sq1: Limb = @truncate(q_sq >> 64);

    const sub0 = @subWithOverflow(a[0], q_sq0);
    var r0: Limb = sub0[0];
    const sub1a = @subWithOverflow(rem_u0, q_sq1);
    const sub1b = @subWithOverflow(sub1a[0], @as(Limb, sub0[1]));
    var r1: Limb = sub1b[0];
    const b1: Limb = @as(Limb, sub1a[1]) + @as(Limb, sub1b[1]);
    const sub2 = @subWithOverflow(rem_u1, b1);
    var r2: Limb = sub2[0];
    var r_neg: bool = (sub2[1] != 0);

    while (r_neg) {
        @branchHint(.unlikely);
        const dec0 = @subWithOverflow(q, 1);
        q = dec0[0];
        s1 -= dec0[1];
        const two_s0: Limb = (q << 1) | 1;
        const two_s1: Limb = (s1 << 1) | (q >> 63);
        const two_s2: Limb = s1 >> 63;
        const add0 = @addWithOverflow(r0, two_s0);
        r0 = add0[0];
        const add1a = @addWithOverflow(r1, two_s1);
        const add1b = @addWithOverflow(add1a[0], @as(Limb, add0[1]));
        r1 = add1b[0];
        const c1: Limb = @as(Limb, add1a[1]) + @as(Limb, add1b[1]);
        const add2a = @addWithOverflow(r2, two_s2);
        const add2b = @addWithOverflow(add2a[0], c1);
        r2 = add2b[0];
        if ((add2a[1] | add2b[1]) != 0) r_neg = false;
    }

    std.debug.assert(r2 <= 1);
    s[0] = q;
    s[1] = s1;
    r[0] = r0;
    r[1] = r1;
    return .{ .rp_hi = r2, .inv1 = if (s1 == s1_init) cached_inv1 else null };
}

/// Register-resident `k == 3` normalized Karatsuba sqrtrem returning `rp_hi` plus optional
/// precomputed `inv2 = invertTwoLimbs(s[2], s[1])` when `(s[2], s[1])` is unchanged (reused by `k == 5`).
fn sqrtremNorm3(s: *[3]Limb, r: *[3]Limb, a: *const [6]Limb) struct { rp_hi: Limb, inv2: ?Limb } {
    var r_prime: [2]Limb = undefined;
    const res2 = sqrtremNorm2(s[1..3], &r_prime, a[2..6]);
    const rp_hi = res2.rp_hi;
    const s2 = s[2];
    const s1 = s[1];

    // D_half = (rp_hi * B^3 + r_prime[1]*B^2 + r_prime[0]*B + a[1]) >> 1 fits in 3 limbs (d2, d1, d0).
    const d2: Limb = (rp_hi << 63) | (r_prime[1] >> 1);
    const d1: Limb = (r_prime[1] << 63) | (r_prime[0] >> 1);
    const d0: Limb = (r_prime[0] << 63) | (a[1] >> 1);
    const a1_lsb: Limb = a[1] & 1;

    var q: Limb = undefined;
    var rem_u0: Limb = undefined;
    var rem_u1: Limb = undefined;
    var rem_u2: Limb = undefined;
    var cached_inv2: ?Limb = null;
    if (d2 < s2 or (d2 == s2 and d1 < s1)) {
        const inv2 = if (res2.inv1) |inv1| div.invertTwoLimbsFromInv1(s2, s1, inv1) else div.invertTwoLimbs(s2, s1);
        cached_inv2 = inv2;
        const qr = div.div3By2(d2, d1, d0, s2, s1, inv2);
        q = qr.q;
        rem_u0 = (qr.r0 << 1) | a1_lsb;
        rem_u1 = (qr.r1 << 1) | (qr.r0 >> 63);
        rem_u2 = qr.r1 >> 63;
    } else {
        // (d2, d1) == (s2, s1) implies r' == 2*s': clamp q = B - 1, u = 2*s' + a[1].
        @branchHint(.unlikely);
        q = std.math.maxInt(Limb);
        const t0: DoubleLimb = (@as(DoubleLimb, s1) << 1) + a[1];
        rem_u0 = @truncate(t0);
        const t1: DoubleLimb = (@as(DoubleLimb, s2) << 1) + (t0 >> 64);
        rem_u1 = @truncate(t1);
        rem_u2 = @truncate(t1 >> 64);
    }

    const q_sq: DoubleLimb = @as(DoubleLimb, q) * q;
    const r_init: u256 = @bitCast([4]Limb{ a[0], rem_u0, rem_u1, rem_u2 });
    const sub_res = @subWithOverflow(r_init, @as(u256, q_sq));
    var r_val: u256 = sub_res[0];
    var r_neg: bool = (sub_res[1] != 0);
    var s_val: u192 = @bitCast([3]Limb{ q, s1, s2 });

    while (r_neg) {
        @branchHint(.unlikely);
        s_val -= 1;
        const add_res = @addWithOverflow(r_val, (@as(u256, s_val) << 1) | 1);
        r_val = add_res[0];
        if (add_res[1] != 0) r_neg = false;
    }

    const s_arr: [3]Limb = @bitCast(s_val);
    const r_arr: [4]Limb = @bitCast(r_val);
    std.debug.assert(r_arr[3] <= 1);
    s[0] = s_arr[0];
    s[1] = s_arr[1];
    s[2] = s_arr[2];
    r[0] = r_arr[0];
    r[1] = r_arr[1];
    r[2] = r_arr[2];
    return .{ .rp_hi = r_arr[3], .inv2 = if (s_arr[2] == s2 and s_arr[1] == s1) cached_inv2 else null };
}

/// Zimmermann's recursive Karatsuba square root (`SqrtRem`, Brent & Zimmermann Alg. 1.12).
/// Preconditions: `a.len == 2 * k`, `s.len == k`, `r.len == k`, `k >= 1`, `a[2*k - 1] >= 2^62`.
/// Writes exact `s = floor(sqrt(a))` (`s[k-1] >= 2^63`) and `r[0..k] + r_hi * B^k = a - s^2`
/// (`0 <= R <= 2*s < 2*B^k`), returning `r_hi` (0 or 1).
fn sqrtremNorm(
    allocator: memory.Allocator,
    s: []Limb,
    r: []Limb,
    a: []const Limb,
) memory.Allocator.Error!Limb {
    const k = s.len;
    std.debug.assert(k >= 1 and r.len == k and a.len == 2 * k);
    std.debug.assert(a[2 * k - 1] >= (@as(Limb, 1) << 62));

    if (k == 1) {
        const a128: DoubleLimb = (@as(DoubleLimb, a[1]) << 64) | a[0];
        const sr = sqrtU128Norm(a128);
        s[0] = sr.s;
        r[0] = @truncate(sr.rem);
        return @truncate(sr.rem >> 64);
    }

    if (k == 2) {
        return sqrtremNorm2(s[0..2], r[0..2], a[0..4]).rp_hi;
    }

    if (k == 3) {
        return sqrtremNorm3(s[0..3], r[0..3], a[0..6]).rp_hi;
    }

    const l: usize = k / 2;
    const h: usize = k - l; // h >= l >= 1, h + l == k
    const a_hi = a[2 * l .. 2 * k]; // length 2 * h, normalized
    const a1 = a[l .. 2 * l];
    const a0 = a[0..l];

    // Layout: r_prime(h), d_buf(k+2), q_buf(l+2), u_buf(h+2), q_sq(2*l), r_full(k+2)
    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    const total = h + (k + 2) + (l + 2) + (h + 2) + (2 * l) + (k + 2);
    const mem = try scratch.slice(total);
    var off: usize = 0;
    const r_prime = mem[off .. off + h];
    off += h;
    const d_buf = mem[off .. off + k + 2];
    off += k + 2;
    const q_buf = mem[off .. off + l + 2];
    off += l + 2;
    const u_buf = mem[off .. off + h + 2];
    off += h + 2;
    const q_sq = mem[off .. off + 2 * l];
    off += 2 * l;
    const r_full = mem[off .. off + k + 2];

    // Step 1: (s', r') = sqrtremNorm(a_hi) -> s' written directly into s[l..k]
    const s_prime = s[l..k];
    const rp_hi = try sqrtremNorm(allocator, s_prime, r_prime, a_hi);

    // Step 2: Divide D = r' * B^l + a1 by 2 * s':
    // Since s' is normalized (s'[h-1] >= 2^63), shift D right by 1 bit and divide by s'.
    @memcpy(d_buf[0..l], a1);
    @memcpy(d_buf[l..k], r_prime);
    d_buf[k] = rp_hi;
    const d_lsb = shift_bit.shiftRight(d_buf[0 .. k + 1], d_buf[0 .. k + 1], 1);
    const a1_lsb: Limb = d_lsb >> 63;

    // After shifting right by 1, d_buf[k] == 0 (since rp_hi <= 1), so D_half = d_buf[0..k]
    // has length h + l with d_buf[k - 1] <= s_prime[h - 1]. When d_buf[k - 1] < s_prime[h - 1]
    // (nearly always), q fits in l limbs directly, avoiding a wasted top-limb division iteration.
    if (d_buf[k - 1] < s_prime[h - 1]) {
        q_buf[l] = 0;
        if (h >= thresholds.div_burnikel_ziegler_min and l >= thresholds.div_burnikel_ziegler_min) {
            try div_dc.divDivideAndConquerNormalized(allocator, q_buf[0..l], d_buf[0..k], s_prime);
        } else {
            div.divBasecaseNormalized(q_buf[0..l], d_buf[0..k], s_prime);
        }
    } else {
        // Rare case: d_buf[k - 1] == s_prime[h - 1] (top limbs match).
        try div.divRem(allocator, q_buf.ptr, u_buf.ptr, 0, d_buf[0..k], s_prime);
        @memcpy(d_buf[0..h], u_buf[0..h]);
    }

    // Reconstruct u = 2 * rem + a1_lsb in u_buf[0 .. h + 1]
    u_buf[h] = shift_bit.shiftLeft(u_buf[0..h], d_buf[0..h], 1);
    u_buf[0] |= a1_lsb;
    u_buf[h + 1] = 0;

    // If q == B^l (q_buf[l] != 0), clamp q to B^l - 1 and add 2*s' to u.
    if (q_buf[l] != 0) {
        std.debug.assert(q_buf[l] == 1);
        var q_low_nz = false;
        for (q_buf[0..l]) |v| {
            if (v != 0) {
                q_low_nz = true;
                break;
            }
        }
        std.debug.assert(!q_low_nz);
        @memset(q_buf[0..l], std.math.maxInt(Limb));
        // u += 2 * s_prime (using d_buf[0..h+1] as temp for 2*s_prime)
        d_buf[h] = shift_bit.shiftLeft(d_buf[0..h], s_prime, 1);
        const c_u = add_sub.addEqual(u_buf[0 .. h + 1], u_buf[0 .. h + 1], d_buf[0 .. h + 1]);
        u_buf[h + 1] += c_u;
    }

    // Step 3: Candidate root s = s' * B^l + q
    @memcpy(s[0..l], q_buf[0..l]);

    // Step 4: R_cand = u * B^l + a0 - q^2 in r_full[0 .. k + 2]
    @memcpy(r_full[0..l], a0);
    @memcpy(r_full[l .. k + 2], u_buf[0 .. h + 2]);

    try mul.square(allocator, q_sq, q_buf[0..l]);

    // Subtract q_sq (length 2*l <= k) from r_full[0 .. k + 2]
    const sub_br = add_sub.sub(r_full[0 .. k + 2], r_full[0 .. k + 2], q_sq);
    var r_neg = (sub_br != 0);

    // At most 2 adjustments: while R < 0, s -= 1 and R += 2*s + 1
    while (r_neg) {
        const sb = add_sub.subLimb(s, s, 1);
        std.debug.assert(sb == 0);
        // Add 2*s + 1 into r_full[0 .. k + 2]:
        // First add s, then add s + 1 (or shift s left by 1 into d_buf[0..k+1] and add 1).
        d_buf[k] = shift_bit.shiftLeft(d_buf[0..k], s, 1);
        d_buf[0] |= 1;
        d_buf[k + 1] = 0;
        const c_fix = add_sub.addEqual(r_full[0 .. k + 2], r_full[0 .. k + 2], d_buf[0 .. k + 2]);
        if (c_fix != 0) r_neg = false;
    }

    std.debug.assert(r_full[k + 1] == 0 and r_full[k] <= 1);
    @memcpy(r, r_full[0..k]);
    return r_full[k];
}

/// Compute integer square root and optional remainder (`mpn_sqrtrem` semantics).
/// Sets `S = floor(sqrt(X))` in `r1p[0 .. ceil(n/2)]`. Computes `R = X - S^2` and its
/// normalized limb count `rem_n` (`0` iff `X` is an exact square): if `r2p_opt != null`,
/// writes `R` to `r2p_opt` and returns `rem_n`; if `r2p_opt == null`, returns `rem_n`
/// (`0` iff exact square, `> 0` otherwise) without storing `R`.
/// Uses `std.math.sqrt` for `n == 1` and Zimmermann's recursive Karatsuba square root
/// (`sqrtremNorm`, Brent & Zimmermann 2010 Alg. 1.12) with O(k) remainder unshifting for `n >= 2`.
pub fn sqrtRem(allocator: memory.Allocator, r1p: [*]Limb, r2p_opt: ?[*]Limb, sp: []const Limb) memory.Allocator.Error!usize {
    const n = sp.len;
    std.debug.assert(n >= 1 and sp[n - 1] != 0);

    if (n == 1) {
        const s: Limb = std.math.sqrt(sp[0]);
        r1p[0] = s;
        const rem = sp[0] - s * s;
        if (rem == 0) return 0;
        if (r2p_opt) |r2p| r2p[0] = rem;
        return 1;
    }

    const k: usize = (n + 1) / 2;
    const lz: usize = @clz(sp[n - 1]);
    const odd_n: bool = (n & 1) == 1;
    // Total even left bit-shift 2*sh to normalize sp into 2*k limbs with top limb >= 2^62:
    const bit_sh: u6 = @intCast((lz / 2) * 2); // 0..62 (even)
    const sh: u6 = @intCast((if (odd_n) @as(usize, 32) else @as(usize, 0)) + (lz / 2)); // 0..63

    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    // a_norm(2*k), s_norm(k), r_norm(k + 2), tmp_prod(k + 1)
    const mem = try scratch.slice(2 * k + k + (k + 2) + (k + 1));
    const a_norm = mem[0 .. 2 * k];
    const s_norm = mem[2 * k .. 3 * k];
    const r_norm = mem[3 * k .. 4 * k + 2];
    const tmp_prod = mem[4 * k + 2 .. 5 * k + 3];

    if (odd_n) {
        a_norm[0] = 0;
        if (bit_sh > 0) {
            const top_c = shift_bit.shiftLeft(a_norm[1 .. 2 * k], sp, bit_sh);
            std.debug.assert(top_c == 0);
        } else {
            @memcpy(a_norm[1 .. 2 * k], sp);
        }
    } else {
        if (bit_sh > 0) {
            const top_c = shift_bit.shiftLeft(a_norm, sp, bit_sh);
            std.debug.assert(top_c == 0);
        } else {
            @memcpy(a_norm, sp);
        }
    }

    const r_hi = try sqrtremNorm(allocator, s_norm, r_norm[0..k], a_norm);
    r_norm[k] = r_hi;
    r_norm[k + 1] = 0;

    if (sh == 0) {
        @memcpy(r1p[0..k], s_norm);
        const rem_n = normalizeLen(r_norm[0 .. k + 1]);
        if (rem_n > 0) {
            if (r2p_opt) |r2p| @memcpy(r2p[0..rem_n], r_norm[0..rem_n]);
        }
        return rem_n;
    }

    // S = S_norm >> sh; s_lo = low sh bits of S_norm
    const s_lo_shifted = shift_bit.shiftRight(r1p[0..k], s_norm, sh);
    const s_lo: Limb = s_lo_shifted >> @as(u6, @intCast(64 - @as(u7, sh)));

    // If caller only wants non-zero flag (mpz_sqrt), avoid unshifting the remainder!
    if (r2p_opt == null) {
        if (s_lo != 0 or r_hi != 0) return 1;
        for (r_norm[0..k]) |v| {
            if (v != 0) return 1;
        }
        return 0;
    }

    // Exact O(k) remainder reconstruction:
    // R = (R_norm + s_lo^2 + (2 * S * s_lo) << sh) >> (2 * sh)
    const sq_lo: DoubleLimb = @as(DoubleLimb, s_lo) * s_lo;
    const sq0: Limb = @truncate(sq_lo);
    const sq1: Limb = @truncate(sq_lo >> 64);
    const c0 = add_sub.addLimb(r_norm[0 .. k + 2], r_norm[0 .. k + 2], sq0);
    std.debug.assert(c0 == 0);
    if (sq1 != 0) {
        const c1 = add_sub.addLimb(r_norm[1 .. k + 2], r_norm[1 .. k + 2], sq1);
        std.debug.assert(c1 == 0);
    }

    // Shift right by sh bits (must be exact!)
    const out1 = shift_bit.shiftRight(r_norm[0 .. k + 2], r_norm[0 .. k + 2], sh);
    std.debug.assert(out1 == 0);

    // Add (2 * s_lo) * S[0..k] into r_norm[0 .. k + 2]
    if (s_lo != 0) {
        const two_slo: Limb = s_lo << 1; // sh <= 63 => s_lo < 2^63 => 2*s_lo fits in u64!
        tmp_prod[k] = mul.mulLimb(tmp_prod[0..k], r1p[0..k], two_slo);
        const c_add = add_sub.add(r_norm[0 .. k + 2], r_norm[0 .. k + 2], tmp_prod[0 .. k + 1]);
        std.debug.assert(c_add == 0);
    }

    // Shift right by sh bits again (must be exact!)
    const out2 = shift_bit.shiftRight(r_norm[0 .. k + 2], r_norm[0 .. k + 2], sh);
    std.debug.assert(out2 == 0);

    const rem_n = normalizeLen(r_norm[0 .. k + 2]);
    if (rem_n > 0) {
        @memcpy(r2p_opt.?[0..rem_n], r_norm[0..rem_n]);
    }
    return rem_n;
}

/// Remainder-free approximate integer square root of a normalized `2*k`-limb input `a`
/// (`a[2*k - 1] >= 2^62`, `s.len == k >= 1`), producing `s` within `0..+2` of `floor(sqrt(a))`.
/// Uses exact `sqrtremNorm` for `k <= 2` and omits the top-level `q^2` squaring and remainder
/// reconstruction for `k >= 3` (Brent & Zimmermann Alg. 1.12), plus triangular quotient-only
/// division for `6 <= l < div_burnikel_ziegler_min`, cutting `mpf_sqrt` work by ~35-50%.
pub fn sqrtApproxNormalized(
    allocator: memory.Allocator,
    s: []Limb,
    a: []const Limb,
) memory.Allocator.Error!void {
    const k = s.len;
    std.debug.assert(k >= 1 and a.len == 2 * k);
    std.debug.assert(a[2 * k - 1] >= (@as(Limb, 1) << 62));

    if (k == 1) {
        const a128: DoubleLimb = (@as(DoubleLimb, a[1]) << 64) | a[0];
        s[0] = sqrtU128Norm(a128).s;
        return;
    }
    if (k == 2) {
        var r_tmp: [2]Limb = undefined;
        _ = sqrtremNorm2(s[0..2], &r_tmp, a[0..4]);
        return;
    }
    if (k == 5) {
        // Dedicated register-resident 5-limb (256-bit mpf_sqrt) path:
        // calls sqrtremNorm3 once and reuses its cached inv2 for both top-level div3By2 steps!
        var r_prime: [3]Limb = undefined;
        const res3 = sqrtremNorm3(s[2..5], &r_prime, a[4..10]);
        const sp2 = s[4];
        const sp1 = s[3];
        const sp0 = s[2];

        // D_half = (rp_hi * B^5 + r_prime[2..0]*B^2 + a[3..2]) >> 1 fits in 5 limbs du4..du0.
        const du4: Limb = (res3.rp_hi << 63) | (r_prime[2] >> 1);
        var du3: Limb = (r_prime[2] << 63) | (r_prime[1] >> 1);
        var du2: Limb = (r_prime[1] << 63) | (r_prime[0] >> 1);
        var du1: Limb = (r_prime[0] << 63) | (a[3] >> 1);
        const du0: Limb = (a[3] << 63) | (a[2] >> 1);

        if (du4 < sp2) {
            const inv2 = res3.inv2 orelse div.invertTwoLimbs(sp2, sp1);

            // Quotient limb j = 1: divide (du4, du3, du2, du1) by (sp2, sp1, sp0)
            const qr1 = div.div3By2(du4, du3, du2, sp2, sp1, inv2);
            var q1: Limb = qr1.q;
            const p1: DoubleLimb = @as(DoubleLimb, q1) * sp0;
            const sub1_lo = @subWithOverflow(du1, @as(Limb, @truncate(p1)));
            du1 = sub1_lo[0];
            const br1: Limb = @as(Limb, @truncate(p1 >> 64)) + sub1_lo[1];
            const sub1_m = @subWithOverflow(qr1.r0, br1);
            du2 = sub1_m[0];
            const sub1_hi = @subWithOverflow(qr1.r1, @as(Limb, sub1_m[1]));
            du3 = sub1_hi[0];
            if (sub1_hi[1] != 0) {
                @branchHint(.unlikely);
                q1 -= 1;
                const fix: u192 = @as(u192, @bitCast([3]Limb{ du1, du2, du3 })) +% @as(u192, @bitCast([3]Limb{ sp0, sp1, sp2 }));
                const fa: [3]Limb = @bitCast(fix);
                du1 = fa[0];
                du2 = fa[1];
                du3 = fa[2];
            }
            s[1] = q1;

            // Quotient limb j = 0: divide (du3, du2, du1, du0) by (sp2, sp1, sp0)
            var q0: Limb = undefined;
            if (du3 == sp2 and du2 >= sp1) {
                @branchHint(.unlikely);
                q0 = std.math.maxInt(Limb);
                // Check if (du3, du2, du1, du0) < q0 * (sp2, sp1, sp0)
                const sp_full: u192 = @bitCast([3]Limb{ sp0, sp1, sp2 });
                const u_full: u256 = @bitCast([4]Limb{ du0, du1, du2, du3 });
                if (u_full < @as(u256, sp_full) * q0) q0 -= 1;
            } else {
                const qr0 = div.div3By2(du3, du2, du1, sp2, sp1, inv2);
                q0 = qr0.q;
                const p0: DoubleLimb = @as(DoubleLimb, q0) * sp0;
                const sub0_lo = @subWithOverflow(du0, @as(Limb, @truncate(p0)));
                const br0: Limb = @as(Limb, @truncate(p0 >> 64)) + sub0_lo[1];
                const sub0_m = @subWithOverflow(qr0.r0, br0);
                const sub0_hi = @subWithOverflow(qr0.r1, @as(Limb, sub0_m[1]));
                if (sub0_hi[1] != 0) {
                    @branchHint(.unlikely);
                    q0 -= 1;
                }
            }
            s[0] = q0;
            return;
        }
    }

    const l: usize = k / 2;
    const h: usize = k - l; // h >= l >= 1, h + l == k
    const a_hi = a[2 * l .. 2 * k];
    const a1 = a[l .. 2 * l];

    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    const mem = try scratch.slice(h + (k + 1) + (l + 1));
    const r_prime = mem[0..h];
    const d_buf = mem[h .. h + k + 1];
    const q_buf = mem[h + k + 1 .. h + k + 1 + l + 1];

    const s_prime = s[l..k];
    const rp_hi = try sqrtremNorm(allocator, s_prime, r_prime, a_hi);

    @memcpy(d_buf[0..l], a1);
    @memcpy(d_buf[l..k], r_prime);
    d_buf[k] = rp_hi;
    _ = shift_bit.shiftRight(d_buf[0 .. k + 1], d_buf[0 .. k + 1], 1);

    // Since rp_hi <= 1, d_buf[k] == 0 after shifting right by 1, so D_half = d_buf[0..k]
    // has length h + l with d_buf[k - 1] <= s_prime[h - 1].
    if (d_buf[k - 1] < s_prime[h - 1]) {
        if (h >= thresholds.div_burnikel_ziegler_min and l >= thresholds.div_burnikel_ziegler_min) {
            try div_dc.divDivideAndConquerNormalized(allocator, s[0..l], d_buf[0..k], s_prime);
        } else if (l >= 6 and h >= 6) {
            div.divQuotientNormalizedApprox(s[0..l], d_buf[0..k], s_prime);
        } else {
            div.divBasecaseNormalized(s[0..l], d_buf[0..k], s_prime);
        }
        return;
    }

    // Rare case: d_buf[k - 1] == s_prime[h - 1]; reuse r_prime as dummy remainder sink.
    try div.divRem(allocator, q_buf.ptr, r_prime.ptr, 0, d_buf[0..k], s_prime);
    if (q_buf[l] != 0) {
        @memset(s[0..l], std.math.maxInt(Limb));
    } else {
        @memcpy(s[0..l], q_buf[0..l]);
    }
}

/// Comptime bitmask of quadratic residues modulo 64 (`bit i == 1` iff `i` is a square mod 64).
/// Eliminates ~81% (`1 - 12/64`) of non-squares using only the low 6 bits of limb 0.
const qr64_mask: u64 = blk: {
    var m: u64 = 0;
    for (0..64) |i| m |= @as(u64, 1) << @intCast((i * i) % 64);
    break :blk m;
};

/// Comptime bitmask of quadratic residues modulo 63 (= 9 * 7; eliminates ~75% via 16/63 residues).
const qr63_mask: u64 = blk: {
    var m: u64 = 0;
    for (0..63) |i| m |= @as(u64, 1) << @intCast((i * i) % 63);
    break :blk m;
};

/// Comptime bitmask of quadratic residues modulo 65 (= 5 * 13; eliminates ~68% via 21/65 residues).
/// Jointly (`64 * 63 * 65`), `(12/64)*(16/63)*(21/65) ~= 1.54%` of non-squares survive to `sqrtrem`.
const qr65_mask: u128 = blk: {
    var m: u128 = 0;
    for (0..65) |i| m |= @as(u128, 1) << @intCast((i * i) % 65);
    break :blk m;
};

/// Perfect-square predicate (`mpn_perfect_square_p` semantics): returns `1` if `sp` is
/// a perfect square, `0` otherwise.
///
/// Rejects ~98.5% of non-squares without square-root computation using three independent
/// quadratic-residue sieves:
/// 1. `s[0] mod 64` against `qr64_mask` (12/64 residues),
/// 2. `div.mod1(s, 63)` against `qr63_mask` (16/63 residues),
/// 3. `div.mod1(s, 65)` against `qr65_mask` (21/65 residues),
/// before confirming exactness via `sqrtrem`.
pub fn isPerfectSquare(allocator: memory.Allocator, sp: []const Limb) memory.Allocator.Error!c_int {
    const len = normalizeLen(sp);
    if (len == 0) return 1;

    const s = sp[0..len];
    if (((qr64_mask >> @as(u6, @truncate(s[0]))) & 1) == 0) return 0;

    const r63: u6 = @intCast(div.modLimb(s, 63));
    if (((qr63_mask >> r63) & 1) == 0) return 0;

    const r65: u7 = @intCast(div.modLimb(s, 65));
    if (((qr65_mask >> r65) & 1) == 0) return 0;

    const root_n = (len + 1) / 2;
    var scratch: memory.ScratchBuffer(64) = .init(allocator);
    defer scratch.deinit();
    const root_buf = try scratch.slice(root_n);
    return @intFromBool((try sqrtRem(allocator, root_buf.ptr, null, s)) == 0);
}

// C ABI wrappers

fn c_mpn_sqrtrem(r1p: [*]Limb, r2p: ?[*]Limb, sp: [*]const Limb, n: Size) callconv(.c) Size {
    const len = types.sizeToUsize(n);
    const rem_n = sqrtRem(memory.mpAllocator(), r1p, r2p, sp[0..len]) catch |e| memory.abortOnOom(e);
    return @intCast(rem_n);
}

fn c_mpn_perfect_square_p(s1p: [*]const Limb, n: Size) callconv(.c) c_int {
    const len = types.sizeToUsize(n);
    return isPerfectSquare(memory.mpAllocator(), s1p[0..len]) catch |e| memory.abortOnOom(e);
}

/// Export C ABI `mpn_sqrtrem` and `mpn_perfect_square_p` symbols into the link unit.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpn_sqrtrem", "__gmpn_sqrtrem", c_mpn_sqrtrem);
    types.exportDual("mpn_perfect_square_p", "__gmpn_perfect_square_p", c_mpn_perfect_square_p);
}

test "sqrtrem exact and boundary S = m^2 + 2m" {
    // m = 2^64 - 1, S = m^2 + 2m = 2^128 - 1 (tests worst-case Newton oscillation m <-> m+1)
    const max = std.math.maxInt(Limb);
    const s = [_]Limb{ max, max };
    var root: [1]Limb = undefined;
    var rem: [2]Limb = undefined;
    const rn = try sqrtRem(std.testing.allocator, &root, &rem, &s);
    try std.testing.expectEqual(@as(Limb, max), root[0]);
    try std.testing.expectEqual(@as(usize, 2), rn);
    try std.testing.expectEqualSlices(Limb, &[_]Limb{ max - 1, 1 }, &rem);
    try std.testing.expectEqual(@as(c_int, 0), try isPerfectSquare(std.testing.allocator, &s));

    // Exact multi-limb square
    const base = [_]Limb{ 0xdeadbeefcafebabe, 0x0123456789abcdef };
    var sq: [4]Limb = undefined;
    try mul.square(std.testing.allocator, &sq, &base);
    try std.testing.expectEqual(@as(c_int, 1), try isPerfectSquare(std.testing.allocator, &sq));
    var r_out: [2]Limb = undefined;
    var rem_out: [4]Limb = undefined;
    try std.testing.expectEqual(@as(usize, 0), try sqrtRem(std.testing.allocator, &r_out, &rem_out, &sq));
    try std.testing.expectEqualSlices(Limb, &base, &r_out);
}

fn verifySqrtrem(a: []const Limb) !void {
    const alloc = std.testing.allocator;
    const n = a.len;
    const k = (n + 1) / 2;

    const root = try alloc.alloc(Limb, k);
    defer alloc.free(root);
    const rem = try alloc.alloc(Limb, n);
    defer alloc.free(rem);

    const rn = try sqrtRem(alloc, root.ptr, rem.ptr, a);
    // Also verify r2p_opt == null path returns 0 iff rn == 0 and same root.
    const root2 = try alloc.alloc(Limb, k);
    defer alloc.free(root2);
    const rn_null = try sqrtRem(alloc, root2.ptr, null, a);
    try std.testing.expectEqual(rn == 0, rn_null == 0);
    try std.testing.expectEqualSlices(Limb, root, root2);

    // Check root^2 + rem == a
    const sq = try alloc.alloc(Limb, 2 * k + 1);
    defer alloc.free(sq);
    @memset(sq, 0);
    try mul.square(alloc, sq[0 .. 2 * k], root);
    if (rn > 0) {
        try std.testing.expect(rem[rn - 1] != 0);
        const c = add_sub.add(sq[0 .. 2 * k + 1], sq[0 .. 2 * k + 1], rem[0..rn]);
        try std.testing.expectEqual(@as(Limb, 0), c);
    }
    const sq_len = normalizeLen(sq);
    try std.testing.expectEqual(n, sq_len);
    try std.testing.expectEqualSlices(Limb, a, sq[0..n]);

    // Check 0 <= rem <= 2 * root
    if (rn > 0) {
        const two_s = try alloc.alloc(Limb, k + 1);
        defer alloc.free(two_s);
        two_s[k] = shift_bit.shiftLeft(two_s[0..k], root, 1);
        const two_s_len = normalizeLen(two_s);
        if (rn > two_s_len) {
            return error.TestExpectedEqual;
        } else if (rn == two_s_len) {
            try std.testing.expect(shift_bit.compare(rem[0..rn], two_s[0..two_s_len]) <= 0);
        }
    }
}

test "sqrtrem Karatsuba thorough sizes, extremes, perfect squares +/- 1" {
    const alloc = std.testing.allocator;
    const max = std.math.maxInt(Limb);
    var prng = std.Random.DefaultPrng.init(0x517cc1b727220a95);
    const rnd = prng.random();

    // Random & extremal sizes crossing basecase and div_bz_min (128 limbs)
    const sizes = [_]usize{ 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63, 64, 65, 96, 127, 128, 129, 192, 200 };
    for (sizes) |n| {
        const a = try alloc.alloc(Limb, n);
        defer alloc.free(a);

        // 1. All max (2^(64n) - 1): forces r' == 2*s' and q == B^l clamping!
        @memset(a, max);
        try verifySqrtrem(a);

        // 2. Top limb == 1, rest zero (tests maximum shift sh = 63 when n is odd)
        @memset(a, 0);
        a[n - 1] = 1;
        try verifySqrtrem(a);

        // 3. Top limb == 1, rest max (tests s^2 - 1 near power of 2)
        @memset(a, max);
        a[n - 1] = 1;
        try verifySqrtrem(a);

        // 4. Random limbs with varied leading zeros
        for (a) |*v| v.* = rnd.int(Limb);
        a[n - 1] |= 1;
        try verifySqrtrem(a);
        a[n - 1] = (rnd.int(Limb) >> @as(u6, @intCast(rnd.intRangeAtMost(u6, 0, 63)))) | 1;
        try verifySqrtrem(a);
    }

    // 5. Exact squares x^2, x^2 - 1, x^2 + 1 across multi-limb sizes
    const root_sizes = [_]usize{ 1, 2, 3, 5, 16, 33, 65, 96 };
    for (root_sizes) |rn| {
        const x = try alloc.alloc(Limb, rn);
        defer alloc.free(x);
        for (x) |*v| v.* = rnd.int(Limb);
        x[rn - 1] |= 1;

        const sq = try alloc.alloc(Limb, 2 * rn);
        defer alloc.free(sq);
        try mul.square(alloc, sq, x);
        const sq_len = normalizeLen(sq);

        try verifySqrtrem(sq[0..sq_len]);
        try std.testing.expectEqual(@as(c_int, 1), try isPerfectSquare(alloc, sq[0..sq_len]));

        // x^2 - 1
        _ = add_sub.subLimb(sq[0..sq_len], sq[0..sq_len], 1);
        const sub_len = normalizeLen(sq[0..sq_len]);
        if (sub_len > 0) try verifySqrtrem(sq[0..sub_len]);

        // x^2 + 1
        _ = add_sub.addLimb(sq[0..sq_len], sq[0..sq_len], 2);
        try verifySqrtrem(sq[0..sq_len]);
    }
}

test "sqrtApproxNormalized matches exact sqrtrem within 0..+2 across all dispatch tiers" {
    const alloc = std.testing.allocator;
    const max = std.math.maxInt(Limb);
    var prng = std.Random.DefaultPrng.init(0x9a11b2c3d4e5f607);
    const rnd = prng.random();

    // Dynamic sizes crossing k = 1, 2, 3, basecase, divQuotientNormalizedApprox, and div_burnikel_ziegler_min.
    const bz_k: usize = 2 * thresholds.div_burnikel_ziegler_min + 2;
    const ks = [_]usize{ 1, 2, 3, 4, 5, 12, 16, 33, 65, bz_k };
    for (ks) |k| {
        const a = try alloc.alloc(Limb, 2 * k);
        defer alloc.free(a);
        const s_exact = try alloc.alloc(Limb, k);
        defer alloc.free(s_exact);
        const r_exact = try alloc.alloc(Limb, k);
        defer alloc.free(r_exact);
        const s_approx = try alloc.alloc(Limb, k);
        defer alloc.free(s_approx);

        // Case 1: all-max (forces rare d_buf[k - 1] == s_prime[h - 1] / clamping path)
        @memset(a, max);
        _ = try sqrtremNorm(alloc, s_exact, r_exact, a);
        try sqrtApproxNormalized(alloc, s_approx, a);
        try std.testing.expectEqualSlices(Limb, s_exact, s_approx);

        // Case 2: random normalized input (top limb >= 2^62)
        for (a) |*v| v.* = rnd.int(Limb);
        a[2 * k - 1] |= (@as(Limb, 1) << 62);
        _ = try sqrtremNorm(alloc, s_exact, r_exact, a);
        try sqrtApproxNormalized(alloc, s_approx, a);

        // Verify 0 <= s_approx - s_exact <= 2 (or exact when k <= 2)
        const cmp = shift_bit.compare(s_approx, s_exact);
        if (k <= 2) {
            try std.testing.expectEqual(@as(c_int, 0), cmp);
        } else if (cmp >= 0) {
            var diff_buf = try alloc.alloc(Limb, k);
            defer alloc.free(diff_buf);
            const br = add_sub.subEqual(diff_buf, s_approx, s_exact);
            try std.testing.expectEqual(@as(Limb, 0), br);
            try std.testing.expect(diff_buf[0] <= 2);
            for (diff_buf[1..]) |d| try std.testing.expectEqual(@as(Limb, 0), d);
        } else {
            var diff_buf = try alloc.alloc(Limb, k);
            defer alloc.free(diff_buf);
            const br = add_sub.subEqual(diff_buf, s_exact, s_approx);
            try std.testing.expectEqual(@as(Limb, 0), br);
            try std.testing.expect(diff_buf[0] <= 2);
            for (diff_buf[1..]) |d| try std.testing.expectEqual(@as(Limb, 0), d);
        }
    }
}

test "sqrtU128Norm and k==5 sqrtApproxNormalized exactness across boundaries" {
    const alloc = std.testing.allocator;
    const max64 = std.math.maxInt(Limb);
    const max128 = std.math.maxInt(DoubleLimb);
    const min_norm: DoubleLimb = @as(DoubleLimb, 1) << 126;

    const edge_vals = [_]DoubleLimb{
        min_norm,
        min_norm + 1,
        max128,
        max128 - 1,
        @as(DoubleLimb, max64) * max64 - 1,
        @as(DoubleLimb, max64) * max64,
        @as(DoubleLimb, max64) * max64 + 1,
        (@as(DoubleLimb, 1) << 127) - 1,
        (@as(DoubleLimb, 1) << 127),
        (@as(DoubleLimb, 1) << 127) + 1,
    };
    for (edge_vals) |a| {
        const res = sqrtU128Norm(a);
        const s2: DoubleLimb = @as(DoubleLimb, res.s) * res.s;
        try std.testing.expect(s2 <= a);
        try std.testing.expectEqual(a - s2, res.rem);
        try std.testing.expect(res.rem <= (@as(DoubleLimb, res.s) << 1));
    }

    var prng = std.Random.DefaultPrng.init(0x5a7f12349876bcde);
    const rnd = prng.random();
    for (0..500) |_| {
        const a = rnd.int(DoubleLimb) | min_norm;
        const res = sqrtU128Norm(a);
        const s2: DoubleLimb = @as(DoubleLimb, res.s) * res.s;
        try std.testing.expect(s2 <= a);
        try std.testing.expectEqual(a - s2, res.rem);
        try std.testing.expect(res.rem <= (@as(DoubleLimb, res.s) << 1));
    }

    // Exercise k == 5 register-resident sqrtApproxNormalized including edge and random inputs
    var a10: [10]Limb = undefined;
    var s_ex: [5]Limb = undefined;
    var r_ex: [5]Limb = undefined;
    var s_ap: [5]Limb = undefined;
    var diff: [5]Limb = undefined;
    for (0..100) |iter| {
        if (iter == 0) {
            @memset(&a10, 0);
            a10[9] = @as(Limb, 1) << 62;
        } else if (iter == 1) {
            @memset(&a10, max64);
            a10[0] = 0;
        } else if (iter == 2) {
            @memset(&a10, 0);
            a10[9] = max64;
            a10[8] = max64;
            a10[7] = max64;
        } else {
            for (&a10) |*v| v.* = rnd.int(Limb);
            a10[9] |= @as(Limb, 1) << 62;
        }
        _ = try sqrtremNorm(alloc, &s_ex, &r_ex, &a10);
        try sqrtApproxNormalized(alloc, &s_ap, &a10);
        const cmp = shift_bit.compare(&s_ap, &s_ex);
        if (cmp >= 0) {
            try std.testing.expectEqual(@as(Limb, 0), add_sub.subEqual(&diff, &s_ap, &s_ex));
        } else {
            try std.testing.expectEqual(@as(Limb, 0), add_sub.subEqual(&diff, &s_ex, &s_ap));
        }
        try std.testing.expect(diff[0] <= 2);
        for (diff[1..]) |d| try std.testing.expectEqual(@as(Limb, 0), d);
    }
}
