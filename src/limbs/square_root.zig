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
        const s0: Limb = @intCast(std.math.sqrt(a128));
        const rem: DoubleLimb = a128 - @as(DoubleLimb, s0) * s0;
        s[0] = s0;
        r[0] = @truncate(rem);
        return @truncate(rem >> 64);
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

    // d_buf[0 .. k + 1] has length l + h + 1; since r' <= 2*s', D_half <= s'*B^l + (B^l - 1)/2,
    // so d_buf[k] <= s'[h-1]. Compute quotient q_buf[0 .. l + 1] and remainder in d_buf[0..h].
    const q_len = l + 1;
    if (h == 1) {
        d_buf[0] = div.divRemLimb(q_buf.ptr, 0, d_buf[0 .. k + 1], s_prime[0]);
    } else if (d_buf[k] < s_prime[h - 1]) {
        if (h >= thresholds.div_burnikel_ziegler_min and q_len >= thresholds.div_burnikel_ziegler_min) {
            try div_dc.divDivideAndConquerNormalized(allocator, q_buf[0..q_len], d_buf[0 .. k + 1], s_prime);
        } else {
            div.divBasecaseNormalized(q_buf[0..q_len], d_buf[0 .. k + 1], s_prime);
        }
    } else {
        // Rare case: d_buf[k] == s_prime[h - 1] (only when r' == 2*s' and high bits match).
        // Use tdivQr which handles any top limb cleanly.
        try div.divRem(allocator, q_buf.ptr, u_buf.ptr, 0, d_buf[0 .. k + 1], s_prime);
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
