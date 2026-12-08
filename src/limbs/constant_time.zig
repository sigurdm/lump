// SPDX-License-Identifier: MIT OR Apache-2.0
//! Constant-time side-channel-resistant arithmetic (`mpn_cnd_*`, `mpn_sec_*`) and
//! non-cryptographic test PRNGs (`mpn_random`, `mpn_random2`).
//!
//! Security model & guarantees for `cnd_*` / `mpn_sec_*`:
//! - **Control flow and memory access independence**: branches, loop bounds, and address
//!   offsets depend ONLY on public operand lengths (`n`, `dn`, `nn`), table size (`nents`),
//!   and bit bound (`nbcnt`, `enb`) — NEVER on secret limb values, secret exponents, or
//!   indices (`which`).
//! - **Compiler optimization defense**: `ctBarrier` and `ctMask` use volatile memory round-trips
//!   (and `cndSwap`/`secTabselect` operate directly on `[*]volatile Limb` without stripping
//!   `volatile`) to prevent LLVM from rewriting branchless bitwise masks into conditional branches
//!   or hoisting equality checks outside inner loops.
//! - **Zero internal heap allocation**: callers allocate scratch buffers of size `*_itch(...)`
//!   (e.g. `secPowmItch`, `secInvertItch`), eliminating allocator timing/failure channels.
//! - **Forced quadratic arithmetic**: `secMul`/`secSqr` invoke fixed-iteration `mulBasecase` /
//!   `sqrBasecase` directly (never subquadratic Karatsuba/Toom/FFT whose sign/zero shortcuts branch).
//! - **Constant-time word-level division**: `secDivQr`/`secDivR` use branchless `ctClz`, lookup-free
//!   Newton reciprocal `invertLimbCt`, branchless 2-by-1 `udiv2by1Ct`, and fixed-bound Knuth TAOCP
//!   Vol. 2 §4.3.1 Algorithm D (`submul1` + branchless `cndAddN` add-back) in $O(nn \cdot dn)$ word steps.
//!
//! WARNING on `random` / `random2`:
//! These functions use an unlocked/CAS global `xorshift64*` state seeded at compile time with
//! a fixed constant (`0x9e3779b97f4a7c15`) to satisfy the legacy GNU MP `mpn_random`/`mpn_random2`
//! deterministic/non-cryptographic testing API. They are **NOT cryptographically secure (CSPRNG)**.
//!
//! Algorithms and literature:
//! - Conditional masking & full-table constant-time selection: Jean-Sébastien Coron,
//!   "Resistance against Differential Power Analysis for Elliptic Curve Cryptosystems", CHES 1999.
//! - Constant-time Montgomery modular exponentiation (Separated Operand Scanning `montMul` +
//!   fixed-window `win_k in 1..5` chosen from public `enb` via `secWindowWidth`, using
//!   full-table constant-time `secTabselect`): Peter L. Montgomery, "Modular Multiplication
//!   Without Trial Division", Math. Comp. 44(170), 1985, pp. 519–521; Çetin Kaya Koç, Tolga Acar,
//!   and Burton S. Kaliski Jr., IEEE Micro 16(3), 1996, pp. 26–33; Coron (1999).
//! - Constant-time binary modular inversion (`secInvert`): fixed-`nbcnt` oblivious Stein/Kaliski
//!   extended binary GCD (`Josef Stein, 1967`; `Burton S. Kaliski Jr., "The Montgomery Inverse and
//!   Its Applications", IEEE Trans. Computers 44(8), 1995`). Note: `mpn_sec_invert` runs a fixed
//!   `nbcnt >= bitlen(a) + bitlen(M)` iteration binary GCD (not Bernstein–Yang `divsteps`).
//! - Non-cryptographic `random`/`random2`: George Marsaglia, "Xorshift RNGs", J. Stat. Softw. 8(14),
//!   2003; Sebastiano Vigna, "An experimental exploration of Marsaglia's xorshift generators,
//!   scrambled" (`xorshift64*` multiplier `0x2545f4914f6cdd1d`), ACM TOMS 42(4), 2016.
//!
//! C ABI contracts and `*_itch` scratch sizing follow the public GNU MP manual.

const std = @import("std");
const types = @import("../types.zig");
const add_sub = @import("add_sub.zig");
const multiplication = @import("multiplication.zig");
const kernels = @import("kernels.zig");
const shift_bit = @import("shift_bit.zig");

const Limb = types.Limb;
const DoubleLimb = types.DoubleLimb;
const Size = types.Size;
const BitCnt = types.BitCount;

/// Optimization barrier via volatile stack round-trip, keeping bit patterns opaque to LLVM.
pub inline fn constantTimeBarrier(x: Limb) Limb {
    var v: Limb = x;
    const ptr: *volatile Limb = &v;
    return ptr.*;
}

/// Branchless constant-time mask: returns `0xffff_ffff_ffff_ffff` if `cnd != 0`, `0` if `cnd == 0`.
/// `(b | (0 -% b)) >> 63` sets bit 0 iff `b != 0` without conditional jumps or shifts >= 64.
pub inline fn constantTimeMask(cnd: Limb) Limb {
    const b = constantTimeBarrier(cnd);
    const nz = (b | (0 -% b)) >> 63;
    return constantTimeBarrier(0 -% nz);
}

/// Constant-time conditional addition (`mpn_cnd_add_n` semantics): computes `rp = s1 + (cnd ? s2 : 0)`
/// across all `s1.len` limbs and returns carry-out `{0, 1}`. Safe for `rp.ptr == s1.ptr` or `s2.ptr`.
pub fn conditionalAdd(cnd: Limb, rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    std.debug.assert(rp.len == s1.len and s1.len == s2.len);
    const mask = constantTimeMask(cnd);
    var carry: Limb = 0;
    for (0..s1.len) |i| {
        const s2_m = s2[i] & mask;
        const sum1 = @addWithOverflow(s1[i], s2_m);
        const sum2 = @addWithOverflow(sum1[0], carry);
        rp[i] = sum2[0];
        carry = @as(Limb, sum1[1]) | @as(Limb, sum2[1]);
    }
    return carry;
}

/// Constant-time conditional subtraction (`mpn_cnd_sub_n` semantics): computes `rp = s1 - (cnd ? s2 : 0)`
/// across all `s1.len` limbs and returns borrow-out `{0, 1}`. Safe for `rp.ptr == s1.ptr` or `s2.ptr`.
pub fn conditionalSub(cnd: Limb, rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    std.debug.assert(rp.len == s1.len and s1.len == s2.len);
    const mask = constantTimeMask(cnd);
    var borrow: Limb = 0;
    for (0..s1.len) |i| {
        const s2_m = s2[i] & mask;
        const diff1 = @subWithOverflow(s1[i], s2_m);
        const diff2 = @subWithOverflow(diff1[0], borrow);
        rp[i] = diff2[0];
        borrow = @as(Limb, diff1[1]) | @as(Limb, diff2[1]);
    }
    return borrow;
}

/// Constant-time conditional swap (`mpn_cnd_swap` semantics): exchanges `ap[0..n]` and `bp[0..n]`
/// via XOR mask when `cnd != 0`, reading/writing both volatile buffers unconditionally.
pub fn conditionalSwap(cnd: Limb, ap: [*]volatile Limb, bp: [*]volatile Limb, n: usize) void {
    const mask = constantTimeMask(cnd);
    for (0..n) |i| {
        const a = ap[i];
        const b = bp[i];
        const diff = (a ^ b) & mask;
        ap[i] = a ^ diff;
        bp[i] = b ^ diff;
    }
}

/// Constant-time table lookup (`mpn_sec_tabselect` semantics): copies entry `which` (`n` limbs)
/// out of `tab` (`nents * n` limbs) into `rp[0..n]` by scanning every entry unconditionally
/// via `volatile` accesses and equality masks (preventing secret-index cache leaks and LLVM
/// loop-unswitching/hoisting).
pub fn tableSelect(
    rp: [*]volatile Limb,
    tab: [*]volatile const Limb,
    n: usize,
    nents: usize,
    which: usize,
) void {
    for (0..n) |i| {
        rp[i] = 0;
    }
    for (0..nents) |k| {
        const diff: Limb = @as(Limb, k) ^ @as(Limb, which);
        const eq_mask: Limb = ~constantTimeMask(diff);
        const base = k * n;
        for (0..n) |i| {
            rp[i] = rp[i] | (tab[base + i] & eq_mask);
        }
    }
}

/// Constant-time single-limb addition (`mpn_sec_add_1` semantics): adds `b` across ALL `ap.len` limbs
/// without short-circuiting when carry drops to zero (`tp` is unused; `mpn_sec_add_1_itch` returns 1).
pub fn addLimb(rp: []Limb, ap: []const Limb, b: Limb, tp: [*]Limb) Limb {
    _ = tp;
    std.debug.assert(rp.len == ap.len);
    var carry: Limb = b;
    for (0..ap.len) |i| {
        const res = @addWithOverflow(ap[i], carry);
        rp[i] = res[0];
        carry = res[1];
    }
    return carry;
}

/// Constant-time single-limb subtraction (`mpn_sec_sub_1` semantics): subtracts `b` across ALL
/// `ap.len` limbs without short-circuiting on zero borrow (`tp` is unused; `itch == 1`).
pub fn subLimb(rp: []Limb, ap: []const Limb, b: Limb, tp: [*]Limb) Limb {
    _ = tp;
    std.debug.assert(rp.len == ap.len);
    var borrow: Limb = b;
    for (0..ap.len) |i| {
        const res = @subWithOverflow(ap[i], borrow);
        rp[i] = res[0];
        borrow = res[1];
    }
    return borrow;
}

/// Constant-time multiplication (`mpn_sec_mul` semantics): unconditionally runs `multiplication.mulBasecase`
/// (ignoring zero high limbs and avoiding branchy Karatsuba/Toom thresholds; `tp` is unused).
pub fn mul(rp: []Limb, ap: []const Limb, bp: []const Limb, tp: [*]Limb) void {
    _ = tp;
    if (ap.len >= bp.len) {
        _ = multiplication.mulBasecase(rp, ap, bp);
    } else {
        _ = multiplication.mulBasecase(rp, bp, ap);
    }
}

/// Constant-time squaring (`mpn_sec_sqr` semantics): unconditionally runs `multiplication.squareBasecase` (`tp` unused).
pub fn square(rp: []Limb, ap: []const Limb, tp: [*]Limb) void {
    _ = tp;
    multiplication.squareBasecase(rp, ap);
}

/// Required scratch limb count (`2 * dn`, min 1) for `secDivQr`.
pub fn divRemScratchLimbs(nn: usize, dn: usize) usize {
    _ = nn;
    return @max(@as(usize, 1), 2 * dn);
}

/// Required scratch limb count (`2 * dn`, min 1) for `secDivR`.
pub fn remScratchLimbs(nn: usize, dn: usize) usize {
    _ = nn;
    return @max(@as(usize, 1), 2 * dn);
}

/// Branchless leading-zero bit count (`0..63` for nonzero `x_in`, `63` if `0`) without `bsr`/`lzcnt` branches.
inline fn ctClz(x_in: Limb) u6 {
    var x = constantTimeBarrier(x_in);
    var c: Limb = 0;
    inline for (.{ 32, 16, 8, 4, 2, 1 }) |step| {
        const hi = x >> step;
        const zero_mask = ~constantTimeMask(hi);
        c += step & zero_mask;
        x = (x & zero_mask) | (hi & ~zero_mask);
    }
    return @truncate(c);
}

/// Constant-time Möller–Granlund normalized single-limb reciprocal (`floor((2^128 - 1) / d_norm) - 2^64`)
/// for `d_norm >= 2^63`, using a minimax linear seed and fixed Newton–Raphson lifts (zero table lookups).
fn invertLimbCt(d_norm: Limb) Limb {
    std.debug.assert((d_norm >> 63) == 1);
    const y0: DoubleLimb = 95493 - @as(DoubleLimb, d_norm >> 48);
    const p0: DoubleLimb = @as(DoubleLimb, d_norm) * y0;
    const y1: DoubleLimb = (((@as(DoubleLimb, 1) << 80) - p0) * y0) >> 64;
    const p1: DoubleLimb = @as(DoubleLimb, d_norm) * y1;
    const t1: DoubleLimb = ((@as(DoubleLimb, 1) << 95) - p1) >> 62;
    const y2: DoubleLimb = t1 * y1;
    const p2: DoubleLimb = @as(DoubleLimb, d_norm) * y2;
    const t2: DoubleLimb = ((@as(DoubleLimb, 1) << 127) - p2) >> 63;
    const y3: DoubleLimb = (t2 * y2) >> 63;
    const p3: DoubleLimb = @as(DoubleLimb, d_norm) * y3;
    const t3: DoubleLimb = ((@as(DoubleLimb, 1) << 127) - p3) >> 63;
    const y4: DoubleLimb = (t3 * y3) >> 63;

    const p4: DoubleLimb = @as(DoubleLimb, d_norm) * y4;
    const r4: i128 = (@as(i128, 1) << 126) - @as(i128, @intCast(p4));
    const corr: i128 = ((r4 >> 8) * @as(i128, @intCast(y4))) >> 116;
    const v_full: DoubleLimb = @intCast((@as(i128, @intCast(y4)) << 2) + corr);

    const upper: DoubleLimb = (@as(DoubleLimb, 1) << 65) - 1;
    const lower: DoubleLimb = (@as(DoubleLimb, 1) << 64) + 1;
    const too_high: Limb = @subWithOverflow(upper, v_full)[1];
    const too_low: Limb = @subWithOverflow(v_full, lower)[1];
    var v: Limb = @truncate(v_full);
    const hi_mask = constantTimeMask(too_high);
    const lo_mask = constantTimeMask(too_low);
    v = (v & ~hi_mask) | (std.math.maxInt(Limb) & hi_mask);
    v = (v & ~lo_mask) | (@as(Limb, 1) & lo_mask);

    const rem_limit: DoubleLimb = (@as(DoubleLimb, ~d_norm) << 64) | std.math.maxInt(Limb);
    var prod: DoubleLimb = @as(DoubleLimb, v) * d_norm;
    inline for (0..3) |_| {
        const over: Limb = @subWithOverflow(rem_limit, prod)[1];
        const m_limb = constantTimeMask(over);
        const m_128: DoubleLimb = 0 -% @as(DoubleLimb, m_limb & 1);
        v -%= (m_limb & 1);
        prod -= @as(DoubleLimb, d_norm) & m_128;
    }
    inline for (0..3) |_| {
        const diff = rem_limit - prod;
        const under: Limb = 1 ^ @as(Limb, @subWithOverflow(diff, @as(DoubleLimb, d_norm))[1]);
        const m_limb = constantTimeMask(under);
        const m_128: DoubleLimb = 0 -% @as(DoubleLimb, m_limb & 1);
        v +%= (m_limb & 1);
        prod += @as(DoubleLimb, d_norm) & m_128;
    }
    return v;
}

/// Branchless Möller–Granlund 2-by-1 division: requires `d_norm >= 2^63` and `u_hi < d_norm`.
inline fn udiv2by1Ct(u_hi: Limb, u_lo: Limb, d_norm: Limb, inv: Limb) struct { q: Limb, r: Limb } {
    const q_full: DoubleLimb = @as(DoubleLimb, inv) * u_hi + ((@as(DoubleLimb, u_hi) << 64) | u_lo);
    var q1: Limb = @truncate(q_full >> 64);
    const q0: Limb = @truncate(q_full);

    q1 +%= 1;
    var r: Limb = u_lo -% (q1 *% d_norm);
    const m1 = constantTimeMask(@as(Limb, @subWithOverflow(q0, r)[1]));
    q1 +%= m1;
    r +%= d_norm & m1;

    const m2 = constantTimeMask(1 ^ @as(Limb, @subWithOverflow(r, d_norm)[1]));
    q1 -%= m2;
    r -%= d_norm & m2;
    return .{ .q = q1, .r = r };
}

/// Shared word-level constant-time Euclidean division (`qp_opt != null` emits quotient limbs).
/// Complexity: $O(nn \cdot dn)$ word operations using branchless `ctClz`, `invertLimbCt`,
/// `udiv2by1Ct`, and fixed-bound Knuth TAOCP Vol. 2 §4.3.1 Algorithm D (`submul1` + `cndAddN`).
fn secDivImpl(qp_opt: ?[*]Limb, np: []Limb, dp: []const Limb, tp: [*]Limb) Limb {
    const nn = np.len;
    const dn = dp.len;
    std.debug.assert(nn >= dn and dn >= 1);
    std.debug.assert(dp[dn - 1] != 0);

    const shift = ctClz(dp[dn - 1]);
    const inv_shift: u6 = 63 - shift;

    if (dn == 1) {
        const d_norm: Limb = dp[0] << shift;
        const inv = invertLimbCt(d_norm);

        var rem_limb: Limb = (np[nn - 1] >> 1) >> inv_shift;
        var i: usize = nn - 1;
        while (i > 0) {
            np[i] = (np[i] << shift) | ((np[i - 1] >> 1) >> inv_shift);
            i -= 1;
        }
        np[0] <<= shift;

        var q_top: Limb = 0;
        var j: usize = nn;
        while (j > 0) {
            j -= 1;
            const qr = udiv2by1Ct(rem_limb, np[j], d_norm, inv);
            rem_limb = qr.r;
            if (j < nn - 1) {
                if (qp_opt) |qp| qp[j] = qr.q;
            } else {
                q_top = qr.q;
            }
        }
        np[0] = rem_limb >> shift;
        return q_top;
    }

    const d_norm = tp[0..dn];
    {
        var i: usize = dn - 1;
        while (i > 0) {
            d_norm[i] = (dp[i] << shift) | ((dp[i - 1] >> 1) >> inv_shift);
            i -= 1;
        }
        d_norm[0] = dp[0] << shift;
    }

    var u_top: Limb = (np[nn - 1] >> 1) >> inv_shift;
    {
        var i: usize = nn - 1;
        while (i > 0) {
            np[i] = (np[i] << shift) | ((np[i - 1] >> 1) >> inv_shift);
            i -= 1;
        }
        np[0] <<= shift;
    }

    const d1 = d_norm[dn - 1];
    const d2 = d_norm[dn - 2];
    const inv = invertLimbCt(d1);

    var q_top: Limb = 0;
    var j: usize = nn - dn + 1;
    while (j > 0) {
        j -= 1;
        const uj2: Limb = if (j == nn - dn) u_top else np[j + dn];
        const uj1 = np[j + dn - 1];
        const uj0 = np[j + dn - 2];

        const ge_bit: Limb = constantTimeBarrier(1 ^ @as(Limb, @subWithOverflow(uj2, d1)[1]));
        const ge_mask: Limb = 0 -% ge_bit;
        const ge_mask_128: DoubleLimb = 0 -% @as(DoubleLimb, ge_bit);
        const qr = udiv2by1Ct(uj2 & ~ge_mask, uj1, d1, inv);
        var qhat: Limb = (qr.q & ~ge_mask) | (std.math.maxInt(Limb) & ge_mask);
        var rhat: DoubleLimb = (@as(DoubleLimb, qr.r) & ~ge_mask_128) | ((@as(DoubleLimb, uj1) + d1) & ge_mask_128);

        inline for (0..2) |_| {
            const rhat_hi: Limb = @truncate(rhat >> 64);
            const rhat_lo: Limb = @truncate(rhat);
            const under_b: Limb = 1 ^ rhat_hi;
            const lhs: DoubleLimb = @as(DoubleLimb, qhat) * d2;
            const rhs: DoubleLimb = (@as(DoubleLimb, rhat_lo) << 64) | uj0;
            const gt: Limb = @subWithOverflow(rhs, lhs)[1];
            const do_dec: Limb = constantTimeBarrier(under_b & gt);
            qhat -%= do_dec;
            rhat += @as(DoubleLimb, d1) & (0 -% @as(DoubleLimb, do_dec));
        }

        const sub_borrow = multiplication.subMulLimb(np[j .. j + dn], d_norm, qhat);
        const addback: Limb = constantTimeBarrier(@as(Limb, @subWithOverflow(uj2, sub_borrow)[1]));
        _ = conditionalAdd(addback, np[j .. j + dn], np[j .. j + dn], d_norm);
        qhat -%= addback;

        if (j == nn - dn) {
            u_top = 0;
        } else {
            np[j + dn] = 0;
        }
        if (j < nn - dn) {
            if (qp_opt) |qp| qp[j] = qhat;
        } else {
            q_top = qhat;
        }
    }

    for (0..dn - 1) |k| {
        np[k] = (np[k] >> shift) | ((np[k + 1] << 1) << inv_shift);
    }
    np[dn - 1] >>= shift;
    return q_top;
}

/// Constant-time word-level Euclidean division (`mpn_sec_div_qr` semantics).
/// Overwrites `np[0..dn]` in place with the remainder (destroying `np[dn..nn]`), writes
/// low `nn - dn` quotient limbs to `qp`, and returns `q_top`. Requires `tp[0 .. secDivQrItch(nn, dn)]`.
pub fn divRem(
    qp: [*]Limb,
    np: []Limb,
    dp: []const Limb,
    tp: [*]Limb,
) Limb {
    return secDivImpl(qp, np, dp, tp);
}

/// Constant-time word-level modular remainder (`mpn_sec_div_r` semantics): overwrites `np[0..dn]`
/// in place with `np mod dp` (destroying `np[dn..nn]`) without storing quotient limbs.
/// Requires `tp[0 .. secDivRItch(nn, dn)]`.
pub fn rem(np: []Limb, dp: []const Limb, tp: [*]Limb) void {
    _ = secDivImpl(null, np, dp, tp);
}

/// Constant-time deferred-carry Montgomery reduction (`REDC_1`):
/// computes `res = tmp_2n * B^(-n) mod mp` with zero secret-dependent branches.
inline fn montRedcCt(
    res: []Limb,
    tmp_2n: []Limb,
    mp: []const Limb,
    m_prime: Limb,
) void {
    kernels.montgomeryReduce1ConstantTime(res, tmp_2n, mp, m_prime);
}

/// Constant-time Montgomery modular multiplication: `res = a * b * R^(-1) mod mp`
/// where `R = 2^(64 * mp.len)` and `m_prime = -mp[0]^(-1) mod 2^64`.
inline fn montMulCt(
    res: []Limb,
    a: []const Limb,
    b: []const Limb,
    mp: []const Limb,
    m_prime: Limb,
    tmp_2n: []Limb,
) void {
    _ = multiplication.mulBasecase(tmp_2n, a, b);
    montRedcCt(res, tmp_2n, mp, m_prime);
}

inline fn montSqrCt(
    res: []Limb,
    a: []const Limb,
    mp: []const Limb,
    m_prime: Limb,
    tmp_2n: []Limb,
) void {
    multiplication.squareBasecase(tmp_2n, a);
    montRedcCt(res, tmp_2n, mp, m_prime);
}

inline fn secWindowWidth(enb: usize) u6 {
    if (enb < 16) return 1;
    if (enb < 64) return 2;
    if (enb < 192) return 3;
    if (enb < 512) return 4;
    return 5;
}

inline fn extractWindowBits(ep: [*]const Limb, pos: usize, width: u6) usize {
    const limb_idx = pos >> 6;
    const bit_off: u6 = @truncate(pos);
    var w: Limb = ep[limb_idx] >> bit_off;
    const rem_in_limb: usize = 64 - @as(usize, bit_off);
    if (rem_in_limb < width) {
        w |= ep[limb_idx + 1] << @as(u6, @intCast(rem_in_limb));
    }
    const mask: Limb = (@as(Limb, 1) << width) - 1;
    return @intCast(w & mask);
}

/// Required scratch limb count `4 * n + max(2^win_k * n, 2 * n + max(bn + n, 2 * n) + 2 * n)` for `secPowm`.
/// Scratch layout: `acc(n)`, `sel(n)`, `tmp_2n(2n)`, and `tab(2^win_k * n)` overlapping setup
/// `div_work(max(bn + n, 2n))` + `div_itch(2n)` after `tab[0..2n]`.
pub fn powModScratchLimbs(bn: usize, enb: usize, n: usize) usize {
    const win_k = secWindowWidth(enb);
    const nents: usize = @as(usize, 1) << @intCast(win_k);
    const div_work_len = @max(bn + n, 2 * n);
    const div_setup = div_work_len + remScratchLimbs(div_work_len, n);
    const tab_need = nents * n;
    // Working bufs: acc(n) + sel(n) + tmp_2n(2*n) = 4*n, plus max(tab_need, 2*n + div_setup)
    return 4 * n + @max(tab_need, 2 * n + div_setup);
}

/// Constant-time modular exponentiation (`mpn_sec_powm` semantics): computes `rp = bp^ep mod mp`
/// where `ep` has `enb >= 1` secret exponent bits and `mp` is odd (`mp[0] & 1 == 1`).
/// Uses 6-step Hensel Newton lifting for `-mp[0]^(-1) mod 2^64`, constant-time `secDivR` domain
/// entry, precomputed power table `tab[j] = b^j * R mod mp` (`0 <= j < 2^win_k`), and a public
/// fixed-window `win_k` loop (`win_k` squarings + `secTabselect` + Montgomery multiply per window)
/// before Montgomery exit. Note: `enb`, `bn`, `n` are public.
pub fn powMod(
    rp: []Limb,
    bp: []const Limb,
    ep: [*]const Limb,
    enb: usize,
    mp: []const Limb,
    tp: [*]Limb,
) void {
    const n = mp.len;
    const bn = bp.len;
    std.debug.assert(n >= 1 and bn >= 1 and enb >= 1 and rp.len == n);
    std.debug.assert((mp[0] & 1) == 1);

    // Compute -mp[0]^(-1) mod 2^64
    var inv: Limb = mp[0];
    for (0..6) |_| {
        inv *%= 2 -% (mp[0] *% inv);
    }
    const m_prime: Limb = 0 -% inv;

    const win_k = secWindowWidth(enb);
    const nents: usize = @as(usize, 1) << @intCast(win_k);

    var off: usize = 0;
    const acc = tp[off .. off + n];
    off += n;
    const sel = tp[off .. off + n];
    off += n;
    const tmp_2n = tp[off .. off + 2 * n];
    off += 2 * n;
    const tab = tp[off .. off + nents * n];

    // Setup div scratch sits cleanly after tab[0..2*n] (within secPowmItch).
    const div_off = off + 2 * n;
    const div_work_len = @max(bn + n, 2 * n);
    const div_work = tp[div_off .. div_off + div_work_len];
    const div_itch = tp[div_off + div_work_len .. div_off + div_work_len + remScratchLimbs(div_work_len, n)];

    // tab[1] = bp * 2^(64*n) mod M in a single CT remainder pass
    @memset(div_work[0..n], 0);
    @memcpy(div_work[n .. n + bn], bp);
    rem(div_work[0 .. n + bn], mp, div_itch.ptr);
    @memcpy(tab[n .. 2 * n], div_work[0..n]);

    // tab[0] = 2^(64*n) mod M (= 1 in Montgomery domain)
    @memset(div_work[0..n], 0);
    div_work[n] = 1;
    rem(div_work[0 .. n + 1], mp, div_itch.ptr);
    @memcpy(tab[0..n], div_work[0..n]);

    // Precompute tab[j] = b^j * R mod M for j = 2 .. nents - 1 (public loop indices)
    for (2..nents) |j| {
        const dst = tab[j * n .. (j + 1) * n];
        if ((j & 1) == 0) {
            const half = j >> 1;
            montSqrCt(dst, tab[half * n .. (half + 1) * n], mp, m_prime, tmp_2n);
        } else {
            montMulCt(dst, tab[(j - 1) * n .. j * n], tab[n .. 2 * n], mp, m_prime, tmp_2n);
        }
    }

    // Fixed-window constant-time exponentiation from MSB to LSB
    const rem_bits = enb % @as(usize, win_k);
    const first_bits: u6 = if (rem_bits == 0) win_k else @intCast(rem_bits);
    var pos: usize = enb - first_bits;

    const first_w = extractWindowBits(ep, pos, first_bits);
    tableSelect(acc.ptr, tab.ptr, n, nents, first_w);

    while (pos > 0) {
        pos -= win_k;
        for (0..win_k) |_| {
            montSqrCt(acc, acc, mp, m_prime, tmp_2n);
        }
        const w = extractWindowBits(ep, pos, win_k);
        tableSelect(sel.ptr, tab.ptr, n, nents, w);
        montMulCt(acc, acc, sel, mp, m_prime, tmp_2n);
    }

    // Convert out of Montgomery domain: REDC(acc)
    // Reduce into scratch `sel` first so `rp == mp` cannot violate `montRedc1Ct` `noalias`.
    @memcpy(tmp_2n[0..n], acc);
    @memset(tmp_2n[n .. 2 * n], 0);
    montRedcCt(sel, tmp_2n, mp, m_prime);
    @memcpy(rp, sel);
}

/// Required scratch limb count (`5 * n`, min 1) for `secInvert`.
pub fn invertScratchLimbs(n: usize) usize {
    return @max(@as(usize, 1), 5 * n);
}

/// Constant-time modular inversion (`mpn_sec_invert` semantics): computes `vp = ap^(-1) mod mp`
/// in fixed `nbcnt` iterations of binary extended GCD (Stein/Kaliski) where `mp` is odd and
/// `nbcnt >= bitlen(ap) + bitlen(mp)` (e.g., `2 * 64 * n`).
/// Returns `1` if invertible (`u == 0 && v == 1` at loop end), `0` otherwise.
/// **Clobbers/zeroes `ap`** (`std.crypto.secureZero(Limb, ap)`) to avoid leaving input secret material in `ap`.
pub fn invert(
    vp: []Limb,
    ap: []Limb,
    mp: []const Limb,
    nbcnt: usize,
    tp: [*]Limb,
) c_int {
    const n = mp.len;
    std.debug.assert(vp.len == n and ap.len == n and n >= 1);
    std.debug.assert((mp[0] & 1) == 1);

    const u = tp[0..n];
    const v = tp[n .. 2 * n];
    const r = tp[2 * n .. 3 * n];
    const s = tp[3 * n .. 4 * n];
    const tmp = tp[4 * n .. 5 * n];

    @memcpy(u, ap);
    @memcpy(v, mp);
    @memset(r, 0);
    r[0] = 1;
    @memset(s, 0);

    // Note: ap may be clobbered per spec; zeroing avoids leaking input in ap
    std.crypto.secureZero(Limb, ap);

    for (0..nbcnt) |_| {
        const u_odd: Limb = u[0] & 1;
        const lt_flag: Limb = add_sub.subEqual(tmp, u, v);
        const do_swap: Limb = u_odd & lt_flag;

        conditionalSwap(do_swap, u.ptr, v.ptr, n);
        conditionalSwap(do_swap, r.ptr, s.ptr, n);

        _ = conditionalSub(u_odd, u, u, v);
        const r_borrow = conditionalSub(u_odd, r, r, s);
        _ = conditionalAdd(r_borrow, r, r, mp);

        // Halve u and r mod M
        _ = shift_bit.shiftRight(u, u, 1);
        const r_odd: Limb = r[0] & 1;
        const r_carry = conditionalAdd(r_odd, r, r, mp);
        _ = shift_bit.shiftRight(r, r, 1);
        r[n - 1] |= r_carry << 63;
    }

    @memcpy(vp, s);

    var u_acc: Limb = 0;
    var v_diff: Limb = v[0] ^ 1;
    for (0..n) |i| {
        u_acc |= u[i];
        if (i > 0) v_diff |= v[i];
    }
    const ok: Limb = (~constantTimeMask(u_acc)) & (~constantTimeMask(v_diff));
    return @intCast(ok & 1);
}

var rng_state: if (@bitSizeOf(usize) >= 64) std.atomic.Value(u64) else u64 =
    if (@bitSizeOf(usize) >= 64) .init(0x9e3779b97f4a7c15) else 0x9e3779b97f4a7c15;

/// Legacy non-cryptographic `xorshift64*` generator (Marsaglia 2003; Vigna 2016) with multiplier
/// `0x2545f4914f6cdd1d` and thread-safe monotonic CAS state update. **NOT a CSPRNG.**
fn nextRand64() u64 {
    if (@bitSizeOf(usize) < 64) {
        var x = rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        rng_state = x;
        return x *% 0x2545f4914f6cdd1d;
    }
    var cur = rng_state.load(.monotonic);
    while (true) {
        var x = cur;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        if (rng_state.cmpxchgWeak(cur, x, .monotonic, .monotonic)) |updated| {
            cur = updated;
        } else {
            return x *% 0x2545f4914f6cdd1d;
        }
    }
}

/// Populate `r1p` with uniform-looking non-cryptographic pseudo-random limbs (`mpn_random` semantics),
/// forcing MSW non-zero when `r1p.len > 0`. **Not cryptographically secure.**
pub fn random(r1p: []Limb) void {
    if (r1p.len == 0) return;
    for (r1p) |*limb| {
        limb.* = nextRand64();
    }
    if (r1p[r1p.len - 1] == 0) {
        r1p[r1p.len - 1] = 1;
    }
}

/// Populate `r1p` with alternating runs of identical `0` and `1` bits (`mpn_random2` semantics)
/// for stress-testing carry/borrow propagation across limb boundaries, forcing MSW non-zero.
/// **Not cryptographically secure.**
pub fn random2(r1p: []Limb) void {
    if (r1p.len == 0) return;
    var bit_val: u64 = 1;
    var run_rem: u32 = 1 + @as(u32, @truncate(nextRand64() % 16));
    for (0..r1p.len) |i| {
        var w: u64 = 0;
        for (0..64) |b| {
            if (run_rem == 0) {
                bit_val ^= 1;
                run_rem = 1 + @as(u32, @truncate(nextRand64() % 20));
            }
            w |= bit_val << @intCast(b);
            run_rem -= 1;
        }
        r1p[i] = w;
    }
    if (r1p[r1p.len - 1] == 0) {
        r1p[r1p.len - 1] = 1;
    }
}

// C ABI wrappers

fn c_mpn_random(r1p: [*]Limb, r1n: Size) callconv(.c) void {
    const len = types.sizeToUsize(r1n);
    random(r1p[0..len]);
}

fn c_mpn_random2(r1p: [*]Limb, r1n: Size) callconv(.c) void {
    const len = types.sizeToUsize(r1n);
    random2(r1p[0..len]);
}

fn c_mpn_cnd_add_n(cnd: Limb, rp: [*]Limb, s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    if (len == 0) return 0;
    return conditionalAdd(cnd, rp[0..len], s1p[0..len], s2p[0..len]);
}

fn c_mpn_cnd_sub_n(cnd: Limb, rp: [*]Limb, s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    if (len == 0) return 0;
    return conditionalSub(cnd, rp[0..len], s1p[0..len], s2p[0..len]);
}

fn c_mpn_cnd_swap(cnd: Limb, ap: [*]volatile Limb, bp: [*]volatile Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    conditionalSwap(cnd, ap, bp, len);
}

fn c_mpn_sec_tabselect(
    rp: [*]volatile Limb,
    tab: [*]volatile const Limb,
    n: Size,
    nents: Size,
    which: Size,
) callconv(.c) void {
    tableSelect(rp, tab, types.sizeToUsize(n), types.sizeToUsize(nents), types.sizeToUsize(which));
}

fn c_mpn_sec_add_1(rp: [*]Limb, ap: [*]const Limb, n: Size, b: Limb, tp: [*]Limb) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    if (len == 0) return b;
    return addLimb(rp[0..len], ap[0..len], b, tp);
}

fn c_mpn_sec_add_1_itch(n: Size) callconv(.c) Size {
    return @max(@as(Size, 1), n);
}

fn c_mpn_sec_sub_1(rp: [*]Limb, ap: [*]const Limb, n: Size, b: Limb, tp: [*]Limb) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    if (len == 0) return b;
    return subLimb(rp[0..len], ap[0..len], b, tp);
}

fn c_mpn_sec_sub_1_itch(n: Size) callconv(.c) Size {
    return @max(@as(Size, 1), n);
}

fn c_mpn_sec_mul(rp: [*]Limb, ap: [*]const Limb, an: Size, bp: [*]const Limb, bn: Size, tp: [*]Limb) callconv(.c) void {
    const al = types.sizeToUsize(an);
    const bl = types.sizeToUsize(bn);
    mul(rp[0 .. al + bl], ap[0..al], bp[0..bl], tp);
}

fn c_mpn_sec_mul_itch(an: Size, bn: Size) callconv(.c) Size {
    return @max(@as(Size, 1), an + bn);
}

fn c_mpn_sec_sqr(rp: [*]Limb, ap: [*]const Limb, an: Size, tp: [*]Limb) callconv(.c) void {
    const al = types.sizeToUsize(an);
    square(rp[0 .. 2 * al], ap[0..al], tp);
}

fn c_mpn_sec_sqr_itch(an: Size) callconv(.c) Size {
    return @max(@as(Size, 1), 2 * an);
}

fn c_mpn_sec_div_qr(qp: [*]Limb, np: [*]Limb, nn: Size, dp: [*]const Limb, dn: Size, tp: [*]Limb) callconv(.c) Limb {
    const nl = types.sizeToUsize(nn);
    const dl = types.sizeToUsize(dn);
    return divRem(qp, np[0..nl], dp[0..dl], tp);
}

fn c_mpn_sec_div_qr_itch(nn: Size, dn: Size) callconv(.c) Size {
    return @intCast(divRemScratchLimbs(types.sizeToUsize(nn), types.sizeToUsize(dn)));
}

fn c_mpn_sec_div_r(np: [*]Limb, nn: Size, dp: [*]const Limb, dn: Size, tp: [*]Limb) callconv(.c) void {
    const nl = types.sizeToUsize(nn);
    const dl = types.sizeToUsize(dn);
    rem(np[0..nl], dp[0..dl], tp);
}

fn c_mpn_sec_div_r_itch(nn: Size, dn: Size) callconv(.c) Size {
    return @intCast(remScratchLimbs(types.sizeToUsize(nn), types.sizeToUsize(dn)));
}

fn c_mpn_sec_powm(
    rp: [*]Limb,
    bp: [*]const Limb,
    bn: Size,
    ep: [*]const Limb,
    enb: BitCnt,
    mp: [*]const Limb,
    n: Size,
    tp: [*]Limb,
) callconv(.c) void {
    const bl = types.sizeToUsize(bn);
    const nl = types.sizeToUsize(n);
    powMod(rp[0..nl], bp[0..bl], ep, @intCast(enb), mp[0..nl], tp);
}

fn c_mpn_sec_powm_itch(bn: Size, enb: BitCnt, n: Size) callconv(.c) Size {
    return @intCast(powModScratchLimbs(types.sizeToUsize(bn), @intCast(enb), types.sizeToUsize(n)));
}

fn c_mpn_sec_invert(
    vp: [*]Limb,
    ap: [*]Limb,
    mp: [*]const Limb,
    n: Size,
    nbcnt: BitCnt,
    tp: [*]Limb,
) callconv(.c) c_int {
    const nl = types.sizeToUsize(n);
    return invert(vp[0..nl], ap[0..nl], mp[0..nl], @intCast(nbcnt), tp);
}

fn c_mpn_sec_invert_itch(n: Size) callconv(.c) Size {
    return @intCast(invertScratchLimbs(types.sizeToUsize(n)));
}

/// Export C ABI `mpn_random*`, `mpn_cnd_*`, and `mpn_sec_*` (`*_itch`) symbols into the link unit.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpn_random", "__gmpn_random", c_mpn_random);
    types.exportDual("mpn_random2", "__gmpn_random2", c_mpn_random2);
    types.exportDual("mpn_cnd_add_n", "__gmpn_cnd_add_n", c_mpn_cnd_add_n);
    types.exportDual("mpn_cnd_sub_n", "__gmpn_cnd_sub_n", c_mpn_cnd_sub_n);
    types.exportDual("mpn_cnd_swap", "__gmpn_cnd_swap", c_mpn_cnd_swap);
    types.exportDual("mpn_sec_tabselect", "__gmpn_sec_tabselect", c_mpn_sec_tabselect);
    types.exportDual("mpn_sec_add_1", "__gmpn_sec_add_1", c_mpn_sec_add_1);
    types.exportDual("mpn_sec_add_1_itch", "__gmpn_sec_add_1_itch", c_mpn_sec_add_1_itch);
    types.exportDual("mpn_sec_sub_1", "__gmpn_sec_sub_1", c_mpn_sec_sub_1);
    types.exportDual("mpn_sec_sub_1_itch", "__gmpn_sec_sub_1_itch", c_mpn_sec_sub_1_itch);
    types.exportDual("mpn_sec_mul", "__gmpn_sec_mul", c_mpn_sec_mul);
    types.exportDual("mpn_sec_mul_itch", "__gmpn_sec_mul_itch", c_mpn_sec_mul_itch);
    types.exportDual("mpn_sec_sqr", "__gmpn_sec_sqr", c_mpn_sec_sqr);
    types.exportDual("mpn_sec_sqr_itch", "__gmpn_sec_sqr_itch", c_mpn_sec_sqr_itch);
    types.exportDual("mpn_sec_div_qr", "__gmpn_sec_div_qr", c_mpn_sec_div_qr);
    types.exportDual("mpn_sec_div_qr_itch", "__gmpn_sec_div_qr_itch", c_mpn_sec_div_qr_itch);
    types.exportDual("mpn_sec_div_r", "__gmpn_sec_div_r", c_mpn_sec_div_r);
    types.exportDual("mpn_sec_div_r_itch", "__gmpn_sec_div_r_itch", c_mpn_sec_div_r_itch);
    types.exportDual("mpn_sec_powm", "__gmpn_sec_powm", c_mpn_sec_powm);
    types.exportDual("mpn_sec_powm_itch", "__gmpn_sec_powm_itch", c_mpn_sec_powm_itch);
    types.exportDual("mpn_sec_invert", "__gmpn_sec_invert", c_mpn_sec_invert);
    types.exportDual("mpn_sec_invert_itch", "__gmpn_sec_invert_itch", c_mpn_sec_invert_itch);
}

test "sec_powm and sec_invert match modular arithmetic" {
    const m = [_]Limb{ 0xffffffffffffffc5, 0x0000000000000003 }; // odd 2-limb modulus
    const base = [_]Limb{ 0x123456789abcdef1, 0x0000000000000001 };
    const exp = [_]Limb{ 0x10001 };
    var res: [2]Limb = undefined;
    var scratch: [64]Limb = undefined;
    powMod(&res, &base, &exp, 17, &m, &scratch);

    // Also test sec_invert: a * a^-1 mod m == 1
    var a_in = base;
    var inv_out: [2]Limb = undefined;
    const ok = invert(&inv_out, &a_in, &m, 2 * 128, &scratch);
    try std.testing.expectEqual(@as(c_int, 1), ok);

    var prod: [4]Limb = undefined;
    _ = try multiplication.mul(std.testing.allocator, &prod, &base, &inv_out);
    rem(&prod, &m, &scratch);
    try std.testing.expectEqualSlices(Limb, &[_]Limb{ 1, 0 }, prod[0..2]);

    // Non-invertible (a = 0)
    var zero_a = [_]Limb{ 0, 0 };
    try std.testing.expectEqual(@as(c_int, 0), invert(&inv_out, &zero_a, &m, 2 * 128, &scratch));

    // secPowm aliasing rp == mp, rp == bp, rp == ep, rp == bp == mp
    {
        var m_alias = m;
        var res_alias: [2]Limb = undefined;
        powMod(&res_alias, &base, &exp, 17, &m, &scratch);
        powMod(&m_alias, &base, &exp, 17, &m_alias, &scratch);
        try std.testing.expectEqualSlices(Limb, &res_alias, &m_alias);

        var b_alias = base;
        powMod(&b_alias, &b_alias, &exp, 17, &m, &scratch);
        try std.testing.expectEqualSlices(Limb, &res_alias, &b_alias);

        var e_alias = [_]Limb{ 0x10001, 0 };
        powMod(&e_alias, &base, &e_alias, 17, &m, &scratch);
        try std.testing.expectEqualSlices(Limb, &res_alias, &e_alias);
    }

    // Word-level secDivQr / secDivR differential checks across dn=1..12, shifts 0..63, and add-back edges
    {
        const div = @import("division.zig");
        var prng = std.Random.DefaultPrng.init(0x7365636469765f31);
        const rnd = prng.random();
        const shifts = [_]u6{ 0, 1, 17, 32, 63 };
        const dns = [_]usize{ 1, 2, 3, 4, 8, 12 };

        var np_buf: [24]Limb = undefined;
        var dp_buf: [12]Limb = undefined;
        var qp_buf: [24]Limb = undefined;
        var q_ref: [24]Limb = undefined;
        var r_ref: [12]Limb = undefined;
        var div_tp: [48]Limb = undefined;

        for (dns) |dn| {
            for (shifts) |sh| {
                for ([_]usize{ dn, dn + 1, dn + 4, dn + dn }) |nn| {
                    for (0..nn) |i| np_buf[i] = rnd.int(Limb);
                    for (0..dn) |i| dp_buf[i] = rnd.int(Limb);
                    dp_buf[dn - 1] = (@as(Limb, 1) << @intCast(63 - sh)) | (dp_buf[dn - 1] >> sh);
                    if (dp_buf[dn - 1] == 0) dp_buf[dn - 1] = 1;

                    var np_copy = np_buf;
                    try div.divRem(std.testing.allocator, &q_ref, &r_ref, 0, np_copy[0..nn], dp_buf[0..dn]);
                    const q_top = divRem(&qp_buf, np_copy[0..nn], dp_buf[0..dn], &div_tp);
                    try std.testing.expectEqual(q_ref[nn - dn], q_top);
                    try std.testing.expectEqualSlices(Limb, q_ref[0 .. nn - dn], qp_buf[0 .. nn - dn]);
                    try std.testing.expectEqualSlices(Limb, r_ref[0..dn], np_copy[0..dn]);

                    var np_r = np_buf;
                    rem(np_r[0..nn], dp_buf[0..dn], &div_tp);
                    try std.testing.expectEqualSlices(Limb, r_ref[0..dn], np_r[0..dn]);
                }
            }
        }

        // Explicit Knuth Algorithm D add-back / uj2 == d1 trigger case (d = [max, 2^63], u high close to d)
        var d_edge = [_]Limb{ std.math.maxInt(Limb), @as(Limb, 1) << 63 };
        var n_edge = [_]Limb{ std.math.maxInt(Limb) - 5, std.math.maxInt(Limb), @as(Limb, 1) << 63, @as(Limb, 1) << 62 };
        var n_ref = n_edge;
        try div.divRem(std.testing.allocator, &q_ref, &r_ref, 0, &n_ref, &d_edge);
        const q_edge_top = divRem(&qp_buf, &n_edge, &d_edge, &div_tp);
        try std.testing.expectEqual(q_ref[2], q_edge_top);
        try std.testing.expectEqualSlices(Limb, q_ref[0..2], qp_buf[0..2]);
        try std.testing.expectEqualSlices(Limb, r_ref[0..2], n_edge[0..2]);
    }
}
