// SPDX-License-Identifier: MIT OR Apache-2.0
//! Side-channel-resistant (constant-time) Zig slice arithmetic interface (`lump.constant_time`).
//!
//! Security & buffer contracts:
//! - Execution time, branch outcomes, and memory accesses depend strictly on public slice lengths,
//!   table dimension `nents`, and bound `nbcnt`/`enb` — never on secret limb data, condition flags
//!   `cnd`, secret lookup index `which`, or exponent bits `ep`.
//! - Scratch slices `tp`: `addLimb`, `subLimb`, `mul`, and `square` take `tp` for symmetry with the GNU MP
//!   `*_itch` API (leaving `tp` unused; a `>= 1`-limb or zero-len dummy slice suffices). `divRem`, `rem`,
//!   `powMod`, and `invert` require `tp.len >= *ScratchLimbs(...)`.
//! - **In-place side effects**: `divRem`/`rem` overwrite `np[0..dp.len]` with the remainder; `invert`
//!   zeroes `ap` (`std.crypto.secureZero(Limb, ap)`) to scrub input key material.

const std = @import("std");
const types = @import("../types.zig");
const limbs_ct = @import("../limbs/constant_time.zig");

pub const Limb = types.Limb;

/// Constant-time `rp = s1 + (cnd != 0 ? s2 : 0)`, returning carry-out `{0, 1}`.
pub fn conditionalAdd(cnd: Limb, rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    if (rp.len != s1.len or s1.len != s2.len) @panic("constant_time.conditionalAdd: slice length mismatch");
    return limbs_ct.conditionalAdd(cnd, rp, s1, s2);
}

/// Constant-time `rp = s1 - (cnd != 0 ? s2 : 0)`, returning borrow-out `{0, 1}`.
pub fn conditionalSub(cnd: Limb, rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    if (rp.len != s1.len or s1.len != s2.len) @panic("constant_time.conditionalSub: slice length mismatch");
    return limbs_ct.conditionalSub(cnd, rp, s1, s2);
}

/// Constant-time conditional swap of volatile slices `ap` and `bp` (`ap.len == bp.len`).
pub fn conditionalSwap(cnd: Limb, ap: []volatile Limb, bp: []volatile Limb) void {
    if (ap.len != bp.len) @panic("constant_time.conditionalSwap: slice length mismatch");
    const n = ap.len;
    if (n == 0) return;
    limbs_ct.conditionalSwap(cnd, ap.ptr, bp.ptr, n);
}

/// Constant-time full-scan selection of entry `which` (`rp.len` limbs) out of `nents` entries in `tab`.
/// Public dimensions `rp.len`, `nents`, and `tab.len` are validated; `which` is never branched on
/// (an out-of-range secret `which >= nents` scans all `nents` entries and leaves `rp` zeroed).
pub fn tableSelect(rp: []volatile Limb, tab: []volatile const Limb, nents: usize, which: usize) void {
    if (rp.len == 0 or nents == 0) @panic("constant_time.tableSelect: invalid empty dimensions");
    const tab_need = std.math.mul(usize, rp.len, nents) catch @panic("constant_time.tableSelect: table size overflow");
    if (tab.len < tab_need) @panic("constant_time.tableSelect: table slice too short");
    limbs_ct.tableSelect(rp.ptr, tab.ptr, rp.len, nents, which);
}

/// Constant-time single-limb addition `rp = ap + b` across all limbs (`tp` unused).
pub fn addLimb(rp: []Limb, ap: []const Limb, b: Limb, tp: []Limb) Limb {
    if (rp.len != ap.len) @panic("constant_time.addLimb: slice length mismatch");
    return limbs_ct.addLimb(rp, ap, b, tp.ptr);
}

/// Constant-time single-limb subtraction `rp = ap - b` across all limbs (`tp` unused).
pub fn subLimb(rp: []Limb, ap: []const Limb, b: Limb, tp: []Limb) Limb {
    if (rp.len != ap.len) @panic("constant_time.subLimb: slice length mismatch");
    return limbs_ct.subLimb(rp, ap, b, tp.ptr);
}

/// Constant-time schoolbook product `rp[0 .. ap.len + bp.len] = ap * bp` (`tp` unused).
pub fn mul(rp: []Limb, ap: []const Limb, bp: []const Limb, tp: []Limb) void {
    if (ap.len == 0 or bp.len == 0) @panic("constant_time.mul: empty operand");
    const out_need = std.math.add(usize, ap.len, bp.len) catch @panic("constant_time.mul: output length overflow");
    if (rp.len < out_need) @panic("constant_time.mul: destination slice too short");
    limbs_ct.mul(rp[0..out_need], ap, bp, tp.ptr);
}

/// Constant-time schoolbook square `rp[0 .. 2 * ap.len] = ap^2` (`tp` unused).
pub fn square(rp: []Limb, ap: []const Limb, tp: []Limb) void {
    if (ap.len == 0) @panic("constant_time.square: empty operand");
    const out_need = std.math.mul(usize, 2, ap.len) catch @panic("constant_time.square: output length overflow");
    if (rp.len < out_need) @panic("constant_time.square: destination slice too short");
    limbs_ct.square(rp[0..out_need], ap, tp.ptr);
}

/// Required scratch limb count (`2 * dn`, min 1) for `divRem`.
pub fn divRemScratchLimbs(nn: usize, dn: usize) usize {
    return limbs_ct.divRemScratchLimbs(nn, dn);
}

/// Required scratch limb count (`2 * dn`, min 1) for `rem`.
pub fn remScratchLimbs(nn: usize, dn: usize) usize {
    return limbs_ct.remScratchLimbs(nn, dn);
}

/// Constant-time word-level division `np / dp`: writes quotient to `qp` (returning `q_top`)
/// and **overwrites `np[0..dp.len]` with remainder** (clobbering `np[dp.len..]`).
pub fn divRem(qp: []Limb, np: []Limb, dp: []const Limb, tp: []Limb) Limb {
    if (dp.len == 0 or np.len < dp.len) @panic("constant_time.divRem: invalid dividend/divisor lengths");
    if (dp[dp.len - 1] == 0) @panic("constant_time.divRem: divisor most significant limb must be non-zero");
    if (qp.len < np.len - dp.len) @panic("constant_time.divRem: quotient slice too short");
    if (tp.len < divRemScratchLimbs(np.len, dp.len)) @panic("constant_time.divRem: scratch slice smaller than divRemScratchLimbs");
    return limbs_ct.divRem(qp.ptr, np, dp, tp.ptr);
}

/// Constant-time word-level remainder: **overwrites `np[0..dp.len]` with `np mod dp`**
/// (clobbering `np[dp.len..]`).
pub fn rem(np: []Limb, dp: []const Limb, tp: []Limb) void {
    if (dp.len == 0 or np.len < dp.len) @panic("constant_time.rem: invalid dividend/divisor lengths");
    if (dp[dp.len - 1] == 0) @panic("constant_time.rem: divisor most significant limb must be non-zero");
    if (tp.len < remScratchLimbs(np.len, dp.len)) @panic("constant_time.rem: scratch slice smaller than remScratchLimbs");
    limbs_ct.rem(np, dp, tp.ptr);
}

/// Required scratch limb count `4 * n + max(2^win_k * n, 2 * n + max(bn + n, 2 * n) + 2 * n)` for `powMod`.
pub fn powModScratchLimbs(bn: usize, enb: usize, n: usize) usize {
    return limbs_ct.powModScratchLimbs(bn, enb, n);
}

/// Constant-time modular exponentiation `rp = bp^ep mod mp` (`mp` odd, `ep` has `enb` secret bits).
pub fn powMod(rp: []Limb, bp: []const Limb, ep: []const Limb, enb: usize, mp: []const Limb, tp: []Limb) void {
    if (mp.len == 0 or bp.len == 0 or enb == 0) @panic("constant_time.powMod: invalid empty operand or exponent");
    if ((mp[0] & 1) == 0) @panic("constant_time.powMod: modulus must be odd");
    if (mp[mp.len - 1] == 0) @panic("constant_time.powMod: modulus most significant limb must be non-zero");
    if (rp.len < mp.len) @panic("constant_time.powMod: result slice too short");
    if (ep.len < types.bitsToLimbs(enb)) @panic("constant_time.powMod: exponent slice too short for enb bits");
    if (tp.len < powModScratchLimbs(bp.len, enb, mp.len)) @panic("constant_time.powMod: scratch slice smaller than powModScratchLimbs");
    limbs_ct.powMod(rp[0..mp.len], bp, ep.ptr, enb, mp, tp.ptr);
}

/// Required scratch limb count (`5 * n`, min 1) for `invert`.
pub fn invertScratchLimbs(n: usize) usize {
    return limbs_ct.invertScratchLimbs(n);
}

/// Constant-time modular inverse `vp = ap^(-1) mod mp` in fixed `nbcnt` iterations (`mp` odd).
/// Returns `true` iff invertible; **zeroes `ap` in place** before returning.
pub fn invert(vp: []Limb, ap: []Limb, mp: []const Limb, nbcnt: usize, tp: []Limb) bool {
    if (mp.len == 0 or vp.len != mp.len or ap.len != mp.len) @panic("constant_time.invert: slice length mismatch");
    if ((mp[0] & 1) == 0) @panic("constant_time.invert: modulus must be odd");
    if (mp[mp.len - 1] == 0) @panic("constant_time.invert: modulus most significant limb must be non-zero");
    if (tp.len < invertScratchLimbs(mp.len)) @panic("constant_time.invert: scratch slice smaller than invertScratchLimbs");
    return limbs_ct.invert(vp, ap, mp, nbcnt, tp.ptr) != 0;
}
