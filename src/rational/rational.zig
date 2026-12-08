// SPDX-License-Identifier: MIT OR Apache-2.0
//! Arbitrary-precision rational numbers (`mpq_t` / `MpqStruct`).
//!
//! Representation invariants (per the public GNU MP manual):
//! - Rational value equals `_mp_num / _mp_den`.
//! - **Canonical form** (required before calling rational arithmetic or comparison functions,
//!   and maintained automatically by `add`, `sub`, `mul`, `div`, `mul2exp`, `div2exp`, `inv`,
//!   `setZ`, `setD`, `setF`, `canonicalize`):
//!   - `_mp_den > 0`,
//!   - `gcd(|_mp_num|, _mp_den) == 1`,
//!   - `0` is uniquely represented as `0 / 1`.
//! - **Non-canonicalizing raw setters** (`setU64`, `setI64`, `setSlice`, `setNum`, `setDen`):
//!   per the public GNU MP contract, these modify numerator/denominator directly without running
//!   `canonicalize`; callers must invoke `canonicalize` afterwards when non-canonical inputs occur.
//!
//! Algorithms and literature:
//! - Reduced-GCD rational addition/subtraction (`addSubImpl`): Peter Henrici, "A Subroutine for
//!   Computations with Rational Numbers", J. ACM 3(1), 1956, pp. 6–9;
//!   Donald E. Knuth, *TAOCP*, Vol. 2, 3rd ed., §4.5.1.
//! - Exact IEEE 754 binary64 conversion (`setD`, `getD`): normal and subnormal (`2^-1074`) handling,
//!   with GCD-free odd-significand scaling in `setD`.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const integer_core = @import("../integer/core.zig");
const integer_init = @import("../integer/init_set.zig");
const integer_arith = @import("../integer/arithmetic.zig");
const integer_div = @import("../integer/division.zig");
const integer_nt = @import("../integer/number_theory.zig");

const Allocator = std.mem.Allocator;
const Limb = types.Limb;
const BitCnt = types.BitCount;
const MpzStruct = types.MpzStruct;
const MpqStruct = types.MpqStruct;
const MpfStruct = types.MpfStruct;

// Public Zig API

/// Initialize rational `x = 0 / 1` (`mpq_init`).
pub fn init(allocator: Allocator, x: *MpqStruct) Allocator.Error!void {
    integer_init.init(&x._mp_num);
    integer_init.init(&x._mp_den);
    errdefer integer_init.clear(allocator, &x._mp_den);
    try integer_init.setU64(allocator, &x._mp_den, 1);
}

/// Release numerator and denominator limb buffers (`mpq_clear`).
pub fn clear(allocator: Allocator, x: *MpqStruct) void {
    integer_init.clear(allocator, &x._mp_num);
    integer_init.clear(allocator, &x._mp_den);
}

/// Reduce `op` in place to canonical form (`den > 0`, `gcd(|num|, den) == 1`, `0 -> 0/1`; `mpq_canonicalize`).
/// Precondition: `op._mp_den != 0`.
pub fn canonicalize(allocator: Allocator, op: *MpqStruct) Allocator.Error!void {
    std.debug.assert(op._mp_den._mp_size != 0);
    if (op._mp_num._mp_size == 0) {
        try integer_init.setU64(allocator, &op._mp_den, 1);
        return;
    }
    if (op._mp_den._mp_size < 0) {
        op._mp_num._mp_size = -op._mp_num._mp_size;
        op._mp_den._mp_size = -op._mp_den._mp_size;
    }
    if (integer_arith.compareU64(&op._mp_den, 1) == 0) return;

    var g: MpzStruct = undefined;
    integer_init.init(&g);
    defer integer_init.clear(allocator, &g);
    try integer_nt.gcd(allocator, &g, &op._mp_num, &op._mp_den);
    if (integer_arith.compareU64(&g, 1) > 0) {
        var q_num: MpzStruct = undefined;
        var q_den: MpzStruct = undefined;
        integer_init.init(&q_num);
        defer integer_init.clear(allocator, &q_num);
        integer_init.init(&q_den);
        defer integer_init.clear(allocator, &q_den);
        try integer_div.divExact(allocator, &q_num, &op._mp_num, &g);
        try integer_div.divExact(allocator, &q_den, &op._mp_den, &g);
        integer_init.swap(&op._mp_num, &q_num);
        integer_init.swap(&op._mp_den, &q_den);
    }
}

/// Assign rational `rop = op` (`mpq_set`). Pre-ensures both allocations before copying for OOM safety.
pub fn set(allocator: Allocator, rop: *MpqStruct, op: *const MpqStruct) Allocator.Error!void {
    if (rop == op) return;
    _ = try integer_core.ensureAllocation(allocator, &rop._mp_num, integer_core.magnitudeLength(&op._mp_num));
    _ = try integer_core.ensureAllocation(allocator, &rop._mp_den, integer_core.magnitudeLength(&op._mp_den));
    try integer_init.set(allocator, &rop._mp_num, &op._mp_num);
    try integer_init.set(allocator, &rop._mp_den, &op._mp_den);
}

/// Assign integer `rop = op / 1` (`mpq_set_z`).
pub fn setInteger(allocator: Allocator, rop: *MpqStruct, op: *const MpzStruct) Allocator.Error!void {
    _ = try integer_core.ensureAllocation(allocator, &rop._mp_num, integer_core.magnitudeLength(op));
    _ = try integer_core.ensureAllocation(allocator, &rop._mp_den, 1);
    try integer_init.set(allocator, &rop._mp_num, op);
    try integer_init.setU64(allocator, &rop._mp_den, 1);
}

/// Assign raw fraction `rop = op1 / op2` (`mpq_set_ui`) **without canonicalizing**.
pub fn setU64(allocator: Allocator, rop: *MpqStruct, op1: u64, op2: u64) Allocator.Error!void {
    _ = try integer_core.ensureAllocation(allocator, &rop._mp_num, if (op1 == 0) 0 else 1);
    _ = try integer_core.ensureAllocation(allocator, &rop._mp_den, if (op2 == 0) 0 else 1);
    try integer_init.setU64(allocator, &rop._mp_num, op1);
    try integer_init.setU64(allocator, &rop._mp_den, op2);
}

/// Assign raw signed fraction `rop = op1 / op2` (`mpq_set_si`) **without canonicalizing**.
pub fn setI64(allocator: Allocator, rop: *MpqStruct, op1: i64, op2: u64) Allocator.Error!void {
    _ = try integer_core.ensureAllocation(allocator, &rop._mp_num, if (op1 == 0) 0 else 1);
    _ = try integer_core.ensureAllocation(allocator, &rop._mp_den, if (op2 == 0) 0 else 1);
    try integer_init.setI64(allocator, &rop._mp_num, op1);
    try integer_init.setU64(allocator, &rop._mp_den, op2);
}

/// Parse `"num"` or `"num/den"` string in `base` (`mpq_set_str`) **without canonicalizing** (call
/// `canonicalize` afterwards if unreduced or negative denominator was parsed).
pub fn parseSlice(allocator: Allocator, rop: *MpqStruct, s: []const u8, base: c_int) Allocator.Error!integer_init.ParseResult {
    var tmp_num: MpzStruct = undefined;
    var tmp_den: MpzStruct = undefined;
    integer_init.init(&tmp_num);
    defer integer_init.clear(allocator, &tmp_num);
    integer_init.init(&tmp_den);
    defer integer_init.clear(allocator, &tmp_den);

    if (std.mem.indexOfScalar(u8, s, '/')) |slash| {
        const res1 = try integer_init.parseSlice(allocator, &tmp_num, s[0..slash], base);
        if (res1 != .ok) return res1;
        const res2 = try integer_init.parseSlice(allocator, &tmp_den, s[slash + 1 ..], base);
        if (res2 != .ok) return res2;
    } else {
        const res1 = try integer_init.parseSlice(allocator, &tmp_num, s, base);
        if (res1 != .ok) return res1;
        try integer_init.setU64(allocator, &tmp_den, 1);
    }
    integer_init.swap(&rop._mp_num, &tmp_num);
    integer_init.swap(&rop._mp_den, &tmp_den);
    return .ok;
}

/// Swap two rationals in $O(1)$ (`mpq_swap`).
pub fn swap(a: *MpqStruct, b: *MpqStruct) callconv(.c) void {
    integer_init.swap(&a._mp_num, &b._mp_num);
    integer_init.swap(&a._mp_den, &b._mp_den);
}

/// Convert IEEE 754 binary64 `op` to exact canonical rational `rop` (`mpq_set_d`).
/// Sets `0/1` for `+/-0.0`, `NaN`, or `Inf` (matching public GMP non-finite convention);
/// strips trailing zeros from the 52/53-bit significand `sig` so `sig_odd` is odd and no
/// GCD step is needed against `2^|-eff_shift|`.
pub fn setFloat64(allocator: Allocator, rop: *MpqStruct, op: f64) Allocator.Error!void {
    const bits: u64 = @bitCast(op);
    const is_neg = (bits >> 63) != 0;
    const exp_raw: i32 = @intCast((bits >> 52) & 0x7ff);
    const mant: u64 = bits & ((@as(u64, 1) << 52) - 1);

    var tmp_num: MpzStruct = undefined;
    var tmp_den: MpzStruct = undefined;
    integer_init.init(&tmp_num);
    defer integer_init.clear(allocator, &tmp_num);
    integer_init.init(&tmp_den);
    defer integer_init.clear(allocator, &tmp_den);

    if (exp_raw == 0x7ff or (exp_raw == 0 and mant == 0)) {
        try integer_init.setU64(allocator, &tmp_den, 1);
        integer_init.swap(&rop._mp_num, &tmp_num);
        integer_init.swap(&rop._mp_den, &tmp_den);
        return;
    }

    var sig: u64 = undefined;
    var shift: i32 = undefined;
    if (exp_raw == 0) {
        sig = mant;
        shift = 1 - 1023 - 52;
    } else {
        sig = (@as(u64, 1) << 52) | mant;
        shift = exp_raw - 1023 - 52;
    }

    const tz: u6 = @intCast(@ctz(sig));
    const sig_odd = sig >> tz;
    const eff_shift: i32 = shift + @as(i32, tz);

    try integer_core.setMagnitude(allocator, &tmp_num, &.{sig_odd}, false);
    try integer_init.setU64(allocator, &tmp_den, 1);
    if (eff_shift > 0) {
        try integer_arith.mul2Exp(allocator, &tmp_num, &tmp_num, @intCast(eff_shift));
    } else if (eff_shift < 0) {
        try integer_arith.mul2Exp(allocator, &tmp_den, &tmp_den, @intCast(-eff_shift));
    }
    if (is_neg) tmp_num._mp_size = -tmp_num._mp_size;
    integer_init.swap(&rop._mp_num, &tmp_num);
    integer_init.swap(&rop._mp_den, &tmp_den);
}

/// Convert multi-precision float `op` to exact canonical rational `rop` (`mpq_set_f`).
pub fn setFloat(allocator: Allocator, rop: *MpqStruct, op: *const MpfStruct) Allocator.Error!void {
    var tmp_num: MpzStruct = undefined;
    var tmp_den: MpzStruct = undefined;
    integer_init.init(&tmp_num);
    defer integer_init.clear(allocator, &tmp_num);
    integer_init.init(&tmp_den);
    defer integer_init.clear(allocator, &tmp_den);

    if (op._mp_size == 0) {
        try integer_init.setU64(allocator, &tmp_den, 1);
        integer_init.swap(&rop._mp_num, &tmp_num);
        integer_init.swap(&rop._mp_den, &tmp_den);
        return;
    }
    const is_neg = op._mp_size < 0;
    const n: usize = @abs(op._mp_size);
    const limbs = op._mp_d.?[0..n];

    try integer_core.setMagnitude(allocator, &tmp_num, limbs, is_neg);
    try integer_init.setU64(allocator, &tmp_den, 1);

    const limb_exp: i128 = @as(i128, op._mp_exp) - @as(i128, @intCast(n));
    const abs_limb_exp: u128 = @abs(limb_exp);
    const bit_shift: u128 = abs_limb_exp * 64;
    const base_limbs: u128 = if (limb_exp >= 0) @intCast(n) else 1;
    if (bit_shift > std.math.maxInt(usize) or base_limbs + abs_limb_exp > std.math.maxInt(c_int)) {
        return error.OutOfMemory;
    }
    if (limb_exp > 0) {
        try integer_arith.mul2Exp(allocator, &tmp_num, &tmp_num, @intCast(bit_shift));
    } else if (limb_exp < 0) {
        try integer_arith.mul2Exp(allocator, &tmp_den, &tmp_den, @intCast(bit_shift));
        var tmp_q = MpqStruct{ ._mp_num = tmp_num, ._mp_den = tmp_den };
        defer {
            tmp_num = tmp_q._mp_num;
            tmp_den = tmp_q._mp_den;
        }
        try canonicalize(allocator, &tmp_q);
    }
    integer_init.swap(&rop._mp_num, &tmp_num);
    integer_init.swap(&rop._mp_den, &tmp_den);
}

/// Convert `op` to IEEE 754 binary64 truncated toward zero (`mpq_get_d`).
/// Computes top `53` quotient bits via `shift = 53 - (bitLen(num) - bitLen(den))`,
/// handles overflow (`> 1023` -> `+/-inf`), underflow (`< -1074` -> `+/-0.0`), and exact
/// subnormal scaling (`* 2^1074` in `[-1074, -1023]`).
pub fn toFloat64(allocator: Allocator, op: *const MpqStruct) Allocator.Error!f64 {
    std.debug.assert(op._mp_den._mp_size != 0);
    if (op._mp_num._mp_size == 0) return 0.0;

    const is_neg = (op._mp_num._mp_size < 0) != (op._mp_den._mp_size < 0);
    const sign_bit: u64 = if (is_neg) (@as(u64, 1) << 63) else 0;

    // Early overflow/underflow exit in O(1) before allocating/shifting multi-gigabyte intermediates.
    const bl_n_early = integer_core.bitLength(&op._mp_num);
    const bl_d_early = integer_core.bitLength(&op._mp_den);
    const e_est: i128 = @as(i128, @intCast(bl_n_early)) - @as(i128, @intCast(bl_d_early));
    if (e_est > 1024) {
        return @bitCast(sign_bit | (@as(u64, 0x7ff) << 52));
    }
    if (e_est < -1075) {
        return @bitCast(sign_bit);
    }

    var num_abs: MpzStruct = undefined;
    var den_abs: MpzStruct = undefined;
    var q: MpzStruct = undefined;
    integer_init.init(&num_abs);
    defer integer_init.clear(allocator, &num_abs);
    integer_init.init(&den_abs);
    defer integer_init.clear(allocator, &den_abs);
    integer_init.init(&q);
    defer integer_init.clear(allocator, &q);

    try integer_arith.abs(allocator, &num_abs, &op._mp_num);
    try integer_arith.abs(allocator, &den_abs, &op._mp_den);

    const e_est_i64: i64 = @intCast(e_est);
    const shift: i64 = 53 - e_est_i64;

    if (shift >= 0) {
        try integer_arith.mul2Exp(allocator, &num_abs, &num_abs, @intCast(shift));
    } else {
        try integer_arith.mul2Exp(allocator, &den_abs, &den_abs, @intCast(-shift));
    }
    try integer_div.divTruncating(allocator, &q, &num_abs, &den_abs);

    const q_val: u64 = integer_init.getLimb(&q, 0);
    const q_bits = integer_core.bitLength(&q);
    const exp_unbiased: i64 = if (q_bits >= 54) e_est_i64 else e_est_i64 - 1;
    const mant53: u64 = if (q_bits >= 54) (q_val >> 1) else q_val;

    if (exp_unbiased > 1023) {
        return @bitCast(sign_bit | (@as(u64, 0x7ff) << 52));
    }
    if (exp_unbiased < -1022) {
        if (exp_unbiased < -1074) {
            return @bitCast(sign_bit);
        }
        try integer_arith.abs(allocator, &num_abs, &op._mp_num);
        try integer_arith.abs(allocator, &den_abs, &op._mp_den);
        try integer_arith.mul2Exp(allocator, &num_abs, &num_abs, 1074);
        try integer_div.divTruncating(allocator, &q, &num_abs, &den_abs);
        const sub_q = integer_init.getLimb(&q, 0);
        return @bitCast(sign_bit | sub_q);
    }

    const biased: u64 = @intCast(exp_unbiased + 1023);
    const frac: u64 = mant53 & ((@as(u64, 1) << 52) - 1);
    return @bitCast(sign_bit | (biased << 52) | frac);
}

/// Format `op` as allocated ASCII slice in `base`, omitting `"/1"` when denominator is `1`.
pub fn formatStringAlloc(allocator: Allocator, base: c_int, op: *const MpqStruct) Allocator.Error![]u8 {
    if (integer_arith.compareU64(&op._mp_den, 1) == 0) {
        return integer_init.formatStringAlloc(allocator, base, &op._mp_num);
    }
    const sn = try integer_init.formatStringAlloc(allocator, base, &op._mp_num);
    defer allocator.free(sn);
    const sd = try integer_init.formatStringAlloc(allocator, base, &op._mp_den);
    defer allocator.free(sd);

    const out = try allocator.alloc(u8, sn.len + 1 + sd.len);
    @memcpy(out[0..sn.len], sn);
    out[sn.len] = '/';
    @memcpy(out[sn.len + 1 ..], sd);
    return out;
}

/// Format `op` as NUL-terminated `"num/den"` (or `"num"` if `den == 1`) (`mpq_get_str`).
pub fn formatStringC(allocator: Allocator, str_opt: ?[*]u8, base: c_int, op: *const MpqStruct) Allocator.Error![*:0]u8 {
    if (integer_arith.compareU64(&op._mp_den, 1) == 0) {
        return integer_init.formatStringC(allocator, str_opt, base, &op._mp_num);
    }
    const sn = try integer_init.formatStringAlloc(allocator, base, &op._mp_num);
    defer allocator.free(sn);
    const sd = try integer_init.formatStringAlloc(allocator, base, &op._mp_den);
    defer allocator.free(sd);

    const total = sn.len + 1 + sd.len;
    const out = str_opt orelse try memory.allocBytes(allocator, total + 1);
    @memcpy(out[0..sn.len], sn);
    out[sn.len] = '/';
    @memcpy(out[sn.len + 1 .. total], sd);
    out[total] = 0;
    return @ptrCast(out);
}

/// Copy numerator of `rat` into `num` (`mpq_get_num`).
pub fn getNumerator(allocator: Allocator, num: *MpzStruct, rat: *const MpqStruct) Allocator.Error!void {
    try integer_init.set(allocator, num, &rat._mp_num);
}

/// Copy denominator of `rat` into `den` (`mpq_get_den`).
pub fn getDenominator(allocator: Allocator, den: *MpzStruct, rat: *const MpqStruct) Allocator.Error!void {
    try integer_init.set(allocator, den, &rat._mp_den);
}

/// Replace numerator of `rat` with `num` (`mpq_set_num`) **without canonicalizing**.
pub fn setNumerator(allocator: Allocator, rat: *MpqStruct, num: *const MpzStruct) Allocator.Error!void {
    try integer_init.set(allocator, &rat._mp_num, num);
}

/// Replace denominator of `rat` with `den` (`mpq_set_den`) **without canonicalizing**.
pub fn setDenominator(allocator: Allocator, rat: *MpqStruct, den: *const MpzStruct) Allocator.Error!void {
    try integer_init.set(allocator, &rat._mp_den, den);
}

/// Henrici (1956) / Knuth (§4.5.1) canonical rational addition/subtraction (`rop = op1 +/- op2`).
/// Computes `g = gcd(d1, d2)`: if `g == 1`, `n1*d2 +/- n2*d1` is automatically coprime to `d1*d2`;
/// if `g > 1`, divides out `g` early (`d1/g`, `d2/g`) and removes only the small remaining
/// common factor `gcd(t1, g)` at the end. Safe for arbitrary aliasing among `rop`, `op1`, `op2`.
fn addSubImpl(allocator: Allocator, rop: *MpqStruct, op1: *const MpqStruct, op2: *const MpqStruct, is_sub: bool) Allocator.Error!void {
    if (op2._mp_num._mp_size == 0) {
        try set(allocator, rop, op1);
        return;
    }
    if (op1._mp_num._mp_size == 0) {
        if (is_sub) try neg(allocator, rop, op2) else try set(allocator, rop, op2);
        return;
    }

    var g: MpzStruct = undefined;
    var d1g: MpzStruct = undefined;
    var d2g: MpzStruct = undefined;
    var t1: MpzStruct = undefined;
    var t2: MpzStruct = undefined;
    var num_res: MpzStruct = undefined;
    var den_res: MpzStruct = undefined;
    integer_init.init(&g);
    defer integer_init.clear(allocator, &g);
    integer_init.init(&d1g);
    defer integer_init.clear(allocator, &d1g);
    integer_init.init(&d2g);
    defer integer_init.clear(allocator, &d2g);
    integer_init.init(&t1);
    defer integer_init.clear(allocator, &t1);
    integer_init.init(&t2);
    defer integer_init.clear(allocator, &t2);
    integer_init.init(&num_res);
    defer integer_init.clear(allocator, &num_res);
    integer_init.init(&den_res);
    defer integer_init.clear(allocator, &den_res);

    try integer_nt.gcd(allocator, &g, &op1._mp_den, &op2._mp_den);
    if (integer_arith.compareU64(&g, 1) == 0) {
        try integer_arith.mul(allocator, &t1, &op1._mp_num, &op2._mp_den);
        try integer_arith.mul(allocator, &t2, &op2._mp_num, &op1._mp_den);
        if (is_sub) {
            try integer_arith.sub(allocator, &num_res, &t1, &t2);
        } else {
            try integer_arith.add(allocator, &num_res, &t1, &t2);
        }
        if (num_res._mp_size == 0) {
            try integer_init.setU64(allocator, &den_res, 1);
            integer_init.swap(&rop._mp_num, &num_res);
            integer_init.swap(&rop._mp_den, &den_res);
            return;
        }
        try integer_arith.mul(allocator, &den_res, &op1._mp_den, &op2._mp_den);
    } else {
        try integer_div.divExact(allocator, &d1g, &op1._mp_den, &g);
        try integer_div.divExact(allocator, &d2g, &op2._mp_den, &g);
        try integer_arith.mul(allocator, &t1, &op1._mp_num, &d2g);
        try integer_arith.mul(allocator, &t2, &op2._mp_num, &d1g);
        if (is_sub) {
            try integer_arith.sub(allocator, &t1, &t1, &t2);
        } else {
            try integer_arith.add(allocator, &t1, &t1, &t2);
        }
        if (t1._mp_size == 0) {
            try integer_init.setU64(allocator, &den_res, 1);
            integer_init.swap(&rop._mp_num, &num_res);
            integer_init.swap(&rop._mp_den, &den_res);
            return;
        }
        try integer_nt.gcd(allocator, &t2, &t1, &g);
        if (integer_arith.compareU64(&t2, 1) > 0) {
            try integer_div.divExact(allocator, &num_res, &t1, &t2);
            try integer_div.divExact(allocator, &t1, &op2._mp_den, &t2);
            try integer_arith.mul(allocator, &den_res, &d1g, &t1);
        } else {
            try integer_init.set(allocator, &num_res, &t1);
            try integer_arith.mul(allocator, &den_res, &d1g, &op2._mp_den);
        }
    }

    integer_init.swap(&rop._mp_num, &num_res);
    integer_init.swap(&rop._mp_den, &den_res);
}

/// Canonical rational addition `rop = op1 + op2` (`mpq_add`).
pub fn add(allocator: Allocator, rop: *MpqStruct, op1: *const MpqStruct, op2: *const MpqStruct) Allocator.Error!void {
    try addSubImpl(allocator, rop, op1, op2, false);
}

/// Canonical rational subtraction `rop = op1 - op2` (`mpq_sub`).
pub fn sub(allocator: Allocator, rop: *MpqStruct, op1: *const MpqStruct, op2: *const MpqStruct) Allocator.Error!void {
    try addSubImpl(allocator, rop, op1, op2, true);
}

/// Canonical rational multiplication `(n1/d1) * (n2/d2)` via Knuth (§4.5.1) cross-GCD cancellation:
/// cancels `g1 = gcd(n1, d2)` and `g2 = gcd(n2, d1)` BEFORE multiplying so the final product is reduced
/// without ever computing `gcd(n1*n2, d1*d2)`.
fn mulInternal(
    allocator: Allocator,
    rop: *MpqStruct,
    n1: *const MpzStruct,
    d1: *const MpzStruct,
    n2: *const MpzStruct,
    d2: *const MpzStruct,
) Allocator.Error!void {
    var num_res: MpzStruct = undefined;
    var den_res: MpzStruct = undefined;
    integer_init.init(&num_res);
    defer integer_init.clear(allocator, &num_res);
    integer_init.init(&den_res);
    defer integer_init.clear(allocator, &den_res);

    if (n1._mp_size == 0 or n2._mp_size == 0) {
        try integer_init.setU64(allocator, &den_res, 1);
        integer_init.swap(&rop._mp_num, &num_res);
        integer_init.swap(&rop._mp_den, &den_res);
        return;
    }

    var g1: MpzStruct = undefined;
    var g2: MpzStruct = undefined;
    var a: MpzStruct = undefined;
    var b: MpzStruct = undefined;
    var c: MpzStruct = undefined;
    var d: MpzStruct = undefined;
    integer_init.init(&g1);
    defer integer_init.clear(allocator, &g1);
    integer_init.init(&g2);
    defer integer_init.clear(allocator, &g2);
    integer_init.init(&a);
    defer integer_init.clear(allocator, &a);
    integer_init.init(&b);
    defer integer_init.clear(allocator, &b);
    integer_init.init(&c);
    defer integer_init.clear(allocator, &c);
    integer_init.init(&d);
    defer integer_init.clear(allocator, &d);

    try integer_nt.gcd(allocator, &g1, n1, d2);
    try integer_nt.gcd(allocator, &g2, n2, d1);

    if (integer_arith.compareU64(&g1, 1) > 0) {
        try integer_div.divExact(allocator, &a, n1, &g1);
        try integer_div.divExact(allocator, &d, d2, &g1);
    } else {
        try integer_init.set(allocator, &a, n1);
        try integer_init.set(allocator, &d, d2);
    }

    if (integer_arith.compareU64(&g2, 1) > 0) {
        try integer_div.divExact(allocator, &b, n2, &g2);
        try integer_div.divExact(allocator, &c, d1, &g2);
    } else {
        try integer_init.set(allocator, &b, n2);
        try integer_init.set(allocator, &c, d1);
    }

    try integer_arith.mul(allocator, &num_res, &a, &b);
    try integer_arith.mul(allocator, &den_res, &c, &d);
    integer_init.swap(&rop._mp_num, &num_res);
    integer_init.swap(&rop._mp_den, &den_res);
}

/// Canonical rational product `rop = op1 * op2` (`mpq_mul`).
pub fn mul(allocator: Allocator, rop: *MpqStruct, op1: *const MpqStruct, op2: *const MpqStruct) Allocator.Error!void {
    try mulInternal(allocator, rop, &op1._mp_num, &op1._mp_den, &op2._mp_num, &op2._mp_den);
}

/// Canonical rational quotient `rop = op1 / op2` (`mpq_div`), asserting `op2 != 0` and flipping sign if `op2 < 0`.
pub fn div(allocator: Allocator, rop: *MpqStruct, op1: *const MpqStruct, op2: *const MpqStruct) Allocator.Error!void {
    std.debug.assert(op2._mp_num._mp_size != 0);
    var n2 = try integer_core.copyToTemporary(allocator, &op2._mp_den);
    defer integer_init.clear(allocator, &n2);
    var d2 = try integer_core.copyToTemporary(allocator, &op2._mp_num);
    defer integer_init.clear(allocator, &d2);
    if (d2._mp_size < 0) {
        d2._mp_size = -d2._mp_size;
        n2._mp_size = -n2._mp_size;
    }
    try mulInternal(allocator, rop, &op1._mp_num, &op1._mp_den, &n2, &d2);
}

/// Count trailing zero bits of `|x|`.
fn tzMpz(x: *const MpzStruct) usize {
    const limbs = integer_core.limbsConst(x);
    for (limbs, 0..) |w, i| {
        if (w != 0) return i * 64 + @as(usize, @ctz(w));
    }
    return limbs.len * 64;
}

/// Canonical power-of-two scaling `rop = op1 * 2^bits` (`mpq_mul_2exp`), canceling `min(bits, v_2(den))`
/// factors of 2 directly from denominator before shifting numerator left by the remainder.
pub fn mul2Exp(allocator: Allocator, rop: *MpqStruct, op1: *const MpqStruct, bits: usize) Allocator.Error!void {
    var tmp_num: MpzStruct = undefined;
    var tmp_den: MpzStruct = undefined;
    integer_init.init(&tmp_num);
    defer integer_init.clear(allocator, &tmp_num);
    integer_init.init(&tmp_den);
    defer integer_init.clear(allocator, &tmp_den);

    if (op1._mp_num._mp_size == 0) {
        try integer_init.setU64(allocator, &tmp_den, 1);
        integer_init.swap(&rop._mp_num, &tmp_num);
        integer_init.swap(&rop._mp_den, &tmp_den);
        return;
    }
    const tz_den = tzMpz(&op1._mp_den);
    const cancel = @min(bits, tz_den);
    try integer_arith.mul2Exp(allocator, &tmp_num, &op1._mp_num, bits - cancel);
    try integer_div.divTruncating2Exp(allocator, &tmp_den, &op1._mp_den, cancel);
    integer_init.swap(&rop._mp_num, &tmp_num);
    integer_init.swap(&rop._mp_den, &tmp_den);
}

/// Canonical power-of-two division `rop = op1 / 2^bits` (`mpq_div_2exp`), canceling `min(bits, v_2(num))`
/// factors of 2 directly from numerator before shifting denominator left by the remainder.
pub fn div2Exp(allocator: Allocator, rop: *MpqStruct, op1: *const MpqStruct, bits: usize) Allocator.Error!void {
    var tmp_num: MpzStruct = undefined;
    var tmp_den: MpzStruct = undefined;
    integer_init.init(&tmp_num);
    defer integer_init.clear(allocator, &tmp_num);
    integer_init.init(&tmp_den);
    defer integer_init.clear(allocator, &tmp_den);

    if (op1._mp_num._mp_size == 0) {
        try integer_init.setU64(allocator, &tmp_den, 1);
        integer_init.swap(&rop._mp_num, &tmp_num);
        integer_init.swap(&rop._mp_den, &tmp_den);
        return;
    }
    const tz_num = tzMpz(&op1._mp_num);
    const cancel = @min(bits, tz_num);
    try integer_div.divTruncating2Exp(allocator, &tmp_num, &op1._mp_num, cancel);
    try integer_arith.mul2Exp(allocator, &tmp_den, &op1._mp_den, bits - cancel);
    integer_init.swap(&rop._mp_num, &tmp_num);
    integer_init.swap(&rop._mp_den, &tmp_den);
}

/// Negate `rop = -op` (`mpq_neg`).
pub fn neg(allocator: Allocator, rop: *MpqStruct, op: *const MpqStruct) Allocator.Error!void {
    if (rop != op) {
        _ = try integer_core.ensureAllocation(allocator, &rop._mp_num, integer_core.magnitudeLength(&op._mp_num));
        _ = try integer_core.ensureAllocation(allocator, &rop._mp_den, integer_core.magnitudeLength(&op._mp_den));
        try integer_init.set(allocator, &rop._mp_den, &op._mp_den);
    }
    try integer_arith.neg(allocator, &rop._mp_num, &op._mp_num);
}

/// Absolute value `rop = |op|` (`mpq_abs`).
pub fn abs(allocator: Allocator, rop: *MpqStruct, op: *const MpqStruct) Allocator.Error!void {
    if (rop != op) {
        _ = try integer_core.ensureAllocation(allocator, &rop._mp_num, integer_core.magnitudeLength(&op._mp_num));
        _ = try integer_core.ensureAllocation(allocator, &rop._mp_den, integer_core.magnitudeLength(&op._mp_den));
        try integer_init.set(allocator, &rop._mp_den, &op._mp_den);
    }
    try integer_arith.abs(allocator, &rop._mp_num, &op._mp_num);
}

/// Reciprocal `rop = 1 / op` (`mpq_inv`), asserting `op != 0` and moving negative sign to numerator.
pub fn invert(allocator: Allocator, rop: *MpqStruct, op: *const MpqStruct) Allocator.Error!void {
    std.debug.assert(op._mp_num._mp_size != 0);
    const neg_num = op._mp_num._mp_size < 0;
    if (rop == op) {
        integer_init.swap(&rop._mp_num, &rop._mp_den);
    } else {
        _ = try integer_core.ensureAllocation(allocator, &rop._mp_num, integer_core.magnitudeLength(&op._mp_den));
        _ = try integer_core.ensureAllocation(allocator, &rop._mp_den, integer_core.magnitudeLength(&op._mp_num));
        try integer_init.set(allocator, &rop._mp_num, &op._mp_den);
        try integer_init.set(allocator, &rop._mp_den, &op._mp_num);
    }
    if (neg_num) {
        rop._mp_num._mp_size = -rop._mp_num._mp_size;
        rop._mp_den._mp_size = -rop._mp_den._mp_size;
    }
}

/// Signed rational comparison `mpq_cmp`: compares signs, denominator-1 shortcut, then
/// `bitLen(|n1|) + bitLen(|d2|)` vs `bitLen(|n2|) + bitLen(|d1|)` (difference `>= 2` proves order
/// without cross-multiplying, since `2^(k-1) <= |x| < 2^k`), else exact `n1*d2` vs `n2*d1`.
pub fn compare(allocator: Allocator, op1: *const MpqStruct, op2: *const MpqStruct) Allocator.Error!c_int {
    const s1 = integer_arith.sign(&op1._mp_num);
    const s2 = integer_arith.sign(&op2._mp_num);
    if (s1 < s2) return -1;
    if (s1 > s2) return 1;
    if (s1 == 0) return 0;

    if (integer_arith.compareU64(&op1._mp_den, 1) == 0 and integer_arith.compareU64(&op2._mp_den, 1) == 0) {
        return integer_arith.compare(&op1._mp_num, &op2._mp_num);
    }

    const bl1: i64 = @as(i64, @intCast(integer_core.bitLength(&op1._mp_num))) + @as(i64, @intCast(integer_core.bitLength(&op2._mp_den)));
    const bl2: i64 = @as(i64, @intCast(integer_core.bitLength(&op2._mp_num))) + @as(i64, @intCast(integer_core.bitLength(&op1._mp_den)));
    if (bl1 - bl2 >= 2) return s1;
    if (bl2 - bl1 >= 2) return -s1;

    var lhs: MpzStruct = undefined;
    var rhs: MpzStruct = undefined;
    integer_init.init(&lhs);
    defer integer_init.clear(allocator, &lhs);
    integer_init.init(&rhs);
    defer integer_init.clear(allocator, &rhs);

    try integer_arith.mul(allocator, &lhs, &op1._mp_num, &op2._mp_den);
    try integer_arith.mul(allocator, &rhs, &op2._mp_num, &op1._mp_den);
    return integer_arith.compare(&lhs, &rhs);
}

/// Compare rational `op1` against integer `op2` (`mpq_cmp_z`).
pub fn compareInteger(allocator: Allocator, op1: *const MpqStruct, op2: *const MpzStruct) Allocator.Error!c_int {
    const one_limb = [_]Limb{1};
    const q2 = MpqStruct{
        ._mp_num = op2.*,
        ._mp_den = MpzStruct{ ._mp_alloc = 0, ._mp_size = 1, ._mp_d = @constCast(&one_limb) },
    };
    return compare(allocator, op1, &q2);
}

/// Compare rational `op1` against unsigned ratio `num2 / den2` (`mpq_cmp_ui`).
pub fn compareU64(allocator: Allocator, op1: *const MpqStruct, num2: u64, den2: u64) Allocator.Error!c_int {
    std.debug.assert(den2 != 0);
    const n2_limb = [_]Limb{num2};
    const d2_limb = [_]Limb{den2};
    const q2 = MpqStruct{
        ._mp_num = MpzStruct{ ._mp_alloc = 0, ._mp_size = if (num2 == 0) 0 else 1, ._mp_d = @constCast(&n2_limb) },
        ._mp_den = MpzStruct{ ._mp_alloc = 0, ._mp_size = 1, ._mp_d = @constCast(&d2_limb) },
    };
    return compare(allocator, op1, &q2);
}

/// Compare rational `op1` against signed ratio `num2 / den2` (`mpq_cmp_si`).
pub fn compareI64(allocator: Allocator, op1: *const MpqStruct, num2: i64, den2: u64) Allocator.Error!c_int {
    std.debug.assert(den2 != 0);
    const n2_limb = [_]Limb{@abs(num2)};
    const d2_limb = [_]Limb{den2};
    const q2 = MpqStruct{
        ._mp_num = MpzStruct{
            ._mp_alloc = 0,
            ._mp_size = if (num2 == 0) 0 else (if (num2 < 0) @as(c_int, -1) else 1),
            ._mp_d = @constCast(&n2_limb),
        },
        ._mp_den = MpzStruct{ ._mp_alloc = 0, ._mp_size = 1, ._mp_d = @constCast(&d2_limb) },
    };
    return compare(allocator, op1, &q2);
}

/// Return sign of `op` (`-1`, `0`, or `1`; `mpq_sgn`), assuming canonical `den > 0`.
pub fn sign(op: *const MpqStruct) callconv(.c) c_int {
    return integer_arith.sign(&op._mp_num);
}

/// Fast rational equality test (`mpq_equal`), comparing numerators and denominators directly
/// without GCD reduction (assumes both operands are canonicalized).
pub fn equal(op1: *const MpqStruct, op2: *const MpqStruct) bool {
    return integer_arith.compare(&op1._mp_num, &op2._mp_num) == 0 and
        integer_arith.compare(&op1._mp_den, &op2._mp_den) == 0;
}

/// Truncate rational `op` toward zero to integer `rop` (`mpz_set_q`).
pub fn toIntegerTruncating(allocator: Allocator, rop: *MpzStruct, op: *const MpqStruct) Allocator.Error!void {
    try integer_div.divTruncating(allocator, rop, &op._mp_num, &op._mp_den);
}

// Public C ABI wrappers

fn c_init(x: *MpqStruct) callconv(.c) void {
    init(memory.mpAllocator(), x) catch |err| memory.abortOnOom(err);
}
fn c_clear(x: *MpqStruct) callconv(.c) void {
    clear(memory.mpAllocator(), x);
}
fn c_canonicalize(op: *MpqStruct) callconv(.c) void {
    canonicalize(memory.mpAllocator(), op) catch |err| memory.abortOnOom(err);
}
fn c_set(rop: *MpqStruct, op: *const MpqStruct) callconv(.c) void {
    set(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_setZ(rop: *MpqStruct, op: *const MpzStruct) callconv(.c) void {
    setInteger(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_setUi(rop: *MpqStruct, op1: c_ulong, op2: c_ulong) callconv(.c) void {
    setU64(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_setSi(rop: *MpqStruct, op1: c_long, op2: c_ulong) callconv(.c) void {
    setI64(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_setStr(rop: *MpqStruct, str_ptr: [*:0]const u8, base: c_int) callconv(.c) c_int {
    const res = parseSlice(memory.mpAllocator(), rop, std.mem.span(str_ptr), base) catch |err| memory.abortOnOom(err);
    return if (res == .ok) 0 else -1;
}
fn c_setD(rop: *MpqStruct, op: f64) callconv(.c) void {
    setFloat64(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_setF(rop: *MpqStruct, op: *const MpfStruct) callconv(.c) void {
    setFloat(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_getD(op: *const MpqStruct) callconv(.c) f64 {
    return toFloat64(memory.mpAllocator(), op) catch |err| memory.abortOnOom(err);
}
fn c_getStr(str_opt: ?[*]u8, base: c_int, op: *const MpqStruct) callconv(.c) [*:0]u8 {
    return formatStringC(memory.mpAllocator(), str_opt, base, op) catch |err| memory.abortOnOom(err);
}
fn c_getNum(num: *MpzStruct, rat: *const MpqStruct) callconv(.c) void {
    getNumerator(memory.mpAllocator(), num, rat) catch |err| memory.abortOnOom(err);
}
fn c_getDen(den: *MpzStruct, rat: *const MpqStruct) callconv(.c) void {
    getDenominator(memory.mpAllocator(), den, rat) catch |err| memory.abortOnOom(err);
}
fn c_setNum(rat: *MpqStruct, num: *const MpzStruct) callconv(.c) void {
    setNumerator(memory.mpAllocator(), rat, num) catch |err| memory.abortOnOom(err);
}
fn c_setDen(rat: *MpqStruct, den: *const MpzStruct) callconv(.c) void {
    setDenominator(memory.mpAllocator(), rat, den) catch |err| memory.abortOnOom(err);
}
fn c_add(rop: *MpqStruct, op1: *const MpqStruct, op2: *const MpqStruct) callconv(.c) void {
    add(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_sub(rop: *MpqStruct, op1: *const MpqStruct, op2: *const MpqStruct) callconv(.c) void {
    sub(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_mul(rop: *MpqStruct, op1: *const MpqStruct, op2: *const MpqStruct) callconv(.c) void {
    mul(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_mul2exp(rop: *MpqStruct, op1: *const MpqStruct, op2: BitCnt) callconv(.c) void {
    mul2Exp(memory.mpAllocator(), rop, op1, @intCast(op2)) catch |err| memory.abortOnOom(err);
}
fn c_div(rop: *MpqStruct, op1: *const MpqStruct, op2: *const MpqStruct) callconv(.c) void {
    div(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_div2exp(rop: *MpqStruct, op1: *const MpqStruct, op2: BitCnt) callconv(.c) void {
    div2Exp(memory.mpAllocator(), rop, op1, @intCast(op2)) catch |err| memory.abortOnOom(err);
}
fn c_neg(rop: *MpqStruct, op: *const MpqStruct) callconv(.c) void {
    neg(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_abs(rop: *MpqStruct, op: *const MpqStruct) callconv(.c) void {
    abs(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_inv(rop: *MpqStruct, op: *const MpqStruct) callconv(.c) void {
    invert(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_cmp(op1: *const MpqStruct, op2: *const MpqStruct) callconv(.c) c_int {
    return compare(memory.mpAllocator(), op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_cmpZ(op1: *const MpqStruct, op2: *const MpzStruct) callconv(.c) c_int {
    return compareInteger(memory.mpAllocator(), op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_cmpUi(op1: *const MpqStruct, num2: c_ulong, den2: c_ulong) callconv(.c) c_int {
    return compareU64(memory.mpAllocator(), op1, num2, den2) catch |err| memory.abortOnOom(err);
}
fn c_cmpSi(op1: *const MpqStruct, num2: c_long, den2: c_ulong) callconv(.c) c_int {
    return compareI64(memory.mpAllocator(), op1, num2, den2) catch |err| memory.abortOnOom(err);
}
fn c_equal(op1: *const MpqStruct, op2: *const MpqStruct) callconv(.c) c_int {
    return @intFromBool(equal(op1, op2));
}
fn c_mpzSetQ(rop: *MpzStruct, op: *const MpqStruct) callconv(.c) void {
    toIntegerTruncating(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}

/// Export C ABI `mpq_*` and `mpz_set_q` symbols into the link unit.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpq_init", "__gmpq_init", c_init);
    types.exportDual("mpq_clear", "__gmpq_clear", c_clear);
    types.exportDual("mpq_canonicalize", "__gmpq_canonicalize", c_canonicalize);

    types.exportDual("mpq_set", "__gmpq_set", c_set);
    types.exportDual("mpq_set_z", "__gmpq_set_z", c_setZ);
    types.exportDual("mpq_set_ui", "__gmpq_set_ui", c_setUi);
    types.exportDual("mpq_set_si", "__gmpq_set_si", c_setSi);
    types.exportDual("mpq_set_str", "__gmpq_set_str", c_setStr);
    types.exportDual("mpq_swap", "__gmpq_swap", swap);
    types.exportDual("mpq_set_d", "__gmpq_set_d", c_setD);
    types.exportDual("mpq_set_f", "__gmpq_set_f", c_setF);

    types.exportDual("mpq_get_d", "__gmpq_get_d", c_getD);
    types.exportDual("mpq_get_str", "__gmpq_get_str", c_getStr);
    types.exportDual("mpq_get_num", "__gmpq_get_num", c_getNum);
    types.exportDual("mpq_get_den", "__gmpq_get_den", c_getDen);
    types.exportDual("mpq_set_num", "__gmpq_set_num", c_setNum);
    types.exportDual("mpq_set_den", "__gmpq_set_den", c_setDen);

    types.exportDual("mpq_add", "__gmpq_add", c_add);
    types.exportDual("mpq_sub", "__gmpq_sub", c_sub);
    types.exportDual("mpq_mul", "__gmpq_mul", c_mul);
    types.exportDual("mpq_mul_2exp", "__gmpq_mul_2exp", c_mul2exp);
    types.exportDual("mpq_div", "__gmpq_div", c_div);
    types.exportDual("mpq_div_2exp", "__gmpq_div_2exp", c_div2exp);
    types.exportDual("mpq_neg", "__gmpq_neg", c_neg);
    types.exportDual("mpq_abs", "__gmpq_abs", c_abs);
    types.exportDual("mpq_inv", "__gmpq_inv", c_inv);

    types.exportDual("mpq_cmp", "__gmpq_cmp", c_cmp);
    types.exportDual("mpq_cmp_z", "__gmpq_cmp_z", c_cmpZ);
    types.exportDual("mpq_cmp_ui", "__gmpq_cmp_ui", c_cmpUi);
    types.exportDual("mpq_cmp_si", "__gmpq_cmp_si", c_cmpSi);
    types.exportDual("mpq_sgn", "__gmpq_sgn", sign);
    types.exportDual("mpq_equal", "__gmpq_equal", c_equal);

    types.exportDual("mpz_set_q", "__gmpz_set_q", c_mpzSetQ);
}

test "mpq canonical arithmetic and exact IEEE set_d/get_d" {
    const allocator = std.testing.allocator;
    var a: MpqStruct = undefined;
    var b: MpqStruct = undefined;
    var c: MpqStruct = undefined;
    try init(allocator, &a);
    defer clear(allocator, &a);
    try init(allocator, &b);
    defer clear(allocator, &b);
    try init(allocator, &c);
    defer clear(allocator, &c);

    try setI64(allocator, &a, -6, 9);
    try canonicalize(allocator, &a);
    try std.testing.expectEqual(@as(i64, -2), integer_init.getI64(&a._mp_num));
    try std.testing.expectEqual(@as(u64, 3), integer_init.getU64(&a._mp_den));

    try setU64(allocator, &b, 1, 6);
    try add(allocator, &c, &a, &b);
    try std.testing.expectEqual(@as(i64, -1), integer_init.getI64(&c._mp_num));
    try std.testing.expectEqual(@as(u64, 2), integer_init.getU64(&c._mp_den));

    const subnormal: f64 = 5e-320;
    try setFloat64(allocator, &a, subnormal);
    try std.testing.expectEqual(subnormal, try toFloat64(allocator, &a));
}

test "mpq getD O(1) extreme overflow/underflow early exit and setF shift overflow guard" {
    const allocator = std.testing.allocator;
    var q: MpqStruct = undefined;
    try init(allocator, &q);
    defer clear(allocator, &q);

    // 2^200_000 / 3 -> +inf in O(1)
    try integer_init.setU64(allocator, &q._mp_num, 1);
    try integer_arith.mul2Exp(allocator, &q._mp_num, &q._mp_num, 200_000);
    try integer_init.setU64(allocator, &q._mp_den, 3);
    try std.testing.expectEqual(std.math.inf(f64), try toFloat64(allocator, &q));

    q._mp_num._mp_size = -q._mp_num._mp_size;
    try std.testing.expectEqual(-std.math.inf(f64), try toFloat64(allocator, &q));

    // 3 / 2^200_000 -> +0.0 / -0.0 in O(1)
    mpq_swap_ends: {
        integer_init.swap(&q._mp_num, &q._mp_den);
        q._mp_den._mp_size = @intCast(@abs(q._mp_den._mp_size));
        q._mp_num._mp_size = 1;
        try std.testing.expectEqual(@as(f64, 0.0), try toFloat64(allocator, &q));
        q._mp_num._mp_size = -1;
        const nzero = try toFloat64(allocator, &q);
        try std.testing.expectEqual(@as(u64, @as(u64, 1) << 63), @as(u64, @bitCast(nzero)));
        break :mpq_swap_ends;
    }

    // setF huge _mp_exp must return error.OutOfMemory rather than silently wrapping or @intCast panicking
    const ro_limb = [_]Limb{1};
    const huge_neg_f = MpfStruct{
        ._mp_prec = 2,
        ._mp_size = 1,
        ._mp_exp = std.math.minInt(types.Exponent),
        ._mp_d = @constCast(&ro_limb),
    };
    try std.testing.expectError(error.OutOfMemory, setFloat(allocator, &q, &huge_neg_f));

    const huge_pos_f = MpfStruct{
        ._mp_prec = 2,
        ._mp_size = 1,
        ._mp_exp = std.math.maxInt(types.Exponent),
        ._mp_d = @constCast(&ro_limb),
    };
    if (@bitSizeOf(types.Exponent) >= 64) {
        try std.testing.expectError(error.OutOfMemory, setFloat(allocator, &q, &huge_pos_f));
    } else {
        try std.testing.expectError(error.OutOfMemory, setFloat(std.testing.failing_allocator, &q, &huge_pos_f));
    }
}
