// SPDX-License-Identifier: MIT OR Apache-2.0
//! Signed-magnitude arithmetic, shifts, and exact integer/IEEE-754 comparisons on `MpzStruct`.
//!
//! All `mpz_*` arithmetic operations support unrestricted pointer aliasing among `rop`, `op1`, and
//! `op2`: when `rop` aliases an input across `core.ensureAlloc`, source slices are rebound to the
//! newly grown `dst` buffer (for linear passes) or computed into scratch first (`mulMag`, `addmul`).
//! Self-multiplication `mulMag(..., x, x)` automatically promotes to `mpn_mul.sqr`.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const limbs_add_sub = @import("../limbs/add_sub.zig");
const limbs_mul = @import("../limbs/multiplication.zig");
const limbs_shift = @import("../limbs/shift_bit.zig");
const core = @import("core.zig");
const init_set = @import("init_set.zig");

const Limb = types.Limb;
const BitCnt = types.BitCount;
const MpzStruct = types.MpzStruct;

/// Unsigned limb-slice magnitude comparison: returns `-1` if `a < b`, `0` if `a == b`, `1` if `a > b`.
pub fn compareMagnitude(a: []const Limb, b: []const Limb) c_int {
    if (a.len < b.len) return -1;
    if (a.len > b.len) return 1;
    return limbs_shift.compare(a, b);
}

/// Core signed addition/subtraction `rop = (-1)^a_neg * |a| + (-1)^b_neg * |b|`.
/// Handles arbitrary aliasing: captures `a_alias`/`b_alias` BEFORE `core.ensureAlloc` (which may
/// reallocate `rop._mp_d`), then rebinds aliased slices to `dst[0..len]` (preserving inputs).
pub fn addSignedMagnitude(
    allocator: memory.Allocator,
    rop: *MpzStruct,
    a: []const Limb,
    a_neg: bool,
    b: []const Limb,
    b_neg: bool,
) memory.Allocator.Error!void {
    if (a.len == 0) {
        try core.setMagnitude(allocator, rop, b, b_neg);
        return;
    }
    if (b.len == 0) {
        try core.setMagnitude(allocator, rop, a, a_neg);
        return;
    }

    const a_alias = rop._mp_d != null and a.ptr == rop._mp_d.?;
    const b_alias = rop._mp_d != null and b.ptr == rop._mp_d.?;

    if (a_neg == b_neg) {
        const hi_len = @max(a.len, b.len);
        const dst = try core.ensureAllocation(allocator, rop, hi_len + 1);
        const a_cur: []const Limb = if (a_alias) dst[0..a.len] else a;
        const b_cur: []const Limb = if (b_alias) dst[0..b.len] else b;
        const carry = if (a_cur.len >= b_cur.len)
            limbs_add_sub.add(dst[0..a_cur.len], a_cur, b_cur)
        else
            limbs_add_sub.add(dst[0..b_cur.len], b_cur, a_cur);
        dst[hi_len] = carry;
        core.normalize(rop, hi_len + 1, a_neg);
        return;
    }

    const order = compareMagnitude(a, b);
    if (order == 0) {
        rop._mp_size = 0;
        return;
    }
    if (order > 0) {
        const dst = try core.ensureAllocation(allocator, rop, a.len);
        const a_cur: []const Limb = if (a_alias) dst[0..a.len] else a;
        const b_cur: []const Limb = if (b_alias) dst[0..b.len] else b;
        const borrow = limbs_add_sub.sub(dst[0..a_cur.len], a_cur, b_cur);
        std.debug.assert(borrow == 0);
        core.normalize(rop, a_cur.len, a_neg);
    } else {
        const dst = try core.ensureAllocation(allocator, rop, b.len);
        const a_cur: []const Limb = if (a_alias) dst[0..a.len] else a;
        const b_cur: []const Limb = if (b_alias) dst[0..b.len] else b;
        const borrow = limbs_add_sub.sub(dst[0..b_cur.len], b_cur, a_cur);
        std.debug.assert(borrow == 0);
        core.normalize(rop, b_cur.len, b_neg);
    }
}

/// Signed integer addition `rop = op1 + op2` (`mpz_add`).
pub fn add(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) memory.Allocator.Error!void {
    try addSignedMagnitude(allocator, rop, core.limbsConst(op1), core.isNegative(op1), core.limbsConst(op2), core.isNegative(op2));
}

/// Signed integer plus unsigned 64-bit scalar `rop = op1 + op2` (`mpz_add_ui`).
pub fn addU64(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: u64) memory.Allocator.Error!void {
    if (op2 == 0) {
        try init_set.set(allocator, rop, op1);
        return;
    }
    const b = [_]Limb{op2};
    try addSignedMagnitude(allocator, rop, core.limbsConst(op1), core.isNegative(op1), &b, false);
}

/// Signed integer subtraction `rop = op1 - op2` (`mpz_sub`).
pub fn sub(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) memory.Allocator.Error!void {
    try addSignedMagnitude(allocator, rop, core.limbsConst(op1), core.isNegative(op1), core.limbsConst(op2), !core.isNegative(op2));
}

/// Signed integer minus unsigned 64-bit scalar `rop = op1 - op2` (`mpz_sub_ui`).
pub fn subU64(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: u64) memory.Allocator.Error!void {
    if (op2 == 0) {
        try init_set.set(allocator, rop, op1);
        return;
    }
    const b = [_]Limb{op2};
    try addSignedMagnitude(allocator, rop, core.limbsConst(op1), core.isNegative(op1), &b, true);
}

/// Unsigned 64-bit scalar minus signed integer `rop = op1 - op2` (`mpz_ui_sub`).
pub fn u64Sub(allocator: memory.Allocator, rop: *MpzStruct, op1: u64, op2: *const MpzStruct) memory.Allocator.Error!void {
    if (op1 == 0) {
        try neg(allocator, rop, op2);
        return;
    }
    const a = [_]Limb{op1};
    try addSignedMagnitude(allocator, rop, &a, false, core.limbsConst(op2), !core.isNegative(op2));
}

/// Unsigned magnitude multiplication `rop = (-1)^neg_res * (|a| * |b|)`.
/// Automatically uses `mpn_mul.sqr` when `a.ptr == b.ptr and a.len == b.len`, and evaluates into
/// temporary scratch whenever `rop` aliases either input.
pub fn mulMagnitude(allocator: memory.Allocator, rop: *MpzStruct, a: []const Limb, b: []const Limb, neg_res: bool) memory.Allocator.Error!void {
    if (a.len == 0 or b.len == 0) {
        rop._mp_size = 0;
        return;
    }
    const prod_len = a.len + b.len;
    const aliased = rop._mp_d != null and (a.ptr == rop._mp_d.? or b.ptr == rop._mp_d.?);

    if (aliased) {
        var scratch: memory.ScratchBuffer(128) = .init(allocator);
        defer scratch.deinit();
        const tmp = try scratch.slice(prod_len);
        if (a.ptr == b.ptr and a.len == b.len) {
            try limbs_mul.square(allocator, tmp, a);
        } else if (a.len >= b.len) {
            _ = try limbs_mul.mul(allocator, tmp, a, b);
        } else {
            _ = try limbs_mul.mul(allocator, tmp, b, a);
        }
        try core.setMagnitude(allocator, rop, tmp, neg_res);
    } else {
        const dst = try core.ensureAllocation(allocator, rop, prod_len);
        if (a.ptr == b.ptr and a.len == b.len) {
            try limbs_mul.square(allocator, dst[0..prod_len], a);
        } else if (a.len >= b.len) {
            _ = try limbs_mul.mul(allocator, dst[0..prod_len], a, b);
        } else {
            _ = try limbs_mul.mul(allocator, dst[0..prod_len], b, a);
        }
        core.normalize(rop, prod_len, neg_res);
    }
}

/// Signed integer multiplication `rop = op1 * op2` (`mpz_mul`).
pub fn mul(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) memory.Allocator.Error!void {
    try mulMagnitude(allocator, rop, core.limbsConst(op1), core.limbsConst(op2), core.isNegative(op1) != core.isNegative(op2));
}

/// Multiply `op1` by unsigned 64-bit scalar `op2` (`mpz_mul_ui`).
pub fn mulU64(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: u64) memory.Allocator.Error!void {
    if (op1._mp_size == 0 or op2 == 0) {
        rop._mp_size = 0;
        return;
    }
    const n = core.magnitudeLength(op1);
    const neg_res = core.isNegative(op1);
    const dst = try core.ensureAllocation(allocator, rop, n + 1);
    const src: []const Limb = if (rop == op1) dst[0..n] else core.limbsConst(op1);
    dst[n] = limbs_mul.mulLimb(dst[0..n], src, op2);
    core.normalize(rop, n + 1, neg_res);
}

/// Multiply `op1` by signed 64-bit scalar `op2` (`@abs(op2)` handles `minInt(i64)`).
pub fn mulI64(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: i64) memory.Allocator.Error!void {
    if (op1._mp_size == 0 or op2 == 0) {
        rop._mp_size = 0;
        return;
    }
    const n = core.magnitudeLength(op1);
    const neg_res = core.isNegative(op1) != (op2 < 0);
    const mag: Limb = @abs(op2);
    const dst = try core.ensureAllocation(allocator, rop, n + 1);
    const src: []const Limb = if (rop == op1) dst[0..n] else core.limbsConst(op1);
    dst[n] = limbs_mul.mulLimb(dst[0..n], src, mag);
    core.normalize(rop, n + 1, neg_res);
}

/// Fused multiply-accumulate `rop += op1 * op2` (`mpz_addmul`).
pub fn addMul(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) memory.Allocator.Error!void {
    if (op1._mp_size == 0 or op2._mp_size == 0) return;
    var prod: MpzStruct = undefined;
    init_set.init(&prod);
    defer init_set.clear(allocator, &prod);
    try mul(allocator, &prod, op1, op2);
    try add(allocator, rop, rop, &prod);
}

/// Fused scalar multiply-accumulate `rop += op1 * op2` (`mpz_addmul_ui`).
pub fn addMulU64(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: u64) memory.Allocator.Error!void {
    if (op1._mp_size == 0 or op2 == 0) return;
    var prod: MpzStruct = undefined;
    init_set.init(&prod);
    defer init_set.clear(allocator, &prod);
    try mulU64(allocator, &prod, op1, op2);
    try add(allocator, rop, rop, &prod);
}

/// Fused multiply-subtract `rop -= op1 * op2` (`mpz_submul`).
pub fn subMul(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) memory.Allocator.Error!void {
    if (op1._mp_size == 0 or op2._mp_size == 0) return;
    var prod: MpzStruct = undefined;
    init_set.init(&prod);
    defer init_set.clear(allocator, &prod);
    try mul(allocator, &prod, op1, op2);
    try sub(allocator, rop, rop, &prod);
}

/// Fused scalar multiply-subtract `rop -= op1 * op2` (`mpz_submul_ui`).
pub fn subMulU64(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: u64) memory.Allocator.Error!void {
    if (op1._mp_size == 0 or op2 == 0) return;
    var prod: MpzStruct = undefined;
    init_set.init(&prod);
    defer init_set.clear(allocator, &prod);
    try mulU64(allocator, &prod, op1, op2);
    try sub(allocator, rop, rop, &prod);
}

/// Left bit-shift `rop = op1 * 2^bit_cnt` (`mpz_mul_2exp`).
/// Writes upper limbs high-to-low (`copyd` or `lshift`) before zeroing low `limb_shift`
/// limbs so in-place `rop == op1` never overwrites unread source limbs.
pub fn mul2Exp(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, bit_cnt: usize) memory.Allocator.Error!void {
    if (op1._mp_size == 0) {
        rop._mp_size = 0;
        return;
    }
    const limb_shift = bit_cnt / 64;
    const bit_shift: u6 = @intCast(bit_cnt % 64);
    const n = core.magnitudeLength(op1);
    const neg_res = core.isNegative(op1);
    const needed = n + limb_shift + @as(usize, @intFromBool(bit_shift != 0));
    const dst = try core.ensureAllocation(allocator, rop, needed);
    const src: []const Limb = if (rop == op1) dst[0..n] else core.limbsConst(op1);
    if (bit_shift == 0) {
        limbs_shift.copyDecreasing(dst[limb_shift .. limb_shift + n], src);
        @memset(dst[0..limb_shift], 0);
        core.normalize(rop, limb_shift + n, neg_res);
    } else {
        const hi = limbs_shift.shiftLeft(dst[limb_shift .. limb_shift + n], src, bit_shift);
        dst[limb_shift + n] = hi;
        @memset(dst[0..limb_shift], 0);
        core.normalize(rop, needed, neg_res);
    }
}

/// Negate `rop = -op` (`mpz_neg`); flips sign bit in $O(1)$ on self-assignment.
pub fn neg(allocator: memory.Allocator, rop: *MpzStruct, op: *const MpzStruct) memory.Allocator.Error!void {
    if (rop == op) {
        rop._mp_size = -rop._mp_size;
        return;
    }
    try core.setMagnitude(allocator, rop, core.limbsConst(op), !core.isNegative(op));
}

/// Absolute value `rop = |op|` (`mpz_abs`); clears sign bit in $O(1)$ on self-assignment.
pub fn abs(allocator: memory.Allocator, rop: *MpzStruct, op: *const MpzStruct) memory.Allocator.Error!void {
    if (rop == op) {
        if (rop._mp_size < 0) rop._mp_size = -rop._mp_size;
        return;
    }
    try core.setMagnitude(allocator, rop, core.limbsConst(op), false);
}

/// Signed comparison `mpz_cmp`: negative if `op1 < op2`, `0` if equal, positive if `op1 > op2`.
pub fn compare(op1: *const MpzStruct, op2: *const MpzStruct) c_int {
    const s1 = op1._mp_size;
    const s2 = op2._mp_size;
    if (s1 < s2) return -1;
    if (s1 > s2) return 1;
    if (s1 == 0) return 0;
    const c = limbs_shift.compare(core.limbsConst(op1), core.limbsConst(op2));
    return if (s1 < 0) -c else c;
}

/// Compare `op1` against signed 64-bit `op2` (`mpz_cmp_si` widened to `i64`).
pub fn compareI64(op1: *const MpzStruct, op2: i64) c_int {
    if (op2 == 0) return sign(op1);
    const s1 = op1._mp_size;
    if (op2 > 0) {
        if (s1 <= 0) return -1;
        if (s1 > 1) return 1;
        const a = op1._mp_d.?[0];
        const b: Limb = @intCast(op2);
        return if (a < b) -1 else @intFromBool(a > b);
    } else {
        if (s1 >= 0) return 1;
        if (s1 < -1) return -1;
        const a = op1._mp_d.?[0];
        const b: Limb = @abs(op2);
        return if (a > b) -1 else @intFromBool(a < b);
    }
}

/// Compare `op1` against unsigned 64-bit `op2` (`mpz_cmp_ui` widened to `u64`).
pub fn compareU64(op1: *const MpzStruct, op2: u64) c_int {
    const s1 = op1._mp_size;
    if (s1 < 0) return -1;
    if (op2 == 0) return @intFromBool(s1 > 0);
    if (s1 == 0) return -1;
    if (s1 > 1) return 1;
    const a = op1._mp_d.?[0];
    return if (a < op2) -1 else @intFromBool(a > op2);
}

/// Compare magnitudes `|op1|` vs `|op2|` (`mpz_cmpabs`).
pub fn compareAbs(op1: *const MpzStruct, op2: *const MpzStruct) c_int {
    return compareMagnitude(core.limbsConst(op1), core.limbsConst(op2));
}

/// Compare magnitude `|op1|` against unsigned 64-bit `op2` (`mpz_cmpabs_ui`).
pub fn compareAbsU64(op1: *const MpzStruct, op2: u64) c_int {
    const n = core.magnitudeLength(op1);
    if (n == 0) return if (op2 == 0) 0 else -1;
    if (n > 1) return 1;
    const a = op1._mp_d.?[0];
    return if (a < op2) -1 else @intFromBool(a > op2);
}

/// Exact comparison of integer magnitude `|op1|` vs IEEE 754 binary64 `|op2|` (`mpz_cmpabs_d`).
/// Matches public GNU MP behavior (returns `0` on `NaN`, `-1` for `+/-inf`, checks fractional
/// significand bits for `e <= 52` and nonzero bits below top 53 bits for `e > 52` rather than
/// rounding `|op1|` to `f64`).
pub fn compareAbsFloat64(op1: *const MpzStruct, op2: f64) c_int {
    if (std.math.isNan(op2)) return 0;
    const bits: u64 = @bitCast(op2);
    const exp_raw: i32 = @intCast((bits >> 52) & 0x7ff);
    const mant: u64 = bits & ((@as(u64, 1) << 52) - 1);

    if (exp_raw == 0 and mant == 0) {
        return @intFromBool(!core.isZero(op1));
    }
    if (core.isZero(op1)) return -1;
    if (exp_raw == 0x7ff) return -1;
    if (exp_raw < 1023) return 1;

    const e: usize = @intCast(exp_raw - 1023);
    const bl = core.bitLength(op1);
    if (bl > e + 1) return 1;
    if (bl < e + 1) return -1;

    const sig: u64 = (@as(u64, 1) << 52) | mant;
    const d = core.limbsConst(op1);
    if (e <= 52) {
        const shift: u6 = @intCast(52 - e);
        const int_part = sig >> shift;
        const frac_mask = (@as(u64, 1) << shift) - 1;
        const has_frac = (sig & frac_mask) != 0;
        const v = d[0];
        if (v > int_part) return 1;
        if (v < int_part) return -1;
        return if (has_frac) -1 else 0;
    }

    const n = d.len;
    const top_bits: usize = 64 - @as(usize, @clz(d[n - 1]));
    var top53: u64 = undefined;
    if (top_bits >= 53) {
        top53 = d[n - 1] >> @intCast(top_bits - 53);
    } else {
        const need: u6 = @intCast(53 - top_bits);
        top53 = (d[n - 1] << need) | (d[n - 2] >> @intCast(64 - @as(u7, need)));
    }
    if (top53 > sig) return 1;
    if (top53 < sig) return -1;

    // Check if any bit below the top 53 bits of |op1| is nonzero
    const low_bits = bl - 53;
    const full_low_limbs = low_bits / 64;
    const rem_bits: u6 = @intCast(low_bits % 64);
    for (0..full_low_limbs) |i| {
        if (d[i] != 0) return 1;
    }
    if (rem_bits > 0) {
        const mask = (@as(u64, 1) << rem_bits) - 1;
        if ((d[full_low_limbs] & mask) != 0) return 1;
    }
    return 0;
}

/// Exact comparison of signed integer `op1` vs IEEE 754 `f64` `op2` (`mpz_cmp_d`; `0` on `NaN`).
pub fn compareFloat64(op1: *const MpzStruct, op2: f64) c_int {
    if (std.math.isNan(op2)) return 0;
    const bits: u64 = @bitCast(op2);
    const d_neg = (bits >> 63) != 0;
    const exp_raw: i32 = @intCast((bits >> 52) & 0x7ff);
    const mant: u64 = bits & ((@as(u64, 1) << 52) - 1);
    if (exp_raw == 0 and mant == 0) return sign(op1);
    if (core.isZero(op1)) return if (d_neg) 1 else -1;
    const x_neg = core.isNegative(op1);
    if (x_neg != d_neg) return if (x_neg) -1 else 1;
    const c = compareAbsFloat64(op1, op2);
    return if (x_neg) -c else c;
}

/// Return `-1` if `op < 0`, `0` if `op == 0`, `+1` if `op > 0` (`mpz_sgn`).
pub fn sign(op: *const MpzStruct) c_int {
    if (op._mp_size < 0) return -1;
    if (op._mp_size > 0) return 1;
    return 0;
}

// C ABI wrappers

fn c_add(rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) callconv(.c) void {
    add(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_addUi(rop: *MpzStruct, op1: *const MpzStruct, op2: c_ulong) callconv(.c) void {
    addU64(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_sub(rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) callconv(.c) void {
    sub(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_subUi(rop: *MpzStruct, op1: *const MpzStruct, op2: c_ulong) callconv(.c) void {
    subU64(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_uiSub(rop: *MpzStruct, op1: c_ulong, op2: *const MpzStruct) callconv(.c) void {
    u64Sub(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_mul(rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) callconv(.c) void {
    mul(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_mulUi(rop: *MpzStruct, op1: *const MpzStruct, op2: c_ulong) callconv(.c) void {
    mulU64(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_mulSi(rop: *MpzStruct, op1: *const MpzStruct, op2: c_long) callconv(.c) void {
    mulI64(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_addmul(rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) callconv(.c) void {
    addMul(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_addmulUi(rop: *MpzStruct, op1: *const MpzStruct, op2: c_ulong) callconv(.c) void {
    addMulU64(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_submul(rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) callconv(.c) void {
    subMul(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_submulUi(rop: *MpzStruct, op1: *const MpzStruct, op2: c_ulong) callconv(.c) void {
    subMulU64(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_mul2exp(rop: *MpzStruct, op1: *const MpzStruct, op2: BitCnt) callconv(.c) void {
    mul2Exp(memory.mpAllocator(), rop, op1, @intCast(op2)) catch |e| memory.abortOnOom(e);
}
fn c_neg(rop: *MpzStruct, op: *const MpzStruct) callconv(.c) void {
    neg(memory.mpAllocator(), rop, op) catch |e| memory.abortOnOom(e);
}
fn c_abs(rop: *MpzStruct, op: *const MpzStruct) callconv(.c) void {
    abs(memory.mpAllocator(), rop, op) catch |e| memory.abortOnOom(e);
}
fn c_cmp(op1: *const MpzStruct, op2: *const MpzStruct) callconv(.c) c_int {
    return compare(op1, op2);
}
fn c_cmpSi(op1: *const MpzStruct, op2: c_long) callconv(.c) c_int {
    return compareI64(op1, op2);
}
fn c_cmpUi(op1: *const MpzStruct, op2: c_ulong) callconv(.c) c_int {
    return compareU64(op1, op2);
}
fn c_cmpabs(op1: *const MpzStruct, op2: *const MpzStruct) callconv(.c) c_int {
    return compareAbs(op1, op2);
}
fn c_cmpabsUi(op1: *const MpzStruct, op2: c_ulong) callconv(.c) c_int {
    return compareAbsU64(op1, op2);
}
fn c_cmpabsD(op1: *const MpzStruct, op2: f64) callconv(.c) c_int {
    return compareAbsFloat64(op1, op2);
}
fn c_cmpD(op1: *const MpzStruct, op2: f64) callconv(.c) c_int {
    return compareFloat64(op1, op2);
}
fn c_sgn(op: *const MpzStruct) callconv(.c) c_int {
    return sign(op);
}

/// Export C ABI `mpz_{add,sub,mul,addmul,submul,mul_2exp,neg,abs,cmp*,sgn}` symbols.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpz_add", "__gmpz_add", c_add);
    types.exportDual("mpz_add_ui", "__gmpz_add_ui", c_addUi);
    types.exportDual("mpz_sub", "__gmpz_sub", c_sub);
    types.exportDual("mpz_sub_ui", "__gmpz_sub_ui", c_subUi);
    types.exportDual("mpz_ui_sub", "__gmpz_ui_sub", c_uiSub);
    types.exportDual("mpz_mul", "__gmpz_mul", c_mul);
    types.exportDual("mpz_mul_si", "__gmpz_mul_si", c_mulSi);
    types.exportDual("mpz_mul_ui", "__gmpz_mul_ui", c_mulUi);
    types.exportDual("mpz_addmul", "__gmpz_addmul", c_addmul);
    types.exportDual("mpz_addmul_ui", "__gmpz_addmul_ui", c_addmulUi);
    types.exportDual("mpz_submul", "__gmpz_submul", c_submul);
    types.exportDual("mpz_submul_ui", "__gmpz_submul_ui", c_submulUi);
    types.exportDual("mpz_mul_2exp", "__gmpz_mul_2exp", c_mul2exp);
    types.exportDual("mpz_neg", "__gmpz_neg", c_neg);
    types.exportDual("mpz_abs", "__gmpz_abs", c_abs);

    types.exportDual("mpz_cmp", "__gmpz_cmp", c_cmp);
    types.exportDual("mpz_cmp_d", "__gmpz_cmp_d", c_cmpD);
    types.exportDual("mpz_cmp_si", "__gmpz_cmp_si", c_cmpSi);
    types.exportDual("mpz_cmp_ui", "__gmpz_cmp_ui", c_cmpUi);
    types.exportDual("mpz_cmpabs", "__gmpz_cmpabs", c_cmpabs);
    types.exportDual("mpz_cmpabs_d", "__gmpz_cmpabs_d", c_cmpabsD);
    types.exportDual("mpz_cmpabs_ui", "__gmpz_cmpabs_ui", c_cmpabsUi);
    types.exportDual("mpz_sgn", "__gmpz_sgn", c_sgn);
}

test "mpz add sub mul alias and cmp_d exactness" {
    const alloc = std.testing.allocator;
    var a: MpzStruct = undefined;
    var b: MpzStruct = undefined;
    try init_set.initSetI64(alloc, &a, -123456789);
    defer init_set.clear(alloc, &a);
    try init_set.initSetU64(alloc, &b, 987654321);
    defer init_set.clear(alloc, &b);

    try mul(alloc, &a, &a, &a); // self alias squaring
    try std.testing.expectEqual(@as(c_int, 1), sign(&a));
    try addMul(alloc, &a, &a, &b); // self alias addmul

    // cmp_d exact boundary at 2^53 and 2^53 + 1
    try core.setMagnitude(alloc, &a, &.{(@as(Limb, 1) << 53) + 1}, false);
    try std.testing.expectEqual(@as(c_int, 1), compareFloat64(&a, @floatFromInt(@as(u64, 1) << 53)));
    try init_set.setU64(alloc, &a, 5);
    try std.testing.expectEqual(@as(c_int, -1), compareFloat64(&a, 5.25));
    try std.testing.expectEqual(@as(c_int, 0), compareFloat64(&a, 5.0));
    try std.testing.expectEqual(@as(c_int, 1), compareFloat64(&a, 4.99));
}
