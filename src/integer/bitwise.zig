// SPDX-License-Identifier: MIT OR Apache-2.0
//! Infinite-precision two's-complement bitwise operations on sign-magnitude `MpzStruct`.
//!
//! Mathematical model (per the public GNU MP manual):
//! - Non-negative integers `x >= 0` behave as having infinitely many `0` bits above their MSW.
//! - Negative integers `x < 0` behave as two's-complement `-(2^K) + ...` with infinitely many
//!   `1` sign-extension bits; equivalently, `~x = -(x + 1)` (`x >= 0 <=> ~x < 0`).
//! - Streaming two's complement without temporary buffers:
//!   Because `-|x| = ~|x| + 1`, iterating from LSW (`i = 0`) upward flips bits `~w +% carry`
//!   where `carry` starts at `1` and becomes `0` permanently after the first non-zero limb (`w != 0`).
//!   Similarly, `tstbit(x < 0, k)` checks `k` against the lowest set bit index `tz = ctz(|x|)`:
//!   bits `< tz` are `0`, bit `tz` is `1`, and bits `> tz` are inverted (`^ 1`) or `1` past MSW.
//! - Functions whose count would be infinite (`popcount(x < 0)`, `hamdist` on opposite signs,
//!   unfound `scan0(x >= 0)`? — note `scan0(x >= 0)` finds the trailing `0` at `limbs.len * 64` or
//!   first `0` bit, whereas `scan1(x >= 0)` above MSW returns `null` / `~@as(mp_bitcnt_t, 0)`).

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const limbs_shift = @import("../limbs/shift_bit.zig");
const core = @import("core.zig");
const init_set = @import("init_set.zig");
const arith = @import("arithmetic.zig");

const Limb = types.Limb;
const BitCnt = types.BitCount;
const MpzStruct = types.MpzStruct;

/// Elementwise bitwise boolean combinator (`and`, `ior`, `xor`).
const BitLogicOp = enum { and_op, ior_op, xor_op };

/// Apply boolean combinator `op` to matching limbs `a` and `b`.
inline fn applyLogicOp(comptime op: BitLogicOp, a: Limb, b: Limb) Limb {
    return switch (op) {
        .and_op => a & b,
        .ior_op => a | b,
        .xor_op => a ^ b,
    };
}

/// Single-pass streaming infinite two's-complement bitwise operation (`and`, `ior`, `xor`).
/// Computes sign-extension bits on the fly (`~w +% carry` with `if (w != 0) carry = 0`),
/// applies `op`, and when `res_neg` holds converts the negative two's-complement result back to
/// sign-magnitude in `dst[0 .. max_len + 1]` (storing final `out_carry` at `dst[max_len]` for
/// boundary cases like `-(2^64 - 1) & -2 == -2^64`). Handles arbitrary aliasing across `ensureAlloc`.
fn bitOp(comptime op: BitLogicOp, allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) memory.Allocator.Error!void {
    const a_neg = core.isNegative(op1);
    const b_neg = core.isNegative(op2);
    const a_len = core.magnitudeLength(op1);
    const b_len = core.magnitudeLength(op2);
    const max_len = @max(a_len, b_len);

    if (max_len == 0) {
        rop._mp_size = 0;
        return;
    }

    const res_neg = switch (op) {
        .and_op => a_neg and b_neg,
        .ior_op => a_neg or b_neg,
        .xor_op => a_neg != b_neg,
    };

    const a_alias = rop._mp_d != null and op1._mp_d != null and op1._mp_d.? == rop._mp_d.?;
    const b_alias = rop._mp_d != null and op2._mp_d != null and op2._mp_d.? == rop._mp_d.?;

    const needed = max_len + @as(usize, @intFromBool(res_neg));
    const dst = try core.ensureAllocation(allocator, rop, needed);
    const a_cur: []const Limb = if (a_len == 0) &.{} else (if (a_alias) dst[0..a_len] else op1._mp_d.?[0..a_len]);
    const b_cur: []const Limb = if (b_len == 0) &.{} else (if (b_alias) dst[0..b_len] else op2._mp_d.?[0..b_len]);

    var a_carry: Limb = if (a_neg) 1 else 0;
    var b_carry: Limb = if (b_neg) 1 else 0;
    var out_carry: Limb = if (res_neg) 1 else 0;

    for (0..max_len) |i| {
        const a_tc: Limb = if (!a_neg)
            (if (i < a_cur.len) a_cur[i] else 0)
        else if (i < a_cur.len) blk: {
            const w = a_cur[i];
            const val = (~w) +% a_carry;
            if (w != 0) a_carry = 0;
            break :blk val;
        } else std.math.maxInt(Limb);

        const b_tc: Limb = if (!b_neg)
            (if (i < b_cur.len) b_cur[i] else 0)
        else if (i < b_cur.len) blk: {
            const w = b_cur[i];
            const val = (~w) +% b_carry;
            if (w != 0) b_carry = 0;
            break :blk val;
        } else std.math.maxInt(Limb);

        const r_tc = applyLogicOp(op, a_tc, b_tc);
        if (!res_neg) {
            dst[i] = r_tc;
        } else {
            const sum = @addWithOverflow(~r_tc, out_carry);
            dst[i] = sum[0];
            out_carry = sum[1];
        }
    }

    if (res_neg) {
        dst[max_len] = out_carry;
    }
    core.normalize(rop, needed, res_neg);
}

/// Bitwise AND in infinite two's complement (`mpz_and`).
pub fn bitAnd(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) memory.Allocator.Error!void {
    try bitOp(.and_op, allocator, rop, op1, op2);
}

/// Bitwise inclusive OR in infinite two's complement (`mpz_ior`).
pub fn bitOr(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) memory.Allocator.Error!void {
    try bitOp(.ior_op, allocator, rop, op1, op2);
}

/// Bitwise XOR in infinite two's complement (`mpz_xor`).
pub fn bitXor(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) memory.Allocator.Error!void {
    try bitOp(.xor_op, allocator, rop, op1, op2);
}

/// One's complement `rop = ~op = -(op + 1)` (`mpz_com`).
pub fn bitNot(allocator: memory.Allocator, rop: *MpzStruct, op: *const MpzStruct) memory.Allocator.Error!void {
    try arith.addU64(allocator, rop, op, 1);
    try arith.neg(allocator, rop, rop);
}

/// Population count (`mpz_popcount`): count of `1` bits if `op >= 0`, or `null` if `op < 0`
/// (mapped to `~0UL` / `maxInt(BitCnt)` in the C wrapper because negative values have infinitely many `1`s).
pub fn popCount(op: *const MpzStruct) ?usize {
    if (op._mp_size < 0) return null;
    if (op._mp_size == 0) return 0;
    return @intCast(limbs_shift.popCount(core.limbsConst(op)));
}

/// Hamming distance between `op1` and `op2` (`mpz_hamdist`): uses `hamdist(~op1, ~op2)` when both
/// negative and returns `null` (`~0UL` in C) when signs differ (infinitely many differing sign bits).
pub fn hammingDistance(allocator: memory.Allocator, op1: *const MpzStruct, op2: *const MpzStruct) memory.Allocator.Error!?usize {
    const n1 = core.isNegative(op1);
    const n2 = core.isNegative(op2);
    if (n1 != n2) return null;

    if (!n1) {
        const l1 = core.limbsConst(op1);
        const l2 = core.limbsConst(op2);
        const min_l = @min(l1.len, l2.len);
        var total: usize = 0;
        for (0..min_l) |i| {
            total += @popCount(l1[i] ^ l2[i]);
        }
        for (min_l..l1.len) |i| total += @popCount(l1[i]);
        for (min_l..l2.len) |i| total += @popCount(l2[i]);
        return total;
    }

    var a: MpzStruct = undefined;
    init_set.init(&a);
    defer init_set.clear(allocator, &a);
    var b: MpzStruct = undefined;
    init_set.init(&b);
    defer init_set.clear(allocator, &b);

    try arith.abs(allocator, &a, op1);
    try arith.abs(allocator, &b, op2);
    try arith.subU64(allocator, &a, &a, 1);
    try arith.subU64(allocator, &b, &b, 1);
    return hammingDistance(allocator, &a, &b);
}

/// Find index >= `start_bit` of first `0` bit in non-negative `limbs` (always exists at or before `limbs.len * 64`).
fn scan0NonNeg(limbs: []const Limb, start_bit: usize) usize {
    const start_limb = start_bit / 64;
    if (start_limb >= limbs.len) return start_bit;

    const bit_off: u6 = @intCast(start_bit % 64);
    for (start_limb..limbs.len) |i| {
        var w = ~limbs[i];
        if (i == start_limb) {
            w &= (@as(Limb, std.math.maxInt(Limb)) << bit_off);
        }
        if (w != 0) {
            return i * 64 + @ctz(w);
        }
    }
    return limbs.len * 64;
}

/// Find index >= `start_bit` of first `1` bit in non-negative `limbs`, or `null` if none exists.
fn scan1NonNeg(limbs: []const Limb, start_bit: usize) ?usize {
    const start_limb = start_bit / 64;
    if (start_limb >= limbs.len) return null;

    const bit_off: u6 = @intCast(start_bit % 64);
    for (start_limb..limbs.len) |i| {
        var w = limbs[i];
        if (i == start_limb) {
            w &= (@as(Limb, std.math.maxInt(Limb)) << bit_off);
        }
        if (w != 0) {
            return i * 64 + @ctz(w);
        }
    }
    return null;
}

/// Scan for first `0` bit at index >= `starting_bit` (`mpz_scan0`; returns `null` -> `~0UL` when
/// `op < 0` has only `1` bits from `starting_bit` upward). Uses `scan1NonNeg(|op| - 1)` for `op < 0`.
pub fn scan0(allocator: memory.Allocator, op: *const MpzStruct, starting_bit: usize) memory.Allocator.Error!?usize {
    if (op._mp_size >= 0) {
        return scan0NonNeg(core.limbsConst(op), starting_bit);
    }
    var m: MpzStruct = undefined;
    init_set.init(&m);
    defer init_set.clear(allocator, &m);
    try arith.abs(allocator, &m, op);
    try arith.subU64(allocator, &m, &m, 1);
    return scan1NonNeg(core.limbsConst(&m), starting_bit);
}

/// Scan for first `1` bit at index >= `starting_bit` (`mpz_scan1`; returns `null` -> `~0UL` when
/// `op >= 0` has no `1` bits at or above `starting_bit`). Uses `scan0NonNeg(|op| - 1)` for `op < 0`.
pub fn scan1(allocator: memory.Allocator, op: *const MpzStruct, starting_bit: usize) memory.Allocator.Error!?usize {
    if (op._mp_size >= 0) {
        return scan1NonNeg(core.limbsConst(op), starting_bit);
    }
    var m: MpzStruct = undefined;
    init_set.init(&m);
    defer init_set.clear(allocator, &m);
    try arith.abs(allocator, &m, op);
    try arith.subU64(allocator, &m, &m, 1);
    return scan0NonNeg(core.limbsConst(&m), starting_bit);
}

/// Test bit `bit_index` in infinite two's complement (`mpz_tstbit`) in $O(1)$ space.
/// For negative `op`, finds lowest set bit `tz` of `|op|`: bits `< tz` are `false`,
/// bit `tz` is `true`, bits `[tz + 1, 64 * len)` are inverted, and bits `>= 64 * len` are `true`.
pub fn testBit(op: *const MpzStruct, bit_index: usize) bool {
    if (op._mp_size == 0) return false;
    const limbs = core.limbsConst(op);
    const limb_idx = bit_index / 64;
    const bit_off: u6 = @intCast(bit_index % 64);

    if (op._mp_size > 0) {
        if (limb_idx >= limbs.len) return false;
        return ((limbs[limb_idx] >> bit_off) & 1) != 0;
    }

    // Negative: find lowest set bit tz of |op|
    var tz: usize = 0;
    for (limbs, 0..) |w, i| {
        if (w != 0) {
            tz = i * 64 + @as(usize, @ctz(w));
            break;
        }
    }
    if (bit_index < tz) return false;
    if (bit_index == tz) return true;
    if (limb_idx >= limbs.len) return true;
    return (((limbs[limb_idx] >> bit_off) & 1) ^ 1) != 0;
}

fn setBitNonNeg(allocator: memory.Allocator, rop: *MpzStruct, bit_index: usize) memory.Allocator.Error!void {
    const limb_idx = bit_index / 64;
    const bit_off: u6 = @intCast(bit_index % 64);
    const old_len = core.magnitudeLength(rop);
    const new_len = @max(old_len, limb_idx + 1);
    const dst = try core.ensureAllocation(allocator, rop, new_len);
    if (new_len > old_len) {
        @memset(dst[old_len..new_len], 0);
    }
    dst[limb_idx] |= @as(Limb, 1) << bit_off;
    core.normalize(rop, new_len, false);
}

fn clrBitNonNeg(allocator: memory.Allocator, rop: *MpzStruct, bit_index: usize) memory.Allocator.Error!void {
    const limb_idx = bit_index / 64;
    const bit_off: u6 = @intCast(bit_index % 64);
    const old_len = core.magnitudeLength(rop);
    if (limb_idx >= old_len) return;
    const dst = try core.ensureAllocation(allocator, rop, old_len);
    dst[limb_idx] &= ~(@as(Limb, 1) << bit_off);
    core.normalize(rop, old_len, false);
}

fn comBitNonNeg(allocator: memory.Allocator, rop: *MpzStruct, bit_index: usize) memory.Allocator.Error!void {
    const limb_idx = bit_index / 64;
    const bit_off: u6 = @intCast(bit_index % 64);
    const old_len = core.magnitudeLength(rop);
    const new_len = @max(old_len, limb_idx + 1);
    const dst = try core.ensureAllocation(allocator, rop, new_len);
    if (new_len > old_len) {
        @memset(dst[old_len..new_len], 0);
    }
    dst[limb_idx] ^= @as(Limb, 1) << bit_off;
    core.normalize(rop, new_len, false);
}

/// Set bit `bit_index` to `1` in infinite two's complement (`mpz_setbit`).
/// For negative `rop = -(m + 1)` (`m = |rop| - 1`), setting bit in `~m` clears bit `bit_index` in `m`.
pub fn setBit(allocator: memory.Allocator, rop: *MpzStruct, bit_index: usize) memory.Allocator.Error!void {
    if (rop._mp_size >= 0) {
        try setBitNonNeg(allocator, rop, bit_index);
        return;
    }
    // -(m + 1) with bit set in ~m == clrbit in m
    var tmp = try core.copyToTemporary(allocator, rop);
    defer init_set.clear(allocator, &tmp);
    try arith.abs(allocator, &tmp, &tmp);
    try arith.subU64(allocator, &tmp, &tmp, 1);
    try clrBitNonNeg(allocator, &tmp, bit_index);
    try bitNot(allocator, &tmp, &tmp);
    init_set.swap(rop, &tmp);
}

/// Clear bit `bit_index` to `0` in infinite two's complement (`mpz_clrbit`).
/// For negative `rop = -(m + 1)`, clearing bit in `~m` sets bit `bit_index` in `m`.
pub fn clearBit(allocator: memory.Allocator, rop: *MpzStruct, bit_index: usize) memory.Allocator.Error!void {
    if (rop._mp_size >= 0) {
        try clrBitNonNeg(allocator, rop, bit_index);
        return;
    }
    var tmp = try core.copyToTemporary(allocator, rop);
    defer init_set.clear(allocator, &tmp);
    try arith.abs(allocator, &tmp, &tmp);
    try arith.subU64(allocator, &tmp, &tmp, 1);
    try setBitNonNeg(allocator, &tmp, bit_index);
    try bitNot(allocator, &tmp, &tmp);
    init_set.swap(rop, &tmp);
}

/// Complement (toggle) bit `bit_index` in infinite two's complement (`mpz_combit`).
pub fn toggleBit(allocator: memory.Allocator, rop: *MpzStruct, bit_index: usize) memory.Allocator.Error!void {
    if (rop._mp_size >= 0) {
        try comBitNonNeg(allocator, rop, bit_index);
        return;
    }
    var tmp = try core.copyToTemporary(allocator, rop);
    defer init_set.clear(allocator, &tmp);
    try arith.abs(allocator, &tmp, &tmp);
    try arith.subU64(allocator, &tmp, &tmp, 1);
    try comBitNonNeg(allocator, &tmp, bit_index);
    try bitNot(allocator, &tmp, &tmp);
    init_set.swap(rop, &tmp);
}

// C ABI wrappers

fn c_andOp(rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) callconv(.c) void {
    bitAnd(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_iorOp(rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) callconv(.c) void {
    bitOr(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_xorOp(rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) callconv(.c) void {
    bitXor(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_com(rop: *MpzStruct, op: *const MpzStruct) callconv(.c) void {
    bitNot(memory.mpAllocator(), rop, op) catch |e| memory.abortOnOom(e);
}
fn c_popcount(op: *const MpzStruct) callconv(.c) BitCnt {
    const res = popCount(op) orelse return std.math.maxInt(BitCnt);
    return if (res > std.math.maxInt(BitCnt)) std.math.maxInt(BitCnt) else @intCast(res);
}
fn c_hamdist(op1: *const MpzStruct, op2: *const MpzStruct) callconv(.c) BitCnt {
    const res = (hammingDistance(memory.mpAllocator(), op1, op2) catch |e| memory.abortOnOom(e)) orelse return std.math.maxInt(BitCnt);
    return if (res > std.math.maxInt(BitCnt)) std.math.maxInt(BitCnt) else @intCast(res);
}
fn c_scan0(op: *const MpzStruct, starting_bit: BitCnt) callconv(.c) BitCnt {
    const res = (scan0(memory.mpAllocator(), op, @intCast(starting_bit)) catch |e| memory.abortOnOom(e)) orelse return std.math.maxInt(BitCnt);
    return if (res > std.math.maxInt(BitCnt)) std.math.maxInt(BitCnt) else @intCast(res);
}
fn c_scan1(op: *const MpzStruct, starting_bit: BitCnt) callconv(.c) BitCnt {
    const res = (scan1(memory.mpAllocator(), op, @intCast(starting_bit)) catch |e| memory.abortOnOom(e)) orelse return std.math.maxInt(BitCnt);
    return if (res > std.math.maxInt(BitCnt)) std.math.maxInt(BitCnt) else @intCast(res);
}
fn c_setbit(rop: *MpzStruct, bit_index: BitCnt) callconv(.c) void {
    setBit(memory.mpAllocator(), rop, @intCast(bit_index)) catch |e| memory.abortOnOom(e);
}
fn c_clrbit(rop: *MpzStruct, bit_index: BitCnt) callconv(.c) void {
    clearBit(memory.mpAllocator(), rop, @intCast(bit_index)) catch |e| memory.abortOnOom(e);
}
fn c_combit(rop: *MpzStruct, bit_index: BitCnt) callconv(.c) void {
    toggleBit(memory.mpAllocator(), rop, @intCast(bit_index)) catch |e| memory.abortOnOom(e);
}
fn c_tstbit(op: *const MpzStruct, bit_index: BitCnt) callconv(.c) c_int {
    return @intFromBool(testBit(op, @intCast(bit_index)));
}

/// Export C ABI `mpz_{and,ior,xor,com,popcount,hamdist,scan0,scan1,setbit,clrbit,combit,tstbit}` symbols.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpz_and", "__gmpz_and", c_andOp);
    types.exportDual("mpz_ior", "__gmpz_ior", c_iorOp);
    types.exportDual("mpz_xor", "__gmpz_xor", c_xorOp);
    types.exportDual("mpz_com", "__gmpz_com", c_com);
    types.exportDual("mpz_popcount", "__gmpz_popcount", c_popcount);
    types.exportDual("mpz_hamdist", "__gmpz_hamdist", c_hamdist);
    types.exportDual("mpz_scan0", "__gmpz_scan0", c_scan0);
    types.exportDual("mpz_scan1", "__gmpz_scan1", c_scan1);
    types.exportDual("mpz_setbit", "__gmpz_setbit", c_setbit);
    types.exportDual("mpz_clrbit", "__gmpz_clrbit", c_clrbit);
    types.exportDual("mpz_combit", "__gmpz_combit", c_combit);
    types.exportDual("mpz_tstbit", "__gmpz_tstbit", c_tstbit);
}

test "mpz bitwise two's complement edge cases" {
    const alloc = std.testing.allocator;
    var a: MpzStruct = undefined;
    var b: MpzStruct = undefined;
    var r: MpzStruct = undefined;
    init_set.init(&a);
    defer init_set.clear(alloc, &a);
    init_set.init(&b);
    defer init_set.clear(alloc, &b);
    init_set.init(&r);
    defer init_set.clear(alloc, &r);

    // -(2^64 - 1) & -2 == -2^64 (crosses from 1 limb inputs to 2 limb output!)
    try init_set.setI64(alloc, &a, 1);
    try arith.mul2Exp(alloc, &a, &a, 64);
    try arith.subU64(alloc, &a, &a, 1);
    try arith.neg(alloc, &a, &a);
    try init_set.setI64(alloc, &b, -2);
    try bitAnd(alloc, &r, &a, &b);
    try std.testing.expectEqual(@as(c_int, -2), r._mp_size);
    try std.testing.expectEqual(@as(Limb, 0), r._mp_d.?[0]);
    try std.testing.expectEqual(@as(Limb, 1), r._mp_d.?[1]);

    // clrbit(-1, 5) == -33
    try init_set.setI64(alloc, &a, -1);
    try clearBit(alloc, &a, 5);
    try std.testing.expectEqual(@as(i64, -33), init_set.getI64(&a));
    try std.testing.expect(!testBit(&a, 5));
    try std.testing.expect(testBit(&a, 100));
    try std.testing.expectEqual(@as(?usize, 5), try scan0(alloc, &a, 0));
    try setBit(alloc, &a, 5);
    try std.testing.expectEqual(@as(i64, -1), init_set.getI64(&a));
}

test "mpz clrbit promotes MPZ_ROINIT_N read-only storage via CoW" {
    const alloc = std.testing.allocator;
    const ro_limbs align(8) = [_]Limb{ 0xff, 0x05 };
    var z: MpzStruct = undefined;
    _ = init_set.initReadOnlyLimbs(&z, &ro_limbs, @intCast(ro_limbs.len));
    defer init_set.clear(alloc, &z);

    try std.testing.expectEqual(@as(c_int, 0), z._mp_alloc);
    try clearBit(alloc, &z, 0);
    try std.testing.expect(z._mp_alloc > 0);
    try std.testing.expect(z._mp_d.? != &ro_limbs);
    try std.testing.expectEqual(@as(Limb, 0xff), ro_limbs[0]);
    try std.testing.expectEqual(@as(Limb, 0xfe), z._mp_d.?[0]);
    try std.testing.expectEqual(@as(Limb, 0x05), z._mp_d.?[1]);

    // Clearing bit above absSize on ROINIT keeps value unchanged cleanly
    const ro_small align(8) = [_]Limb{0x3};
    var z2: MpzStruct = undefined;
    _ = init_set.initReadOnlyLimbs(&z2, &ro_small, @intCast(ro_small.len));
    defer init_set.clear(alloc, &z2);
    try clearBit(alloc, &z2, 128);
    try std.testing.expectEqual(@as(u64, 3), init_set.getU64(&z2));

    // Negative ROINIT clrbit
    var zneg: MpzStruct = undefined;
    _ = init_set.initReadOnlyLimbs(&zneg, &ro_small, -1);
    defer init_set.clear(alloc, &zneg);
    try clearBit(alloc, &zneg, 0);
    try std.testing.expectEqual(@as(i64, -4), init_set.getI64(&zneg));
}
