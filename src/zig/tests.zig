// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit tests and exhaustive OOM fault-injection tests (`checkAllAllocationFailures`)
//! for the pure-Zig high-level API (`Int`, `Rational`, `Float`, `Random`, `limbs`, `constant_time`).

const std = @import("std");
const lump = @import("../lump.zig");

const Int = lump.Int;
const Rational = lump.Rational;
const Float = lump.Float;
const Random = lump.Random;
const limbs = lump.limbs;
const constant_time = lump.constant_time;

test "Int native widths, comptime_int, overflow, and negative signs" {
    const allocator = std.testing.allocator;

    // u0 / i0 / u1 / i1
    var z0 = try Int.initInt(allocator, @as(u0, 0));
    defer z0.deinit(allocator);
    try std.testing.expectEqual(@as(u0, 0), try z0.toInt(u0));

    var one = try Int.initInt(allocator, @as(u1, 1));
    defer one.deinit(allocator);
    try std.testing.expectEqual(@as(u1, 1), try one.toInt(u1));
    try std.testing.expectError(error.Overflow, one.toInt(u0));
    try std.testing.expectError(error.Overflow, one.toInt(i1));

    var neg1 = try Int.initInt(allocator, @as(i1, -1));
    defer neg1.deinit(allocator);
    try std.testing.expectEqual(@as(i1, -1), try neg1.toInt(i1));
    try std.testing.expectError(error.NegativeIntoUnsigned, neg1.toInt(u1));

    // i8 / u8 / i16 / u32 / i64 / u64 min & max
    var v_i8 = try Int.initInt(allocator, std.math.minInt(i8));
    defer v_i8.deinit(allocator);
    try std.testing.expectEqual(std.math.minInt(i8), try v_i8.toInt(i8));
    try v_i8.subU64(allocator, &v_i8, 1);
    try std.testing.expectError(error.Overflow, v_i8.toInt(i8));

    var v_i64 = try Int.initInt(allocator, std.math.minInt(i64));
    defer v_i64.deinit(allocator);
    try std.testing.expectEqual(std.math.minInt(i64), try v_i64.toInt(i64));
    try v_i64.subU64(allocator, &v_i64, 1);
    try std.testing.expectError(error.Overflow, v_i64.toInt(i64));

    var v_u64 = try Int.initInt(allocator, std.math.maxInt(u64));
    defer v_u64.deinit(allocator);
    try std.testing.expectEqual(std.math.maxInt(u64), try v_u64.toInt(u64));
    try v_u64.addU64(allocator, &v_u64, 1);
    try std.testing.expectError(error.Overflow, v_u64.toInt(u64));
    try std.testing.expectEqual(@as(u128, @as(u128, std.math.maxInt(u64)) + 1), try v_u64.toInt(u128));

    // i128 / u128 / i256 / u256
    var v_i128 = try Int.initInt(allocator, std.math.minInt(i128));
    defer v_i128.deinit(allocator);
    try std.testing.expectEqual(std.math.minInt(i128), try v_i128.toInt(i128));
    try v_i128.subU64(allocator, &v_i128, 1);
    try std.testing.expectError(error.Overflow, v_i128.toInt(i128));

    var v_i256 = try Int.initInt(allocator, std.math.minInt(i256));
    defer v_i256.deinit(allocator);
    try std.testing.expectEqual(std.math.minInt(i256), try v_i256.toInt(i256));
    try v_i256.subU64(allocator, &v_i256, 1);
    try std.testing.expectError(error.Overflow, v_i256.toInt(i256));

    var v_u256 = try Int.initInt(allocator, std.math.maxInt(u256));
    defer v_u256.deinit(allocator);
    try std.testing.expectEqual(std.math.maxInt(u256), try v_u256.toInt(u256));
    try std.testing.expectEqual(std.math.Order.eq, v_u256.orderInt(std.math.maxInt(u256)));
    try v_u256.addU64(allocator, &v_u256, 1);
    try std.testing.expectError(error.Overflow, v_u256.toInt(u256));
    try std.testing.expectEqual(@as(u257, @as(u257, std.math.maxInt(u256)) + 1), try v_u256.toInt(u257));

    // comptime_int literal > 128 bits
    const big_lit = -12345678901234567890123456789012345678901234567890;
    var lit = try Int.initInt(allocator, big_lit);
    defer lit.deinit(allocator);
    try std.testing.expectEqual(std.math.Order.eq, lit.orderInt(big_lit));
    try std.testing.expectEqual(@as(i256, big_lit), try lit.toInt(i256));
}

test "Int.Const views, aliasing, and arithmetic/division/roots" {
    const allocator = std.testing.allocator;

    const c = Int.Const.fromLimbs(&.{ 0, 5, 0 }, true);
    try std.testing.expectEqual(@as(usize, 2), c.limbLength());
    try std.testing.expect(c.isNegative());
    try std.testing.expectEqual(@as(i128, -5 * (@as(i128, 1) << 64)), try c.toInt(i128));

    var a = try Int.initInt(allocator, 42);
    defer a.deinit(allocator);
    var b = try Int.initInt(allocator, -17);
    defer b.deinit(allocator);

    // Self aliasing: a = a + a, a = a * a, a = a - b
    try a.add(allocator, &a, &a);
    try std.testing.expectEqual(@as(i64, 84), try a.toInt(i64));
    try a.mul(allocator, &a, &a);
    try std.testing.expectEqual(@as(i64, 7056), try a.toInt(i64));
    try a.divTruncating(allocator, &a, &b);
    try std.testing.expectEqual(@as(i64, -415), try a.toInt(i64));

    var q = Int.zero;
    defer q.deinit(allocator);
    var r = Int.zero;
    defer r.deinit(allocator);

    try a.setInt(allocator, 100);
    try q.setInt(allocator, -7);
    try q.divRemFloor(allocator, &r, &a, &q);
    try std.testing.expectEqual(@as(i64, -15), try q.toInt(i64));
    try std.testing.expectEqual(@as(i64, -5), try r.toInt(i64));

    // Root errors & exactness
    var neg4 = try Int.initInt(allocator, -4);
    defer neg4.deinit(allocator);
    try std.testing.expectError(error.NegativeEvenRoot, q.root(allocator, &neg4, 2));
    try std.testing.expectError(error.ZeroDegree, q.root(allocator, &neg4, 0));

    var neg125 = try Int.initInt(allocator, -125);
    defer neg125.deinit(allocator);
    try std.testing.expect(try q.root(allocator, &neg125, 3));
    try std.testing.expectEqual(@as(i64, -5), try q.toInt(i64));

    // powMod error vs non-clobbering & powModConstantTime
    var sentinel = try Int.initInt(allocator, 777);
    defer sentinel.deinit(allocator);
    var two = try Int.initInt(allocator, 2);
    defer two.deinit(allocator);
    var neg_one = try Int.initInt(allocator, -1);
    defer neg_one.deinit(allocator);
    var six = try Int.initInt(allocator, 6);
    defer six.deinit(allocator);
    try std.testing.expectError(error.NotInvertible, sentinel.powMod(allocator, &two, &neg_one, &six));
    try std.testing.expectEqual(@as(i64, 777), try sentinel.toInt(i64));

    var odd_m = try Int.initInt(allocator, 1000000007);
    defer odd_m.deinit(allocator);
    var exp5 = try Int.initInt(allocator, 5);
    defer exp5.deinit(allocator);
    try q.powMod(allocator, &two, &exp5, &odd_m);
    try r.powModConstantTime(allocator, &two, &exp5, &odd_m);
    try std.testing.expect(q.eql(&r));
    try std.testing.expectEqual(@as(u64, 32), try q.toInt(u64));
}

test "Int byte serialization and large algorithm paths (Toom, BZ, HGCD, D&C str)" {
    const allocator = std.testing.allocator;

    const raw_be = [_]u8{ 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09 };
    var from_be = try Int.initFromBytes(allocator, &raw_be, .big);
    defer from_be.deinit(allocator);
    try std.testing.expectEqual(@as(usize, raw_be.len), from_be.byteLength());

    const round_be = try from_be.toBytesAlloc(allocator, .big);
    defer allocator.free(round_be);
    try std.testing.expectEqualSlices(u8, &raw_be, round_be);

    var stack_bytes: [16]u8 = undefined;
    try std.testing.expectError(error.NoSpaceLeft, from_be.writeBytes(stack_bytes[0..8], .little));
    const n_le = try from_be.writeBytes(&stack_bytes, .little);
    try std.testing.expectEqual(@as(usize, 9), n_le);
    try std.testing.expectEqual(@as(u8, 0x09), stack_bytes[0]);
    try std.testing.expectEqual(@as(u8, 0x01), stack_bytes[8]);

    // Factorial, Fibonacci, Binomial, Primality
    var f = Int.zero;
    defer f.deinit(allocator);
    try f.factorial(allocator, 200);
    const s_f = try f.toStringAlloc(allocator, 10);
    defer allocator.free(s_f);
    try std.testing.expectEqual(@as(usize, 375), s_f.len);

    var back = try Int.initParse(allocator, s_f, 10);
    defer back.deinit(allocator);
    try std.testing.expect(back.eql(&f));

    // > 128 limbs multiplication + division + HGCD gcd + big decimal formatNumber fallback
    var rng = try Random.initDefault(allocator);
    defer rng.deinit(allocator);
    try rng.seedU64(allocator, 0xdeadbeefcafe);

    var big_a = try rng.intBits(allocator, 9000); // ~141 limbs -> exercises Toom-33 & >128-limb formatter
    defer big_a.deinit(allocator);
    var big_b = try rng.intBits(allocator, 4500);
    defer big_b.deinit(allocator);
    var big_q = Int.zero;
    defer big_q.deinit(allocator);
    var big_r = Int.zero;
    defer big_r.deinit(allocator);
    var check = Int.zero;
    defer check.deinit(allocator);

    try big_q.divRemTruncating(allocator, &big_r, &big_a, &big_b);
    try check.mul(allocator, &big_q, &big_b);
    try check.add(allocator, &check, &big_r);
    try std.testing.expect(check.eql(&big_a));

    var g = Int.zero;
    defer g.deinit(allocator);
    var u = Int.zero;
    defer u.deinit(allocator);
    var v = Int.zero;
    defer v.deinit(allocator);
    try g.extendedGcd(allocator, &u, &v, &big_a, &big_b);
    try check.mul(allocator, &u, &big_a);
    try check.addMul(allocator, &v, &big_b);
    try std.testing.expect(check.eql(&g));

    // Large decimal format (>128 limbs path) vs toStringAlloc
    var aw = std.Io.Writer.Allocating.init(allocator);
    defer aw.deinit();
    try aw.writer.print("{f}", .{big_a});
    const big_s = try big_a.toStringAlloc(allocator, 10);
    defer allocator.free(big_s);
    try std.testing.expectEqualStrings(big_s, aw.written());
}

test "Int std.fmt specifiers" {
    const allocator = std.testing.allocator;

    var x = try Int.initInt(allocator, -255);
    defer x.deinit(allocator);

    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings("-255", try std.fmt.bufPrint(&buf, "{f}", .{x}));
    try std.testing.expectEqualStrings("-255", try std.fmt.bufPrint(&buf, "{d}", .{x}));
    try std.testing.expectEqualStrings("-ff", try std.fmt.bufPrint(&buf, "{x}", .{x}));
    try std.testing.expectEqualStrings("-FF", try std.fmt.bufPrint(&buf, "{X}", .{x}));
    try std.testing.expectEqualStrings("-377", try std.fmt.bufPrint(&buf, "{o}", .{x}));
    try std.testing.expectEqualStrings("-11111111", try std.fmt.bufPrint(&buf, "{b}", .{x}));
    try std.testing.expectEqualStrings("___-ff", try std.fmt.bufPrint(&buf, "{x:_>6}", .{x}));
    try std.testing.expectEqualStrings("-255__", try std.fmt.bufPrint(&buf, "{d:_<6}", .{x.toConst()}));
}

test "Rational canonicalization, errors, conversions, and formatting" {
    const allocator = std.testing.allocator;

    try std.testing.expectError(error.DivisionByZero, Rational.initRatio(allocator, 5, 0));
    try std.testing.expectError(error.DivisionByZero, Rational.initParse(allocator, "7/0", 10));
    try std.testing.expectError(error.InvalidSyntax, Rational.initParse(allocator, "12/xyz", 10));
    try std.testing.expectError(error.InvalidBase, Rational.initParse(allocator, "1/2", 99));

    var a = try Rational.initRatio(allocator, -6, 9);
    defer a.deinit(allocator);
    try std.testing.expectEqual(@as(i64, -2), try a.numerator().toInt(i64));
    try std.testing.expectEqual(@as(u64, 3), try a.denominator().toInt(u64));

    var b = try Rational.initParse(allocator, "1/6", 10);
    defer b.deinit(allocator);
    var c = try Rational.init(allocator);
    defer c.deinit(allocator);

    try c.add(allocator, &a, &b); // -1/2
    try std.testing.expectEqual(@as(i64, -1), try c.numerator().toInt(i64));
    try std.testing.expectEqual(@as(u64, 2), try c.denominator().toInt(u64));

    // Aliasing + division by zero preservation
    try c.mul(allocator, &c, &c); // 1/4
    var zero_q = try Rational.init(allocator);
    defer zero_q.deinit(allocator);
    try std.testing.expectError(error.DivisionByZero, c.div(allocator, &a, &zero_q));
    try std.testing.expectEqual(@as(i64, 1), try c.numerator().toInt(i64));
    try std.testing.expectEqual(@as(u64, 4), try c.denominator().toInt(u64));

    var buf: [128]u8 = undefined;
    try std.testing.expectEqualStrings("1/4", try std.fmt.bufPrint(&buf, "{f}", .{c}));
    var ten = try Rational.initRatio(allocator, 255, 1);
    defer ten.deinit(allocator);
    try std.testing.expectEqualStrings("FF", try std.fmt.bufPrint(&buf, "{X}", .{ten}));
    try std.testing.expectEqualStrings("-10/11", try std.fmt.bufPrint(&buf, "{b}", .{a}));
}

test "Float precision, rounding, formatting, and error paths" {
    const allocator = std.testing.allocator;

    var x = try Float.initPrecision(allocator, 256);
    defer x.deinit(allocator);
    var y = try Float.initPrecision(allocator, 256);
    defer y.deinit(allocator);

    try x.setParse(allocator, "2", 10);
    try y.sqrt(allocator, &x);

    // 256-bit sqrt(2) checks
    var sq = try Float.initPrecision(allocator, 256);
    defer sq.deinit(allocator);
    try sq.mul(allocator, &y, &y);
    var rd = try Float.initPrecision(allocator, 256);
    defer rd.deinit(allocator);
    try rd.relativeDifference(allocator, &x, &sq);
    try std.testing.expectEqual(std.math.Order.lt, rd.orderFloat64(1e-70));

    var a_eq = try Float.initParse(allocator, 256, "100.0", 10);
    defer a_eq.deinit(allocator);
    var b_eq = try Float.initParse(allocator, 256, "100.0000000000000000000000000000000000001", 10);
    defer b_eq.deinit(allocator);
    try std.testing.expect(try a_eq.approxEqual(allocator, &b_eq, 100));
    try std.testing.expect(!(try a_eq.approxEqual(allocator, &b_eq, 200)));

    // Precision shrink & grow preserve MSBs
    var pi_approx = try Float.initParse(allocator, 256, "3.14159265358979323846", 10);
    defer pi_approx.deinit(allocator);
    try pi_approx.setPrecision(allocator, 64);
    try std.testing.expect(pi_approx.precision() >= 64);
    try std.testing.expect(std.math.approxEqAbs(f64, 3.141592653589793, pi_approx.toFloat64(), 1e-12));

    // Rounding and DivisionByZero / Parse errors
    var z_f = try Float.init(allocator);
    defer z_f.deinit(allocator);
    try std.testing.expectError(error.DivisionByZero, z_f.div(allocator, &x, &z_f));
    try std.testing.expectError(error.ExponentOverflow, z_f.setParse(allocator, "1e999999999999999999", 10));

    var d = try Float.initFloat64(allocator, 128, -3.25);
    defer d.deinit(allocator);
    var fl = try Float.initPrecision(allocator, 128);
    defer fl.deinit(allocator);
    var cl = try Float.initPrecision(allocator, 128);
    defer cl.deinit(allocator);
    try fl.floor(allocator, &d);
    try cl.ceiling(allocator, &d);
    try std.testing.expectEqual(@as(i64, -4), fl.toI64());
    try std.testing.expectEqual(@as(i64, -3), cl.toI64());

    var digits = try d.toDigitsAlloc(allocator, 10, 0);
    defer digits.deinit(allocator);
    try std.testing.expect(digits.is_negative);
    try std.testing.expectEqual(@as(i64, 1), digits.exponent);
    try std.testing.expectEqualStrings("325", digits.digits);

    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings("-3.25", try std.fmt.bufPrint(&buf, "{d}", .{d}));
    try std.testing.expectEqualStrings("-3.3", try std.fmt.bufPrint(&buf, "{d:.1}", .{d}));
    try std.testing.expectEqualStrings("-3.25e0", try std.fmt.bufPrint(&buf, "{e}", .{d}));
    try std.testing.expectEqualStrings("-3.250E0", try std.fmt.bufPrint(&buf, "{E:.3}", .{d}));
}

test "Random determinism, cloning, and LinearCongruential2Exp" {
    const allocator = std.testing.allocator;

    try std.testing.expectError(error.InvalidSize, Random.initLinearCongruential2ExpSize(allocator, 999));

    var r1 = try Random.initDefault(allocator);
    defer r1.deinit(allocator);
    try r1.seedU64(allocator, 987654321);

    var r2 = try r1.clone(allocator);
    defer r2.deinit(allocator);

    try std.testing.expectEqual(try r1.belowU64(allocator, 1000), try r2.belowU64(allocator, 1000));

    var bound = try Int.initInt(allocator, 1_000_000_000_000);
    defer bound.deinit(allocator);
    var v1 = try r1.intBelow(allocator, &bound);
    defer v1.deinit(allocator);
    var v2 = try r2.intBelow(allocator, &bound);
    defer v2.deinit(allocator);
    try std.testing.expect(v1.eql(&v2));
    try std.testing.expectEqual(std.math.Order.lt, v1.order(&bound));

    var f = try r1.floatUnit(allocator, 128, 128);
    defer f.deinit(allocator);
    try std.testing.expect(f.toFloat64() >= 0.0 and f.toFloat64() < 1.0);

    var lc = try Random.initLinearCongruential2ExpSize(allocator, 64);
    defer lc.deinit(allocator);
    var lc_clone = try lc.clone(allocator);
    defer lc_clone.deinit(allocator);
    try std.testing.expectEqual(try lc.bitsU64(allocator, 64), try lc_clone.bitsU64(allocator, 64));
}

test "limbs and constant_time slice wrappers" {
    const allocator = std.testing.allocator;

    const a = [_]lump.Limb{ 0xffffffffffffffff, 1 };
    const b = [_]lump.Limb{ 1, 0 };
    var sum: [2]lump.Limb = undefined;
    const carry = limbs.add(&sum, &a, &b);
    try std.testing.expectEqual(@as(lump.Limb, 0), carry);
    try std.testing.expectEqualSlices(lump.Limb, &.{ 0, 2 }, &sum);

    try std.testing.expectEqual(@as(?usize, 65), limbs.scan1(&sum, 0));
    try std.testing.expectEqual(@as(?usize, null), limbs.scan1(&sum, 66));

    // constant_time modular exponentiation
    const mod_l = [_]lump.Limb{1000000007};
    const base_l = [_]lump.Limb{2};
    const exp_l = [_]lump.Limb{10};
    var res_l: [1]lump.Limb = undefined;
    const scratch_len = constant_time.powModScratchLimbs(base_l.len, 64, mod_l.len);
    const tp = try allocator.alloc(lump.Limb, scratch_len);
    defer allocator.free(tp);
    constant_time.powMod(&res_l, &base_l, &exp_l, 64, &mod_l, tp);
    try std.testing.expectEqual(@as(lump.Limb, 1024), res_l[0]);
}

// Exhaustive OOM tests using std.testing.checkAllAllocationFailures

fn oomIntWorkload(allocator: std.mem.Allocator) !void {
    var a = try Int.initParse(allocator, "12345678901234567890123456789012345678901234567890", 10);
    defer a.deinit(allocator);

    var b = try Int.initInt(allocator, @as(u256, (@as(u256, 1) << 200) | 97));
    defer b.deinit(allocator);

    var c = Int.zero;
    defer c.deinit(allocator);
    var r = Int.zero;
    defer r.deinit(allocator);

    try c.mul(allocator, &a, &b);
    try c.divRemTruncating(allocator, &r, &c, &b);
    try std.testing.expect(c.eql(&a));
    try std.testing.expect(r.isZero());

    try c.extendedGcd(allocator, &r, null, &a, &b);
    try c.sqrtRem(allocator, &r, &a);

    var mod_odd = try Int.initInt(allocator, (@as(u128, 1) << 100) + 27);
    defer mod_odd.deinit(allocator);
    var e = try Int.initInt(allocator, 65537);
    defer e.deinit(allocator);
    try c.powMod(allocator, &a, &e, &mod_odd);
    try r.powModConstantTime(allocator, &a, &e, &mod_odd);
    try std.testing.expect(c.eql(&r));

    const s = try c.toStringAlloc(allocator, 16);
    defer allocator.free(s);
    const bytes = try c.toBytesAlloc(allocator, .big);
    defer allocator.free(bytes);

    var rem = Int.zero;
    defer rem.deinit(allocator);
    _ = try rem.removeFactor(allocator, &b, &mod_odd);
}

fn oomRationalWorkload(allocator: std.mem.Allocator) !void {
    var a = try Rational.initParse(allocator, "123456789012345678901/987654321098765432109", 10);
    defer a.deinit(allocator);

    var b = try Rational.initRatio(allocator, -7777777777777777, 13);
    defer b.deinit(allocator);

    var c = try a.clone(allocator);
    defer c.deinit(allocator);

    try c.add(allocator, &a, &b);
    try c.mul(allocator, &c, &a);
    try c.div(allocator, &c, &b);
    try c.setFloat64(allocator, 3.125);
    _ = try c.toFloat64(allocator);

    const s = try c.toStringAlloc(allocator, 10);
    defer allocator.free(s);
}

/// OOM stress workload exercising `Float` parsing, sqrt, arithmetic, precision change, and digit output.
fn oomFloatWorkload(allocator: std.mem.Allocator) !void {
    var a = try Float.initParse(allocator, 256, "12345.67890123456789012345e-3", 10);
    defer a.deinit(allocator);

    var b = try a.clone(allocator);
    defer b.deinit(allocator);

    try b.sqrt(allocator, &a);
    try b.mul(allocator, &b, &b);
    try b.sub(allocator, &b, &a);
    _ = try b.approxEqual(allocator, &a, 128);
    try b.setPrecision(allocator, 128);

    const d = try b.toDigitsAlloc(allocator, 10, 12);
    defer d.deinit(allocator);
}

/// OOM stress workload exercising `Random` LCG init, big-int seeding, cloning, and variates.
fn oomRandomWorkload(allocator: std.mem.Allocator) !void {
    var rng = try Random.initLinearCongruential2ExpSize(allocator, 64);
    defer rng.deinit(allocator);

    var seed = try Int.initInt(allocator, @as(u128, 0xdeadbeef1234567890));
    defer seed.deinit(allocator);
    try rng.seedInt(allocator, &seed);

    var clone_rng = try rng.clone(allocator);
    defer clone_rng.deinit(allocator);

    var x = try rng.intBits(allocator, 200);
    defer x.deinit(allocator);

    var bound = try Int.initInt(allocator, 1_000_000_007);
    defer bound.deinit(allocator);
    var b = try clone_rng.intBelow(allocator, &bound);
    defer b.deinit(allocator);
}

/// OOM stress workload exercising subquadratic `limbs` multiplication, squaring, and division.
fn oomLimbsWorkload(allocator: std.mem.Allocator) !void {
    const n = 40;
    const a = try allocator.alloc(lump.Limb, n);
    defer allocator.free(a);
    const b = try allocator.alloc(lump.Limb, n);
    defer allocator.free(b);
    const p = try allocator.alloc(lump.Limb, 2 * n);
    defer allocator.free(p);
    const q = try allocator.alloc(lump.Limb, n + 1);
    defer allocator.free(q);
    const r = try allocator.alloc(lump.Limb, n);
    defer allocator.free(r);

    for (0..n) |i| {
        a[i] = @as(lump.Limb, i) *% 0x9e3779b97f4a7c15 | 1;
        b[i] = @as(lump.Limb, i) *% 0xbf58476d1ce4e5b9 | 1;
    }

    try limbs.mulEqual(allocator, p, a, b);
    try limbs.square(allocator, p, a);
    try limbs.divRem(allocator, q, r, 0, p, b);
}

test "OOM safety across Int, Rational, Float, Random, and limbs" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomIntWorkload, .{});
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomRationalWorkload, .{});
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomFloatWorkload, .{});
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomRandomWorkload, .{});
    try std.testing.checkAllAllocationFailures(std.testing.allocator, oomLimbsWorkload, .{});
}

test "Float formatting zero scientific precision, power-of-2 boundaries, Int.Const, limbs, constant_time, and reps" {
    const alloc = std.testing.allocator;
    var buf: [256]u8 = undefined;

    // 1. Float zero formatting across scientific/decimal/alignment without page_allocator
    var f0 = try Float.initPrecision(alloc, 128);
    defer f0.deinit(alloc);
    try std.testing.expectEqualStrings("0.000e0", try std.fmt.bufPrint(&buf, "{e:.3}", .{f0}));
    try std.testing.expectEqualStrings("0.00E0", try std.fmt.bufPrint(&buf, "{E:.2}", .{f0}));
    try std.testing.expectEqualStrings("0e0", try std.fmt.bufPrint(&buf, "{e:.0}", .{f0}));
    try std.testing.expectEqualStrings("0e0", try std.fmt.bufPrint(&buf, "{e}", .{f0}));
    try std.testing.expectEqualStrings("0.000", try std.fmt.bufPrint(&buf, "{d:.3}", .{f0}));
    try std.testing.expectEqualStrings("___0.000e0", try std.fmt.bufPrint(&buf, "{e:_>10.3}", .{f0}));

    // 2. Float power-of-2 vs power-of-10 formatting boundaries
    f0.setFloat64(512.0);
    try std.testing.expectEqualStrings("512.00", try std.fmt.bufPrint(&buf, "{d:.2}", .{f0}));
    try std.testing.expectEqualStrings("5.12e2", try std.fmt.bufPrint(&buf, "{e:.2}", .{f0}));
    f0.setFloat64(65536.0);
    try std.testing.expectEqualStrings("6.5536e4", try std.fmt.bufPrint(&buf, "{e:.4}", .{f0}));
    f0.setFloat64(0.0625);
    try std.testing.expectEqualStrings("6.25e-2", try std.fmt.bufPrint(&buf, "{e:.2}", .{f0}));

    // 3. Int.Const encapsulation and Rational.numerator/denominator views
    const c_view = Int.Const.fromLimbs(&.{ 42, 0 }, true);
    try std.testing.expectEqual(@as(i64, -42), try c_view.toInt(i64));
    var q = try Rational.initRatio(alloc, -7, 13);
    defer q.deinit(alloc);
    try std.testing.expectEqual(@as(i64, -7), try q.numerator().toInt(i64));
    try std.testing.expectEqual(@as(i64, 13), try q.denominator().toInt(i64));

    // 4. lump.limbs base 256 (u16) and exact buffer size checks
    var src_limbs = [_]lump.Limb{ 0x0123456789abcdef, 0xfedcba9876543210 };
    try std.testing.expectEqual(@as(usize, 16), limbs.sizeInBase(&src_limbs, 256));
    var out256: [16]u8 = undefined;
    var work_copy = src_limbs;
    const nd256 = try limbs.formatRawDigits(alloc, &out256, 256, &work_copy);
    try std.testing.expectEqual(@as(usize, 16), nd256);
    var parsed_limbs = [_]lump.Limb{ 0, 0 };
    const rn256 = try limbs.parseRawDigits(alloc, &parsed_limbs, out256[0..nd256], 256);
    try std.testing.expectEqual(@as(usize, 2), rn256);
    try std.testing.expectEqualSlices(lump.Limb, &src_limbs, parsed_limbs[0..rn256]);

    // Tight formatRawDigits/parseRawDigits in base 10 when sizeInBase overestimates by 1 (value 9 fits in 1 digit)
    var val9 = [_]lump.Limb{9};
    var tight_dec: [1]u8 = undefined;
    const nd9 = try limbs.formatRawDigits(alloc, &tight_dec, 10, &val9);
    try std.testing.expectEqual(@as(usize, 1), nd9);
    try std.testing.expectEqual(@as(u8, 9), tight_dec[0]);

    // 5. lump.constant_time full wrapper validation
    var s1 = [_]lump.Limb{ 0xfffffffffffffff1, 3 };
    var s2 = [_]lump.Limb{ 0x1000000000000001, 5 };
    var sum: [2]lump.Limb = undefined;
    var dummy_tp: [1]lump.Limb = undefined;
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.constant_time.addLimb(&sum, &s1, 1, &dummy_tp));
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.constant_time.subLimb(&sum, &sum, 1, &dummy_tp));
    try std.testing.expectEqualSlices(lump.Limb, &s1, &sum);

    var prod4: [4]lump.Limb = undefined;
    var sqr4: [4]lump.Limb = undefined;
    lump.constant_time.mul(&prod4, &s1, &s2, &dummy_tp);
    lump.constant_time.square(&sqr4, &s1, &dummy_tp);

    var vol_a align(8) = s1;
    var vol_b align(8) = s2;
    lump.constant_time.conditionalSwap(1, &vol_a, &vol_b);
    try std.testing.expectEqual(s2[0], vol_a[0]);
    const tab = [_]lump.Limb{ 10, 20, 30, 40 };
    var sel: [2]lump.Limb = undefined;
    lump.constant_time.tableSelect(&sel, &tab, 2, 1);
    try std.testing.expectEqualSlices(lump.Limb, &.{ 30, 40 }, &sel);

    const scratch_qr = lump.constant_time.divRemScratchLimbs(4, 2);
    const scratch_r = lump.constant_time.remScratchLimbs(4, 2);
    const tp_div = try alloc.alloc(lump.Limb, @max(scratch_qr, scratch_r));
    defer alloc.free(tp_div);
    var quo: [2]lump.Limb = undefined;
    _ = lump.constant_time.divRem(&quo, &prod4, &s2, tp_div);
    try std.testing.expectEqual(@as(lump.Limb, 0), prod4[0]);
    try std.testing.expectEqual(@as(lump.Limb, 0), prod4[1]);
    lump.constant_time.rem(&sqr4, &s2, tp_div);

    const mod_p = [_]lump.Limb{ 1000000007, 1 };
    const base_p = [_]lump.Limb{7};
    const exp_p = [_]lump.Limb{5};
    const scratch_pm = lump.constant_time.powModScratchLimbs(1, 3, 2);
    const tp_pm = try alloc.alloc(lump.Limb, scratch_pm);
    defer alloc.free(tp_pm);
    var res_pm: [2]lump.Limb = undefined;
    lump.constant_time.powMod(&res_pm, &base_p, &exp_p, 3, &mod_p, tp_pm);
    try std.testing.expectEqual(@as(lump.Limb, 16807), res_pm[0]);

    // 6. Int.isProbablePrime reps > INT_MAX clamping + huge ensureBitCapacity boundary
    var prime_int = try Int.initInt(alloc, 1_000_000_007);
    defer prime_int.deinit(alloc);
    try std.testing.expectEqual(Int.Primality.prime, try prime_int.isProbablePrime(alloc, std.math.maxInt(u32)));
    try prime_int.ensureBitCapacity(alloc, 128);
    try std.testing.expectEqual(Int.Primality.prime, try prime_int.isProbablePrime(alloc, 30));
    var huge_failing = Int.init();
    try std.testing.expectError(error.OutOfMemory, huge_failing.ensureBitCapacity(std.testing.failing_allocator, std.math.maxInt(usize)));
}

test "refAllDecls compiles every public Zig declaration" {
    std.testing.refAllDecls(lump);
    std.testing.refAllDecls(Int);
    std.testing.refAllDecls(Int.Const);
    std.testing.refAllDecls(Rational);
    std.testing.refAllDecls(Float);
    std.testing.refAllDecls(Float.Digits);
    std.testing.refAllDecls(Random);
    std.testing.refAllDecls(lump.limbs);
    std.testing.refAllDecls(lump.constant_time);
}

test "ReleaseFast-safe runtime boundary errors across Int, Float, and Random" {
    const alloc = std.testing.allocator;
    var a = try Int.initInt(alloc, 7);
    defer a.deinit(alloc);
    var neg_a = try Int.initInt(alloc, -9);
    defer neg_a.deinit(alloc);
    var z = Int.init();
    var out = Int.init();
    defer out.deinit(alloc);
    var rem = Int.init();
    defer rem.deinit(alloc);
    var exp3 = try Int.initInt(alloc, 3);
    defer exp3.deinit(alloc);
    var neg_exp = try Int.initInt(alloc, -1);
    defer neg_exp.deinit(alloc);
    var even_mod = try Int.initInt(alloc, 1000);
    defer even_mod.deinit(alloc);
    var odd_mod = try Int.initInt(alloc, 1009);
    defer odd_mod.deinit(alloc);
    var neg_mod = try Int.initInt(alloc, -1009);
    defer neg_mod.deinit(alloc);

    // Int.powModConstantTime & powMod / powModU64 runtime guards
    try std.testing.expectError(error.InvalidModulus, out.powModConstantTime(alloc, &a, &exp3, &even_mod));
    try std.testing.expectError(error.InvalidModulus, out.powModConstantTime(alloc, &a, &exp3, &z));
    try std.testing.expectError(error.InvalidModulus, out.powModConstantTime(alloc, &a, &exp3, &neg_mod));
    try std.testing.expectError(error.NonPositiveExponent, out.powModConstantTime(alloc, &a, &z, &odd_mod));
    try std.testing.expectError(error.NonPositiveExponent, out.powModConstantTime(alloc, &a, &neg_exp, &odd_mod));
    try std.testing.expectError(error.DivisionByZero, out.powMod(alloc, &a, &exp3, &z));
    try std.testing.expectError(error.DivisionByZero, out.powModU64(alloc, &a, 3, &z));

    // Int division/modulo zero-divisor guards
    try std.testing.expectError(error.DivisionByZero, out.divTruncating(alloc, &a, &z));
    try std.testing.expectError(error.DivisionByZero, out.remTruncating(alloc, &a, &z));
    try std.testing.expectError(error.DivisionByZero, out.divRemTruncating(alloc, &rem, &a, &z));
    try std.testing.expectError(error.DivisionByZero, out.divFloor(alloc, &a, &z));
    try std.testing.expectError(error.DivisionByZero, out.remFloor(alloc, &a, &z));
    try std.testing.expectError(error.DivisionByZero, out.divRemFloor(alloc, &rem, &a, &z));
    try std.testing.expectError(error.DivisionByZero, out.divCeiling(alloc, &a, &z));
    try std.testing.expectError(error.DivisionByZero, out.remCeiling(alloc, &a, &z));
    try std.testing.expectError(error.DivisionByZero, out.divRemCeiling(alloc, &rem, &a, &z));
    try std.testing.expectError(error.DivisionByZero, out.mod(alloc, &a, &z));
    try std.testing.expectError(error.DivisionByZero, out.divExact(alloc, &a, &z));
    try std.testing.expectError(error.DivisionByZero, out.divExactU64(alloc, &a, 0));
    try std.testing.expectError(error.DivisionByZero, out.divTruncatingU64(alloc, &a, 0));
    try std.testing.expectError(error.DivisionByZero, out.divFloorU64(alloc, &a, 0));
    try std.testing.expectError(error.DivisionByZero, out.divCeilingU64(alloc, &a, 0));
    try std.testing.expectError(error.DivisionByZero, a.modU64(0));

    // Int & Float negative sqrt guards
    try std.testing.expectError(error.NegativeOperand, out.sqrt(alloc, &neg_a));
    try std.testing.expectError(error.NegativeOperand, out.sqrtRem(alloc, &rem, &neg_a));
    var f_neg = try Float.initFloat64(alloc, 128, -4.0);
    defer f_neg.deinit(alloc);
    var f_out = try Float.initPrecision(alloc, 128);
    defer f_out.deinit(alloc);
    try std.testing.expectError(error.NegativeOperand, f_out.sqrt(alloc, &f_neg));

    // Random zero / negative upper-bound guards
    var rng = try Random.initDefault(alloc);
    defer rng.deinit(alloc);
    try std.testing.expectError(error.InvalidUpperBound, rng.belowU64(alloc, 0));
    try std.testing.expectError(error.InvalidUpperBound, rng.fillIntBelow(alloc, &out, &z));
    try std.testing.expectError(error.InvalidUpperBound, rng.fillIntBelow(alloc, &out, &neg_a));
    try std.testing.expectError(error.InvalidUpperBound, rng.intBelow(alloc, &z));
    try std.testing.expectError(error.InvalidUpperBound, rng.intBelow(alloc, &neg_a));
}

test "complete Int and Int.Const public API coverage" {
    const alloc = std.testing.allocator;

    // Lifecycle, capacity, swap, raw interop, setters
    var a = try Int.initCapacity(alloc, 256);
    defer a.deinit(alloc);
    var b = try Int.initInt(alloc, 42);
    defer b.deinit(alloc);
    try a.set(alloc, &b);
    try std.testing.expect(a.eql(&b));
    try a.setLimbs(alloc, &.{ 13, 0 }, false);
    try std.testing.expectEqual(@as(i64, 13), try a.toInt(i64));
    try a.setFromBytes(alloc, &.{ 0x01, 0x02 }, .big);
    try std.testing.expectEqual(@as(u64, 0x0102), try a.toInt(u64));
    Int.swap(&a, &b);
    try std.testing.expectEqual(@as(u64, 42), try a.toInt(u64));
    const raw_b = b.toRaw();
    var b2 = Int.fromRaw(raw_b);
    defer b2.deinit(alloc);
    try std.testing.expectEqual(@as(c_int, 1), b2.asRaw()._mp_size);
    b2.asRawMutable()._mp_size = b2.asRaw()._mp_size;

    // Int.Const complete surface
    const c_borrow = Int.Const.borrowRaw(a.asRaw().*);
    try std.testing.expect(c_borrow.asInt().eql(&a));
    try std.testing.expect(c_borrow.isPositive());
    try std.testing.expect(!c_borrow.isOdd());
    try std.testing.expect(c_borrow.isEven());
    try std.testing.expectEqual(@as(i2, 1), c_borrow.sign());
    try std.testing.expectEqual(@as(usize, 6), c_borrow.bitLength());
    try std.testing.expectEqual(@as(usize, 1), c_borrow.limbs().len);
    try std.testing.expectEqual(@as(usize, 1), c_borrow.byteLength());
    try std.testing.expectEqual(std.math.Order.lt, c_borrow.orderAbs(&b2));
    const c_fe = c_borrow.toFloat64Exponent();
    try std.testing.expectApproxEqAbs(@as(f64, 42.0), std.math.ldexp(c_fe.mantissa, @intCast(c_fe.exponent)), 1e-12);
    try std.testing.expectEqual(@as(?usize, 3), c_borrow.popCount());
    try std.testing.expect(c_borrow.testBit(1));
    try std.testing.expect(!c_borrow.testBit(0));

    // Int queries, toFloat64Exponent, formatNumber
    try std.testing.expect(a.isPositive());
    try std.testing.expect(a.isEven());
    try std.testing.expect(!a.isOdd());
    try std.testing.expectEqual(@as(i2, 1), a.sign());
    try std.testing.expectEqual(@as(usize, 6), a.bitLength());
    try std.testing.expectEqual(@as(usize, 1), a.limbLength());
    try std.testing.expectEqual(@as(usize, 1), a.limbs().len);
    try std.testing.expectEqual(std.math.Order.lt, a.orderAbs(&b2));
    const fe = a.toFloat64Exponent();
    try std.testing.expectEqual(c_fe.exponent, fe.exponent);
    var aw = std.Io.Writer.Allocating.init(alloc);
    defer aw.deinit();
    try a.formatNumber(&aw.writer, .{ .mode = .hex });
    try std.testing.expectEqualStrings("2a", aw.written());
    aw.clearRetainingCapacity();
    try c_borrow.formatNumber(&aw.writer, .{ .mode = .binary });
    try std.testing.expectEqualStrings("101010", aw.written());

    // Arithmetic variants
    var r = Int.init();
    defer r.deinit(alloc);
    var q = Int.init();
    defer q.deinit(alloc);
    var x = try Int.initInt(alloc, -17);
    defer x.deinit(alloc);
    var y = try Int.initInt(alloc, 5);
    defer y.deinit(alloc);

    try r.u64Sub(alloc, 100, &a);
    try std.testing.expectEqual(@as(i64, 58), try r.toInt(i64));
    try r.mulU64(alloc, &a, 3);
    try std.testing.expectEqual(@as(i64, 126), try r.toInt(i64));
    try r.mulI64(alloc, &a, -2);
    try std.testing.expectEqual(@as(i64, -84), try r.toInt(i64));
    try r.addMulU64(alloc, &y, 10);
    try std.testing.expectEqual(@as(i64, -34), try r.toInt(i64));
    try r.subMul(alloc, &y, &y);
    try std.testing.expectEqual(@as(i64, -59), try r.toInt(i64));
    try r.subMulU64(alloc, &y, 2);
    try std.testing.expectEqual(@as(i64, -69), try r.toInt(i64));
    try r.shiftLeft(alloc, &y, 4);
    try std.testing.expectEqual(@as(i64, 80), try r.toInt(i64));
    r.negate();
    try std.testing.expectEqual(@as(i64, -80), try r.toInt(i64));
    try q.neg(alloc, &r);
    try std.testing.expectEqual(@as(i64, 80), try q.toInt(i64));
    r.absInPlace();
    try std.testing.expectEqual(@as(i64, 80), try r.toInt(i64));
    try q.abs(alloc, &x);
    try std.testing.expectEqual(@as(i64, 17), try q.toInt(i64));

    // Division / shifts / divisibility / congruences
    try r.remTruncating(alloc, &x, &y);
    try std.testing.expectEqual(@as(i64, -2), try r.toInt(i64));
    try q.divFloor(alloc, &x, &y);
    try r.remFloor(alloc, &x, &y);
    try std.testing.expectEqual(@as(i64, -4), try q.toInt(i64));
    try std.testing.expectEqual(@as(i64, 3), try r.toInt(i64));
    try q.divCeiling(alloc, &x, &y);
    try r.remCeiling(alloc, &x, &y);
    try std.testing.expectEqual(@as(i64, -3), try q.toInt(i64));
    try std.testing.expectEqual(@as(i64, -2), try r.toInt(i64));
    try q.divRemCeiling(alloc, &r, &x, &y);
    try std.testing.expectEqual(@as(i64, -3), try q.toInt(i64));
    try std.testing.expectEqual(@as(i64, -2), try r.toInt(i64));
    try r.mod(alloc, &x, &y);
    try std.testing.expectEqual(@as(i64, 3), try r.toInt(i64));
    var prod = try Int.initInt(alloc, 85);
    defer prod.deinit(alloc);
    try q.divExact(alloc, &prod, &y);
    try std.testing.expectEqual(@as(i64, 17), try q.toInt(i64));
    try q.divExactU64(alloc, &prod, 5);
    try std.testing.expectEqual(@as(i64, 17), try q.toInt(i64));
    try std.testing.expectEqual(@as(u64, 2), try q.divTruncatingU64(alloc, &x, 5));
    try std.testing.expectEqual(@as(i64, -3), try q.toInt(i64));
    try std.testing.expectEqual(@as(u64, 3), try q.divFloorU64(alloc, &x, 5));
    try std.testing.expectEqual(@as(i64, -4), try q.toInt(i64));
    try std.testing.expectEqual(@as(u64, 2), try q.divCeilingU64(alloc, &x, 5));
    try std.testing.expectEqual(@as(i64, -3), try q.toInt(i64));
    try std.testing.expectEqual(@as(u64, 3), try x.modU64(5));

    try q.shiftRightTruncating(alloc, &x, 2);
    try r.remTruncating2Exp(alloc, &x, 2);
    try std.testing.expectEqual(@as(i64, -4), try q.toInt(i64));
    try std.testing.expectEqual(@as(i64, -1), try r.toInt(i64));
    try q.shiftRightFloor(alloc, &x, 2);
    try r.remFloor2Exp(alloc, &x, 2);
    try std.testing.expectEqual(@as(i64, -5), try q.toInt(i64));
    try std.testing.expectEqual(@as(i64, 3), try r.toInt(i64));
    try q.shiftRightCeiling(alloc, &x, 2);
    try r.remCeiling2Exp(alloc, &x, 2);
    try std.testing.expectEqual(@as(i64, -4), try q.toInt(i64));
    try std.testing.expectEqual(@as(i64, -1), try r.toInt(i64));

    try std.testing.expect(try prod.isDivisibleBy(alloc, &y));
    try std.testing.expect(prod.isDivisibleByU64(5));
    try std.testing.expect(!prod.isDivisibleBy2Exp(1));
    var c3 = try Int.initInt(alloc, 3);
    defer c3.deinit(alloc);
    try std.testing.expect(try x.isCongruent(alloc, &c3, &y));
    try std.testing.expect(x.isCongruentU64(3, 5));
    try std.testing.expect(try x.isCongruent2Exp(alloc, &c3, 2));

    // Powers, roots, number theory, combinatorics
    try r.pow(alloc, &y, 3);
    try std.testing.expectEqual(@as(u64, 125), try r.toInt(u64));
    try r.powU64(alloc, 3, 4);
    try std.testing.expectEqual(@as(u64, 81), try r.toInt(u64));
    var mod100 = try Int.initInt(alloc, 100);
    defer mod100.deinit(alloc);
    try r.powModU64(alloc, &y, 3, &mod100);
    try std.testing.expectEqual(@as(u64, 25), try r.toInt(u64));
    try std.testing.expect(!(try q.rootRem(alloc, &r, &prod, 3)));
    try std.testing.expectEqual(@as(u64, 4), try q.toInt(u64));
    try std.testing.expectEqual(@as(u64, 21), try r.toInt(u64));
    var sq81 = try Int.initInt(alloc, 81);
    defer sq81.deinit(alloc);
    try std.testing.expect(try sq81.isPerfectSquare(alloc));
    try std.testing.expect(try sq81.isPerfectPower(alloc));

    var n18 = try Int.initInt(alloc, 18);
    defer n18.deinit(alloc);
    var n12 = try Int.initInt(alloc, 12);
    defer n12.deinit(alloc);
    try r.gcd(alloc, &n18, &n12);
    try std.testing.expectEqual(@as(u64, 6), try r.toInt(u64));
    try std.testing.expectEqual(@as(u64, 6), try Int.gcdU64(&r, alloc, &n18, 12));
    try r.lcm(alloc, &n18, &n12);
    try std.testing.expectEqual(@as(u64, 36), try r.toInt(u64));
    try r.lcmU64(alloc, &n18, 12);
    try std.testing.expectEqual(@as(u64, 36), try r.toInt(u64));
    var p17 = try Int.initInt(alloc, 17);
    defer p17.deinit(alloc);
    try r.invertMod(alloc, &y, &p17);
    try std.testing.expectEqual(@as(u64, 7), try r.toInt(u64));
    try std.testing.expectEqual(@as(i2, -1), try Int.jacobi(&y, alloc, &p17));
    try std.testing.expectEqual(@as(i2, -1), try Int.legendre(&y, alloc, &p17));
    try std.testing.expectEqual(@as(i2, -1), try Int.kronecker(&y, alloc, &p17));
    try std.testing.expectEqual(@as(i2, -1), try Int.kroneckerI64(&y, alloc, 17));
    try std.testing.expectEqual(@as(i2, -1), try Int.kroneckerU64(&y, alloc, 17));
    try r.nextPrime(alloc, &p17);
    try std.testing.expectEqual(@as(u64, 19), try r.toInt(u64));
    try std.testing.expect(try r.previousPrime(alloc, &p17));
    try std.testing.expectEqual(@as(u64, 13), try r.toInt(u64));
    try r.doubleFactorial(alloc, 7);
    try std.testing.expectEqual(@as(u64, 105), try r.toInt(u64));
    try r.multiFactorial(alloc, 7, 3);
    try std.testing.expectEqual(@as(u64, 28), try r.toInt(u64));
    try r.primorial(alloc, 10);
    try std.testing.expectEqual(@as(u64, 210), try r.toInt(u64));
    try r.binomial(alloc, &y, 2);
    try std.testing.expectEqual(@as(u64, 10), try r.toInt(u64));
    try r.binomialU64(alloc, 6, 3);
    try std.testing.expectEqual(@as(u64, 20), try r.toInt(u64));
    try r.fibonacci(alloc, 10);
    try std.testing.expectEqual(@as(u64, 55), try r.toInt(u64));
    try r.fibonacci2(alloc, &q, 10);
    try std.testing.expectEqual(@as(u64, 55), try r.toInt(u64));
    try std.testing.expectEqual(@as(u64, 34), try q.toInt(u64));
    try r.lucas(alloc, 7);
    try std.testing.expectEqual(@as(u64, 29), try r.toInt(u64));
    try r.lucas2(alloc, &q, 7);
    try std.testing.expectEqual(@as(u64, 29), try r.toInt(u64));
    try std.testing.expectEqual(@as(u64, 18), try q.toInt(u64));

    // Bitwise
    try r.bitAnd(alloc, &n18, &n12);
    try std.testing.expectEqual(@as(u64, 18 & 12), try r.toInt(u64));
    try r.bitOr(alloc, &n18, &n12);
    try std.testing.expectEqual(@as(u64, 18 | 12), try r.toInt(u64));
    try r.bitXor(alloc, &n18, &n12);
    try std.testing.expectEqual(@as(u64, 18 ^ 12), try r.toInt(u64));
    try r.bitNot(alloc, &y);
    try std.testing.expectEqual(@as(i64, -6), try r.toInt(i64));
    try std.testing.expectEqual(@as(?usize, 2), y.popCount());
    try std.testing.expectEqual(@as(?usize, 4), try n18.hammingDistance(alloc, &n12));
    try std.testing.expectEqual(@as(?usize, 1), try y.scan0(alloc, 0));
    try std.testing.expect(y.testBit(2));
    try r.set(alloc, &y);
    try r.setBit(alloc, 1);
    try std.testing.expectEqual(@as(u64, 7), try r.toInt(u64));
    try r.clearBit(alloc, 0);
    try std.testing.expectEqual(@as(u64, 6), try r.toInt(u64));
    try r.toggleBit(alloc, 3);
    try std.testing.expectEqual(@as(u64, 14), try r.toInt(u64));
}

test "complete Rational, Float, Random, limbs, and constant_time public API coverage" {
    const alloc = std.testing.allocator;

    // Rational
    var v6 = try Int.initInt(alloc, 6);
    defer v6.deinit(alloc);
    var v9 = try Int.initInt(alloc, 9);
    defer v9.deinit(alloc);
    var q1 = try Rational.initFromInts(alloc, &v6, &v9);
    defer q1.deinit(alloc);
    var q2 = try Rational.init(alloc);
    defer q2.deinit(alloc);
    try q2.set(alloc, &q1);
    try q2.setRatio(alloc, 5, 2);
    try q2.setFromInts(alloc, &v9, &v6);
    var f_half = try Float.initFloat64(alloc, 128, 0.5);
    defer f_half.deinit(alloc);
    try q2.setFloat(alloc, &f_half);
    try std.testing.expectEqual(@as(i64, 1), try q2.numerator().toInt(i64));
    try std.testing.expectEqual(@as(i64, 2), try q2.denominator().toInt(i64));
    Rational.swap(&q1, &q2);
    const raw_q2 = q2.toRaw();
    var q3 = Rational.fromRaw(raw_q2);
    defer q3.deinit(alloc);
    _ = q3.asRaw();
    _ = q3.asRawMutable();

    var num_out = Int.init();
    defer num_out.deinit(alloc);
    var den_out = Int.init();
    defer den_out.deinit(alloc);
    try q3.getNumerator(alloc, &num_out);
    try q3.getDenominator(alloc, &den_out);
    try std.testing.expectEqual(@as(i64, 2), try num_out.toInt(i64));
    try std.testing.expectEqual(@as(i64, 3), try den_out.toInt(i64));
    try q3.setNumerator(alloc, &v6);
    try q3.setDenominator(alloc, &v9);
    try q3.canonicalize(alloc);
    try std.testing.expectEqual(@as(i64, 2), try q3.numerator().toInt(i64));
    try q3.toIntTruncating(alloc, &num_out);
    try std.testing.expectEqual(@as(i64, 0), try num_out.toInt(i64));
    try std.testing.expect(q3.isPositive());
    try std.testing.expect(!q3.isInteger());
    try std.testing.expectEqual(@as(i2, 1), q3.sign());
    try std.testing.expectEqual(std.math.Order.eq, try q3.orderRatio(alloc, 2, 3));
    try q2.set(alloc, &q3);
    try q2.invert(alloc, &q3);
    try std.testing.expectEqual(std.math.Order.eq, try q2.orderRatio(alloc, 3, 2));
    try q2.neg(alloc, &q2);
    try std.testing.expectEqual(@as(i2, -1), q2.sign());
    try q2.abs(alloc, &q2);
    try std.testing.expectEqual(@as(i2, 1), q2.sign());
    try q2.mul2Exp(alloc, &q2, 2);
    try q2.div2Exp(alloc, &q2, 1);
    try std.testing.expectEqual(std.math.Order.eq, try q2.orderRatio(alloc, 3, 1));
    var aw = std.Io.Writer.Allocating.init(alloc);
    defer aw.deinit();
    try q3.formatNumber(&aw.writer, .{ .mode = .decimal });
    try std.testing.expectEqualStrings("2/3", aw.written());

    // Float
    const saved_prec = Float.getDefaultPrecision();
    Float.setDefaultPrecision(192);
    defer Float.setDefaultPrecision(saved_prec);
    try std.testing.expect(Float.getDefaultPrecision() >= 192);

    var f1 = try Float.initPrecision(alloc, 128);
    defer f1.deinit(alloc);
    var f2 = try Float.initPrecision(alloc, 128);
    defer f2.deinit(alloc);
    f1.setU64(16);
    f2.setI64(-12);
    Float.swap(&f1, &f2);
    try std.testing.expectEqual(@as(i64, -12), f1.toI64());
    try std.testing.expectEqual(@as(u64, 16), f2.toU64());
    const raw_f2 = f2.toRaw();
    var f3 = Float.fromRaw(raw_f2);
    defer f3.deinit(alloc);
    _ = f3.asRaw();
    _ = f3.asRawMutable();
    const orig_p = f3.precision();
    f3.setPrecisionRaw(64);
    f3.setPrecisionRaw(orig_p);
    f1.set(&f3);
    try f1.setRational(alloc, &q2);
    try std.testing.expectEqual(@as(u64, 3), f1.toU64());
    const f_fe = f1.toFloat64Exponent();
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), std.math.ldexp(f_fe.mantissa, @intCast(f_fe.exponent)), 1e-12);
    try f1.toIntTruncating(alloc, &num_out);
    try std.testing.expectEqual(@as(i64, 3), try num_out.toInt(i64));
    aw.clearRetainingCapacity();
    try f1.formatNumber(&aw.writer, .{ .mode = .decimal });
    try std.testing.expectEqualStrings("3", aw.written());
    try std.testing.expect(f1.isPositive());
    try std.testing.expect(f1.isInteger());
    try std.testing.expectEqual(@as(i2, 1), f1.sign());
    try std.testing.expect(f1.fitsU64());
    try std.testing.expect(f1.fitsI64());
    try std.testing.expectEqual(std.math.Order.eq, f1.orderU64(3));
    try std.testing.expectEqual(std.math.Order.eq, f1.orderI64(3));
    try f1.u64Sub(alloc, 10, &f1);
    try std.testing.expectEqual(@as(u64, 7), f1.toU64());
    try f1.mulU64(alloc, &f1, 6);
    try std.testing.expectEqual(@as(u64, 42), f1.toU64());
    try f1.divU64(alloc, &f1, 7);
    try std.testing.expectEqual(@as(u64, 6), f1.toU64());
    try f1.u64Div(alloc, 24, &f1);
    try std.testing.expectEqual(@as(u64, 4), f1.toU64());
    try f1.sqrtU64(alloc, 81);
    try std.testing.expectEqual(@as(u64, 9), f1.toU64());
    try f1.powU64(alloc, &f1, 2);
    try std.testing.expectEqual(@as(u64, 81), f1.toU64());
    f1.neg(&f1);
    try std.testing.expectEqual(@as(i64, -81), f1.toI64());
    f1.abs(&f1);
    try std.testing.expectEqual(@as(i64, 81), f1.toI64());
    try f1.mul2Exp(alloc, &f1, 3);
    try f1.div2Exp(alloc, &f1, 3);
    try std.testing.expectEqual(@as(u64, 81), f1.toU64());
    f1.setFloat64(3.75);
    f1.truncate(&f1);
    try std.testing.expectEqual(@as(u64, 3), f1.toU64());

    // Random remaining constructors & fill helpers
    var rng_mt = try Random.initMersenneTwister(alloc);
    defer rng_mt.deinit(alloc);
    var lcg_a = try Int.initInt(alloc, 2862933555777941757);
    defer lcg_a.deinit(alloc);
    var rng_lc = try Random.initLinearCongruential2Exp(alloc, &lcg_a, 3037000493, 64);
    defer rng_lc.deinit(alloc);
    try rng_mt.fillIntBits(alloc, &num_out, 64);
    try rng_mt.fillIntBelow(alloc, &num_out, &v9);
    try std.testing.expect(num_out.order(&v9) == .lt);
    try rng_mt.fillIntBitRuns(alloc, &num_out, 70);
    try std.testing.expectEqual(@as(usize, 70), num_out.bitLength());
    var rr = try rng_lc.intBitRuns(alloc, 65);
    defer rr.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 65), rr.bitLength());
    try rng_mt.fillFloatUnit(alloc, &f1, 64);
    try std.testing.expect(f1.toFloat64() >= 0.0 and f1.toFloat64() < 1.0);

    // limbs remaining ops
    const la = [_]lump.Limb{ 10, 2 };
    const lb = [_]lump.Limb{ 3, 1 };
    var lc: [2]lump.Limb = undefined;
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.limbs.addLimb(&lc, &la, 5));
    try std.testing.expectEqualSlices(lump.Limb, &.{ 15, 2 }, &lc);
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.limbs.subLimb(&lc, &lc, 5));
    try std.testing.expectEqualSlices(lump.Limb, &la, &lc);
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.limbs.sub(&lc, &la, &lb));
    try std.testing.expectEqualSlices(lump.Limb, &.{ 7, 1 }, &lc);
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.limbs.addEqual(&lc, &la, &lb));
    try std.testing.expectEqualSlices(lump.Limb, &.{ 13, 3 }, &lc);
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.limbs.subEqual(&lc, &lc, &lb));
    try std.testing.expectEqualSlices(lump.Limb, &la, &lc);
    try std.testing.expectEqual(@as(lump.Limb, 1), lump.limbs.neg(&lc, &.{ 1, 0 }));
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.limbs.mulLimb(&lc, &la, 2));
    try std.testing.expectEqualSlices(lump.Limb, &.{ 20, 4 }, &lc);
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.limbs.addMulLimb(&lc, &lb, 2));
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.limbs.subMulLimb(&lc, &lb, 2));
    try std.testing.expectEqualSlices(lump.Limb, &.{ 20, 4 }, &lc);
    var lm_prod: [3]lump.Limb = undefined;
    _ = try lump.limbs.mul(alloc, &lm_prod, &la, &.{3});
    try std.testing.expectEqualSlices(lump.Limb, &.{ 30, 6, 0 }, &lm_prod);
    var lq: [2]lump.Limb = undefined;
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.limbs.divRemLimb(&lq, 0, &lc, 2));
    try std.testing.expectEqualSlices(lump.Limb, &la, &lq);
    try std.testing.expectEqual(@as(lump.Limb, 1), lump.limbs.modLimb(&.{ 10, 0 }, 3));
    lump.limbs.divExactLimb(&lq, &lc, 2);
    try std.testing.expectEqualSlices(lump.Limb, &la, &lq);
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.limbs.shiftLeft(&lc, &la, 1));
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.limbs.shiftRight(&lc, &lc, 1));
    try std.testing.expectEqual(std.math.Order.eq, lump.limbs.order(&lc, &la));
    lump.limbs.copyIncreasing(&lq, &la);
    lump.limbs.copyDecreasing(&lc, &lq);
    lump.limbs.zero(&lq);
    try std.testing.expect(lump.limbs.isZero(&lq));
    lump.limbs.bitNot(&lq, &.{0});
    try std.testing.expectEqual(std.math.maxInt(lump.Limb), lq[0]);
    try std.testing.expectEqual(@as(usize, 64), lump.limbs.popCount(&.{std.math.maxInt(lump.Limb)}));
    try std.testing.expectEqual(@as(usize, 2), lump.limbs.hammingDistance(&.{0b1010}, &.{0b1100}));
    try std.testing.expectEqual(@as(?usize, 1), lump.limbs.scan0(&.{0b101}, 0));
    var sr_root: [1]lump.Limb = undefined;
    var sr_rem: [1]lump.Limb = undefined;
    const sr_rem_len = try lump.limbs.sqrtRem(alloc, &sr_root, &sr_rem, &.{85});
    try std.testing.expectEqual(@as(lump.Limb, 9), sr_root[0]);
    try std.testing.expectEqual(@as(usize, 1), sr_rem_len);
    try std.testing.expectEqual(@as(lump.Limb, 4), sr_rem[0]);
    try std.testing.expect(try lump.limbs.isPerfectSquare(alloc, &.{81}));
    try std.testing.expectEqual(@as(lump.Limb, 6), lump.limbs.gcdLimb(&.{18}, 12));
    var gx = [_]lump.Limb{21};
    var gy = [_]lump.Limb{15};
    var gg: [1]lump.Limb = undefined;
    const gn = try lump.limbs.gcd(alloc, &gg, &gx, &gy);
    try std.testing.expectEqual(@as(usize, 1), gn);
    try std.testing.expectEqual(@as(lump.Limb, 3), gg[0]);
    var eu = [_]lump.Limb{21};
    var ev = [_]lump.Limb{15};
    var eg: [1]lump.Limb = undefined;
    var es: [2]lump.Limb = undefined;
    const ext_res = try lump.limbs.extendedGcd(alloc, &eg, &es, &eu, &ev);
    try std.testing.expectEqual(@as(usize, 1), ext_res.gcd_length);
    try std.testing.expectEqual(@as(lump.Limb, 3), eg[0]);
    try std.testing.expect(ext_res.cofactor_size != 0);

    // constant_time remaining ops: conditionalAdd, conditionalSub, invertScratchLimbs, invert
    var cs: [2]lump.Limb = undefined;
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.constant_time.conditionalAdd(1, &cs, &la, &lb));
    try std.testing.expectEqualSlices(lump.Limb, &.{ 13, 3 }, &cs);
    try std.testing.expectEqual(@as(lump.Limb, 0), lump.constant_time.conditionalSub(1, &cs, &cs, &lb));
    try std.testing.expectEqualSlices(lump.Limb, &la, &cs);

    const inv_m = [_]lump.Limb{17};
    var inv_a = [_]lump.Limb{5};
    var inv_v: [1]lump.Limb = undefined;
    const inv_scratch = lump.constant_time.invertScratchLimbs(1);
    const inv_tp = try alloc.alloc(lump.Limb, inv_scratch);
    defer alloc.free(inv_tp);
    try std.testing.expect(lump.constant_time.invert(&inv_v, &inv_a, &inv_m, 2 * 64, inv_tp));
    try std.testing.expectEqual(@as(lump.Limb, 7), inv_v[0]);
    try std.testing.expectEqual(@as(lump.Limb, 0), inv_a[0]);

    // Oversized destination slices on constant_time.mul / square / powMod and out-of-range tableSelect
    var over_mul = [_]lump.Limb{ 0xdeadbeef, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef };
    var over_sqr = [_]lump.Limb{ 0xdeadbeef, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef };
    var dummy_sec_tp: [1]lump.Limb = undefined;
    lump.constant_time.mul(&over_mul, &la, &lb, &dummy_sec_tp);
    try std.testing.expectEqual(@as(lump.Limb, 0xdeadbeef), over_mul[4]);
    try std.testing.expectEqual(@as(lump.Limb, 0xdeadbeef), over_mul[5]);
    lump.constant_time.square(&over_sqr, &la, &dummy_sec_tp);
    try std.testing.expectEqual(@as(lump.Limb, 0xdeadbeef), over_sqr[4]);
    try std.testing.expectEqual(@as(lump.Limb, 0xdeadbeef), over_sqr[5]);

    const pm_mod = [_]lump.Limb{ 1000000007, 1 };
    const pm_base = [_]lump.Limb{7};
    const pm_exp = [_]lump.Limb{5};
    const pm_tp = try alloc.alloc(lump.Limb, lump.constant_time.powModScratchLimbs(1, 3, 2));
    defer alloc.free(pm_tp);
    var over_pm = [_]lump.Limb{ 0xdeadbeef, 0xdeadbeef, 0xdeadbeef, 0xdeadbeef };
    lump.constant_time.powMod(&over_pm, &pm_base, &pm_exp, 3, &pm_mod, pm_tp);
    try std.testing.expectEqual(@as(lump.Limb, 16807), over_pm[0]);
    try std.testing.expectEqual(@as(lump.Limb, 0), over_pm[1]);
    try std.testing.expectEqual(@as(lump.Limb, 0xdeadbeef), over_pm[2]);

    const sel_tab = [_]lump.Limb{ 11, 22, 33, 44 };
    var sel_oob = [_]lump.Limb{ 99, 99 };
    lump.constant_time.tableSelect(&sel_oob, &sel_tab, 2, 5);
    try std.testing.expectEqualSlices(lump.Limb, &.{ 0, 0 }, &sel_oob);
}
