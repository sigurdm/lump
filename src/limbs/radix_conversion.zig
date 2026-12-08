// SPDX-License-Identifier: MIT OR Apache-2.0
//! Base-`base` radix conversion (`base in 2..=256`) using raw byte digit encoding (`0..base-1`).
//!
//! Algorithms and literature:
//! - Super-base limb grouping (`BASE_PARAMS_TABLE`, Horner chunks, and `mpn_divrem_1`
//!   repeated reduction): Donald E. Knuth, *TAOCP*, Vol. 2, 3rd ed., §4.4;
//!   Richard P. Brent and Paul Zimmermann, *Modern Computer Arithmetic*, CUP, 2010, §1.7.
//! - Subquadratic divide-and-conquer dispatch above `str_get_dc_min` /
//!   `parse_digits_divide_and_conquer_min`: delegates to `radix_conversion_divide_and_conquer.zig`.
//! - Fast precomputed single-limb reciprocal division: Niels Möller and Torbjörn Granlund,
//!   "Improved Division by Invariant Integers", IEEE Trans. Computers 60(2), 2011.
//!
//! **Digit encoding & aliasing contract (public GNU MP manual)**:
//! - Digits in `str` are raw numerical byte values `0 .. base-1` in big-endian (MSW-first)
//!   order — **NOT ASCII characters**. Callers formatting text (`mpz`/`mpf`) must map bytes
//!   to `'0'..'9'` / letters separately.
//! - **`getStr` / `getStrBasecase` destroy `s1p` in place** for non-power-of-two bases.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const add_sub = @import("add_sub.zig");
const kernels = @import("kernels.zig");
const mul = @import("multiplication.zig");
const div = @import("division.zig");
const thresholds = @import("thresholds.zig");
const str_dc = @import("radix_conversion_divide_and_conquer.zig");

const Limb = types.Limb;
const Size = types.Size;

/// Strip trailing zero limbs and return the normalized limb count (`0` if all zero).
fn normalizeLen(s: []const Limb) usize {
    var len = s.len;
    while (len > 0 and s[len - 1] == 0) {
        len -= 1;
    }
    return len;
}

/// Tight upper bound on the number of base-`base` digits of `xp` (`mpn_sizeinbase` semantics).
/// Returns either the exact digit count or `exact + 1` (never underestimates).
/// For power-of-two bases, computes exact `ceil(bits / log2(base))`. For general bases, multiplies
/// `bits / log2(base)` by `(1.0 + 1e-12)` in `f64` to guard against IEEE-754 under-rounding
/// up to ~`10^12` bits (`~1.5e10` limbs) before `+ 1` headroom. Precondition: `2 <= base <= 256`.
pub fn sizeInBase(xp: []const Limb, base: c_int) usize {
    std.debug.assert(base >= 2 and base <= 256);
    const len = normalizeLen(xp);
    if (len == 0) return 1;

    const bits: usize = (len - 1) * 64 + (64 - @as(usize, @clz(xp[len - 1])));
    const b: u32 = @intCast(base);
    if ((b & (b - 1)) == 0) {
        const shift: usize = @ctz(b);
        return (bits + shift - 1) / shift;
    }

    const d: f64 = @as(f64, @floatFromInt(bits)) / @log2(@as(f64, @floatFromInt(b)));
    return @as(usize, @intFromFloat(@floor(d * (1.0 + 1e-12)))) + 1;
}

/// Super-base parameters for radix `b`: largest `k` such that `b^k <= 2^64 - 1`.
pub const BaseParameters = struct {
    big_base: u64,
    digits: usize,
};

/// Compile-time lookup table mapping `base in 2..=256` to `(big_base = base^digits, digits)`.
const BASE_PARAMS_TABLE: [257]BaseParameters = blk: {
    @setEvalBranchQuota(20000);
    var tbl: [257]BaseParameters = undefined;
    tbl[0] = .{ .big_base = 0, .digits = 0 };
    tbl[1] = .{ .big_base = 0, .digits = 0 };
    for (2..257) |b| {
        const base: u64 = @intCast(b);
        var big_base: u64 = base;
        var digits: usize = 1;
        while (std.math.maxInt(u64) / base >= big_base) {
            big_base *= base;
            digits += 1;
        }
        tbl[b] = .{ .big_base = big_base, .digits = digits };
    }
    break :blk tbl;
};

/// Return the precomputed super-base `(big_base, digits)` for `base in 2..=256`.
pub fn limbBaseParameters(base: u64) BaseParameters {
    std.debug.assert(base >= 2 and base <= 256);
    return BASE_PARAMS_TABLE[@intCast(base)];
}

/// LSB-first 2-digit decimal lookup table: `DIGIT_PAIRS[x] = { x % 10, x / 10 }` for `x in 0..99`.
const DIGIT_PAIRS: [100][2]u8 = blk: {
    var tbl: [100][2]u8 = undefined;
    for (0..100) |i| {
        tbl[i] = .{ @intCast(i % 10), @intCast(i / 10) };
    }
    break :blk tbl;
};

/// Emit exactly 19 decimal digits (LSB-first, zero-padded) for `rem_in < 10^19` using `u32`
/// chunks (`10^9 < 2^32`) and 2-digit `DIGIT_PAIRS` lookups (8 divisions instead of 18).
inline fn emitBase10DigitsFull(dst: [*]u8, rem_in: u64) void {
    var lo: u32 = @intCast(rem_in % 1_000_000_000);
    const hi: u64 = rem_in / 1_000_000_000; // < 10^10
    inline for (0..4) |k| {
        const pair = DIGIT_PAIRS[lo % 100];
        dst[2 * k] = pair[0];
        dst[2 * k + 1] = pair[1];
        lo /= 100;
    }
    dst[8] = @intCast(lo);

    var hi_lo: u32 = @intCast(hi % 1_000_000_000);
    const top: u8 = @intCast(hi / 1_000_000_000);
    inline for (0..4) |k| {
        const pair = DIGIT_PAIRS[hi_lo % 100];
        dst[9 + 2 * k] = pair[0];
        dst[9 + 2 * k + 1] = pair[1];
        hi_lo /= 100;
    }
    dst[17] = @intCast(hi_lo);
    dst[18] = top;
}

/// Parse exactly 19 raw base-10 digits into a `u64` using two parallel 9+10 digit chains.
inline fn parseBase10Chunk19(d: []const u8) u64 {
    var hi: u64 = 0;
    inline for (0..9) |j| hi = hi * 10 + d[j];
    var lo: u64 = 0;
    inline for (9..19) |j| lo = lo * 10 + d[j];
    return hi * 10_000_000_000 + lo;
}

/// Quadratic base conversion (`getStrBasecase`): writes big-endian raw digits (`0..base-1`)
/// of `s1p` into `str`, returning the digit count (`>= 1`; writes `{0}` for zero).
/// Power-of-two bases stream bits in `u128` (`acc_bits < 8 + 64 = 72 < 128`) without mutating
/// `s1p`; non-power-of-two bases repeatedly divide `s1p` in place by `big_base` using
/// `div.divrem1Preinv`, **clobbering `s1p`** and reversing the emitted LSB-first buffer.
pub fn formatDigitsBasecase(str: [*]u8, base: c_int, s1p: []Limb) usize {
    std.debug.assert(base >= 2 and base <= 256);
    var n = normalizeLen(s1p);
    if (n == 0) {
        str[0] = 0;
        return 1;
    }

    const b: u32 = @intCast(base);
    if ((b & (b - 1)) == 0) {
        if (b == 16) {
            // Fast path: exact 16 nibbles per 64-bit limb (no u128 / runtime shift).
            const top_w = s1p[n - 1];
            const top_bits: usize = 64 - @as(usize, @clz(top_w));
            const top_digits: usize = (top_bits + 3) >> 2;
            const ndigits: usize = (n - 1) * 16 + top_digits;
            var pos: usize = ndigits;
            for (0 .. n - 1) |i| {
                const w = s1p[i];
                pos -= 16;
                inline for (0..16) |k| {
                    str[pos + (15 - k)] = @truncate((w >> @as(u6, @intCast(4 * k))) & 0xF);
                }
            }
            var rem_w = top_w;
            var j: usize = top_digits;
            while (j > 0) {
                j -= 1;
                str[j] = @truncate(rem_w & 0xF);
                rem_w >>= 4;
            }
            return ndigits;
        }
        if (b == 256) {
            const top_w = s1p[n - 1];
            const top_bits: usize = 64 - @as(usize, @clz(top_w));
            const top_digits: usize = (top_bits + 7) >> 3;
            const ndigits: usize = (n - 1) * 8 + top_digits;
            var pos: usize = ndigits;
            for (0 .. n - 1) |i| {
                const w = s1p[i];
                pos -= 8;
                inline for (0..8) |k| {
                    str[pos + (7 - k)] = @truncate(w >> @as(u6, @intCast(8 * k)));
                }
            }
            var rem_w = top_w;
            var j: usize = top_digits;
            while (j > 0) {
                j -= 1;
                str[j] = @truncate(rem_w);
                rem_w >>= 8;
            }
            return ndigits;
        }
        const shift: u7 = @intCast(@ctz(b));
        const bits: usize = (n - 1) * 64 + (64 - @as(usize, @clz(s1p[n - 1])));
        const ndigits = (bits + shift - 1) / shift;
        const mask: u8 = @intCast(b - 1);

        var out_idx: usize = ndigits;
        var limb_idx: usize = 0;
        var acc: u128 = 0;
        var acc_bits: u7 = 0;
        while (out_idx > 0) {
            while (acc_bits < shift and limb_idx < n) {
                acc |= @as(u128, s1p[limb_idx]) << acc_bits;
                acc_bits += 64;
                limb_idx += 1;
            }
            out_idx -= 1;
            str[out_idx] = @as(u8, @truncate(acc)) & mask;
            acc >>= @intCast(shift);
            acc_bits -= @min(acc_bits, shift);
        }
        return ndigits;
    }

    const b_u64: u64 = @intCast(base);
    const params = limbBaseParameters(b_u64);
    const d_shift: u6 = @intCast(@clz(params.big_base));
    const d_norm: Limb = params.big_base << d_shift;
    const d_inv: Limb = div.invertLimb(d_norm);
    var total: usize = 0;

    if (b_u64 == 10) {
        while (n > 0) {
            var rem: u64 = if (n == 1) blk: {
                const v = s1p[0];
                s1p[0] = v / 10_000_000_000_000_000_000;
                break :blk v % 10_000_000_000_000_000_000;
            } else div.divRemLimbPreinverted(s1p.ptr, 0, s1p[0..n], d_norm, d_shift, d_inv);
            n = normalizeLen(s1p[0..n]);
            if (n > 0) {
                emitBase10DigitsFull(str + total, rem);
                total += 19;
            } else {
                while (rem > 0) {
                    str[total] = @intCast(rem % 10);
                    rem /= 10;
                    total += 1;
                }
            }
        }
    } else {
        while (n > 0) {
            var rem: u64 = if (n == 1) blk: {
                const v = s1p[0];
                s1p[0] = v / params.big_base;
                break :blk v % params.big_base;
            } else div.divRemLimbPreinverted(s1p.ptr, 0, s1p[0..n], d_norm, d_shift, d_inv);
            n = normalizeLen(s1p[0..n]);
            if (n > 0) {
                for (0..params.digits) |_| {
                    str[total] = @intCast(rem % b_u64);
                    rem /= b_u64;
                    total += 1;
                }
            } else {
                while (rem > 0) {
                    str[total] = @intCast(rem % b_u64);
                    rem /= b_u64;
                    total += 1;
                }
            }
        }
    }

    if (total == 0) {
        str[0] = 0;
        return 1;
    }

    std.mem.reverse(u8, str[0..total]);
    return total;
}

/// Radix conversion entry point (`mpn_get_str` semantics).
/// Dispatches non-power-of-two inputs with normalized length `>= thresholds.str_get_dc_min`
/// to `str_dc.getStrDc`, and smaller or power-of-two inputs to `getStrBasecase`.
/// Note: **clobbers `s1p` in place** when handled by `getStrBasecase` for non-power-of-two bases.
pub fn formatDigits(allocator: memory.Allocator, str: [*]u8, base: c_int, s1p: []Limb) memory.Allocator.Error!usize {
    const b: u32 = @intCast(base);
    if ((b & (b - 1)) != 0 and normalizeLen(s1p) >= thresholds.format_digits_divide_and_conquer_min) {
        const params = limbBaseParameters(@intCast(base));
        return str_dc.formatDigitsDivideAndConquer(allocator, str, base, s1p, params.big_base, params.digits);
    }
    return formatDigitsBasecase(str, base, s1p);
}

/// Quadratic string-to-limbs conversion (`setStrBasecase`): parses big-endian raw byte digits
/// (`0..base-1`, `base in 2..=256`) into `rp`, returning normalized limb count (`0` if all zeros).
/// Power-of-two bases pack bits directly via a `u128` accumulator; general bases apply Horner's
/// method on super-base chunks (`rp = rp * mult + chunk`, where `c1 <= B - 2` and
/// `chunk < B` guarantee `c1 + c2 < B` without second-limb carry overflow).
pub fn parseDigitsBasecase(rp: [*]Limb, str: [*]const u8, strsize: usize, base: c_int) usize {
    std.debug.assert(base >= 2 and base <= 256);
    var start: usize = 0;
    while (start < strsize and str[start] == 0) : (start += 1) {}
    if (start == strsize) return 0;

    const digits = str[start..strsize];
    const b: u32 = @intCast(base);
    if ((b & (b - 1)) == 0) {
        if (b == 16) {
            var out_len: usize = 0;
            var idx: usize = digits.len;
            while (idx >= 16) {
                idx -= 16;
                var w: Limb = 0;
                inline for (0..16) |k| {
                    w |= @as(Limb, digits[idx + (15 - k)]) << @as(u6, @intCast(4 * k));
                }
                rp[out_len] = w;
                out_len += 1;
            }
            if (idx > 0) {
                var w: Limb = 0;
                for (digits[0..idx]) |d| {
                    w = (w << 4) | @as(Limb, d);
                }
                rp[out_len] = w;
                out_len += 1;
            }
            return normalizeLen(rp[0..out_len]);
        }
        if (b == 256) {
            var out_len: usize = 0;
            var idx: usize = digits.len;
            while (idx >= 8) {
                idx -= 8;
                var w: Limb = 0;
                inline for (0..8) |k| {
                    w |= @as(Limb, digits[idx + (7 - k)]) << @as(u6, @intCast(8 * k));
                }
                rp[out_len] = w;
                out_len += 1;
            }
            if (idx > 0) {
                var w: Limb = 0;
                for (digits[0..idx]) |d| {
                    w = (w << 8) | @as(Limb, d);
                }
                rp[out_len] = w;
                out_len += 1;
            }
            return normalizeLen(rp[0..out_len]);
        }
        const shift: u7 = @intCast(@ctz(b));
        var acc: u128 = 0;
        var acc_bits: u7 = 0;
        var out_len: usize = 0;
        var idx: usize = digits.len;
        while (idx > 0) {
            idx -= 1;
            acc |= @as(u128, digits[idx]) << acc_bits;
            acc_bits += shift;
            if (acc_bits >= 64) {
                rp[out_len] = @truncate(acc);
                out_len += 1;
                acc >>= 64;
                acc_bits -= 64;
            }
        }
        if (acc != 0) {
            rp[out_len] = @truncate(acc);
            out_len += 1;
        }
        return normalizeLen(rp[0..out_len]);
    }

    const b_u64: u64 = @intCast(base);
    const params = limbBaseParameters(b_u64);

    var pos: usize = 0;
    const first_k = @min(params.digits, digits.len);
    var first_val: u64 = 0;
    for (digits[0..first_k]) |d| {
        first_val = first_val * b_u64 + d;
    }
    rp[0] = first_val;
    var rn: usize = 1;
    pos = first_k;

    while (pos < digits.len) {
        const k = @min(params.digits, digits.len - pos);
        var mult: u64 = 1;
        var chunk: u64 = 0;
        if (b_u64 == 10) {
            if (k == 19) {
                mult = 10_000_000_000_000_000_000;
                chunk = parseBase10Chunk19(digits[pos .. pos + 19]);
            } else {
                for (digits[pos .. pos + k]) |d| {
                    mult *= 10;
                    chunk = chunk * 10 + d;
                }
            }
        } else if (k == params.digits) {
            mult = params.big_base;
            for (digits[pos .. pos + k]) |d| {
                chunk = chunk * b_u64 + d;
            }
        } else {
            for (digits[pos .. pos + k]) |d| {
                mult *= b_u64;
                chunk = chunk * b_u64 + d;
            }
        }
        const total_c = kernels.mulLimbAddCarry(rp[0..rn], rp[0..rn], mult, chunk);
        if (total_c != 0) {
            rp[rn] = total_c;
            rn += 1;
        }
        pos += k;
    }

    return normalizeLen(rp[0..rn]);
}

/// Radix parsing entry point (`mpn_set_str` semantics): converts `str[0..strsize]` (raw byte
/// digits `0..base-1`) into `rp`, returning the normalized limb count (`0` for zero).
/// Dispatches non-power-of-two inputs with `>= params.digits * str_set_dc_min` digits
/// (after stripping leading zero digits) to `str_dc.setStrDc`, otherwise `setStrBasecase`.
pub fn parseDigits(allocator: memory.Allocator, rp: [*]Limb, str: [*]const u8, strsize: usize, base: c_int) memory.Allocator.Error!usize {
    std.debug.assert(base >= 2 and base <= 256);
    var start: usize = 0;
    while (start < strsize and str[start] == 0) : (start += 1) {}
    if (start == strsize) return 0;

    const b: u32 = @intCast(base);
    if ((b & (b - 1)) != 0) {
        const params = limbBaseParameters(@intCast(base));
        if (strsize - start >= params.digits * thresholds.parse_digits_divide_and_conquer_min) {
            return str_dc.parseDigitsDivideAndConquer(allocator, rp, str[start..strsize], base, params.big_base, params.digits);
        }
    }
    return parseDigitsBasecase(rp, str + start, strsize - start, base);
}

// C ABI wrappers

fn c_mpn_get_str(str: [*]u8, base: c_int, s1p: [*]Limb, s1n: Size) callconv(.c) usize {
    const len = types.sizeToUsize(s1n);
    return formatDigits(memory.mpAllocator(), str, base, s1p[0..len]) catch |e| memory.abortOnOom(e);
}

fn c_mpn_set_str(rp: [*]Limb, str: [*]const u8, strsize: usize, base: c_int) callconv(.c) Size {
    const res = parseDigits(memory.mpAllocator(), rp, str, strsize, base) catch |e| memory.abortOnOom(e);
    return @intCast(res);
}

fn c_mpn_sizeinbase(xp: [*]const Limb, n: Size, base: c_int) callconv(.c) usize {
    const len = types.sizeToUsize(n);
    return sizeInBase(xp[0..len], base);
}

/// Export C ABI `mpn_get_str`, `mpn_set_str`, and `mpn_sizeinbase` symbols into the link unit.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpn_get_str", "__gmpn_get_str", c_mpn_get_str);
    types.exportDual("mpn_set_str", "__gmpn_set_str", c_mpn_set_str);
    types.exportDual("mpn_sizeinbase", "__gmpn_sizeinbase", c_mpn_sizeinbase);
}

test "getStr and setStr roundtrip across bases" {
    const orig = [_]Limb{ 0x123456789abcdef0, 0xfedcba9876543210, 0x0000000100000002 };
    const bases = [_]c_int{ 2, 3, 7, 8, 10, 16, 36, 62, 64, 100, 256 };
    var str_buf: [512]u8 = undefined;
    var tmp: [3]Limb = undefined;
    var back: [4]Limb = undefined;

    for (bases) |base| {
        tmp = orig;
        const sz_est = sizeInBase(&tmp, base);
        const len = try formatDigits(std.testing.allocator, &str_buf, base, &tmp);
        try std.testing.expect(len <= sz_est);
        try std.testing.expect(len + 1 >= sz_est);

        const rn = try parseDigits(std.testing.allocator, &back, &str_buf, len, base);
        try std.testing.expectEqual(@as(usize, 3), rn);
        try std.testing.expectEqualSlices(Limb, &orig, back[0..rn]);
    }
}
