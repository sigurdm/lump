// SPDX-License-Identifier: MIT OR Apache-2.0
//! Subquadratic divide-and-conquer binary power-tower base conversion (`O(M(n) log n)`).
//!
//! Algorithms and literature:
//! - Divide-and-conquer radix output (`getStrDc`) and balanced binary input (`setStrDc`):
//!   Donald E. Knuth, *TAOCP*, Vol. 2, 3rd ed., §4.4, Exercise 14;
//!   Richard P. Brent and Paul Zimmermann, *Modern Computer Arithmetic*, Cambridge University
//!   Press, 2010, §1.7, Algorithms 1.25 (`FastIntegerOutput`) and 1.26 (`FastIntegerInput`).
//! - Factors each power-tower entry `big_base^(2^k) = odd_powers[k] * 2^(shifts[k])`
//!   once per top-level call (shrinking even-base operands such as base 10 by ~30%),
//!   replacing quadratic `O(n^2)` basecase conversion above `str_get_dc_min` /
//!   `str_set_dc_min`.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const thresholds = @import("thresholds.zig");
const add_sub = @import("add_sub.zig");
const mul = @import("multiplication.zig");
const div = @import("division.zig");
const div_dc = @import("division_divide_and_conquer.zig");
const shift_bit = @import("shift_bit.zig");
const str = @import("radix_conversion.zig");

const Limb = types.Limb;

/// Strip leading zero limbs and return the normalized limb count (`0` if all zero).
fn normalizeLen(s: []const Limb) usize {
    var len = s.len;
    while (len > 0 and s[len - 1] == 0) {
        len -= 1;
    }
    return len;
}

/// Binary power-tower `big_base^(2^k) = odd_powers[k] * 2^(shifts[k])` (allocated bottom-up via
/// repeated squaring). For even bases such as base 10 (`10^19 = 2^19 * 5^19`), factoring out all
/// trailing powers of 2 shrinks every squaring, multiplication, and division operand by ~30%.
const PowerTower = struct {
    odd_powers: [64][]Limb = undefined,
    shifts: [64]usize = undefined,
    norm_powers: [64]?[]Limb = @splat(null),
    inv_powers: [64]?[]Limb = @splat(null),
    norm_shifts: [64]u6 = @splat(0),
    count: usize = 0,

    fn totalLimbs(self: *const PowerTower, idx: usize) usize {
        const p = self.odd_powers[idx];
        const bits = (p.len - 1) * 64 + (64 - @as(usize, @clz(p[p.len - 1]))) + self.shifts[idx];
        return (bits + 63) / 64;
    }

    /// Build powers `big_base^(2^k)` until `totalLimbs(prev) > max_limbs_needed` (`n / 2`).
    fn init(allocator: memory.Allocator, big_base: u64, max_limbs_needed: usize) memory.Allocator.Error!PowerTower {
        var t: PowerTower = .{};
        errdefer t.deinit(allocator);
        const tz0: usize = @ctz(big_base);
        const odd0: u64 = big_base >> @intCast(tz0);
        const p0 = try memory.allocLimbs(allocator, 1);
        p0[0] = odd0;
        t.odd_powers[0] = p0;
        t.shifts[0] = tz0;
        t.count = 1;

        while (t.count < 64) {
            if (t.totalLimbs(t.count - 1) > max_limbs_needed) break;
            const prev = t.odd_powers[t.count - 1];
            const sq = try memory.allocLimbs(allocator, 2 * prev.len);
            var sq_owned = true;
            errdefer if (sq_owned) memory.freeLimbs(allocator, sq);
            try mul.square(allocator, sq, prev);
            const norm = normalizeLen(sq);
            const next = if (norm < sq.len) try memory.reallocLimbs(allocator, sq, norm) else sq;
            sq_owned = false;
            t.odd_powers[t.count] = next;
            t.shifts[t.count] = t.shifts[t.count - 1] * 2;
            t.count += 1;
        }
        return t;
    }

    /// Build only the powers `big_base^(2^k)` strictly needed to split `digits_len` digits.
    /// Stops once `3 * span(prev) > digits_len` (so the next power would exceed `2/3` of
    /// `digits_len`, where a 2-step Horner split at `prev` beats squaring `prev` + unbalanced mul).
    fn initForDigits(allocator: memory.Allocator, big_base: u64, digits_per_limb: usize, digits_len: usize) memory.Allocator.Error!PowerTower {
        var t: PowerTower = .{};
        errdefer t.deinit(allocator);
        const tz0: usize = @ctz(big_base);
        const odd0: u64 = big_base >> @intCast(tz0);
        const p0 = try memory.allocLimbs(allocator, 1);
        p0[0] = odd0;
        t.odd_powers[0] = p0;
        t.shifts[0] = tz0;
        t.count = 1;

        if (digits_len == 0) return t;
        const limit = digits_len / 3;
        var chunk_digits = digits_per_limb;
        while (t.count < 64 and chunk_digits <= limit) {
            const prev = t.odd_powers[t.count - 1];
            const sq = try memory.allocLimbs(allocator, 2 * prev.len);
            var sq_owned = true;
            errdefer if (sq_owned) memory.freeLimbs(allocator, sq);
            try mul.square(allocator, sq, prev);
            const norm = normalizeLen(sq);
            const next = if (norm < sq.len) try memory.reallocLimbs(allocator, sq, norm) else sq;
            sq_owned = false;
            t.odd_powers[t.count] = next;
            t.shifts[t.count] = t.shifts[t.count - 1] * 2;
            t.count += 1;
            chunk_digits *= 2;
        }
        return t;
    }

/// Precompute normalized divisors and approximate reciprocals once per level used by
    /// `getStrDc` where `k = 2^(top_level - lvl)` repeated divisions strictly amortize `invertApprNorm`.
    fn initReciprocals(self: *PowerTower, allocator: memory.Allocator, top_level: usize) memory.Allocator.Error!void {
        if (top_level == 0) return;
        const limit = @min(top_level, self.count);
        for (0..limit) |lvl| {
            const p_odd = self.odd_powers[lvl];
            const depth = top_level - lvl; // >= 1; number of divisions at this level is 2^depth
            const min_len: usize = if (depth == 1)
                1536 // 2 divisions: Preinv is 24-40% faster, amortizes inv above 1536
            else if (depth <= 3)
                thresholds.div_barrett_min // 4-8 divisions: amortizes inv at >= 768
            else
                384; // 16+ divisions: amortizes inv at >= 384
            if (p_odd.len < min_len or p_odd.len < 2) continue;

            const nshift: u6 = @intCast(@clz(p_odd[p_odd.len - 1]));
            const d_norm = try memory.allocLimbs(allocator, p_odd.len);
            errdefer memory.freeLimbs(allocator, d_norm);
            if (nshift == 0) {
                @memcpy(d_norm, p_odd);
            } else {
                _ = shift_bit.shiftLeft(d_norm, p_odd, nshift);
            }
            const inv = try memory.allocLimbs(allocator, p_odd.len);
            errdefer memory.freeLimbs(allocator, inv);
            try div_dc.invertApproximateNormalized(allocator, inv, d_norm);

            self.norm_powers[lvl] = d_norm;
            self.inv_powers[lvl] = inv;
            self.norm_shifts[lvl] = nshift;
        }
    }

    /// Free every power-tower slice owned by `self`.
    fn deinit(self: *PowerTower, allocator: memory.Allocator) void {
        for (0..self.count) |i| {
            memory.freeLimbs(allocator, self.odd_powers[i]);
            if (self.norm_powers[i]) |np| memory.freeLimbs(allocator, np);
            if (self.inv_powers[i]) |ip| memory.freeLimbs(allocator, ip);
        }
        self.count = 0;
    }
};

/// Compare two normalized limb slices by value (`a.len`, then MSW-to-LSW).
fn cmpSlices(a: []const Limb, b: []const Limb) std.math.Order {
    if (a.len < b.len) return .lt;
    if (a.len > b.len) return .gt;
    const c = shift_bit.compare(a, b);
    if (c < 0) return .lt;
    if (c > 0) return .gt;
    return .eq;
}

/// Shift `x` right by `shift_bits` into `dst` and return normalized length (`0` if `x < 2^shift_bits`).
fn rshiftInto(dst: []Limb, x: []const Limb, shift_bits: usize) usize {
    const limb_s = shift_bits >> 6;
    if (x.len <= limb_s) return 0;
    const rem_n = x.len - limb_s;
    const bit_s: u6 = @truncate(shift_bits);
    if (bit_s == 0) {
        @memcpy(dst[0..rem_n], x[limb_s..x.len]);
    } else {
        _ = shift_bit.shiftRight(dst[0..rem_n], x[limb_s..x.len], bit_s);
    }
    return normalizeLen(dst[0..rem_n]);
}

/// Recursive divide-and-conquer digit formatting relative to `tower.powers[level] = p_odd * 2^S`.
/// Uses `x / (p_odd * 2^S) = (x >> S) / p_odd` so both dividend and divisor drop ~30% in size
/// for even bases (like base 10), then reconstructs `r = r_hi * 2^S + (x mod 2^S)` in O(n).
fn getStrDcRec(
    allocator: memory.Allocator,
    out: [*]u8,
    base: c_int,
    digits_per_limb: usize,
    x_in: []const Limb,
    tower: *const PowerTower,
    level: usize,
    is_top: bool,
    exact_len: usize,
) memory.Allocator.Error!usize {
    const x_len = normalizeLen(x_in);
    const x = x_in[0..x_len];

    if (x_len == 0) {
        if (is_top) {
            out[0] = 0;
            return 1;
        }
        @memset(out[0..exact_len], 0);
        return exact_len;
    }

    if (level == 0 or x_len < thresholds.format_digits_divide_and_conquer_min) {
        var sc: memory.ScratchBuffer(128) = .init(allocator);
        defer sc.deinit();
        const x_copy = try sc.slice(x_len);
        @memcpy(x_copy, x);

        if (is_top) {
            return str.formatDigitsBasecase(out, base, x_copy);
        }

        var stack_bytes: [2048]u8 = undefined;
        const need = exact_len + 16;
        const use_heap = need > stack_bytes.len;
        const tmp_bytes: [*]u8 = if (use_heap) try memory.allocBytes(allocator, need) else &stack_bytes;
        defer if (use_heap) memory.freeBytes(allocator, tmp_bytes, need);
        const written = str.formatDigitsBasecase(tmp_bytes, base, x_copy);
        std.debug.assert(written <= exact_len);
        const pad = exact_len - written;
        if (pad > 0) @memset(out[0..pad], 0);
        @memcpy(out[pad .. pad + written], tmp_bytes[0..written]);
        return exact_len;
    }

    const p_odd = tower.odd_powers[level];
    const shift_bits = tower.shifts[level];
    const limb_s = shift_bits >> 6;
    const bit_s: u6 = @truncate(shift_bits);
    const half_digits = digits_per_limb << @as(std.math.Log2Int(usize), @intCast(level));

    // Quick check: if x < 2^shift_bits or (x >> shift_bits) < p_odd, then q == 0.
    if (x_len <= limb_s) {
        if (is_top) {
            return getStrDcRec(allocator, out, base, digits_per_limb, x, tower, level - 1, true, 0);
        }
        std.debug.assert(exact_len >= half_digits);
        const zero_hi = exact_len - half_digits;
        if (zero_hi > 0) @memset(out[0..zero_hi], 0);
        _ = try getStrDcRec(allocator, out + zero_hi, base, digits_per_limb, x, tower, level - 1, false, half_digits);
        return exact_len;
    }

    var sc: memory.ScratchBuffer(512) = .init(allocator);
    defer sc.deinit();
    const x_hi_cap = x_len - limb_s;
    const r_full_cap = limb_s + p_odd.len + 1;
    const q_cap = if (x_hi_cap >= p_odd.len) x_hi_cap - p_odd.len + 1 else 1;
    const buf = try sc.slice(x_hi_cap + q_cap + p_odd.len + r_full_cap);
    const x_hi_buf = buf[0..x_hi_cap];
    const q_buf = buf[x_hi_cap .. x_hi_cap + q_cap];
    const r_hi_buf = buf[x_hi_cap + q_cap .. x_hi_cap + q_cap + p_odd.len];
    const r_full = buf[x_hi_cap + q_cap + p_odd.len ..];

    const x_hi_len = rshiftInto(x_hi_buf, x, shift_bits);
    if (cmpSlices(x_hi_buf[0..x_hi_len], p_odd) == .lt) {
        if (is_top) {
            return getStrDcRec(allocator, out, base, digits_per_limb, x, tower, level - 1, true, 0);
        }
        std.debug.assert(exact_len >= half_digits);
        const zero_hi = exact_len - half_digits;
        if (zero_hi > 0) @memset(out[0..zero_hi], 0);
        _ = try getStrDcRec(allocator, out + zero_hi, base, digits_per_limb, x, tower, level - 1, false, half_digits);
        return exact_len;
    }

    const eff_q_cap = x_hi_len - p_odd.len + 1;
    if (tower.inv_powers[level]) |inv_p| {
        const d_norm = tower.norm_powers[level].?;
        const nshift = tower.norm_shifts[level];
        if (nshift == 0) {
            try div_dc.divBarrettFullPreinverted(allocator, q_buf[0..eff_q_cap], r_hi_buf, x_hi_buf[0..x_hi_len], d_norm, inv_p);
        } else {
            var nsc: memory.ScratchBuffer(512) = .init(allocator);
            defer nsc.deinit();
            const x_norm = try nsc.slice(x_hi_len + 1 + eff_q_cap + 1);
            const xn_buf = x_norm[0 .. x_hi_len + 1];
            const q_ext = x_norm[x_hi_len + 1 ..];
            const c_sh = shift_bit.shiftLeft(xn_buf[0..x_hi_len], x_hi_buf[0..x_hi_len], nshift);
            if (c_sh != 0) {
                xn_buf[x_hi_len] = c_sh;
                try div_dc.divBarrettFullPreinverted(allocator, q_ext[0 .. eff_q_cap + 1], r_hi_buf, xn_buf[0 .. x_hi_len + 1], d_norm, inv_p);
                std.debug.assert(q_ext[eff_q_cap] == 0);
                @memcpy(q_buf[0..eff_q_cap], q_ext[0..eff_q_cap]);
            } else {
                try div_dc.divBarrettFullPreinverted(allocator, q_buf[0..eff_q_cap], r_hi_buf, xn_buf[0..x_hi_len], d_norm, inv_p);
            }
            _ = shift_bit.shiftRight(r_hi_buf, r_hi_buf, nshift);
        }
    } else {
        try div.divRem(allocator, q_buf.ptr, r_hi_buf.ptr, 0, x_hi_buf[0..x_hi_len], p_odd);
    }
    const qn = normalizeLen(q_buf[0..eff_q_cap]);
    const r_hi_n = normalizeLen(r_hi_buf);

    // Reconstruct r = r_hi * 2^shift_bits + (x mod 2^shift_bits)
    var rn: usize = undefined;
    if (shift_bits == 0) {
        if (r_hi_n > 0) @memcpy(r_full[0..r_hi_n], r_hi_buf[0..r_hi_n]);
        rn = r_hi_n;
    } else {
        if (limb_s > 0) @memcpy(r_full[0..limb_s], x[0..limb_s]);
        if (bit_s == 0) {
            if (r_hi_n > 0) {
                @memcpy(r_full[limb_s .. limb_s + r_hi_n], r_hi_buf[0..r_hi_n]);
                rn = limb_s + r_hi_n;
            } else {
                rn = normalizeLen(r_full[0..limb_s]);
            }
        } else {
            const low_bits: Limb = x[limb_s] & ((@as(Limb, 1) << bit_s) - 1);
            if (r_hi_n == 0) {
                r_full[limb_s] = low_bits;
                rn = normalizeLen(r_full[0 .. limb_s + 1]);
            } else {
                const c_sh = shift_bit.shiftLeft(r_full[limb_s .. limb_s + r_hi_n], r_hi_buf[0..r_hi_n], bit_s);
                r_full[limb_s] |= low_bits;
                r_full[limb_s + r_hi_n] = c_sh;
                rn = normalizeLen(r_full[0 .. limb_s + r_hi_n + 1]);
            }
        }
    }

    if (is_top) {
        const hi_level = if (qn >= tower.totalLimbs(level)) level else level - 1;
        const hi_digits = try getStrDcRec(allocator, out, base, digits_per_limb, q_buf[0..qn], tower, hi_level, true, 0);
        const lo_digits = try getStrDcRec(allocator, out + hi_digits, base, digits_per_limb, r_full[0..rn], tower, level - 1, false, half_digits);
        return hi_digits + lo_digits;
    } else {
        std.debug.assert(exact_len >= half_digits);
        const hi_exact = exact_len - half_digits;
        _ = try getStrDcRec(allocator, out, base, digits_per_limb, q_buf[0..qn], tower, level - 1, false, hi_exact);
        _ = try getStrDcRec(allocator, out + hi_exact, base, digits_per_limb, r_full[0..rn], tower, level - 1, false, half_digits);
        return exact_len;
    }
}

/// Subquadratic radix output entry point (`O(M(n) log n)`): writes big-endian raw digits
/// (`0..base-1`) of `s1p` into `out`, returning total digit count. Does NOT clobber `s1p`.
pub fn formatDigitsDivideAndConquer(allocator: memory.Allocator, out: [*]u8, base: c_int, s1p: []const Limb, big_base: u64, digits_per_limb: usize) memory.Allocator.Error!usize {
    const n = normalizeLen(s1p);
    var tower = try PowerTower.init(allocator, big_base, n / 3);
    defer tower.deinit(allocator);

    var top_level: usize = tower.count - 1;
    // Skip any unused top levels where totalLimbs(top_level) > n + 1
    while (top_level > 0 and tower.totalLimbs(top_level) > n + 1) {
        top_level -= 1;
    }
    try tower.initReciprocals(allocator, top_level);
    return getStrDcRec(allocator, out, base, digits_per_limb, s1p[0..n], &tower, top_level, true, 0);
}

/// Recursive balanced string-to-limbs evaluation relative to `tower.powers[level] = p_odd * 2^S`.
/// Computes `d_hi * p_odd` (~30% smaller multiplier for base 10), shifts left by `S` bits, and adds `d_lo`.
fn setStrDcRec(
    allocator: memory.Allocator,
    dst: []Limb,
    digits: []const u8,
    base: c_int,
    digits_per_limb: usize,
    tower: *const PowerTower,
    level: usize,
) memory.Allocator.Error!usize {
    // Strip leading zeros in substring
    var start: usize = 0;
    while (start < digits.len and digits[start] == 0) : (start += 1) {}
    if (start == digits.len) return 0;
    const d = digits[start..];

    if (level == 0 or d.len <= digits_per_limb * thresholds.parse_digits_divide_and_conquer_min) {
        return str.parseDigitsBasecase(dst.ptr, d.ptr, d.len, base);
    }

    const half_digits = digits_per_limb << @as(std.math.Log2Int(usize), @intCast(level));
    if (d.len <= half_digits) {
        return setStrDcRec(allocator, dst, d, base, digits_per_limb, tower, level - 1);
    }

    const split_hi = d.len - half_digits;
    const p_odd = tower.odd_powers[level];
    const shift_bits = tower.shifts[level];
    const limb_s = shift_bits >> 6;
    const bit_s: u6 = @truncate(shift_bits);
    const p_full = tower.totalLimbs(level);
    const hi_max = ((split_hi + digits_per_limb - 1) / digits_per_limb) + 4;
    const lo_max = p_full + 2;

    var sc: memory.ScratchBuffer(512) = .init(allocator);
    defer sc.deinit();
    const prod_cap = hi_max + p_odd.len + 2;
    const mem = try sc.slice(hi_max + lo_max + prod_cap);
    const hi_buf = mem[0..hi_max];
    const lo_buf = mem[hi_max .. hi_max + lo_max];
    const prod_buf = mem[hi_max + lo_max ..];

    const hi_level = if (split_hi > half_digits) level else level - 1;
    const hi_len = try setStrDcRec(allocator, hi_buf, d[0..split_hi], base, digits_per_limb, tower, hi_level);
    const lo_len = try setStrDcRec(allocator, lo_buf, d[split_hi..], base, digits_per_limb, tower, level - 1);

    if (hi_len == 0) {
        if (lo_len > 0) @memcpy(dst[0..lo_len], lo_buf[0..lo_len]);
        return lo_len;
    }

    const prod_len = hi_len + p_odd.len;
    if (hi_len >= p_odd.len) {
        _ = try mul.mul(allocator, prod_buf[0..prod_len], hi_buf[0..hi_len], p_odd);
    } else {
        _ = try mul.mul(allocator, prod_buf[0..prod_len], p_odd, hi_buf[0..hi_len]);
    }
    var pn = normalizeLen(prod_buf[0..prod_len]);
    if (bit_s > 0 and pn > 0) {
        const c_sh = shift_bit.shiftLeft(prod_buf[0..pn], prod_buf[0..pn], bit_s);
        if (c_sh != 0) {
            prod_buf[pn] = c_sh;
            pn += 1;
        }
    }

    // Result is prod_buf[0..pn] * B^limb_s + lo_buf[0..lo_len].
    if (limb_s == 0) {
        if (lo_len == 0) {
            @memcpy(dst[0..pn], prod_buf[0..pn]);
            return pn;
        }
        if (pn >= lo_len) {
            const c = add_sub.add(dst[0..pn], prod_buf[0..pn], lo_buf[0..lo_len]);
            if (c != 0) {
                dst[pn] = c;
                return pn + 1;
            }
            return normalizeLen(dst[0..pn]);
        } else {
            const c = add_sub.add(dst[0..lo_len], lo_buf[0..lo_len], prod_buf[0..pn]);
            if (c != 0) {
                dst[lo_len] = c;
                return lo_len + 1;
            }
            return normalizeLen(dst[0..lo_len]);
        }
    }

    // Low limb_s limbs come solely from lo_buf (zero-padded if lo_len < limb_s)
    const copy_lo = @min(lo_len, limb_s);
    if (copy_lo > 0) @memcpy(dst[0..copy_lo], lo_buf[0..copy_lo]);
    if (copy_lo < limb_s) @memset(dst[copy_lo..limb_s], 0);

    if (lo_len <= limb_s) {
        if (pn > 0) @memcpy(dst[limb_s .. limb_s + pn], prod_buf[0..pn]);
        return if (pn > 0) limb_s + pn else normalizeLen(dst[0..copy_lo]);
    }

    const lo_hi = lo_buf[limb_s..lo_len];
    const prod_s = prod_buf[0..pn];
    const dst_hi = dst[limb_s..];
    const hi_out_len: usize = if (prod_s.len >= lo_hi.len) blk: {
        const c = add_sub.add(dst_hi[0..prod_s.len], prod_s, lo_hi);
        if (c != 0) {
            dst_hi[prod_s.len] = c;
            break :blk prod_s.len + 1;
        }
        break :blk normalizeLen(dst_hi[0..prod_s.len]);
    } else blk: {
        const c = add_sub.add(dst_hi[0..lo_hi.len], lo_hi, prod_s);
        if (c != 0) {
            dst_hi[lo_hi.len] = c;
            break :blk lo_hi.len + 1;
        }
        break :blk normalizeLen(dst_hi[0..lo_hi.len]);
    };
    return if (hi_out_len > 0) limb_s + hi_out_len else normalizeLen(dst[0..limb_s]);
}

/// Subquadratic radix parsing entry point (`O(M(n) log n)`): converts big-endian raw digits
/// `digits` (`0..base-1`) into `rp`, returning normalized limb count (`0` if zero).
pub fn parseDigitsDivideAndConquer(
    allocator: memory.Allocator,
    rp: [*]Limb,
    digits: []const u8,
    base: c_int,
    big_base: u64,
    digits_per_limb: usize,
) memory.Allocator.Error!usize {
    // Upper bound on limb count for `digits.len` base-`base` digits: +4 limbs slack
    const d_f: f64 = @as(f64, @floatFromInt(digits.len)) * @log2(@as(f64, @floatFromInt(@as(u32, @intCast(base))))) / 64.0;
    const est_limbs: usize = @as(usize, @intFromFloat(@ceil(d_f))) + 4;

    var tower = try PowerTower.initForDigits(allocator, big_base, digits_per_limb, digits.len);
    defer tower.deinit(allocator);

    const top_level: usize = tower.count - 1;

    var sc: memory.ScratchBuffer(512) = .init(allocator);
    defer sc.deinit();
    const out_buf = try sc.slice(est_limbs + 4);
    const actual = try setStrDcRec(allocator, out_buf, digits, base, digits_per_limb, &tower, top_level);
    if (actual > 0) @memcpy(rp[0..actual], out_buf[0..actual]);
    return actual;
}

test "D&C getStr and setStr match basecase across bases and boundary sizes" {
    var prng = std.Random.DefaultPrng.init(0xabcdef0123456789);
    const rnd = prng.random();

    const sizes = [_]usize{ 32, 64, 90, thresholds.parse_digits_divide_and_conquer_min, thresholds.parse_digits_divide_and_conquer_min + 32, 256 };
    const alloc = std.testing.allocator;

    for (sizes) |n| {
        const x = try alloc.alloc(Limb, n);
        defer alloc.free(x);
        const tmp_copy = try alloc.alloc(Limb, n);
        defer alloc.free(tmp_copy);
        const back_dc = try alloc.alloc(Limb, n + 4);
        defer alloc.free(back_dc);
        const back_base = try alloc.alloc(Limb, n + 4);
        defer alloc.free(back_base);
        const buf_dc = try alloc.alloc(u8, n * 64 + 64);
        defer alloc.free(buf_dc);
        const buf_base = try alloc.alloc(u8, n * 64 + 64);
        defer alloc.free(buf_base);

        for (x) |*v| v.* = rnd.int(Limb);
        x[n - 1] |= 1;

        for ([_]c_int{ 3, 7, 10, 36, 62 }) |base| {
            const params = str.limbBaseParameters(@intCast(base));
            @memcpy(tmp_copy, x);
            const len_base = str.formatDigitsBasecase(buf_base.ptr, base, tmp_copy);
            const len_dc = try formatDigitsDivideAndConquer(alloc, buf_dc.ptr, base, x, params.big_base, params.digits);
            try std.testing.expectEqual(len_base, len_dc);
            try std.testing.expectEqualSlices(u8, buf_base[0..len_base], buf_dc[0..len_dc]);

            const rn_base = str.parseDigitsBasecase(back_base.ptr, buf_base.ptr, len_base, base);
            const rn_dc = try parseDigitsDivideAndConquer(alloc, back_dc.ptr, buf_dc[0..len_dc], base, params.big_base, params.digits);
            try std.testing.expectEqual(rn_base, rn_dc);
            try std.testing.expectEqualSlices(Limb, back_base[0..rn_base], back_dc[0..rn_dc]);
            try std.testing.expectEqualSlices(Limb, x, back_dc[0..rn_dc]);
        }
    }

    // Exercise PowerTower cached Barrett reciprocals (depth=2 with p_odd.len >= div_barrett_min):
    // base 3 has shifts[lvl] == 0 so p_odd.len == p_full; n = 6 * div_barrett_min + 256 triggers
    // cached inv_powers[top_level - 2] and verifies exact getStrDc -> setStrDc roundtrip.
    {
        const n = 6 * thresholds.div_barrett_min + 256;
        const x = try alloc.alloc(Limb, n);
        defer alloc.free(x);
        const back = try alloc.alloc(Limb, n + 4);
        defer alloc.free(back);
        const digits = try alloc.alloc(u8, n * 42 + 64);
        defer alloc.free(digits);

        for (x) |*v| v.* = rnd.int(Limb);
        // Set high bits so lshift(x_hi, nshift) produces carry-out limb (c_sh != 0)
        x[n - 1] = std.math.maxInt(Limb);
        x[n - 2] = std.math.maxInt(Limb);

        const params = str.limbBaseParameters(3);
        const len_dc = try formatDigitsDivideAndConquer(alloc, digits.ptr, 3, x, params.big_base, params.digits);
        const rn_dc = try parseDigitsDivideAndConquer(alloc, back.ptr, digits[0..len_dc], 3, params.big_base, params.digits);
        try std.testing.expectEqual(n, rn_dc);
        try std.testing.expectEqualSlices(Limb, x, back[0..rn_dc]);
    }
}
