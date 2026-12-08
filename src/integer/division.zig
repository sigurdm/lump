// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-precision integer division (`tdiv`, `fdiv`, `cdiv`), modular arithmetic,
//! exact division, divisibility, and congruence predicates (`mpz_*`).
//!
//! Algorithms and literature:
//! - Truncated (`tdiv`, toward `0`), floored (`fdiv`, toward `-inf`), and ceiled
//!   (`cdiv`, toward `+inf`) quotient/remainder sign conventions:
//!   Raymond T. Boute, "The Euclidean Definition of the Functions div and mod",
//!   ACM TOPLAS 14(2), 1992, pp. 127–144; public GNU MP manual (`mpz_tdiv_*`, `mpz_fdiv_*`, `mpz_cdiv_*`).
//!   In every mode, `n = q * d + r` and `0 <= |r| < |d|`, with:
//!   - `tdiv`: `sgn(r) == sgn(n)` (or `0`),
//!   - `fdiv`: `sgn(r) == sgn(d)` (or `0`),
//!   - `cdiv`: `sgn(r) == -sgn(d)` (or `0`).
//! - Multi-limb division delegates to `mpn/div.zig` (Knuth TAOCP Vol. 2 §4.3.1 Algorithm D +
//!   Möller–Granlund 2011 / Burnikel–Ziegler 1998); single-limb exact division uses
//!   Jebelean (1993) Hensel lifting (`mpn_div.divexact1`).
//! - Note on `*_ui` functions: the return value is ALWAYS the unsigned magnitude `|r|`, even
//!   when the stored quotient/remainder sign follows `fdiv`/`cdiv`/`tdiv` rules.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const limbs_add_sub = @import("../limbs/add_sub.zig");
const limbs_div = @import("../limbs/division.zig");
const limbs_shift = @import("../limbs/shift_bit.zig");
const core = @import("core.zig");
const init_set = @import("init_set.zig");
const arith = @import("arithmetic.zig");

const Allocator = std.mem.Allocator;
const Limb = types.Limb;
const BitCnt = types.BitCount;
const MpzStruct = types.MpzStruct;

/// Division rounding direction: truncate toward 0 (`tdiv`), floor toward `-inf` (`fdiv`),
/// or ceil toward `+inf` (`cdiv`).
const DivMode = enum { tdiv, fdiv, cdiv };

/// Shared `tdiv`/`fdiv`/`cdiv` driver for `n / d`.
/// Computes truncated `(q, r)` first and adjusts `q` and `r` when `r != 0` and rounding moves
/// away from `0` (`n_neg != d_neg` for `fdiv`, `n_neg == d_neg` for `cdiv`). Under `adjust`,
/// `fdiv` always yields negative `q` (`mode == .fdiv`) and `cdiv` always yields positive `q`.
fn divMode(
    comptime mode: DivMode,
    allocator: Allocator,
    q_opt: ?*MpzStruct,
    r_opt: ?*MpzStruct,
    n: *const MpzStruct,
    d: *const MpzStruct,
) Allocator.Error!void {
    std.debug.assert(d._mp_size != 0);
    if (n._mp_size == 0) {
        if (q_opt) |q| q._mp_size = 0;
        if (r_opt) |r| r._mp_size = 0;
        return;
    }

    const n_neg = core.isNegative(n);
    const d_neg = core.isNegative(d);
    const nl = core.limbsConst(n);
    const dl = core.limbsConst(d);

    if (arith.compareMagnitude(nl, dl) < 0) {
        const adjust = switch (mode) {
            .tdiv => false,
            .fdiv => n_neg != d_neg,
            .cdiv => n_neg == d_neg,
        };
        if (r_opt) |r| {
            if (!adjust) {
                try core.setMagnitude(allocator, r, nl, n_neg);
                if (r._mp_alloc > 0) {
                    const clear_end = @min(@as(usize, @intCast(r._mp_alloc)), dl.len);
                    if (nl.len < clear_end) {
                        @memset(r._mp_d.?[nl.len..clear_end], 0);
                    }
                }
            } else {
                const r_neg = switch (mode) {
                    .fdiv => d_neg,
                    .cdiv => !d_neg,
                    .tdiv => unreachable,
                };
                var scratch = memory.ScratchBuffer(64).init(allocator);
                defer scratch.deinit();
                const r_tmp = try scratch.slice(dl.len);
                const borrow = limbs_add_sub.sub(r_tmp, dl, nl);
                std.debug.assert(borrow == 0);
                const dst = try core.ensureAllocation(allocator, r, dl.len);
                @memcpy(dst[0..dl.len], r_tmp[0..dl.len]);
                core.normalize(r, dl.len, r_neg);
            }
        }
        if (q_opt) |q| {
            if (!adjust) {
                q._mp_size = 0;
            } else {
                const one = [_]Limb{1};
                try core.setMagnitude(allocator, q, &one, mode == .fdiv);
            }
        }
        return;
    }

    const q_raw_len = nl.len - dl.len + 1;
    const r_raw_len = dl.len;
    var scratch = memory.ScratchBuffer(128).init(allocator);
    defer scratch.deinit();
    const buf = try scratch.slice(q_raw_len + 1 + r_raw_len);
    const q_buf = buf[0 .. q_raw_len + 1];
    const r_buf = buf[q_raw_len + 1 .. q_raw_len + 1 + r_raw_len];

    try limbs_div.divRem(allocator, q_buf.ptr, r_buf.ptr, 0, nl, dl);
    const qn = core.normalizeLength(q_buf[0..q_raw_len]);
    const rn = core.normalizeLength(r_buf);

    const adjust = (rn > 0) and switch (mode) {
        .tdiv => false,
        .fdiv => n_neg != d_neg,
        .cdiv => n_neg == d_neg,
    };

    if (r_opt) |r| {
        if (rn == 0) {
            if (r._mp_alloc > 0) {
                const clear_len = @min(@as(usize, @intCast(r._mp_alloc)), dl.len);
                @memset(r._mp_d.?[0..clear_len], 0);
            }
            r._mp_size = 0;
        } else if (!adjust) {
            const dst = try core.ensureAllocation(allocator, r, dl.len);
            @memcpy(dst[0..dl.len], r_buf[0..dl.len]);
            core.normalize(r, dl.len, n_neg);
        } else {
            const r_neg = switch (mode) {
                .fdiv => d_neg,
                .cdiv => !d_neg,
                .tdiv => unreachable,
            };
            const borrow = limbs_add_sub.sub(r_buf, dl, r_buf[0..rn]);
            std.debug.assert(borrow == 0);
            const dst = try core.ensureAllocation(allocator, r, dl.len);
            @memcpy(dst[0..dl.len], r_buf[0..dl.len]);
            core.normalize(r, dl.len, r_neg);
        }
    }

    if (q_opt) |q| {
        if (!adjust) {
            try core.setMagnitude(allocator, q, q_buf[0..qn], n_neg != d_neg);
        } else {
            const c = if (qn == 0) blk: {
                q_buf[0] = 1;
                break :blk @as(Limb, 0);
            } else limbs_add_sub.addLimb(q_buf[0..qn], q_buf[0..qn], 1);
            if (c != 0) {
                q_buf[qn] = c;
                try core.setMagnitude(allocator, q, q_buf[0 .. qn + 1], mode == .fdiv);
            } else {
                try core.setMagnitude(allocator, q, q_buf[0..@max(@as(usize, 1), qn)], mode == .fdiv);
            }
        }
    }
}

/// Return only the unsigned remainder magnitude `|n mod_mode d|` via single-limb `mod1`.
fn divU64Only(comptime mode: DivMode, n: *const MpzStruct, d: u64) u64 {
    std.debug.assert(d != 0);
    if (n._mp_size == 0) return 0;
    const n_neg = core.isNegative(n);
    const nl = core.limbsConst(n);
    const rem_t: u64 = limbs_div.modLimb(nl, d);
    const adjust = (rem_t != 0) and switch (mode) {
        .tdiv => false,
        .fdiv => n_neg,
        .cdiv => !n_neg,
    };
    return if (adjust) d - rem_t else rem_t;
}

/// Single-limb `tdiv`/`fdiv`/`cdiv` driver returning unsigned remainder magnitude `|r|`.
fn divU64Mode(
    comptime mode: DivMode,
    allocator: Allocator,
    q_opt: ?*MpzStruct,
    r_opt: ?*MpzStruct,
    n: *const MpzStruct,
    d: u64,
) Allocator.Error!u64 {
    std.debug.assert(d != 0);
    if (n._mp_size == 0) {
        if (q_opt) |q| q._mp_size = 0;
        if (r_opt) |r| r._mp_size = 0;
        return 0;
    }
    if (q_opt == null and r_opt == null) {
        return divU64Only(mode, n, d);
    }

    const n_neg = core.isNegative(n);
    const nl = core.limbsConst(n);

    var scratch = memory.ScratchBuffer(64).init(allocator);
    defer scratch.deinit();
    var q_buf: []Limb = &.{};

    const rem_t: u64 = if (q_opt == null)
        limbs_div.modLimb(nl, d)
    else blk: {
        q_buf = try scratch.slice(nl.len + 1);
        break :blk limbs_div.divRemLimb(q_buf.ptr, 0, nl, d);
    };

    const adjust = (rem_t != 0) and switch (mode) {
        .tdiv => false,
        .fdiv => n_neg,
        .cdiv => !n_neg,
    };

    const abs_rem: u64 = if (adjust) d - rem_t else rem_t;
    if (r_opt) |r| {
        if (abs_rem == 0) {
            r._mp_size = 0;
        } else {
            const r_neg = switch (mode) {
                .tdiv => n_neg,
                .fdiv => false,
                .cdiv => true,
            };
            const rl = [_]Limb{abs_rem};
            try core.setMagnitude(allocator, r, &rl, r_neg);
        }
    }

    if (q_opt) |q| {
        const qn = core.normalizeLength(q_buf[0..nl.len]);
        if (!adjust) {
            try core.setMagnitude(allocator, q, q_buf[0..qn], n_neg);
        } else {
            const c = if (qn == 0) blk: {
                q_buf[0] = 1;
                break :blk @as(Limb, 0);
            } else limbs_add_sub.addLimb(q_buf[0..qn], q_buf[0..qn], 1);
            if (c != 0) {
                q_buf[qn] = c;
                try core.setMagnitude(allocator, q, q_buf[0 .. qn + 1], mode == .fdiv);
            } else {
                try core.setMagnitude(allocator, q, q_buf[0..@max(@as(usize, 1), qn)], mode == .fdiv);
            }
        }
    }

    return abs_rem;
}

/// Return `true` iff any bit strictly below bit position `b` is set in `limbs`.
fn hasLowBitsSet(limbs: []const Limb, b: usize) bool {
    const full = @min(limbs.len, b / 64);
    for (0..full) |i| {
        if (limbs[i] != 0) return true;
    }
    const rem_bits: u6 = @intCast(b % 64);
    if (rem_bits > 0 and full < limbs.len) {
        const mask = (@as(Limb, 1) << rem_bits) - 1;
        if ((limbs[full] & mask) != 0) return true;
    }
    return false;
}

/// Power-of-two quotient `q = round_mode(n / 2^b)` using right shift plus rounding adjustment
/// when low `b` bits are non-zero (`fdiv` when `n < 0`; `cdiv` when `n > 0`).
fn divQ2expMode(comptime mode: DivMode, allocator: Allocator, q: *MpzStruct, n: *const MpzStruct, b: usize) Allocator.Error!void {
    if (n._mp_size == 0) {
        q._mp_size = 0;
        return;
    }
    if (b == 0) {
        try init_set.set(allocator, q, n);
        return;
    }

    const n_neg = core.isNegative(n);
    const nl = core.limbsConst(n);
    const limb_shift = b / 64;
    const bit_shift: u6 = @intCast(b % 64);
    const adjust = switch (mode) {
        .tdiv => false,
        .fdiv => n_neg and hasLowBitsSet(nl, b),
        .cdiv => !n_neg and hasLowBitsSet(nl, b),
    };

    if (limb_shift >= nl.len) {
        if (!adjust) {
            q._mp_size = 0;
        } else {
            const one = [_]Limb{1};
            try core.setMagnitude(allocator, q, &one, mode == .fdiv);
        }
        return;
    }

    const q_len = nl.len - limb_shift;
    const dst = try core.ensureAllocation(allocator, q, q_len + 1);
    const src = if (q == n) dst[limb_shift..nl.len] else nl[limb_shift..];
    if (bit_shift == 0) {
        limbs_shift.copyIncreasing(dst[0..q_len], src);
    } else {
        _ = limbs_shift.shiftRight(dst[0..q_len], src, bit_shift);
    }
    if (adjust) {
        dst[q_len] = limbs_add_sub.addLimb(dst[0..q_len], dst[0..q_len], 1);
        core.normalize(q, q_len + 1, n_neg);
    } else {
        core.normalize(q, q_len, n_neg);
    }
}

/// Copy low `b` bits of `nl` into `r` with sign `neg` (`r == n` aliasing safe).
fn lowBitsCopy(allocator: Allocator, r: *MpzStruct, nl: []const Limb, b: usize, neg: bool) Allocator.Error!void {
    if (b == 0) {
        r._mp_size = 0;
        return;
    }
    const full = @min(nl.len, b / 64);
    const rem_bits: u6 = @intCast(b % 64);
    const need = @min(nl.len, full + @as(usize, @intFromBool(rem_bits != 0)));
    if (need == 0) {
        r._mp_size = 0;
        return;
    }
    const aliased = r._mp_d != null and r._mp_d.? == nl.ptr;
    const dst = try core.ensureAllocation(allocator, r, need);
    const src = if (aliased) dst[0..need] else nl[0..need];
    if (full > 0 and dst != src.ptr) {
        @memcpy(dst[0..full], src[0..full]);
    }
    if (rem_bits > 0 and full < nl.len) {
        const mask = (@as(Limb, 1) << rem_bits) - 1;
        dst[full] = src[full] & mask;
    }
    core.normalize(r, need, neg);
}

/// Power-of-two remainder `r = n - q * 2^b`. When rounding shifts `q` away from `0`
/// (`fdiv` with `n < 0` or `cdiv` with `n > 0`), computes `2^b - (|n| mod 2^b)` via two's-complement
/// negation (`mpn_add_sub.neg`) masked to `b` bits.
fn divR2expMode(comptime mode: DivMode, allocator: Allocator, r: *MpzStruct, n: *const MpzStruct, b: usize) Allocator.Error!void {
    if (n._mp_size == 0 or b == 0) {
        r._mp_size = 0;
        return;
    }
    const n_neg = core.isNegative(n);
    const nl = core.limbsConst(n);

    const complement = switch (mode) {
        .tdiv => false,
        .fdiv => n_neg,
        .cdiv => !n_neg,
    };

    if (!complement) {
        try lowBitsCopy(allocator, r, nl, b, n_neg);
        return;
    }

    if (!hasLowBitsSet(nl, b)) {
        r._mp_size = 0;
        return;
    }

    const full = b / 64;
    const rem_bits: u6 = @intCast(b % 64);
    const need = full + @as(usize, @intFromBool(rem_bits != 0));

    var scratch = memory.ScratchBuffer(64).init(allocator);
    defer scratch.deinit();
    const tmp = try scratch.slice(need);
    @memset(tmp, 0);
    const copy_n = @min(nl.len, need);
    @memcpy(tmp[0..copy_n], nl[0..copy_n]);
    if (rem_bits > 0) {
        tmp[full] &= (@as(Limb, 1) << rem_bits) - 1;
    }
    _ = limbs_add_sub.neg(tmp, tmp);
    if (rem_bits > 0) {
        tmp[full] &= (@as(Limb, 1) << rem_bits) - 1;
    }
    try core.setMagnitude(allocator, r, tmp, mode == .cdiv);
}

// Public Zig API

/// Truncating quotient `q = trunc(n / d)` (`mpz_tdiv_q`).
pub fn divTruncating(allocator: Allocator, q: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) Allocator.Error!void {
    try divMode(.tdiv, allocator, q, null, n, d);
}
/// Truncating remainder `r = n - trunc(n / d) * d` (`mpz_tdiv_r`; sign matches `n`).
pub fn remTruncating(allocator: Allocator, r: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) Allocator.Error!void {
    try divMode(.tdiv, allocator, null, r, n, d);
}
/// Truncating quotient and remainder `(q, r)` for `n / d` (`mpz_tdiv_qr`).
pub fn divRemTruncating(allocator: Allocator, q: *MpzStruct, r: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) Allocator.Error!void {
    try divMode(.tdiv, allocator, q, r, n, d);
}
/// Truncating division by `u64`, storing `q` and returning `|r|` (`mpz_tdiv_q_ui`).
pub fn divTruncatingU64(allocator: Allocator, q: *MpzStruct, n: *const MpzStruct, d: u64) Allocator.Error!u64 {
    return divU64Mode(.tdiv, allocator, q, null, n, d);
}
/// Truncating remainder modulo `u64`, storing signed `r` and returning `|r|` (`mpz_tdiv_r_ui`).
pub fn remTruncatingU64(allocator: Allocator, r: *MpzStruct, n: *const MpzStruct, d: u64) Allocator.Error!u64 {
    return divU64Mode(.tdiv, allocator, null, r, n, d);
}
/// Truncating quotient and remainder modulo `u64`, returning `|r|` (`mpz_tdiv_qr_ui`).
pub fn divRemTruncatingU64(allocator: Allocator, q: *MpzStruct, r: *MpzStruct, n: *const MpzStruct, d: u64) Allocator.Error!u64 {
    return divU64Mode(.tdiv, allocator, q, r, n, d);
}
/// Return unsigned truncated remainder `|n| mod d` (`mpz_tdiv_ui`).
pub fn modTruncatingU64(n: *const MpzStruct, d: u64) u64 {
    return divU64Only(.tdiv, n, d);
}
/// Truncating right shift `q = trunc(n / 2^b)` (`mpz_tdiv_q_2exp`).
pub fn divTruncating2Exp(allocator: Allocator, q: *MpzStruct, n: *const MpzStruct, b: usize) Allocator.Error!void {
    try divQ2expMode(.tdiv, allocator, q, n, b);
}
/// Truncating remainder modulo `2^b` (`mpz_tdiv_r_2exp`, sign matches `n`).
pub fn remTruncating2Exp(allocator: Allocator, r: *MpzStruct, n: *const MpzStruct, b: usize) Allocator.Error!void {
    try divR2expMode(.tdiv, allocator, r, n, b);
}

/// Flooring quotient `q = floor(n / d)` (`mpz_fdiv_q`).
pub fn divFloor(allocator: Allocator, q: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) Allocator.Error!void {
    try divMode(.fdiv, allocator, q, null, n, d);
}
/// Flooring remainder `r = n - floor(n / d) * d` (`mpz_fdiv_r`; sign matches `d`).
pub fn remFloor(allocator: Allocator, r: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) Allocator.Error!void {
    try divMode(.fdiv, allocator, null, r, n, d);
}
/// Flooring quotient and remainder `(q, r)` (`mpz_fdiv_qr`).
pub fn divRemFloor(allocator: Allocator, q: *MpzStruct, r: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) Allocator.Error!void {
    try divMode(.fdiv, allocator, q, r, n, d);
}
/// Flooring division by `u64`, storing `q` and returning remainder `0 <= r < d` (`mpz_fdiv_q_ui`).
pub fn divFloorU64(allocator: Allocator, q: *MpzStruct, n: *const MpzStruct, d: u64) Allocator.Error!u64 {
    return divU64Mode(.fdiv, allocator, q, null, n, d);
}
/// Flooring remainder modulo `u64`, storing `r >= 0` and returning `r` (`mpz_fdiv_r_ui`).
pub fn remFloorU64(allocator: Allocator, r: *MpzStruct, n: *const MpzStruct, d: u64) Allocator.Error!u64 {
    return divU64Mode(.fdiv, allocator, null, r, n, d);
}
/// Flooring quotient and remainder modulo `u64`, returning `r` (`mpz_fdiv_qr_ui`).
pub fn divRemFloorU64(allocator: Allocator, q: *MpzStruct, r: *MpzStruct, n: *const MpzStruct, d: u64) Allocator.Error!u64 {
    return divU64Mode(.fdiv, allocator, q, r, n, d);
}
/// Flooring remainder only `n mod d in [0, d)` (`mpz_fdiv_ui`).
pub fn modFloorU64(n: *const MpzStruct, d: u64) u64 {
    return divU64Only(.fdiv, n, d);
}
/// Flooring right shift `q = floor(n / 2^b)` (`mpz_fdiv_q_2exp`; shifts infinite two's complement).
pub fn divFloor2Exp(allocator: Allocator, q: *MpzStruct, n: *const MpzStruct, b: usize) Allocator.Error!void {
    try divQ2expMode(.fdiv, allocator, q, n, b);
}
/// Flooring remainder modulo `2^b` (`mpz_fdiv_r_2exp`; non-negative result in `[0, 2^b)`).
pub fn remFloor2Exp(allocator: Allocator, r: *MpzStruct, n: *const MpzStruct, b: usize) Allocator.Error!void {
    try divR2expMode(.fdiv, allocator, r, n, b);
}

/// Ceiling quotient `q = ceil(n / d)` (`mpz_cdiv_q`).
pub fn divCeiling(allocator: Allocator, q: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) Allocator.Error!void {
    try divMode(.cdiv, allocator, q, null, n, d);
}
/// Ceiling remainder `r = n - ceil(n / d) * d` (`mpz_cdiv_r`; sign opposite `d`).
pub fn remCeiling(allocator: Allocator, r: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) Allocator.Error!void {
    try divMode(.cdiv, allocator, null, r, n, d);
}
/// Ceiling quotient and remainder `(q, r)` (`mpz_cdiv_qr`).
pub fn divRemCeiling(allocator: Allocator, q: *MpzStruct, r: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) Allocator.Error!void {
    try divMode(.cdiv, allocator, q, r, n, d);
}
/// Ceiling division by `u64`, storing `q` and returning remainder magnitude `|r|` (`mpz_cdiv_q_ui`).
pub fn divCeilingU64(allocator: Allocator, q: *MpzStruct, n: *const MpzStruct, d: u64) Allocator.Error!u64 {
    return divU64Mode(.cdiv, allocator, q, null, n, d);
}
/// Ceiling remainder modulo `u64`, storing `r <= 0` and returning `|r|` (`mpz_cdiv_r_ui`).
pub fn remCeilingU64(allocator: Allocator, r: *MpzStruct, n: *const MpzStruct, d: u64) Allocator.Error!u64 {
    return divU64Mode(.cdiv, allocator, null, r, n, d);
}
/// Ceiling quotient and remainder modulo `u64`, returning `|r|` (`mpz_cdiv_qr_ui`).
pub fn divRemCeilingU64(allocator: Allocator, q: *MpzStruct, r: *MpzStruct, n: *const MpzStruct, d: u64) Allocator.Error!u64 {
    return divU64Mode(.cdiv, allocator, q, r, n, d);
}
/// Ceiling remainder magnitude `|r|` modulo `u64` (`mpz_cdiv_ui`).
pub fn modCeilingU64(n: *const MpzStruct, d: u64) u64 {
    return divU64Only(.cdiv, n, d);
}
/// Ceiling right shift `q = ceil(n / 2^b)` (`mpz_cdiv_q_2exp`).
pub fn divCeiling2Exp(allocator: Allocator, q: *MpzStruct, n: *const MpzStruct, b: usize) Allocator.Error!void {
    try divQ2expMode(.cdiv, allocator, q, n, b);
}
/// Ceiling remainder modulo `2^b` (`mpz_cdiv_r_2exp`; non-positive result in `(-2^b, 0]`).
pub fn remCeiling2Exp(allocator: Allocator, r: *MpzStruct, n: *const MpzStruct, b: usize) Allocator.Error!void {
    try divR2expMode(.cdiv, allocator, r, n, b);
}

/// Non-negative remainder `r = n mod |d|` (`0 <= r < |d|`, ignoring sign of `d`; `mpz_mod`).
pub fn mod(allocator: Allocator, r: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) Allocator.Error!void {
    var d_abs = d.*;
    if (d_abs._mp_size < 0) d_abs._mp_size = -d_abs._mp_size;
    try divMode(.fdiv, allocator, null, r, n, &d_abs);
}

/// Non-negative remainder modulo `u64` (`0 <= r < d`), also returned as `u64` (`mpz_mod_ui`).
pub fn modU64(allocator: Allocator, r: *MpzStruct, n: *const MpzStruct, d: u64) Allocator.Error!u64 {
    return divU64Mode(.fdiv, allocator, null, r, n, d);
}

/// Exact division `q = n / d` assuming `d | n` (`mpz_divexact`). Uses Jebelean (1993) Hensel
/// lifting (`mpn_div.divexact1`) for single-limb divisors and multi-limb 2-adic Hensel exact
/// division (`mpn_div.bdivQ`) for multi-limb divisors.
pub fn divExact(allocator: Allocator, q: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) Allocator.Error!void {
    std.debug.assert(d._mp_size != 0);
    if (n._mp_size == 0) {
        q._mp_size = 0;
        return;
    }
    const dl = core.limbsConst(d);
    const nl = core.limbsConst(n);
    const neg_res = core.isNegative(n) != core.isNegative(d);
    if (dl.len == 1) {
        const d_limb = dl[0];
        const n_len = nl.len;
        const dst = try core.ensureAllocation(allocator, q, n_len);
        const src: []const Limb = if (q == n) dst[0..n_len] else nl;
        limbs_div.divExactLimb(dst[0..n_len], src, d_limb);
        core.normalize(q, n_len, neg_res);
        return;
    }
    if (nl.len < dl.len) {
        q._mp_size = 0;
        return;
    }

    const max_q = nl.len - dl.len + 1;
    if (q == n or q == d) {
        var sc: memory.ScratchBuffer(256) = .init(allocator);
        defer sc.deinit();
        const q_tmp = try sc.slice(max_q);
        const q_len = try limbs_div.exactDivQuotient(allocator, q_tmp, nl, dl);
        try core.setMagnitude(allocator, q, q_tmp[0..q_len], neg_res);
    } else {
        const dst = try core.ensureAllocation(allocator, q, max_q);
        const q_len = try limbs_div.exactDivQuotient(allocator, dst[0..max_q], nl, dl);
        core.normalize(q, q_len, neg_res);
    }
}

/// Exact division by `u64` assuming `d | n` (`mpz_divexact_ui`) via `mpn_div.divexact1`.
pub fn divExactU64(allocator: Allocator, q: *MpzStruct, n: *const MpzStruct, d: u64) Allocator.Error!void {
    std.debug.assert(d != 0);
    if (n._mp_size == 0) {
        q._mp_size = 0;
        return;
    }
    const neg_res = core.isNegative(n);
    const n_len = core.magnitudeLength(n);
    const dst = try core.ensureAllocation(allocator, q, n_len);
    const src: []const Limb = if (q == n) dst[0..n_len] else core.limbsConst(n);
    limbs_div.divExactLimb(dst[0..n_len], src, d);
    core.normalize(q, n_len, neg_res);
}

/// Divisibility predicate (`mpz_divisible_p`): returns `true` iff `d | n` (only `0` is divisible by `0`).
pub fn isDivisible(allocator: Allocator, n: *const MpzStruct, d: *const MpzStruct) Allocator.Error!bool {
    if (d._mp_size == 0) return n._mp_size == 0;
    if (n._mp_size == 0) return true;
    const nl = core.limbsConst(n);
    const dl = core.limbsConst(d);
    if (arith.compareMagnitude(nl, dl) < 0) return false;
    if (dl.len == 1) return limbs_div.modLimb(nl, dl[0]) == 0;

    var r: MpzStruct = undefined;
    init_set.init(&r);
    defer init_set.clear(allocator, &r);
    try remTruncating(allocator, &r, n, d);
    return r._mp_size == 0;
}

/// Single-limb divisibility predicate (`mpz_divisible_ui_p`): `true` iff `d | n`.
pub fn isDivisibleU64(n: *const MpzStruct, d: u64) bool {
    if (d == 0) return n._mp_size == 0;
    if (n._mp_size == 0) return true;
    return limbs_div.modLimb(core.limbsConst(n), d) == 0;
}

/// Power-of-two divisibility predicate (`mpz_divisible_2exp_p`): `true` iff `2^b | n`.
pub fn isDivisible2Exp(n: *const MpzStruct, b: usize) bool {
    if (n._mp_size == 0 or b == 0) return true;
    return !hasLowBitsSet(core.limbsConst(n), b);
}

/// Modular congruence predicate (`mpz_congruent_p`): `true` iff `n ≡ c (mod d)` (`n == c` if `d == 0`).
pub fn isCongruent(allocator: Allocator, n: *const MpzStruct, c: *const MpzStruct, d: *const MpzStruct) Allocator.Error!bool {
    if (d._mp_size == 0) return arith.compare(n, c) == 0;
    var diff: MpzStruct = undefined;
    init_set.init(&diff);
    defer init_set.clear(allocator, &diff);
    try arith.sub(allocator, &diff, n, c);
    return isDivisible(allocator, &diff, d);
}

/// Single-limb congruence predicate (`mpz_congruent_ui_p`): `true` iff `n ≡ c (mod d)`.
pub fn isCongruentU64(n: *const MpzStruct, c: u64, d: u64) bool {
    if (d == 0) return arith.compareU64(n, c) == 0;
    return modFloorU64(n, d) == (c % d);
}

/// Power-of-two congruence predicate (`mpz_congruent_2exp_p`): `true` iff `n ≡ c (mod 2^b)`.
pub fn isCongruent2Exp(allocator: Allocator, n: *const MpzStruct, c: *const MpzStruct, b: usize) Allocator.Error!bool {
    if (b == 0) return true;
    var diff: MpzStruct = undefined;
    init_set.init(&diff);
    defer init_set.clear(allocator, &diff);
    try arith.sub(allocator, &diff, n, c);
    return isDivisible2Exp(&diff, b);
}

// Public C ABI wrappers

fn c_tdivQ(q: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) callconv(.c) void {
    divTruncating(memory.mpAllocator(), q, n, d) catch |err| memory.abortOnOom(err);
}
fn c_tdivR(r: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) callconv(.c) void {
    remTruncating(memory.mpAllocator(), r, n, d) catch |err| memory.abortOnOom(err);
}
fn c_tdivQr(q: *MpzStruct, r: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) callconv(.c) void {
    divRemTruncating(memory.mpAllocator(), q, r, n, d) catch |err| memory.abortOnOom(err);
}
fn c_tdivQUi(q: *MpzStruct, n: *const MpzStruct, d: c_ulong) callconv(.c) c_ulong {
    return @intCast(divTruncatingU64(memory.mpAllocator(), q, n, d) catch |err| memory.abortOnOom(err));
}
fn c_tdivRUi(r: *MpzStruct, n: *const MpzStruct, d: c_ulong) callconv(.c) c_ulong {
    return @intCast(remTruncatingU64(memory.mpAllocator(), r, n, d) catch |err| memory.abortOnOom(err));
}
fn c_tdivQrUi(q: *MpzStruct, r: *MpzStruct, n: *const MpzStruct, d: c_ulong) callconv(.c) c_ulong {
    return @intCast(divRemTruncatingU64(memory.mpAllocator(), q, r, n, d) catch |err| memory.abortOnOom(err));
}
fn c_tdivUi(n: *const MpzStruct, d: c_ulong) callconv(.c) c_ulong {
    return @intCast(modTruncatingU64(n, d));
}
fn c_tdivQ2exp(q: *MpzStruct, n: *const MpzStruct, b: BitCnt) callconv(.c) void {
    divTruncating2Exp(memory.mpAllocator(), q, n, @intCast(b)) catch |err| memory.abortOnOom(err);
}
fn c_tdivR2exp(r: *MpzStruct, n: *const MpzStruct, b: BitCnt) callconv(.c) void {
    remTruncating2Exp(memory.mpAllocator(), r, n, @intCast(b)) catch |err| memory.abortOnOom(err);
}

fn c_fdivQ(q: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) callconv(.c) void {
    divFloor(memory.mpAllocator(), q, n, d) catch |err| memory.abortOnOom(err);
}
fn c_fdivR(r: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) callconv(.c) void {
    remFloor(memory.mpAllocator(), r, n, d) catch |err| memory.abortOnOom(err);
}
fn c_fdivQr(q: *MpzStruct, r: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) callconv(.c) void {
    divRemFloor(memory.mpAllocator(), q, r, n, d) catch |err| memory.abortOnOom(err);
}
fn c_fdivQUi(q: *MpzStruct, n: *const MpzStruct, d: c_ulong) callconv(.c) c_ulong {
    return @intCast(divFloorU64(memory.mpAllocator(), q, n, d) catch |err| memory.abortOnOom(err));
}
fn c_fdivRUi(r: *MpzStruct, n: *const MpzStruct, d: c_ulong) callconv(.c) c_ulong {
    return @intCast(remFloorU64(memory.mpAllocator(), r, n, d) catch |err| memory.abortOnOom(err));
}
fn c_fdivQrUi(q: *MpzStruct, r: *MpzStruct, n: *const MpzStruct, d: c_ulong) callconv(.c) c_ulong {
    return @intCast(divRemFloorU64(memory.mpAllocator(), q, r, n, d) catch |err| memory.abortOnOom(err));
}
fn c_fdivUi(n: *const MpzStruct, d: c_ulong) callconv(.c) c_ulong {
    return @intCast(modFloorU64(n, d));
}
fn c_fdivQ2exp(q: *MpzStruct, n: *const MpzStruct, b: BitCnt) callconv(.c) void {
    divFloor2Exp(memory.mpAllocator(), q, n, @intCast(b)) catch |err| memory.abortOnOom(err);
}
fn c_fdivR2exp(r: *MpzStruct, n: *const MpzStruct, b: BitCnt) callconv(.c) void {
    remFloor2Exp(memory.mpAllocator(), r, n, @intCast(b)) catch |err| memory.abortOnOom(err);
}

fn c_cdivQ(q: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) callconv(.c) void {
    divCeiling(memory.mpAllocator(), q, n, d) catch |err| memory.abortOnOom(err);
}
fn c_cdivR(r: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) callconv(.c) void {
    remCeiling(memory.mpAllocator(), r, n, d) catch |err| memory.abortOnOom(err);
}
fn c_cdivQr(q: *MpzStruct, r: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) callconv(.c) void {
    divRemCeiling(memory.mpAllocator(), q, r, n, d) catch |err| memory.abortOnOom(err);
}
fn c_cdivQUi(q: *MpzStruct, n: *const MpzStruct, d: c_ulong) callconv(.c) c_ulong {
    return @intCast(divCeilingU64(memory.mpAllocator(), q, n, d) catch |err| memory.abortOnOom(err));
}
fn c_cdivRUi(r: *MpzStruct, n: *const MpzStruct, d: c_ulong) callconv(.c) c_ulong {
    return @intCast(remCeilingU64(memory.mpAllocator(), r, n, d) catch |err| memory.abortOnOom(err));
}
fn c_cdivQrUi(q: *MpzStruct, r: *MpzStruct, n: *const MpzStruct, d: c_ulong) callconv(.c) c_ulong {
    return @intCast(divRemCeilingU64(memory.mpAllocator(), q, r, n, d) catch |err| memory.abortOnOom(err));
}
fn c_cdivUi(n: *const MpzStruct, d: c_ulong) callconv(.c) c_ulong {
    return @intCast(modCeilingU64(n, d));
}
fn c_cdivQ2exp(q: *MpzStruct, n: *const MpzStruct, b: BitCnt) callconv(.c) void {
    divCeiling2Exp(memory.mpAllocator(), q, n, @intCast(b)) catch |err| memory.abortOnOom(err);
}
fn c_cdivR2exp(r: *MpzStruct, n: *const MpzStruct, b: BitCnt) callconv(.c) void {
    remCeiling2Exp(memory.mpAllocator(), r, n, @intCast(b)) catch |err| memory.abortOnOom(err);
}

fn c_mod(r: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) callconv(.c) void {
    mod(memory.mpAllocator(), r, n, d) catch |err| memory.abortOnOom(err);
}
fn c_modUi(r: *MpzStruct, n: *const MpzStruct, d: c_ulong) callconv(.c) c_ulong {
    return @intCast(modU64(memory.mpAllocator(), r, n, d) catch |err| memory.abortOnOom(err));
}
fn c_divexact(q: *MpzStruct, n: *const MpzStruct, d: *const MpzStruct) callconv(.c) void {
    divExact(memory.mpAllocator(), q, n, d) catch |err| memory.abortOnOom(err);
}
fn c_divexactUi(q: *MpzStruct, n: *const MpzStruct, d: c_ulong) callconv(.c) void {
    divExactU64(memory.mpAllocator(), q, n, d) catch |err| memory.abortOnOom(err);
}
fn c_divisibleP(n: *const MpzStruct, d: *const MpzStruct) callconv(.c) c_int {
    return @intFromBool(isDivisible(memory.mpAllocator(), n, d) catch |err| memory.abortOnOom(err));
}
fn c_divisibleUiP(n: *const MpzStruct, d: c_ulong) callconv(.c) c_int {
    return @intFromBool(isDivisibleU64(n, d));
}
fn c_divisible2expP(n: *const MpzStruct, b: BitCnt) callconv(.c) c_int {
    return @intFromBool(isDivisible2Exp(n, @intCast(b)));
}
fn c_congruentP(n: *const MpzStruct, c: *const MpzStruct, d: *const MpzStruct) callconv(.c) c_int {
    return @intFromBool(isCongruent(memory.mpAllocator(), n, c, d) catch |err| memory.abortOnOom(err));
}
fn c_congruentUiP(n: *const MpzStruct, c: c_ulong, d: c_ulong) callconv(.c) c_int {
    return @intFromBool(isCongruentU64(n, c, d));
}
fn c_congruent2expP(n: *const MpzStruct, c: *const MpzStruct, b: BitCnt) callconv(.c) c_int {
    return @intFromBool(isCongruent2Exp(memory.mpAllocator(), n, c, @intCast(b)) catch |err| memory.abortOnOom(err));
}

/// Export C ABI `mpz_{t,f,c}div*`, `mpz_mod*`, `mpz_divexact*`, `mpz_divisible*`, and `mpz_congruent*` symbols.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpz_tdiv_q", "__gmpz_tdiv_q", c_tdivQ);
    types.exportDual("mpz_tdiv_r", "__gmpz_tdiv_r", c_tdivR);
    types.exportDual("mpz_tdiv_qr", "__gmpz_tdiv_qr", c_tdivQr);
    types.exportDual("mpz_tdiv_q_ui", "__gmpz_tdiv_q_ui", c_tdivQUi);
    types.exportDual("mpz_tdiv_r_ui", "__gmpz_tdiv_r_ui", c_tdivRUi);
    types.exportDual("mpz_tdiv_qr_ui", "__gmpz_tdiv_qr_ui", c_tdivQrUi);
    types.exportDual("mpz_tdiv_ui", "__gmpz_tdiv_ui", c_tdivUi);
    types.exportDual("mpz_tdiv_q_2exp", "__gmpz_tdiv_q_2exp", c_tdivQ2exp);
    types.exportDual("mpz_tdiv_r_2exp", "__gmpz_tdiv_r_2exp", c_tdivR2exp);

    types.exportDual("mpz_fdiv_q", "__gmpz_fdiv_q", c_fdivQ);
    types.exportDual("mpz_fdiv_r", "__gmpz_fdiv_r", c_fdivR);
    types.exportDual("mpz_fdiv_qr", "__gmpz_fdiv_qr", c_fdivQr);
    types.exportDual("mpz_fdiv_q_ui", "__gmpz_fdiv_q_ui", c_fdivQUi);
    types.exportDual("mpz_fdiv_r_ui", "__gmpz_fdiv_r_ui", c_fdivRUi);
    types.exportDual("mpz_fdiv_qr_ui", "__gmpz_fdiv_qr_ui", c_fdivQrUi);
    types.exportDual("mpz_fdiv_ui", "__gmpz_fdiv_ui", c_fdivUi);
    types.exportDual("mpz_fdiv_q_2exp", "__gmpz_fdiv_q_2exp", c_fdivQ2exp);
    types.exportDual("mpz_fdiv_r_2exp", "__gmpz_fdiv_r_2exp", c_fdivR2exp);

    types.exportDual("mpz_cdiv_q", "__gmpz_cdiv_q", c_cdivQ);
    types.exportDual("mpz_cdiv_r", "__gmpz_cdiv_r", c_cdivR);
    types.exportDual("mpz_cdiv_qr", "__gmpz_cdiv_qr", c_cdivQr);
    types.exportDual("mpz_cdiv_q_ui", "__gmpz_cdiv_q_ui", c_cdivQUi);
    types.exportDual("mpz_cdiv_r_ui", "__gmpz_cdiv_r_ui", c_cdivRUi);
    types.exportDual("mpz_cdiv_qr_ui", "__gmpz_cdiv_qr_ui", c_cdivQrUi);
    types.exportDual("mpz_cdiv_ui", "__gmpz_cdiv_ui", c_cdivUi);
    types.exportDual("mpz_cdiv_q_2exp", "__gmpz_cdiv_q_2exp", c_cdivQ2exp);
    types.exportDual("mpz_cdiv_r_2exp", "__gmpz_cdiv_r_2exp", c_cdivR2exp);

    types.exportDual("mpz_mod", "__gmpz_mod", c_mod);
    types.exportDual("mpz_mod_ui", "__gmpz_mod_ui", c_modUi);
    types.exportDual("mpz_divexact", "__gmpz_divexact", c_divexact);
    types.exportDual("mpz_divexact_ui", "__gmpz_divexact_ui", c_divexactUi);
    types.exportDual("mpz_divisible_p", "__gmpz_divisible_p", c_divisibleP);
    types.exportDual("mpz_divisible_ui_p", "__gmpz_divisible_ui_p", c_divisibleUiP);
    types.exportDual("mpz_divisible_2exp_p", "__gmpz_divisible_2exp_p", c_divisible2expP);
    types.exportDual("mpz_congruent_p", "__gmpz_congruent_p", c_congruentP);
    types.exportDual("mpz_congruent_ui_p", "__gmpz_congruent_ui_p", c_congruentUiP);
    types.exportDual("mpz_congruent_2exp_p", "__gmpz_congruent_2exp_p", c_congruent2expP);
}

test "mpz tdiv fdiv cdiv identity and 2exp" {
    const allocator = std.testing.allocator;
    var n: MpzStruct = undefined;
    var d: MpzStruct = undefined;
    var q: MpzStruct = undefined;
    var r: MpzStruct = undefined;
    var check: MpzStruct = undefined;
    try init_set.initSetI64(allocator, &n, -17);
    try init_set.initSetI64(allocator, &d, 5);
    init_set.init(&q);
    init_set.init(&r);
    init_set.init(&check);
    defer init_set.clear(allocator, &n);
    defer init_set.clear(allocator, &d);
    defer init_set.clear(allocator, &q);
    defer init_set.clear(allocator, &r);
    defer init_set.clear(allocator, &check);

    try divRemFloor(allocator, &q, &r, &n, &d);
    try std.testing.expectEqual(@as(i64, -4), init_set.getI64(&q));
    try std.testing.expectEqual(@as(i64, 3), init_set.getI64(&r));

    try divRemCeiling(allocator, &q, &r, &n, &d);
    try std.testing.expectEqual(@as(i64, -3), init_set.getI64(&q));
    try std.testing.expectEqual(@as(i64, -2), init_set.getI64(&r));

    try init_set.setI64(allocator, &n, -1001);
    try divFloor2Exp(allocator, &q, &n, 5);
    try remFloor2Exp(allocator, &r, &n, 5);
    try arith.mul2Exp(allocator, &check, &q, 5);
    try arith.add(allocator, &check, &check, &r);
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&check, &n));
}

test "mpz fdivR clears upper remainder limbs up to divisor length" {
    const allocator = std.testing.allocator;
    var a: MpzStruct = undefined;
    var d: MpzStruct = undefined;
    init_set.init(&a);
    init_set.init(&d);
    defer init_set.clear(allocator, &a);
    defer init_set.clear(allocator, &d);

    try std.testing.expectEqual(
        init_set.ParseResult.ok,
        try init_set.parseSlice(allocator, &d, "ffffffff0000001ffff00ffffff0000007ffffc0001ffffff03000003e000000", 16),
    );
    try std.testing.expectEqual(
        init_set.ParseResult.ok,
        try init_set.parseSlice(allocator, &a, "fe800200ff8007010002fffe000800f0ffffdc201ffc0", 16),
    );
    try arith.add(allocator, &a, &a, &d);
    try std.testing.expectEqual(@as(c_int, 4), a._mp_size);
    try std.testing.expect(a._mp_d.?[3] != 0);

    // In-place remainder shrinks from 4 limbs to 3 limbs and must zero limb[3]
    try remFloor(allocator, &a, &a, &d);
    try std.testing.expectEqual(@as(c_int, 3), a._mp_size);
    try std.testing.expectEqual(@as(Limb, 0), a._mp_d.?[3]);

    // Exact multiple shrinks to 0 and must zero limbs [0..4]
    try init_set.set(allocator, &a, &d);
    try remFloor(allocator, &a, &a, &d);
    try std.testing.expectEqual(@as(c_int, 0), a._mp_size);
    try std.testing.expectEqualSlices(Limb, &[_]Limb{ 0, 0, 0, 0 }, a._mp_d.?[0..4]);
}

test "mpz fdivQr and cdivQr handle all-ones quotient carry-out" {
    const allocator = std.testing.allocator;
    const max_limb = std.math.maxInt(Limb);
    const d_limbs = [_]Limb{ 0, 1 }; // 2^64

    const Case = struct {
        n_limbs: []const Limb,
        q_expected: []const Limb,
    };
    const cases = [_]Case{
        .{
            .n_limbs = &.{ 1, max_limb },
            .q_expected = &.{ 0, 1 },
        },
        .{
            .n_limbs = &.{ 1, max_limb, max_limb },
            .q_expected = &.{ 0, 0, 1 },
        },
    };
    const r_expected = [_]Limb{max_limb};

    var n: MpzStruct = undefined;
    var d: MpzStruct = undefined;
    var q: MpzStruct = undefined;
    var r: MpzStruct = undefined;
    init_set.init(&n);
    init_set.init(&d);
    init_set.init(&q);
    init_set.init(&r);
    defer init_set.clear(allocator, &n);
    defer init_set.clear(allocator, &d);
    defer init_set.clear(allocator, &q);
    defer init_set.clear(allocator, &r);

    try core.setMagnitude(allocator, &d, &d_limbs, false);

    for (cases) |tc| {
        try core.setMagnitude(allocator, &n, tc.n_limbs, true);
        try divRemFloor(allocator, &q, &r, &n, &d);
        try std.testing.expect(core.isNegative(&q));
        try std.testing.expect(!core.isNegative(&r));
        try std.testing.expectEqualSlices(Limb, tc.q_expected, core.limbsConst(&q));
        try std.testing.expectEqualSlices(Limb, &r_expected, core.limbsConst(&r));

        try core.setMagnitude(allocator, &n, tc.n_limbs, false);
        try divRemCeiling(allocator, &q, &r, &n, &d);
        try std.testing.expect(!core.isNegative(&q));
        try std.testing.expect(core.isNegative(&r));
        try std.testing.expectEqualSlices(Limb, tc.q_expected, core.limbsConst(&q));
        try std.testing.expectEqualSlices(Limb, &r_expected, core.limbsConst(&r));
    }
}
