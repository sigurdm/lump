// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-precision floating-point (`mpf_t`) lifecycle, precision management,
//! IEEE 754 `f64`/integer/rational assignments, and base-`2..62` string formatting & parsing.
//!
//! Algorithms and standards:
//! - Public GNU MP manual for `mpf_*` initialization, `mpf_set_prec`, `mpf_set_prec_raw`,
//!   string exponent conventions (`-base` in `set_str` vs `get_str`), and `mpz_set_f`.
//! - IEEE 754-2008/2019 binary64 decomposition (including subnormals `exp_raw == 0`).
//! - Guarded-precision decimal/radix formatting and parsing (`getDigitsAlloc`, `setSlice`):
//!   Richard P. Brent and Paul Zimmermann, *Modern Computer Arithmetic*, CUP, 2010, §3.4.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const limbs_mul = @import("../limbs/multiplication.zig");
const limbs_radix = @import("../limbs/radix_conversion.zig");
const integer_core = @import("../integer/core.zig");
const integer_init = @import("../integer/init_set.zig");
const integer_arith = @import("../integer/arithmetic.zig");
const integer_div = @import("../integer/division.zig");
const integer_pow = @import("../integer/power_root.zig");
const core = @import("core.zig");
const arith = @import("arithmetic.zig");

const Allocator = std.mem.Allocator;
const Limb = types.Limb;
const Exp = types.Exponent;
const BitCnt = types.BitCount;
const MpzStruct = types.MpzStruct;
const MpqStruct = types.MpqStruct;
const MpfStruct = types.MpfStruct;

/// Parse status for `setSlice` (`exponent_overflow` triggers when parsing huge exponents).
pub const ParseResult = enum {
    ok,
    invalid_base,
    invalid_syntax,
    exponent_overflow,
};

/// Owned digit buffer returned by `getDigitsAlloc` (`value ~= (+/-)0.digits * base^exp`).
pub const DigitsResult = struct {
    digits: []u8,
    neg: bool,
    exp: i64,
};

/// Set process-wide default minimum precision in bits for subsequent `init` calls (`mpf_set_default_prec`).
pub fn setDefaultPrecision(prec: usize) void {
    const p_limbs = core.precisionBitsToLimbs(prec);
    core.setDefaultPrecisionBits(core.limbsToPrecisionBits(p_limbs));
}

/// Return process-wide default precision in bits (`mpf_get_default_prec`).
pub fn getDefaultPrecision() usize {
    return core.getDefaultPrecisionBits();
}

/// Initialize `x = 0.0` at current default precision (`mpf_init`).
pub fn init(allocator: Allocator, x: *MpfStruct) Allocator.Error!void {
    try initPrecision(allocator, x, core.getDefaultPrecisionBits());
}

/// Initialize `x = 0.0` with at least `prec` bits of mantissa precision (`mpf_init2`).
pub fn initPrecision(allocator: Allocator, x: *MpfStruct, prec: usize) Allocator.Error!void {
    const p_limbs = core.precisionBitsToLimbs(prec);
    const mem = try memory.allocLimbs(allocator, @as(usize, @intCast(p_limbs)) + 1);
    x._mp_prec = p_limbs;
    x._mp_size = 0;
    x._mp_exp = 0;
    x._mp_d = mem.ptr;
}

/// Free mantissa storage `ptr[0..allocCount(x)]` and reset `x` (`mpf_clear`).
pub fn clear(allocator: Allocator, x: *MpfStruct) void {
    if (x._mp_d) |ptr| {
        memory.freeLimbs(allocator, ptr[0..core.allocationCount(x)]);
    }
    x._mp_d = null;
    x._mp_size = 0;
    x._mp_exp = 0;
    x._mp_prec = 0;
}

/// Return current mantissa precision of `op` in bits (`mpf_get_prec`).
pub fn getPrecision(op: *const MpfStruct) usize {
    return core.limbsToPrecisionBits(op._mp_prec);
}

/// Reallocate `rop` to hold at least `prec` bits (`mpf_set_prec`).
/// When shrinking (`keep < old_len`), allocates a fresh buffer and copies the top `keep` limbs
/// before freeing the old slice so `rop` remains untouched if allocation fails.
pub fn setPrecision(allocator: Allocator, rop: *MpfStruct, prec: usize) Allocator.Error!void {
    const new_prec = core.precisionBitsToLimbs(prec);
    if (new_prec == rop._mp_prec) return;

    const old_alloc = core.allocationCount(rop);
    const new_alloc = @as(usize, @intCast(new_prec)) + 1;
    const old_len = core.magnitudeLength(rop);
    const keep = @min(old_len, @as(usize, @intCast(new_prec)));
    const old_slice = rop._mp_d.?[0..old_alloc];
    const neg = core.isNegative(rop);

    const new_slice = if (keep < old_len) blk: {
        // Allocate fresh slice before dropping low limbs so OOM keeps `rop` intact.
        const fresh = try memory.allocLimbs(allocator, new_alloc);
        const drop = old_len - keep;
        @memcpy(fresh[0..keep], old_slice[drop .. drop + keep]);
        memory.freeLimbs(allocator, old_slice);
        break :blk fresh;
    } else try memory.reallocLimbs(allocator, old_slice, new_alloc);

    rop._mp_d = new_slice.ptr;
    rop._mp_prec = new_prec;
    if (keep == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
    } else {
        core.setNormalizedLimbs(rop, new_slice[0..keep], rop._mp_exp, neg);
    }
}

/// Change precision metadata in place without reallocating memory (`mpf_set_prec_raw`).
/// **Safety contract (public GNU MP manual)**: caller MUST restore `rop`'s original precision
/// before calling `clear` (or `setPrec`) so `freeLimbs` passes the original allocation size;
/// new `prec` must not exceed the originally allocated precision.
pub fn setPrecisionRaw(rop: *MpfStruct, prec: usize) void {
    const new_prec = core.precisionBitsToLimbs(prec);
    rop._mp_prec = new_prec;
    const max_len: usize = @intCast(@max(@as(c_int, 1), new_prec));
    const old_len = core.magnitudeLength(rop);
    if (old_len > max_len) {
        core.setNormalizedLimbs(rop, rop._mp_d.?[0..old_len], rop._mp_exp, core.isNegative(rop));
    }
}

/// Swap two `MpfStruct` instances in $O(1)$ (`mpf_swap`).
pub fn swap(a: *MpfStruct, b: *MpfStruct) callconv(.c) void {
    const tmp = a.*;
    a.* = b.*;
    b.* = tmp;
}

/// Copy `op` into `rop`, normalizing/truncating to `rop`'s precision (`mpf_set`).
pub fn set(rop: *MpfStruct, op: *const MpfStruct) void {
    if (rop == op) return;
    core.setNormalizedLimbs(rop, core.limbsConst(op), op._mp_exp, core.isNegative(op));
}

/// Set `rop = op` from unsigned 64-bit integer (`mpf_set_ui`).
pub fn setU64(rop: *MpfStruct, op: u64) void {
    if (op == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }
    rop._mp_d.?[0] = op;
    rop._mp_size = 1;
    rop._mp_exp = 1;
}

/// Set `rop = op` from signed 64-bit integer (`mpf_set_si`; safe for `minInt(i64)`).
pub fn setI64(rop: *MpfStruct, op: i64) void {
    if (op == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }
    rop._mp_d.?[0] = @abs(op);
    rop._mp_size = if (op < 0) -1 else 1;
    rop._mp_exp = 1;
}

/// Convert IEEE 754 binary64 `op` to `MpfStruct` (`mpf_set_d`). Sets `0.0` for `NaN`, `Inf`,
/// or `+/-0.0` (public GMP convention); aligns normal and subnormal (`exp_raw == 0`) 53-bit
/// significands onto 1 or 2 base-`2^64` limbs according to `mod(bit_exp, 64)`.
pub fn setFloat64(rop: *MpfStruct, op: f64) void {
    const bits: u64 = @bitCast(op);
    const neg = (bits >> 63) != 0;
    const exp_raw: i32 = @intCast((bits >> 52) & 0x7ff);
    const mant: u64 = bits & ((@as(u64, 1) << 52) - 1);

    if (exp_raw == 0x7ff or (exp_raw == 0 and mant == 0)) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }

    var sig: u64 = undefined;
    var bit_exp: i64 = undefined;
    if (exp_raw == 0) {
        const lz = @clz(mant);
        const shift: u6 = @intCast(lz - 11);
        sig = mant << shift;
        bit_exp = 1 - 1023 + 12 - @as(i64, @intCast(lz));
    } else {
        sig = (@as(u64, 1) << 52) | mant;
        bit_exp = @as(i64, exp_raw) - 1023 + 1;
    }

    const exp_rem = @mod(bit_exp, 64);
    const limb_exp: Exp = @intCast(@divFloor(bit_exp + 63, 64));
    const top_bit: i64 = if (exp_rem == 0) 63 else (exp_rem - 1);
    const shift_up = top_bit - 52;

    if (shift_up >= 0) {
        const limb0 = sig << @intCast(shift_up);
        const arr = [_]Limb{limb0};
        core.setNormalizedLimbs(rop, &arr, limb_exp, neg);
    } else {
        const down: u6 = @intCast(-shift_up);
        const hi = sig >> down;
        const lo = sig << @intCast(64 - @as(u7, down));
        const arr = [_]Limb{ lo, hi };
        core.setNormalizedLimbs(rop, &arr, limb_exp, neg);
    }
}

/// Convert multi-precision integer `op` to `rop`, normalizing to `rop`'s precision (`mpf_set_z`).
pub fn setInteger(rop: *MpfStruct, op: *const MpzStruct) void {
    if (op._mp_size == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }
    const ol = integer_core.limbsConst(op);
    core.setNormalizedLimbs(rop, ol, @intCast(ol.len), integer_core.isNegative(op));
}

/// Convert rational `op` (`_mp_num / _mp_den`) to `rop` using at least `max(prec, |num|, |den|) + 64`
/// temporary bits so the full quotient is rounded to `rop`'s precision (`mpf_set_q`).
pub fn setRational(allocator: Allocator, rop: *MpfStruct, op: *const MpqStruct) Allocator.Error!void {
    if (op._mp_num._mp_size == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }
    const p_bits = getPrecision(rop);
    var num_f: MpfStruct = undefined;
    var den_f: MpfStruct = undefined;
    const work_bits: usize = @max(p_bits + 64, @max(integer_core.bitLength(&op._mp_num), integer_core.bitLength(&op._mp_den)) + 64);
    try initPrecision(allocator, &num_f, work_bits);
    defer clear(allocator, &num_f);
    try initPrecision(allocator, &den_f, work_bits);
    defer clear(allocator, &den_f);

    setInteger(&num_f, &op._mp_num);
    setInteger(&den_f, &op._mp_den);
    try arith.div(allocator, rop, &num_f, &den_f);
}

/// Return `true` for ASCII whitespace characters skipped during float string parsing.
pub fn isSpace(ch: u8) bool {
    return ch == ' ' or ch == '\t' or ch == '\n' or ch == '\r' or ch == '\x0b' or ch == '\x0c';
}

/// Decode ASCII digit for base `2..=62` (bases `<= 36` case-insensitive; `37..=62` uppercase < lowercase).
pub fn decodeDigit(ch: u8, base: c_int) ?u8 {
    if (base <= 36) {
        const val: u8 = switch (ch) {
            '0'...'9' => ch - '0',
            'a'...'z' => ch - 'a' + 10,
            'A'...'Z' => ch - 'A' + 10,
            else => return null,
        };
        return if (val < base) val else null;
    }
    const val: u8 = switch (ch) {
        '0'...'9' => ch - '0',
        'A'...'Z' => ch - 'A' + 10,
        'a'...'z' => ch - 'a' + 36,
        else => return null,
    };
    return if (val < base) val else null;
}

/// Parse floating-point string `s` in `base_in` (`mpf_set_str`).
/// **Exponent base convention**: positive `base_in` parses the optional exponent in base `10`;
/// **negative `base_in` (`-62..-2`) parses the exponent in radix `|base_in|`** (unlike `get_str`,
/// where negative `base` selects uppercase output!). Accepts `'@'` exponent delimiter in all bases
/// and `'e'`/`'E'` when `|base| <= 10`. Uses bounded `exp_limit` and `+128` guard bits.
pub fn parseSlice(allocator: Allocator, rop: *MpfStruct, s: []const u8, base_in: c_int) Allocator.Error!ParseResult {
    const exp_in_base = base_in < 0;
    const base_mag: u32 = @abs(base_in);
    const base: c_int = if (base_mag == 0) 10 else if (base_mag > 62) return .invalid_base else @intCast(base_mag);
    if (base < 2 or base > 62) return .invalid_base;

    var i: usize = 0;
    while (i < s.len and isSpace(s[i])) : (i += 1) {}
    if (i >= s.len) return .invalid_syntax;

    var neg = false;
    if (s[i] == '-') {
        neg = true;
        i += 1;
    }

    var mant_buf = try allocator.alloc(u8, 256);
    defer allocator.free(mant_buf);
    var mant_len: usize = 0;

    var saw_dot = false;
    var frac_digits: i64 = 0;
    var saw_exp_char = false;

    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (isSpace(ch)) continue;
        if (ch == '.') {
            if (saw_dot) return .invalid_syntax;
            saw_dot = true;
            continue;
        }
        if (ch == '@') {
            saw_exp_char = true;
            i += 1;
            break;
        }
        if (base <= 10 and (ch == 'e' or ch == 'E')) {
            saw_exp_char = true;
            i += 1;
            break;
        }
        _ = decodeDigit(ch, base) orelse return .invalid_syntax;
        if (mant_len >= mant_buf.len) {
            mant_buf = try allocator.realloc(mant_buf, mant_buf.len * 2);
        }
        mant_buf[mant_len] = ch;
        mant_len += 1;
        if (saw_dot) frac_digits += 1;
    }

    if (mant_len == 0) return .invalid_syntax;

    const exp_limit: i64 = @intCast(@max(@as(Exp, 1024), @divTrunc(std.math.maxInt(Exp), 128)));
    var exp_val: i64 = 0;
    var exp_overflow = false;
    if (saw_exp_char) {
        while (i < s.len and isSpace(s[i])) : (i += 1) {}
        var exp_neg = false;
        if (i < s.len and s[i] == '-') {
            exp_neg = true;
            i += 1;
        } else if (i < s.len and s[i] == '+') {
            i += 1;
        }
        const exp_base: i64 = if (exp_in_base) base else 10;
        var saw_exp_digit = false;
        while (i < s.len) : (i += 1) {
            const ch = s[i];
            if (isSpace(ch)) continue;
            const d = decodeDigit(ch, @intCast(exp_base)) orelse return .invalid_syntax;
            saw_exp_digit = true;
            if (!exp_overflow) {
                const mul_res = @mulWithOverflow(exp_val, exp_base);
                if (mul_res[1] != 0) {
                    exp_overflow = true;
                } else {
                    const add_res = @addWithOverflow(mul_res[0], @as(i64, d));
                    if (add_res[1] != 0 or add_res[0] > exp_limit) {
                        exp_overflow = true;
                    } else {
                        exp_val = add_res[0];
                    }
                }
            }
        }
        if (!saw_exp_digit) return .invalid_syntax;
        if (!exp_overflow and exp_neg) exp_val = -exp_val;
    }

    var mant_z: MpzStruct = undefined;
    integer_init.init(&mant_z);
    defer integer_init.clear(allocator, &mant_z);
    const parse_res = try integer_init.parseSlice(allocator, &mant_z, mant_buf[0..mant_len], base);
    if (parse_res != .ok) return switch (parse_res) {
        .invalid_base => .invalid_base,
        .invalid_syntax => .invalid_syntax,
        .ok => unreachable,
    };

    if (mant_z._mp_size == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return .ok;
    }
    if (exp_overflow) return .exponent_overflow;

    const tot_sub = @subWithOverflow(exp_val, frac_digits);
    if (tot_sub[1] != 0) return .exponent_overflow;
    const total_exp = tot_sub[0];
    if (total_exp > exp_limit or total_exp < -exp_limit) return .exponent_overflow;
    const work_bits: usize = @max(getPrecision(rop) + 128, integer_core.bitLength(&mant_z) + 128);

    var mf: MpfStruct = undefined;
    var pow_f: MpfStruct = undefined;
    try initPrecision(allocator, &mf, work_bits);
    defer clear(allocator, &mf);
    try initPrecision(allocator, &pow_f, work_bits);
    defer clear(allocator, &pow_f);

    setInteger(&mf, &mant_z);
    if (total_exp != 0) {
        var b_f: MpfStruct = undefined;
        try initPrecision(allocator, &b_f, work_bits);
        defer clear(allocator, &b_f);
        setU64(&b_f, @intCast(base));
        try arith.powU64(allocator, &pow_f, &b_f, @abs(total_exp));
        if (total_exp > 0) {
            try arith.mul(allocator, rop, &mf, &pow_f);
        } else {
            try arith.div(allocator, rop, &mf, &pow_f);
        }
    } else {
        set(rop, &mf);
    }

    if (neg and rop._mp_size > 0) rop._mp_size = -rop._mp_size;
    return .ok;
}

/// Combined `init` + `set` (`mpf_init_set`).
pub fn initSet(allocator: Allocator, rop: *MpfStruct, op: *const MpfStruct) Allocator.Error!void {
    try init(allocator, rop);
    set(rop, op);
}

/// Combined `init` + `setU64` (`mpf_init_set_ui`).
pub fn initSetU64(allocator: Allocator, rop: *MpfStruct, op: u64) Allocator.Error!void {
    try init(allocator, rop);
    setU64(rop, op);
}

/// Combined `init` + `setI64` (`mpf_init_set_si`).
pub fn initSetI64(allocator: Allocator, rop: *MpfStruct, op: i64) Allocator.Error!void {
    try init(allocator, rop);
    setI64(rop, op);
}

/// Combined `init` + `setD` (`mpf_init_set_d`).
pub fn initSetFloat64(allocator: Allocator, rop: *MpfStruct, op: f64) Allocator.Error!void {
    try init(allocator, rop);
    setFloat64(rop, op);
}

/// Combined `init` + `setSlice` (`mpf_init_set_str`), cleaning up if allocation/parsing setup fails.
pub fn initParseSlice(allocator: Allocator, rop: *MpfStruct, s: []const u8, base: c_int) Allocator.Error!ParseResult {
    try init(allocator, rop);
    errdefer clear(allocator, rop);
    return try parseSlice(allocator, rop, s, base);
}

/// Convert `op` to normalized binary64 `d * 2^exp_out` with `0.5 <= |d| < 1.0` (`mpf_get_d_2exp`),
/// placing IEEE-754 biased exponent `1022` (representing `2^-1`). Returns `(0.0, 0)` when zero.
pub fn toFloat64Exponent(exp_out: *i64, op: *const MpfStruct) f64 {
    if (op._mp_size == 0) {
        exp_out.* = 0;
        return 0.0;
    }
    const n = core.magnitudeLength(op);
    const d = op._mp_d.?;
    const top_bits: usize = 64 - @as(usize, @clz(d[n - 1]));
    const b_exp128: i128 = @as(i128, op._mp_exp) * 64 - @as(i128, @clz(d[n - 1]));
    exp_out.* = types.clampCast(i64, b_exp128);

    var mant53: u64 = undefined;
    if (top_bits >= 53) {
        mant53 = d[n - 1] >> @intCast(top_bits - 53);
    } else {
        const need: u6 = @intCast(53 - top_bits);
        const lo_limb: u64 = if (n >= 2) d[n - 2] else 0;
        mant53 = (d[n - 1] << need) | (lo_limb >> @intCast(64 - @as(u7, need)));
    }
    const sign_bit: u64 = if (op._mp_size < 0) (@as(u64, 1) << 63) else 0;
    const frac: u64 = mant53 & ((@as(u64, 1) << 52) - 1);
    return @bitCast(sign_bit | (@as(u64, 1022) << 52) | frac);
}

/// Convert `op` to IEEE 754 `f64` truncated toward zero (`mpf_get_d`), emitting `+/-inf` above
/// `2^1023`, `+/-0.0` below `2^-1074`, and exact subnormal bitshifts in `[-1074, -1023]`.
pub fn toFloat64(op: *const MpfStruct) callconv(.c) f64 {
    if (op._mp_size == 0) return 0.0;
    var exp2: i64 = 0;
    const m = toFloat64Exponent(&exp2, op);
    const bits: u64 = @bitCast(m);
    const sign_bit: u64 = bits & (@as(u64, 1) << 63);
    const mant53: u64 = (@as(u64, 1) << 52) | (bits & ((@as(u64, 1) << 52) - 1));
    // Guard extreme exponents before `exp2 - 1` so `exp2 == minInt(i64)` cannot underflow/wrap.
    if (exp2 > 1024) {
        return @bitCast(sign_bit | (@as(u64, 0x7ff) << 52));
    }
    if (exp2 < -1073) {
        return @bitCast(sign_bit);
    }
    const unbiased = exp2 - 1;
    if (unbiased < -1022) {
        const shift: u6 = @intCast(-1022 - unbiased);
        const sub = mant53 >> shift;
        return @bitCast(sign_bit | sub);
    }
    const biased: u64 = @intCast(unbiased + 1023);
    return @bitCast(sign_bit | (biased << 52) | (mant53 & ((@as(u64, 1) << 52) - 1)));
}

/// Truncate float `op` toward zero into integer `rop` (`mpz_set_f`).
pub fn toIntegerTruncating(allocator: Allocator, rop: *MpzStruct, op: *const MpfStruct) Allocator.Error!void {
    if (op._mp_size == 0 or op._mp_exp <= 0) {
        rop._mp_size = 0;
        return;
    }
    const int_limbs: usize = @intCast(op._mp_exp);
    const n = core.magnitudeLength(op);
    const copy_n = @min(n, int_limbs);
    const dst = try integer_core.ensureAllocation(allocator, rop, int_limbs);
    const low_zeros = int_limbs - copy_n;
    if (low_zeros > 0) {
        @memset(dst[0..low_zeros], 0);
    }
    const src = op._mp_d.?[n - copy_n .. n];
    @memcpy(dst[low_zeros..int_limbs], src);
    integer_core.normalize(rop, int_limbs, core.isNegative(op));
}

/// Extract least-significant limb of `trunc(|op|)`, returning `0` if `op == 0`, `|op| < 1`, or
/// the integer unit limb is truncated below the stored mantissa (`int_limbs > n`).
pub fn getLowLimb(op: *const MpfStruct) Limb {
    if (op._mp_size == 0 or op._mp_exp <= 0) return 0;
    const n = core.magnitudeLength(op);
    const int_limbs: usize = @intCast(op._mp_exp);
    if (int_limbs > n) return 0;
    return op._mp_d.?[n - int_limbs];
}

/// Return least-significant 64 bits of `trunc(|op|)` (`mpf_get_ui` widened to `u64`).
pub fn getU64(op: *const MpfStruct) u64 {
    return getLowLimb(op);
}

/// Return signed 64-bit integer from low bits of `trunc(op)`, using `-1 - ((lo -% 1) & max_pos)`
/// when negative so `-(2^63)` maps to `minInt(i64)`.
pub fn getI64(op: *const MpfStruct) i64 {
    const lo = getLowLimb(op);
    if (op._mp_size == 0 or op._mp_exp <= 0) return 0;
    if (op._mp_size > 0) {
        return @intCast(lo & @as(Limb, std.math.maxInt(i64)));
    }
    const max_pos: Limb = @intCast(std.math.maxInt(i64));
    return -1 - @as(i64, @intCast((lo -% 1) & max_pos));
}

/// Precomputed powers of 10 fitting in `u64` (`10^0` .. `10^19`).
const POW10_U64: [20]u64 = blk: {
    var t: [20]u64 = undefined;
    t[0] = 1;
    for (1..20) |k| t[k] = t[k - 1] * 10;
    break :blk t;
};

/// Encode digit value `d in 0..abs_base-1` into ASCII (`upper` applies for bases `<= 36`).
fn encodeDigit(d: u8, abs_base: c_int, upper: bool) u8 {
    if (abs_base <= 36) {
        if (d < 10) return '0' + d;
        return (if (upper) @as(u8, 'A') else @as(u8, 'a')) + (d - 10);
    }
    if (d < 10) return '0' + d;
    if (d < 36) return 'A' + (d - 10);
    return 'a' + (d - 36);
}

/// Return true iff raw digit tail `tail` (`[d_0, d_1, ...]`, `len >= 1`) rounds >= 1/2 in `abs_base`.
fn rawTailRoundsUp(tail: []const u8, abs_base: c_int) bool {
    const first_d = decodeDigit(tail[0], abs_base) orelse 0;
    const twice = @as(c_int, first_d) * 2;
    if (@mod(abs_base, 2) == 0) {
        return twice >= abs_base;
    }
    const half_floor = @divTrunc(abs_base - 1, 2);
    if (first_d > half_floor) return true;
    if (first_d < half_floor) return false;
    for (tail[1..]) |ch| {
        const d = decodeDigit(ch, abs_base) orelse 0;
        if (d > half_floor) return true;
        if (d < half_floor) return false;
    }
    return false;
}

/// Format mantissa of `op` into base `base_in` (`0` -> `10`; negative selects uppercase for bases `<= 36`)
/// with up to `n_digits_in` significant digits (`0` uses precision-derived full digit count).
///
/// Strategy:
/// - Exact rational scaling via `mpz` for moderate exponents (`|scale_exp128| <= 4096` and
///   `|shift2_128| <= 32768`), aligning the scaled quotient to exact `target_digits` before
///   performing one exact half-up rounding via `2 * rem >= den`.
/// - Bounded-precision `MpfStruct` scaling (`+64..192` extra binary guard bits beyond `target_bits`,
///   no premature `+0.5` pre-round) so final digit rounding runs once with zero double-rounding.
pub fn extractDigitsAlloc(
    allocator: Allocator,
    base_in: c_int,
    n_digits_in: usize,
    op: *const MpfStruct,
) Allocator.Error!DigitsResult {
    // Normalize base per GNU MP manual: [-1, 1] -> 10; invalid bases (< -36 or > 62) also fall back
    // to 10 here (the C ABI wrapper `formatStringC` returns NULL for bases outside [-36, 62]).
    const base: c_int = if (base_in >= -1 and base_in <= 1)
        10
    else if (base_in < -36 or base_in > 62)
        10
    else
        base_in;
    const upper = base < 0;
    const abs_base_u: u32 = @abs(base);
    const abs_base: c_int = @intCast(abs_base_u);

    if (op._mp_size == 0) {
        return .{
            .digits = try allocator.alloc(u8, 0),
            .neg = false,
            .exp = 0,
        };
    }

    const neg = core.isNegative(op);
    const n = core.magnitudeLength(op);
    const b_exp128: i128 = @as(i128, op._mp_exp) * 64 - @as(i128, @clz(op._mp_d.?[n - 1]));
    const shift2_128: i128 = (@as(i128, op._mp_exp) - @as(i128, @intCast(n))) * 64;
    const log2_b = @log2(@as(f64, @floatFromInt(abs_base)));
    const exp_est128: i128 = @intFromFloat(@ceil(@as(f64, @floatFromInt(b_exp128)) / log2_b));

    const max_digits_prec: usize = @as(usize, @intFromFloat(@ceil(@as(f64, @floatFromInt(getPrecision(op))) / log2_b))) + 2;
    const target_digits: usize = if (n_digits_in == 0) max_digits_prec else n_digits_in;

    var scale_exp128: i128 = @as(i128, @intCast(target_digits)) - exp_est128;

    const q_base = if (upper) -abs_base else abs_base;
    var digits_list: std.ArrayList(u8) = .empty;
    defer digits_list.deinit(allocator);
    var round_up = false;
    var out_exp128: i128 = 0;

    if (@abs(scale_exp128) <= 4096 and @abs(shift2_128) <= 32768) {
        var num: MpzStruct = undefined;
        var den: MpzStruct = undefined;
        var q: MpzStruct = undefined;
        var rem: MpzStruct = undefined;
        var pow_b: MpzStruct = undefined;
        var r_q: MpzStruct = undefined;
        integer_init.init(&num);
        defer integer_init.clear(allocator, &num);
        integer_init.init(&den);
        defer integer_init.clear(allocator, &den);
        integer_init.init(&q);
        defer integer_init.clear(allocator, &q);
        integer_init.init(&rem);
        defer integer_init.clear(allocator, &rem);
        integer_init.init(&pow_b);
        defer integer_init.clear(allocator, &pow_b);
        integer_init.init(&r_q);
        defer integer_init.clear(allocator, &r_q);
        try integer_init.setU64(allocator, &den, 1);

        try integer_core.setMagnitude(allocator, &num, op._mp_d.?[0..n], false);

        if (scale_exp128 > 0) {
            const se: usize = @intCast(scale_exp128);
            if (abs_base_u == 10 and se <= 19) {
                try integer_arith.mulU64(allocator, &num, &num, POW10_U64[se]);
            } else {
                try integer_pow.u64PowU64(allocator, &pow_b, @intCast(abs_base_u), @intCast(se));
                try integer_arith.mul(allocator, &num, &num, &pow_b);
            }
        } else if (scale_exp128 < 0) {
            const se: usize = @intCast(-scale_exp128);
            if (abs_base_u == 10 and se <= 19) {
                try integer_init.setU64(allocator, &den, POW10_U64[se]);
            } else {
                try integer_pow.u64PowU64(allocator, &den, @intCast(abs_base_u), @intCast(se));
            }
        }

        if (shift2_128 > 0) {
            try integer_arith.mul2Exp(allocator, &num, &num, @intCast(shift2_128));
        } else if (shift2_128 < 0) {
            try integer_arith.mul2Exp(allocator, &den, &den, @intCast(-shift2_128));
        }

        try integer_div.divRemTruncating(allocator, &q, &rem, &num, &den);
        // exp_est128 can overestimate by 1 (e.g. [8, 10), [512, 1000)) leaving q == 0 or < target_digits.
        while (q._mp_size == 0) {
            try integer_arith.mulU64(allocator, &num, &rem, @intCast(abs_base_u));
            scale_exp128 += 1;
            try integer_div.divRemTruncating(allocator, &q, &rem, &num, &den);
        }

        const q_raw = try integer_init.formatStringAlloc(allocator, q_base, &q);
        defer allocator.free(q_raw);
        try digits_list.appendSlice(allocator, q_raw);

        while (digits_list.items.len < target_digits) {
            try integer_arith.mulU64(allocator, &num, &rem, @intCast(abs_base_u));
            try integer_div.divRemTruncating(allocator, &q, &rem, &num, &den);
            const d: u8 = @intCast(integer_init.getU64(&q));
            try digits_list.append(allocator, encodeDigit(d, abs_base, upper));
            scale_exp128 += 1;
        }

        if (digits_list.items.len > target_digits) {
            const extra_cnt: usize = digits_list.items.len - target_digits;
            try integer_pow.u64PowU64(allocator, &pow_b, @intCast(abs_base_u), @intCast(extra_cnt));
            try integer_div.divRemTruncating(allocator, &num, &r_q, &q, &pow_b);
            try integer_arith.mul(allocator, &num, &r_q, &den);
            try integer_arith.add(allocator, &rem, &num, &rem);
            try integer_arith.mul(allocator, &num, &den, &pow_b);
            integer_init.swap(&den, &num);
            digits_list.shrinkRetainingCapacity(target_digits);
            scale_exp128 -= @intCast(extra_cnt);
        }

        out_exp128 = @as(i128, @intCast(digits_list.items.len)) - scale_exp128;
        try integer_arith.mul2Exp(allocator, &rem, &rem, 1);
        round_up = integer_arith.compare(&rem, &den) >= 0;
    } else {
        // Bounded-precision scaling with +64..+192 guard bits avoids multi-gigabyte exact mpz powers
        // while supplying extra base digits for single-step rounding without +0.5 double-rounding.
        const req_bits: usize = @intFromFloat(@ceil(@as(f64, @floatFromInt(target_digits)) * log2_b));
        const work_bits: usize = @max(getPrecision(op), req_bits) + 320;

        var scaled: MpfStruct = undefined;
        var base_f: MpfStruct = undefined;
        var pow_f: MpfStruct = undefined;
        var tmp_f: MpfStruct = undefined;
        var q: MpzStruct = undefined;
        try initPrecision(allocator, &scaled, work_bits);
        defer clear(allocator, &scaled);
        try initPrecision(allocator, &base_f, work_bits);
        defer clear(allocator, &base_f);
        try initPrecision(allocator, &pow_f, work_bits);
        defer clear(allocator, &pow_f);
        try initPrecision(allocator, &tmp_f, work_bits);
        defer clear(allocator, &tmp_f);
        integer_init.init(&q);
        defer integer_init.clear(allocator, &q);

        set(&scaled, op);
        if (scaled._mp_size < 0) scaled._mp_size = -scaled._mp_size;
        setU64(&base_f, @intCast(abs_base_u));

        const abs_sc: u128 = @abs(scale_exp128);
        const step_e: u64 = @intCast(@min(abs_sc, @as(u128, std.math.maxInt(u64))));
        try arith.powU64(allocator, &pow_f, &base_f, step_e);
        if (scale_exp128 > 0) {
            try arith.mul(allocator, &tmp_f, &scaled, &pow_f);
        } else {
            try arith.div(allocator, &tmp_f, &scaled, &pow_f);
        }
        set(&scaled, &tmp_f);

        const target_bits: i128 = @intFromFloat(@ceil(@as(f64, @floatFromInt(target_digits)) * log2_b));
        for (0..4) |_| {
            const cur_n = core.magnitudeLength(&scaled);
            if (cur_n == 0) break;
            const cur_bits: i128 = @as(i128, scaled._mp_exp) * 64 - @as(i128, @clz(scaled._mp_d.?[cur_n - 1]));
            if (cur_bits >= target_bits + 64 and cur_bits <= target_bits + 192) break;
            const delta: i128 = @intFromFloat(@round(@as(f64, @floatFromInt(target_bits + 96 - cur_bits)) / log2_b));
            if (delta == 0) break;
            const abs_d: u64 = @intCast(@min(@abs(delta), @as(u128, std.math.maxInt(u64))));
            try arith.powU64(allocator, &pow_f, &base_f, abs_d);
            if (delta > 0) {
                try arith.mul(allocator, &tmp_f, &scaled, &pow_f);
            } else {
                try arith.div(allocator, &tmp_f, &scaled, &pow_f);
            }
            set(&scaled, &tmp_f);
            scale_exp128 += delta;
        }

        try toIntegerTruncating(allocator, &q, &scaled);
        const q_raw = try integer_init.formatStringAlloc(allocator, q_base, &q);
        defer allocator.free(q_raw);
        out_exp128 = @as(i128, @intCast(q_raw.len)) - scale_exp128;
        if (q_raw.len > target_digits) {
            try digits_list.appendSlice(allocator, q_raw[0..target_digits]);
            round_up = rawTailRoundsUp(q_raw[target_digits..], abs_base);
        } else {
            try digits_list.appendSlice(allocator, q_raw);
        }
    }

    var used_len = digits_list.items.len;
    if (round_up and used_len > 0) {
        var idx: usize = used_len;
        var carry: u8 = 1;
        while (idx > 0 and carry > 0) {
            idx -= 1;
            const dv = (decodeDigit(digits_list.items[idx], abs_base) orelse 0) + carry;
            if (dv >= abs_base) {
                digits_list.items[idx] = encodeDigit(0, abs_base, upper);
            } else {
                digits_list.items[idx] = encodeDigit(dv, abs_base, upper);
                carry = 0;
            }
        }
        if (carry > 0) {
            digits_list.items[0] = '1';
            used_len = 1;
            out_exp128 += 1;
        }
    }

    while (used_len > 0 and digits_list.items[used_len - 1] == '0') {
        used_len -= 1;
    }
    const out = try allocator.alloc(u8, used_len);
    @memcpy(out, digits_list.items[0..used_len]);
    return .{ .digits = out, .neg = neg, .exp = types.clampCast(i64, out_exp128) };
}

/// Zero-allocation stack fast path for base-10 `formatStringC` when `op` has small limb count
/// (`n <= 16`), non-negative decimal scale (`0 <= scale_exp <= 192`), and non-positive binary
/// shift (`-1024 <= shift2 <= 0`, always a multiple of 64 so `den = B^shift_limbs`).
/// Returns `null` when preconditions are not met so caller falls back to `extractDigitsAlloc`.
fn formatDecimalFastC(
    allocator: Allocator,
    str_opt: ?[*]u8,
    expptr: *Exp,
    n_digits_in: usize,
    op: *const MpfStruct,
) Allocator.Error!?[*:0]u8 {
    const n = core.magnitudeLength(op);
    if (n == 0 or n > 16) return null;

    const shift2_128: i128 = (@as(i128, op._mp_exp) - @as(i128, @intCast(n))) * 64;
    if (shift2_128 > 0 or shift2_128 < -1024) return null;
    const shift_limbs: usize = @intCast(-@divExact(shift2_128, 64));

    const b_exp128: i128 = @as(i128, op._mp_exp) * 64 - @as(i128, @clz(op._mp_d.?[n - 1]));
    const log2_10: f64 = comptime @log2(@as(f64, 10.0));
    const exp_est128: i128 = @intFromFloat(@ceil(@as(f64, @floatFromInt(b_exp128)) / log2_10));
    const max_digits_prec: usize = @as(usize, @intFromFloat(@ceil(@as(f64, @floatFromInt(getPrecision(op))) / log2_10))) + 2;
    const target_digits: usize = if (n_digits_in == 0) max_digits_prec else n_digits_in;
    if (target_digits == 0 or target_digits > 256) return null;

    var scale_exp128: i128 = @as(i128, @intCast(target_digits)) - exp_est128;
    if (scale_exp128 < 0 or scale_exp128 > 192) return null;

    var num: [32]Limb = undefined;
    @memcpy(num[0..n], op._mp_d.?[0..n]);
    var num_len: usize = n;

    var rem_exp: usize = @intCast(scale_exp128);
    while (rem_exp > 0) {
        const step: usize = @min(rem_exp, 19);
        const c = limbs_mul.mulLimb(num[0..num_len], num[0..num_len], POW10_U64[step]);
        if (c != 0) {
            if (num_len >= num.len) return null;
            num[num_len] = c;
            num_len += 1;
        }
        rem_exp -= step;
    }

    while (num_len <= shift_limbs) {
        const c = limbs_mul.mulLimb(num[0..num_len], num[0..num_len], 10);
        if (c != 0) {
            if (num_len >= num.len) return null;
            num[num_len] = c;
            num_len += 1;
        }
        scale_exp128 += 1;
    }

    const q_len = num_len - shift_limbs;
    var q_work: [32]Limb = undefined;
    @memcpy(q_work[0..q_len], num[shift_limbs..num_len]);

    var raw_digits: [640]u8 = undefined;
    if (limbs_radix.sizeInBase(q_work[0..q_len], 10) > raw_digits.len) return null;
    var ndigits = try limbs_radix.formatDigits(allocator, &raw_digits, 10, q_work[0..q_len]);

    while (ndigits < target_digits) {
        if (ndigits >= raw_digits.len) return null;
        if (shift_limbs == 0) {
            raw_digits[ndigits] = 0;
        } else {
            raw_digits[ndigits] = @intCast(limbs_mul.mulLimb(num[0..shift_limbs], num[0..shift_limbs], 10));
        }
        ndigits += 1;
        scale_exp128 += 1;
    }

    var round_up = false;
    if (ndigits == target_digits) {
        round_up = (shift_limbs > 0) and ((num[shift_limbs - 1] >> 63) != 0);
    } else {
        const extra_cnt = ndigits - target_digits;
        // For even base 10, floor((r_q * 2^s + rem) * 2 / (10^extra * 2^s)) >= 1 iff first trimmed digit >= 5.
        round_up = raw_digits[target_digits] >= 5;
        ndigits = target_digits;
        scale_exp128 -= @intCast(extra_cnt);
    }

    var out_exp128: i128 = @as(i128, @intCast(ndigits)) - scale_exp128;
    var used_len = ndigits;
    if (round_up and used_len > 0) {
        var idx: usize = used_len;
        var carry: u8 = 1;
        while (idx > 0 and carry > 0) {
            idx -= 1;
            const dv = raw_digits[idx] + carry;
            if (dv >= 10) {
                raw_digits[idx] = 0;
            } else {
                raw_digits[idx] = dv;
                carry = 0;
            }
        }
        if (carry > 0) {
            raw_digits[0] = 1;
            used_len = 1;
            out_exp128 += 1;
        }
    }

    while (used_len > 0 and raw_digits[used_len - 1] == 0) {
        used_len -= 1;
    }

    const neg = core.isNegative(op);
    expptr.* = types.clampCast(Exp, out_exp128);
    const sign_len: usize = @intFromBool(neg);
    const out = str_opt orelse try memory.allocBytes(allocator, sign_len + used_len + 1);
    if (neg) out[0] = '-';
    for (0..used_len) |k| {
        out[sign_len + k] = '0' + raw_digits[k];
    }
    out[sign_len + used_len] = 0;
    return @ptrCast(out);
}

/// Format `op` as NUL-terminated mantissa string (without radix point, writing leading exponent
/// into `*expptr`, empty string `""` and `*expptr = 0` when zero; `mpf_get_str`).
/// Returns `null` without modifying `str_opt` or `expptr` for out-of-range bases (`< -36` or `> 62`).
pub fn formatStringC(
    allocator: Allocator,
    str_opt: ?[*]u8,
    expptr: *Exp,
    base_in: c_int,
    n_digits_in: usize,
    op: *const MpfStruct,
) Allocator.Error!?[*:0]u8 {
    if (base_in < -36 or base_in > 62) return null;

    if (op._mp_size == 0) {
        expptr.* = 0;
        const out = str_opt orelse try memory.allocBytes(allocator, 1);
        out[0] = 0;
        return @ptrCast(out);
    }

    if ((base_in >= -1 and base_in <= 1) or base_in == 10 or base_in == -10) {
        if (try formatDecimalFastC(allocator, str_opt, expptr, n_digits_in, op)) |fast_out| {
            return fast_out;
        }
    }

    const res = try extractDigitsAlloc(allocator, base_in, n_digits_in, op);
    defer allocator.free(res.digits);

    expptr.* = types.clampCast(Exp, res.exp);
    const sign_len: usize = @intFromBool(res.neg);
    const out = str_opt orelse try memory.allocBytes(allocator, sign_len + res.digits.len + 1);
    if (res.neg) out[0] = '-';
    @memcpy(out[sign_len .. sign_len + res.digits.len], res.digits);
    out[sign_len + res.digits.len] = 0;
    return @ptrCast(out);
}

// Public C ABI wrappers

fn c_setDefaultPrec(prec: BitCnt) callconv(.c) void {
    setDefaultPrecision(@intCast(prec));
}
fn c_getDefaultPrec() callconv(.c) BitCnt {
    return types.clampCast(BitCnt, getDefaultPrecision());
}
fn c_init(x: *MpfStruct) callconv(.c) void {
    init(memory.mpAllocator(), x) catch |err| memory.abortOnOom(err);
}
fn c_init2(x: *MpfStruct, prec: BitCnt) callconv(.c) void {
    initPrecision(memory.mpAllocator(), x, @intCast(prec)) catch |err| memory.abortOnOom(err);
}
fn c_clear(x: *MpfStruct) callconv(.c) void {
    clear(memory.mpAllocator(), x);
}
fn c_getPrec(op: *const MpfStruct) callconv(.c) BitCnt {
    return types.clampCast(BitCnt, getPrecision(op));
}
fn c_setPrec(rop: *MpfStruct, prec: BitCnt) callconv(.c) void {
    setPrecision(memory.mpAllocator(), rop, @intCast(prec)) catch |err| memory.abortOnOom(err);
}
fn c_setPrecRaw(rop: *MpfStruct, prec: BitCnt) callconv(.c) void {
    setPrecisionRaw(rop, @intCast(prec));
}
fn c_set(rop: *MpfStruct, op: *const MpfStruct) callconv(.c) void {
    set(rop, op);
}
fn c_setUi(rop: *MpfStruct, op: c_ulong) callconv(.c) void {
    setU64(rop, op);
}
fn c_setSi(rop: *MpfStruct, op: c_long) callconv(.c) void {
    setI64(rop, op);
}
fn c_setD(rop: *MpfStruct, op: f64) callconv(.c) void {
    setFloat64(rop, op);
}
fn c_setZ(rop: *MpfStruct, op: *const MpzStruct) callconv(.c) void {
    setInteger(rop, op);
}
fn c_setQ(rop: *MpfStruct, op: *const MpqStruct) callconv(.c) void {
    setRational(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_setStr(rop: *MpfStruct, str_ptr: [*:0]const u8, base_in: c_int) callconv(.c) c_int {
    const res = parseSlice(memory.mpAllocator(), rop, std.mem.span(str_ptr), base_in) catch |err| memory.abortOnOom(err);
    return if (res == .ok) 0 else -1;
}
fn c_initSet(rop: *MpfStruct, op: *const MpfStruct) callconv(.c) void {
    initSet(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_initSetUi(rop: *MpfStruct, op: c_ulong) callconv(.c) void {
    initSetU64(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_initSetSi(rop: *MpfStruct, op: c_long) callconv(.c) void {
    initSetI64(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_initSetD(rop: *MpfStruct, op: f64) callconv(.c) void {
    initSetFloat64(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_initSetStr(rop: *MpfStruct, str_ptr: [*:0]const u8, base: c_int) callconv(.c) c_int {
    const res = initParseSlice(memory.mpAllocator(), rop, std.mem.span(str_ptr), base) catch |err| memory.abortOnOom(err);
    return if (res == .ok) 0 else -1;
}
fn c_getD2exp(exp_out: *c_long, op: *const MpfStruct) callconv(.c) f64 {
    var e: i64 = 0;
    const m = toFloat64Exponent(&e, op);
    exp_out.* = types.clampCast(c_long, e);
    return m;
}
fn c_getUi(op: *const MpfStruct) callconv(.c) c_ulong {
    return @truncate(getU64(op));
}
fn c_getSi(op: *const MpfStruct) callconv(.c) c_long {
    const lo = getLowLimb(op);
    if (op._mp_size == 0 or op._mp_exp <= 0) return 0;
    if (op._mp_size > 0) {
        return @intCast(lo & @as(Limb, std.math.maxInt(c_long)));
    }
    const max_pos: Limb = @intCast(std.math.maxInt(c_long));
    return -1 - @as(c_long, @intCast((lo -% 1) & max_pos));
}
fn c_getStr(str_opt: ?[*]u8, expptr: *Exp, base_in: c_int, n_digits_in: usize, op: *const MpfStruct) callconv(.c) ?[*:0]u8 {
    return formatStringC(memory.mpAllocator(), str_opt, expptr, base_in, n_digits_in, op) catch |err| memory.abortOnOom(err);
}
fn c_mpzSetF(rop: *MpzStruct, op: *const MpfStruct) callconv(.c) void {
    toIntegerTruncating(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}

/// Export C ABI `mpf_{init*,clear,set*,get*,prec*}` and `mpz_set_f` symbols into the link unit.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpf_set_default_prec", "__gmpf_set_default_prec", c_setDefaultPrec);
    types.exportDual("mpf_get_default_prec", "__gmpf_get_default_prec", c_getDefaultPrec);
    types.exportDual("mpf_init", "__gmpf_init", c_init);
    types.exportDual("mpf_init2", "__gmpf_init2", c_init2);
    types.exportDual("mpf_clear", "__gmpf_clear", c_clear);
    types.exportDual("mpf_get_prec", "__gmpf_get_prec", c_getPrec);
    types.exportDual("mpf_set_prec", "__gmpf_set_prec", c_setPrec);
    types.exportDual("mpf_set_prec_raw", "__gmpf_set_prec_raw", c_setPrecRaw);
    types.exportDual("mpf_swap", "__gmpf_swap", swap);

    types.exportDual("mpf_set", "__gmpf_set", c_set);
    types.exportDual("mpf_set_ui", "__gmpf_set_ui", c_setUi);
    types.exportDual("mpf_set_si", "__gmpf_set_si", c_setSi);
    types.exportDual("mpf_set_d", "__gmpf_set_d", c_setD);
    types.exportDual("mpf_set_z", "__gmpf_set_z", c_setZ);
    types.exportDual("mpf_set_q", "__gmpf_set_q", c_setQ);
    types.exportDual("mpf_set_str", "__gmpf_set_str", c_setStr);

    types.exportDual("mpf_init_set", "__gmpf_init_set", c_initSet);
    types.exportDual("mpf_init_set_ui", "__gmpf_init_set_ui", c_initSetUi);
    types.exportDual("mpf_init_set_si", "__gmpf_init_set_si", c_initSetSi);
    types.exportDual("mpf_init_set_d", "__gmpf_init_set_d", c_initSetD);
    types.exportDual("mpf_init_set_str", "__gmpf_init_set_str", c_initSetStr);

    types.exportDual("mpf_get_d", "__gmpf_get_d", toFloat64);
    types.exportDual("mpf_get_d_2exp", "__gmpf_get_d_2exp", c_getD2exp);
    types.exportDual("mpf_get_ui", "__gmpf_get_ui", c_getUi);
    types.exportDual("mpf_get_si", "__gmpf_get_si", c_getSi);
    types.exportDual("mpf_get_str", "__gmpf_get_str", c_getStr);

    types.exportDual("mpz_set_f", "__gmpz_set_f", c_mpzSetF);
}

test "mpf getDigitsAlloc huge exponents run in bounded precision without OOM" {
    const alloc = std.testing.allocator;
    var f: MpfStruct = undefined;
    try initPrecision(alloc, &f, 128);
    defer clear(alloc, &f);

    // Bounded-precision scaling within 32-bit `mp_exp_t` (`Exp`) limits (both LP64 and LLP64).
    try std.testing.expectEqual(ParseResult.ok, try parseSlice(alloc, &f, "1.23456789e10000000", 10));
    const d_llp1 = try extractDigitsAlloc(alloc, 10, 10, &f);
    defer alloc.free(d_llp1.digits);
    try std.testing.expectEqual(@as(i64, 10_000_001), d_llp1.exp);
    try std.testing.expectEqualStrings("123456789", d_llp1.digits);

    try std.testing.expectEqual(ParseResult.ok, try parseSlice(alloc, &f, "-9.8765e-10000000", 10));
    const d_llp2 = try extractDigitsAlloc(alloc, 10, 8, &f);
    defer alloc.free(d_llp2.digits);
    try std.testing.expect(d_llp2.neg);
    try std.testing.expectEqual(@as(i64, -9_999_999), d_llp2.exp);
    try std.testing.expect(std.mem.startsWith(u8, d_llp2.digits, "98765"));

    try std.testing.expectEqual(ParseResult.ok, try parseSlice(alloc, &f, "y@40000", -36));
    const d_llp3 = try extractDigitsAlloc(alloc, 10, 16, &f);
    defer alloc.free(d_llp3.digits);
    try std.testing.expect(d_llp3.digits.len > 0);
    try std.testing.expect(d_llp3.exp > 10_000_000);

    var c_exp: Exp = 0;
    const c_str = (try formatStringC(alloc, null, &c_exp, 10, 10, &f)).?;
    defer memory.freeBytes(alloc, c_str, std.mem.len(c_str) + 1);
    try std.testing.expect(c_exp > 10_000_000);

    try std.testing.expectEqual(ParseResult.ok, try parseSlice(alloc, &f, "y@z123", -36));
    const d_llp4 = try extractDigitsAlloc(alloc, 10, 16, &f);
    defer alloc.free(d_llp4.digits);
    try std.testing.expect(d_llp4.digits.len > 0);
    try std.testing.expect(d_llp4.exp > 1_000_000);

    // Explicit overflow checks beyond `maxInt(Exp)`.
    try std.testing.expectEqual(ParseResult.exponent_overflow, try parseSlice(alloc, &f, "1e99999999999999999999", 10));
    try std.testing.expectEqual(ParseResult.exponent_overflow, try parseSlice(alloc, &f, "-1e-99999999999999999999", 10));

    if (@bitSizeOf(Exp) >= 64) {
        try std.testing.expectEqual(ParseResult.ok, try parseSlice(alloc, &f, "1.23456789e1000000000000", 10));
        const d1 = try extractDigitsAlloc(alloc, 10, 10, &f);
        defer alloc.free(d1.digits);
        try std.testing.expectEqual(@as(i64, 1_000_000_000_001), d1.exp);
        try std.testing.expectEqualStrings("123456789", d1.digits);

        try std.testing.expectEqual(ParseResult.ok, try parseSlice(alloc, &f, "-9.8765e-1000000000000", 10));
        const d2 = try extractDigitsAlloc(alloc, 10, 8, &f);
        defer alloc.free(d2.digits);
        try std.testing.expect(d2.neg);
        try std.testing.expectEqual(@as(i64, -999_999_999_999), d2.exp);
        try std.testing.expect(std.mem.startsWith(u8, d2.digits, "98765"));

        try std.testing.expectEqual(ParseResult.ok, try parseSlice(alloc, &f, "y@y5E9e0bF", -36));
        const d3 = try extractDigitsAlloc(alloc, 10, 16, &f);
        defer alloc.free(d3.digits);
        try std.testing.expect(d3.digits.len > 0);
        try std.testing.expect(d3.exp > 1_000_000_000_000);
    } else {
        try std.testing.expectEqual(ParseResult.exponent_overflow, try parseSlice(alloc, &f, "1.23456789e1000000000000", 10));
        try std.testing.expectEqual(ParseResult.exponent_overflow, try parseSlice(alloc, &f, "-9.8765e-1000000000000", 10));
        try std.testing.expectEqual(ParseResult.exponent_overflow, try parseSlice(alloc, &f, "y@y5E9e0bF", -36));
        try std.testing.expectEqual(ParseResult.exponent_overflow, try parseSlice(alloc, &f, "1e2147483648", 10));
        try std.testing.expectEqual(ParseResult.exponent_overflow, try parseSlice(alloc, &f, "-1e-2147483649", 10));

        // Ensure C ABI wrappers never panic on `i32` `@intCast` when limb exponent pushes bit/base exp past `maxInt(i32)`.
        setU64(&f, 1);
        try arith.mul2Exp(alloc, &f, &f, 3_000_000_000);
        var exp_d2: c_long = 0;
        _ = c_getD2exp(&exp_d2, &f);
        try std.testing.expectEqual(std.math.maxInt(c_long), exp_d2);
        var exp_b2: Exp = 0;
        const s_b2 = (try formatStringC(alloc, null, &exp_b2, 2, 8, &f)).?;
        defer memory.freeBytes(alloc, s_b2, std.mem.len(s_b2) + 1);
        try std.testing.expectEqual(std.math.maxInt(Exp), exp_b2);
    }
}

test "mpf types.clampCast saturates out-of-range values without panic" {
    try std.testing.expectEqual(@as(i32, std.math.maxInt(i32)), types.clampCast(i32, @as(i64, 3_000_000_000)));
    try std.testing.expectEqual(@as(i32, std.math.minInt(i32)), types.clampCast(i32, @as(i64, -3_000_000_000)));
    try std.testing.expectEqual(@as(i32, -42), types.clampCast(i32, @as(i64, -42)));
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), types.clampCast(u32, @as(u64, 5_000_000_000)));
}

test "mpf getDigitsAlloc power-of-2 vs power-of-10 boundaries, odd bases, and overflow guards" {
    const alloc = std.testing.allocator;
    var f: MpfStruct = undefined;
    try initPrecision(alloc, &f, 256);
    defer clear(alloc, &f);

    const exact_cases = [_]struct {
        val: f64,
        base: c_int,
        n_digits: usize,
        digits: []const u8,
        exp: i64,
    }{
        .{ .val = 512.0, .base = 10, .n_digits = 1, .digits = "5", .exp = 3 },
        .{ .val = 512.0, .base = 10, .n_digits = 3, .digits = "512", .exp = 3 },
        .{ .val = 512.0, .base = 10, .n_digits = 0, .digits = "512", .exp = 3 },
        .{ .val = 8.0, .base = 10, .n_digits = 1, .digits = "8", .exp = 1 },
        .{ .val = 9.0, .base = 10, .n_digits = 1, .digits = "9", .exp = 1 },
        .{ .val = 65536.0, .base = 10, .n_digits = 1, .digits = "7", .exp = 5 },
        .{ .val = 65536.0, .base = 10, .n_digits = 5, .digits = "65536", .exp = 5 },
        .{ .val = 0.0625, .base = 10, .n_digits = 1, .digits = "6", .exp = -1 },
        .{ .val = 0.0625, .base = 10, .n_digits = 4, .digits = "625", .exp = -1 },
        .{ .val = 1.5, .base = 3, .n_digits = 3, .digits = "112", .exp = 1 },
        .{ .val = 512.0, .base = -16, .n_digits = 2, .digits = "2", .exp = 3 },
    };
    for (exact_cases) |tc| {
        setFloat64(&f, tc.val);
        const r = try extractDigitsAlloc(alloc, tc.base, tc.n_digits, &f);
        defer alloc.free(r.digits);
        try std.testing.expectEqualStrings(tc.digits, r.digits);
        try std.testing.expectEqual(tc.exp, r.exp);
    }

    // Bounded-precision single rounding without +0.5 double-rounding
    try std.testing.expectEqual(ParseResult.ok, try parseSlice(alloc, &f, "1.4946e10000", 10));
    const dr1 = try extractDigitsAlloc(alloc, 10, 3, &f);
    defer alloc.free(dr1.digits);
    try std.testing.expectEqualStrings("149", dr1.digits);
    try std.testing.expectEqual(@as(i64, 10001), dr1.exp);

    try std.testing.expectEqual(ParseResult.ok, try parseSlice(alloc, &f, "1.446e10000", 10));
    const dr2 = try extractDigitsAlloc(alloc, 10, 2, &f);
    defer alloc.free(dr2.digits);
    try std.testing.expectEqualStrings("14", dr2.digits);

    // Signed INT_MIN base must return invalid_base without UB
    try std.testing.expectEqual(ParseResult.invalid_base, try parseSlice(alloc, &f, "1.5", std.math.minInt(c_int)));

    // Extreme _mp_exp in getD2expI64 / c_getD2exp must saturate safely without multiplication overflow
    var huge_e: i64 = 0;
    const ro_limb = [_]Limb{1};
    const huge_f = MpfStruct{ ._mp_prec = 2, ._mp_size = 1, ._mp_exp = std.math.maxInt(types.Exponent), ._mp_d = @constCast(&ro_limb) };
    _ = toFloat64Exponent(&huge_e, &huge_f);
    if (@bitSizeOf(types.Exponent) >= 64) {
        try std.testing.expectEqual(std.math.maxInt(i64), huge_e);
    } else {
        const expected_e: i64 = @as(i64, std.math.maxInt(types.Exponent)) * 64 - 63;
        try std.testing.expectEqual(expected_e, huge_e);
    }
    var c_huge_e: types.Exponent = 0;
    _ = c_getD2exp(&c_huge_e, &huge_f);
    try std.testing.expectEqual(std.math.maxInt(types.Exponent), c_huge_e);
}

test "formatDecimalFastC matches extractDigitsAlloc across rounding, carry-out, and edge cases" {
    const alloc = std.testing.allocator;
    var f: MpfStruct = undefined;
    try initPrecision(alloc, &f, 256);
    defer clear(alloc, &f);

    const cases = [_]struct { s: []const u8, nd: usize }{
        .{ .s = "0.9999999999999999999999999999999999999999999999999", .nd = 10 }, // carry overflow -> "1", exp+1
        .{ .s = "-9.99999999999999999999999999999", .nd = 6 }, // negative carry overflow
        .{ .s = "123456789012345678901234567890.125", .nd = 0 }, // full precision
        .{ .s = "8.0", .nd = 1 }, // [8,10) boundary
        .{ .s = "512.0", .nd = 2 }, // [512,1000) boundary
        .{ .s = "65536.0", .nd = 4 }, // [65536,100000) boundary
        .{ .s = "0.00000000000000000000123456789", .nd = 8 }, // scale_exp > 19
        .{ .s = "42", .nd = 5 }, // shift_limbs == 0, ndigits < target_digits
        .{ .s = "0.3333333333333333333333333333333333333333333333333333333333333333", .nd = 60 },
    };
    var stack_buf: [512]u8 = undefined;
    for (cases) |tc| {
        try std.testing.expectEqual(ParseResult.ok, try parseSlice(alloc, &f, tc.s, 10));
        const ref = try extractDigitsAlloc(alloc, 10, tc.nd, &f);
        defer alloc.free(ref.digits);

        var exp_stack: Exp = 0;
        const c_stack = (try formatStringC(alloc, &stack_buf, &exp_stack, 10, tc.nd, &f)).?;
        const s_stack = std.mem.span(c_stack);
        try std.testing.expectEqual(types.clampCast(Exp, ref.exp), exp_stack);
        if (ref.neg) {
            try std.testing.expectEqual(@as(u8, '-'), s_stack[0]);
            try std.testing.expectEqualStrings(ref.digits, s_stack[1..]);
        } else {
            try std.testing.expectEqualStrings(ref.digits, s_stack);
        }

        // Also exercise str_opt == null heap-alloc return path of formatDecimalFastC
        var exp_heap: Exp = 0;
        const c_heap = (try formatStringC(alloc, null, &exp_heap, 0, tc.nd, &f)).?;
        defer memory.freeBytes(alloc, c_heap, std.mem.len(c_heap) + 1);
        try std.testing.expectEqual(exp_stack, exp_heap);
        try std.testing.expectEqualStrings(s_stack, std.mem.span(c_heap));
    }
}

test "formatStringC base validation and toFloat64 minInt(Exp) safety" {
    const alloc = std.testing.allocator;
    var f: MpfStruct = undefined;
    try initPrecision(alloc, &f, 128);
    defer clear(alloc, &f);
    setFloat64(&f, 1234.5);

    // Invalid bases (< -36 or > 62) must return null without modifying buffer or expptr.
    const invalid_bases = [_]c_int{ std.math.minInt(c_int), -62, -37, 63, 100, std.math.maxInt(c_int) };
    for (invalid_bases) |bad_base| {
        var buf: [32]u8 = undefined;
        @memset(&buf, 'X');
        var exp_out: Exp = 777;
        const res = try formatStringC(alloc, &buf, &exp_out, bad_base, 10, &f);
        try std.testing.expect(res == null);
        try std.testing.expectEqual(@as(Exp, 777), exp_out);
        try std.testing.expectEqual(@as(u8, 'X'), buf[0]);
    }

    // Bases -1, 0, 1 all format in base 10.
    for ([_]c_int{ -1, 0, 1 }) |b10| {
        var buf: [32]u8 = undefined;
        var exp_out: Exp = 0;
        const res = (try formatStringC(alloc, &buf, &exp_out, b10, 5, &f)).?;
        try std.testing.expectEqual(@as(Exp, 4), exp_out);
        try std.testing.expectEqualStrings("12345", std.mem.span(res));
    }

    // Valid extreme bases -36 and 62 succeed.
    {
        var buf: [64]u8 = undefined;
        var exp_out: Exp = 0;
        const r36 = (try formatStringC(alloc, &buf, &exp_out, -36, 4, &f)).?;
        try std.testing.expect(std.mem.len(r36) > 0);
        const r62 = (try formatStringC(alloc, &buf, &exp_out, 62, 4, &f)).?;
        try std.testing.expect(std.mem.len(r62) > 0);
    }

    // toFloat64 on minInt(Exp) must underflow cleanly to +-0.0 without i64 subtraction overflow.
    const ro_limb = [_]Limb{1};
    const tiny_pos = MpfStruct{ ._mp_prec = 2, ._mp_size = 1, ._mp_exp = std.math.minInt(types.Exponent), ._mp_d = @constCast(&ro_limb) };
    const tiny_neg = MpfStruct{ ._mp_prec = 2, ._mp_size = -1, ._mp_exp = std.math.minInt(types.Exponent), ._mp_d = @constCast(&ro_limb) };
    try std.testing.expectEqual(@as(f64, 0.0), toFloat64(&tiny_pos));
    try std.testing.expectEqual(@as(f64, -0.0), toFloat64(&tiny_neg));
    try std.testing.expect(!std.math.isInf(toFloat64(&tiny_pos)));
    try std.testing.expect(!std.math.isInf(toFloat64(&tiny_neg)));
}
