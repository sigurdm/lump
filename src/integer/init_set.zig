// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-precision integer (`mpz_t`) lifecycle, assignments, IEEE 754 `f64` and C-integer
//! conversions, base-`2..62` string formatting/parsing, predicates, and low-level `mpz_limbs_*` views.
//!
//! Conforms to the public GNU MP manual and IEEE 754-2008/2019 binary64 layout;
//! downstream-interoperability shim `_mpz_realloc` (`mpz_realloc`) is governed by `CLEANROOM.md`.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const limbs_radix = @import("../limbs/radix_conversion.zig");
const core = @import("core.zig");

const Limb = types.Limb;
const Size = types.Size;
const BitCnt = types.BitCount;
const MpzStruct = types.MpzStruct;

/// Shared non-null read sentinel returned by `limbsRead` when `_mp_d == null` (`x == 0` lazy init).
var dummy_zero_limb: Limb = 0;

/// Outcome of `setSlice` string parsing (`invalid_base` or `invalid_syntax` maps to `-1` in C).
pub const ParseResult = enum {
    ok,
    invalid_base,
    invalid_syntax,
};

/// Lazy-initialize `x = 0` with no heap allocation (`mpz_init`).
pub fn init(x: *MpzStruct) void {
    core.initEmpty(x);
}

/// Initialize `x = 0` with preallocated capacity for at least `n` bits (`mpz_init2`).
pub fn initCapacity(allocator: memory.Allocator, x: *MpzStruct, n: usize) memory.Allocator.Error!void {
    core.initEmpty(x);
    if (n > 0) {
        const limbs = types.bitsToLimbs(n);
        _ = try core.ensureAllocation(allocator, x, limbs);
    }
}

/// Free `x` limb storage and reset to empty (`mpz_clear`).
pub fn clear(allocator: memory.Allocator, x: *MpzStruct) void {
    core.clear(allocator, x);
}

/// Resize `x` to hold at least `n` bits (`mpz_realloc2`): preserves existing value iff
/// `absSize(x) <= ceil(n / 64)`, otherwise resets `x` to `0` per the public GNU MP manual.
pub fn reallocateBits(allocator: memory.Allocator, x: *MpzStruct, n: usize) memory.Allocator.Error!void {
    const needed: usize = if (n == 0) 1 else types.bitsToLimbs(n);
    if (needed > std.math.maxInt(c_int)) return error.OutOfMemory;
    const old_alloc: usize = if (x._mp_alloc > 0) @intCast(x._mp_alloc) else 0;
    if (needed == old_alloc and old_alloc > 0) return;

    const cur = core.magnitudeLength(x);
    const keep_cur = cur <= needed;
    if (old_alloc == 0) {
        const mem = try memory.allocLimbs(allocator, needed);
        if (keep_cur and cur > 0 and x._mp_d != null) {
            @memcpy(mem[0..cur], x._mp_d.?[0..cur]);
        }
        x._mp_alloc = @intCast(needed);
        x._mp_d = mem.ptr;
    } else {
        const new_slice = try memory.reallocLimbs(allocator, x._mp_d.?[0..old_alloc], needed);
        x._mp_alloc = @intCast(needed);
        x._mp_d = new_slice.ptr;
    }
    if (!keep_cur) {
        x._mp_size = 0;
    }
}

/// Governed downstream-interoperability C-ABI limb reallocation (`_mpz_realloc`, `CLEANROOM.md`):
/// ensures `max(1, new_alloc)` limbs; resets `x = 0` if `absSize(x)` exceeds `needed`. Returns `_mp_d`.
pub fn reallocateLimbs(allocator: memory.Allocator, x: *MpzStruct, new_alloc: usize) memory.Allocator.Error!?*anyopaque {
    const needed: usize = if (new_alloc == 0) 1 else new_alloc;
    if (needed > std.math.maxInt(c_int)) return error.OutOfMemory;
    const cur = core.magnitudeLength(x);
    const keep_cur = cur <= needed;
    const old_alloc: usize = if (x._mp_alloc > 0) @intCast(x._mp_alloc) else 0;
    if (old_alloc == 0) {
        const mem = try memory.allocLimbs(allocator, needed);
        if (keep_cur and cur > 0 and x._mp_d != null) {
            @memcpy(mem[0..cur], x._mp_d.?[0..cur]);
        }
        x._mp_alloc = @intCast(needed);
        x._mp_d = mem.ptr;
        if (!keep_cur) x._mp_size = 0;
        return mem.ptr;
    }
    if (needed != old_alloc) {
        const new_slice = try memory.reallocLimbs(allocator, x._mp_d.?[0..old_alloc], needed);
        x._mp_alloc = @intCast(needed);
        x._mp_d = new_slice.ptr;
        if (!keep_cur) x._mp_size = 0;
        return new_slice.ptr;
    }
    return x._mp_d.?;
}

/// Initialize read-only view `x` referencing caller-owned limbs `xp[0..|xs|]` (`mpz_roinit_n`).
/// Marks `_mp_alloc = 0` so `x` can be passed as an `mpz_srcptr` without heap allocation
/// and must not be `mpz_clear`-ed unless later promoted by a mutating operation.
pub fn initReadOnlyLimbs(x: *MpzStruct, xp: ?[*]const Limb, xs: Size) *const MpzStruct {
    x._mp_alloc = 0;
    if (xs == 0 or xp == null) {
        x._mp_size = 0;
        x._mp_d = null;
        return x;
    }
    const neg = xs < 0;
    const raw_len: usize = @intCast(@abs(xs));
    const n = core.normalizeLength(xp.?[0..raw_len]);
    if (n > std.math.maxInt(c_int)) @panic("mpz_roinit_n: limb count overflows c_int");
    const sn: c_int = @intCast(n);
    x._mp_size = if (n == 0) 0 else (if (neg) -sn else sn);
    x._mp_d = @constCast(xp);
    return x;
}

/// Batch-initialize `array_size` elements with `fixed_num_bits` capacity (`mpz_array_init`),
/// freeing previously initialized elements if a later element hits OOM.
pub fn initArray(allocator: memory.Allocator, arr: [*]MpzStruct, array_size: Size, fixed_num_bits: Size) memory.Allocator.Error!void {
    const count: usize = @intCast(@max(@as(Size, 0), array_size));
    const bits: usize = @intCast(@max(@as(Size, 0), fixed_num_bits));
    var initialized: usize = 0;
    errdefer {
        for (0..initialized) |j| {
            clear(allocator, &arr[j]);
        }
    }
    for (0..count) |i| {
        try initCapacity(allocator, &arr[i], bits);
        initialized += 1;
    }
}

/// Copy value of `op` into `rop` (`mpz_set`), no-op on self-assignment.
pub fn set(allocator: memory.Allocator, rop: *MpzStruct, op: *const MpzStruct) memory.Allocator.Error!void {
    if (rop == op) return;
    try core.setMagnitude(allocator, rop, core.limbsConst(op), core.isNegative(op));
}

/// Assign unsigned 64-bit integer `op` to `rop`.
pub fn setU64(allocator: memory.Allocator, rop: *MpzStruct, op: u64) memory.Allocator.Error!void {
    if (op == 0) {
        rop._mp_size = 0;
        return;
    }
    const d = try core.ensureAllocation(allocator, rop, 1);
    d[0] = op;
    rop._mp_size = 1;
}

/// Assign signed 64-bit integer `op` to `rop` (`@abs(op)` safely handles `minInt(i64)`).
pub fn setI64(allocator: memory.Allocator, rop: *MpzStruct, op: i64) memory.Allocator.Error!void {
    if (op == 0) {
        rop._mp_size = 0;
        return;
    }
    const d = try core.ensureAllocation(allocator, rop, 1);
    d[0] = @abs(op);
    rop._mp_size = if (op < 0) -1 else 1;
}

/// Assign truncated integer part of IEEE 754 binary64 `op` toward zero (`mpz_set_d`).
/// Sets `rop = 0` for `NaN`, `Inf`, or `|op| < 1.0` (matches GMP contract for non-finite inputs);
/// otherwise places the 53-bit significand `((1 << 52) | mant) << (e - 52)` across 1–2 limbs.
pub fn setFloat64(allocator: memory.Allocator, rop: *MpzStruct, op: f64) memory.Allocator.Error!void {
    const bits: u64 = @bitCast(op);
    const neg = (bits >> 63) != 0;
    const exp_raw: i32 = @intCast((bits >> 52) & 0x7ff);
    const mant: u64 = bits & ((@as(u64, 1) << 52) - 1);

    if (exp_raw == 0x7ff or exp_raw < 1023) {
        rop._mp_size = 0;
        return;
    }

    const e: usize = @intCast(exp_raw - 1023);
    const sig: u64 = (@as(u64, 1) << 52) | mant;

    if (e <= 52) {
        const val = sig >> @intCast(52 - e);
        const d = try core.ensureAllocation(allocator, rop, 1);
        d[0] = val;
        rop._mp_size = if (neg) -1 else 1;
        return;
    }

    const shift = e - 52;
    const limb_shift = shift / 64;
    const bit_shift: u6 = @intCast(shift % 64);
    const total_limbs = limb_shift + 2;
    const d = try core.ensureAllocation(allocator, rop, total_limbs);
    @memset(d[0..limb_shift], 0);
    if (bit_shift == 0) {
        d[limb_shift] = sig;
        d[limb_shift + 1] = 0;
    } else {
        d[limb_shift] = sig << bit_shift;
        d[limb_shift + 1] = sig >> @intCast(64 - @as(u7, bit_shift));
    }
    core.normalize(rop, total_limbs, neg);
}

fn isSpace(ch: u8) bool {
    return ch == ' ' or ch == '\t' or ch == '\n' or ch == '\r' or ch == '\x0b' or ch == '\x0c';
}

/// Decode ASCII digit for base `2..=62`: bases `<= 36` are case-insensitive; bases `37..=62`
/// map `'0'..'9' -> 0..9`, `'A'..'Z' -> 10..35`, `'a'..'z' -> 36..61` per the public GNU MP manual.
fn decodeDigit(ch: u8, base: c_int) ?u8 {
    if (base <= 36) {
        const val: u8 = switch (ch) {
            '0'...'9' => ch - '0',
            'a'...'z' => ch - 'a' + 10,
            'A'...'Z' => ch - 'A' + 10,
            else => return null,
        };
        return if (val < base) val else null;
    } else {
        const val: u8 = switch (ch) {
            '0'...'9' => ch - '0',
            'A'...'Z' => ch - 'A' + 10,
            'a'...'z' => ch - 'a' + 36,
            else => return null,
        };
        return if (val < base) val else null;
    }
}

/// Parse ASCII slice `s` in `base_in` (`0` or `2..=62`) into `rop` (`mpz_set_str` core).
/// Skips leading/embedded ASCII whitespace and optional unary `'-'` (rejects unary `'+'`).
/// When `base_in == 0`, detects `0x`/`0X` (base 16), `0b`/`0B` (base 2), leading `0` (base 8),
/// or base 10; note bare prefix `"0x"` / `"-0b"` parses as `0` (`saw_prefix == true`).
pub fn parseSlice(allocator: memory.Allocator, rop: *MpzStruct, s: []const u8, base_in: c_int) memory.Allocator.Error!ParseResult {
    if (base_in != 0 and (base_in < 2 or base_in > 62)) return .invalid_base;

    var i: usize = 0;
    while (i < s.len and isSpace(s[i])) : (i += 1) {}
    if (i == s.len) return .invalid_syntax;

    var neg = false;
    if (s[i] == '-') {
        neg = true;
        i += 1;
    }
    while (i < s.len and isSpace(s[i])) : (i += 1) {}

    var base = base_in;
    var saw_prefix = false;
    if (base == 0) {
        if (i < s.len and s[i] == '0') {
            if (i + 1 < s.len and (s[i + 1] == 'x' or s[i + 1] == 'X')) {
                base = 16;
                i += 2;
                saw_prefix = true;
            } else if (i + 1 < s.len and (s[i + 1] == 'b' or s[i + 1] == 'B')) {
                base = 2;
                i += 2;
                saw_prefix = true;
            } else {
                base = 8;
            }
        } else {
            base = 10;
        }
    }

    var stack_digits: [512]u8 = undefined;
    var heap_digits: ?[*]u8 = null;
    var heap_cap: usize = 0;
    defer if (heap_digits) |hp| memory.freeBytes(allocator, hp, heap_cap);

    var digits: [*]u8 = &stack_digits;
    var cap: usize = stack_digits.len;
    var count: usize = 0;

    while (i < s.len) : (i += 1) {
        const ch = s[i];
        if (isSpace(ch)) continue;
        const d = decodeDigit(ch, base) orelse return .invalid_syntax;
        if (count == cap) {
            const new_cap = cap * 2;
            const new_buf = try memory.allocBytes(allocator, new_cap);
            @memcpy(new_buf[0..count], digits[0..count]);
            if (heap_digits) |hp| memory.freeBytes(allocator, hp, heap_cap);
            heap_digits = new_buf;
            heap_cap = new_cap;
            digits = new_buf;
            cap = new_cap;
        }
        digits[count] = d;
        count += 1;
    }

    if (count == 0) {
        if (saw_prefix) {
            rop._mp_size = 0;
            return .ok;
        }
        return .invalid_syntax;
    }

    const bits_est: usize = @as(usize, @intFromFloat(@ceil(@as(f64, @floatFromInt(count)) * @log2(@as(f64, @floatFromInt(base)))))) + 1;
    const limbs_est = types.bitsToLimbs(bits_est) + 1;
    var sc: memory.ScratchBuffer(128) = .init(allocator);
    defer sc.deinit();
    const tmp_limbs = try sc.slice(limbs_est);
    const rn = try limbs_radix.parseDigits(allocator, tmp_limbs.ptr, digits, count, base);
    try core.setMagnitude(allocator, rop, tmp_limbs[0..rn], neg);
    return .ok;
}

/// Swap the metadata/pointers of `a` and `b` in $O(1)$ (`mpz_swap`).
pub fn swap(a: *MpzStruct, b: *MpzStruct) void {
    const tmp = a.*;
    a.* = b.*;
    b.* = tmp;
}

/// Combined init + set (`mpz_init_set`), cleaning up on error.
pub fn initSet(allocator: memory.Allocator, rop: *MpzStruct, op: *const MpzStruct) memory.Allocator.Error!void {
    init(rop);
    errdefer clear(allocator, rop);
    try set(allocator, rop, op);
}

/// Combined init + set unsigned 64-bit integer.
pub fn initSetU64(allocator: memory.Allocator, rop: *MpzStruct, op: u64) memory.Allocator.Error!void {
    init(rop);
    errdefer clear(allocator, rop);
    try setU64(allocator, rop, op);
}

/// Combined init + set signed 64-bit integer.
pub fn initSetI64(allocator: memory.Allocator, rop: *MpzStruct, op: i64) memory.Allocator.Error!void {
    init(rop);
    errdefer clear(allocator, rop);
    try setI64(allocator, rop, op);
}

/// Combined init + set IEEE 754 `f64` (`mpz_init_set_d`).
pub fn initSetFloat64(allocator: memory.Allocator, rop: *MpzStruct, op: f64) memory.Allocator.Error!void {
    init(rop);
    errdefer clear(allocator, rop);
    try setFloat64(allocator, rop, op);
}

/// Return least-significant 64 bits `|op| mod 2^64` (`0` when `op == 0`).
pub fn getU64(op: *const MpzStruct) u64 {
    if (op._mp_size == 0) return 0;
    return op._mp_d.?[0];
}

/// Return `i64` preserving sign and low 63 bits of magnitude (`mpz_get_si` semantics scaled
/// to `i64`): for `op < 0`, `-1 - ((lo -% 1) & maxInt(i64))` maps `minInt(i64)` exact magnitude
/// `2^63` -> `-(2^63)` and general negatives `lo` -> `-((lo & max_pos) or two's-complement mod 2^63)`.
pub fn getI64(op: *const MpzStruct) i64 {
    if (op._mp_size == 0) return 0;
    const lo = op._mp_d.?[0];
    if (op._mp_size > 0) {
        return @intCast(lo & @as(Limb, std.math.maxInt(i64)));
    }
    const max_pos: Limb = @intCast(std.math.maxInt(i64));
    return -1 - @as(i64, @intCast((lo -% 1) & max_pos));
}

/// Return `|op| mod 2^bits(c_ulong)` (`mpz_get_ui`; truncates to 32-bit on LLP64 Windows).
pub fn getUnsignedLong(op: *const MpzStruct) c_ulong {
    return @truncate(getU64(op));
}

/// Return `c_long` preserving sign and low `bits(c_long) - 1` bits (`mpz_get_si`).
pub fn getSignedLong(op: *const MpzStruct) c_long {
    if (op._mp_size == 0) return 0;
    const lo = op._mp_d.?[0];
    if (op._mp_size > 0) {
        return @intCast(lo & @as(Limb, std.math.maxInt(c_long)));
    }
    const max_pos: Limb = @intCast(std.math.maxInt(c_long));
    return -1 - @as(c_long, @intCast((lo -% 1) & max_pos));
}

/// Extract the top 53 bits of `|op|` (left-aligned with bit 52 set) and total bit length `bl`.
fn top53Bits(op: *const MpzStruct) struct { mant53: u64, bl: usize } {
    const n = core.magnitudeLength(op);
    const d = op._mp_d.?;
    const top_bits: usize = 64 - @as(usize, @clz(d[n - 1]));
    const bl = (n - 1) * 64 + top_bits;
    var mant53: u64 = undefined;
    if (bl <= 53) {
        mant53 = d[0] << @intCast(53 - bl);
    } else if (top_bits >= 53) {
        mant53 = d[n - 1] >> @intCast(top_bits - 53);
    } else {
        const need: u6 = @intCast(53 - top_bits);
        mant53 = (d[n - 1] << need) | (d[n - 2] >> @intCast(64 - @as(u7, need)));
    }
    return .{ .mant53 = mant53, .bl = bl };
}

/// Convert `op` to normalized binary64 `d` and base-2 exponent `*exp_out` (`mpz_get_d_2exp`).
/// Satisfies `op ~= d * 2^exp_out` with `0.5 <= |d| < 1.0` (IEEE-754 biased exponent `1022`),
/// truncated toward zero to 53 bits (or `(0.0, 0)` when `op == 0`).
pub fn toFloat64Exponent(exp_out: *i64, op: *const MpzStruct) f64 {
    if (op._mp_size == 0) {
        exp_out.* = 0;
        return 0.0;
    }
    const info = top53Bits(op);
    exp_out.* = @intCast(info.bl);
    const sign_bit: u64 = if (op._mp_size < 0) (@as(u64, 1) << 63) else 0;
    const biased_exp: u64 = 1022;
    const frac: u64 = info.mant53 & ((@as(u64, 1) << 52) - 1);
    return @bitCast(sign_bit | (biased_exp << 52) | frac);
}

/// Convert `op` to IEEE 754 `f64` truncated toward zero (`mpz_get_d`); returns `+/-inf` when
/// `bitLen(|op|) - 1 > 1023`.
pub fn toFloat64(op: *const MpzStruct) f64 {
    if (op._mp_size == 0) return 0.0;
    const info = top53Bits(op);
    const sign_bit: u64 = if (op._mp_size < 0) (@as(u64, 1) << 63) else 0;
    const unbiased = info.bl - 1;
    if (unbiased > 1023) {
        return @bitCast(sign_bit | (@as(u64, 0x7ff) << 52));
    }
    const biased_exp: u64 = 1023 + unbiased;
    const frac: u64 = info.mant53 & ((@as(u64, 1) << 52) - 1);
    return @bitCast(sign_bit | (biased_exp << 52) | frac);
}

/// Map raw digit value `d in 0..|base|-1` to ASCII according to the public GNU MP manual.
fn encodeDigit(d: u8, abs_base: c_int, upper: bool) u8 {
    if (abs_base <= 36) {
        if (d < 10) return '0' + d;
        return (if (upper) @as(u8, 'A') else @as(u8, 'a')) + (d - 10);
    }
    if (d < 10) return '0' + d;
    if (d < 36) return 'A' + (d - 10);
    return 'a' + (d - 36);
}

/// Format `op` into ASCII digits in `base_in` (`0` treated as `10`, negative `base_in in -36..-2`
/// selects uppercase `'A'..'Z'`, `base_in in 37..=62` distinguishes `'A'..'Z'` and `'a'..'z'`).
/// Copies `op`'s limbs into temporary scratch first because `mpn_str.getStr` overwrites its
/// limb buffer during non-power-of-two base conversions.
fn formatInternal(
    allocator: memory.Allocator,
    str_opt: ?[*]u8,
    comptime with_nul: bool,
    base_in: c_int,
    op: *const MpzStruct,
) memory.Allocator.Error![]u8 {
    const base = if (base_in == 0) @as(c_int, 10) else base_in;
    const upper = base < 0;
    const abs_base_u: u32 = @abs(base);
    const valid_base = if (upper) (abs_base_u >= 2 and abs_base_u <= 36) else (abs_base_u >= 2 and abs_base_u <= 62);
    const abs_base: c_int = if (valid_base) @intCast(abs_base_u) else 10;

    const extra: usize = @intFromBool(with_nul);
    if (op._mp_size == 0) {
        const out = str_opt orelse try memory.allocBytes(allocator, 1 + extra);
        out[0] = '0';
        if (with_nul) out[1] = 0;
        return out[0..1];
    }

    const neg = op._mp_size < 0;
    const n = core.magnitudeLength(op);
    var limb_scratch: memory.ScratchBuffer(64) = .init(allocator);
    defer limb_scratch.deinit();
    const copy_limbs = try limb_scratch.slice(n);
    @memcpy(copy_limbs, op._mp_d.?[0..n]);

    const est = limbs_radix.sizeInBase(copy_limbs, abs_base);
    var stack_raw: [512]u8 = undefined;
    var heap_raw: ?[*]u8 = null;
    defer if (heap_raw) |hr| memory.freeBytes(allocator, hr, est);

    const raw_buf: [*]u8 = if (est <= stack_raw.len) &stack_raw else blk: {
        const hb = try memory.allocBytes(allocator, est);
        heap_raw = hb;
        break :blk hb;
    };

    const ndigits = try limbs_radix.formatDigits(allocator, raw_buf, abs_base, copy_limbs);
    const sign_len: usize = @intFromBool(neg);
    const total_len = sign_len + ndigits;
    const out = str_opt orelse try memory.allocBytes(allocator, total_len + extra);

    if (neg) out[0] = '-';
    for (0..ndigits) |k| {
        out[sign_len + k] = encodeDigit(raw_buf[k], abs_base, upper);
    }
    if (with_nul) out[total_len] = 0;
    return out[0..total_len];
}

/// Allocate and return an ASCII digit slice for `op` in `base_in` (without NUL terminator).
pub fn formatStringAlloc(allocator: memory.Allocator, base_in: c_int, op: *const MpzStruct) memory.Allocator.Error![]u8 {
    return formatInternal(allocator, null, false, base_in, op);
}

/// Format `op` as a NUL-terminated C string into caller buffer `str_opt` or heap allocation (`mpz_get_str`).
pub fn formatStringC(allocator: memory.Allocator, str_opt: ?[*]u8, base_in: c_int, op: *const MpzStruct) memory.Allocator.Error![*:0]u8 {
    const slice = try formatInternal(allocator, str_opt, true, base_in, op);
    return @ptrCast(slice.ptr);
}

/// Return `1` iff `0 <= op <= maxInt(c_ulong)` (`mpz_fits_ulong_p`).
pub fn fitsUnsignedLong(op: *const MpzStruct) c_int {
    if (op._mp_size < 0 or op._mp_size > 1) return 0;
    if (op._mp_size == 0) return 1;
    return @intFromBool(op._mp_d.?[0] <= std.math.maxInt(c_ulong));
}

/// Return `1` iff `minInt(c_long) <= op <= maxInt(c_long)` (`mpz_fits_slong_p`).
pub fn fitsSignedLong(op: *const MpzStruct) c_int {
    const s = op._mp_size;
    if (s == 0) return 1;
    if (s == 1) return @intFromBool(op._mp_d.?[0] <= @as(Limb, std.math.maxInt(c_long)));
    if (s == -1) return @intFromBool(op._mp_d.?[0] <= (@as(Limb, std.math.maxInt(c_long)) + 1));
    return 0;
}

/// Return `1` iff `0 <= op <= maxInt(c_uint)` (`mpz_fits_uint_p`).
pub fn fitsUnsignedInt(op: *const MpzStruct) c_int {
    if (op._mp_size < 0 or op._mp_size > 1) return 0;
    if (op._mp_size == 0) return 1;
    return @intFromBool(op._mp_d.?[0] <= std.math.maxInt(c_uint));
}

/// Return `1` iff `minInt(c_int) <= op <= maxInt(c_int)` (`mpz_fits_sint_p`).
pub fn fitsSignedInt(op: *const MpzStruct) c_int {
    const s = op._mp_size;
    if (s == 0) return 1;
    if (s == 1) return @intFromBool(op._mp_d.?[0] <= @as(Limb, std.math.maxInt(c_int)));
    if (s == -1) return @intFromBool(op._mp_d.?[0] <= (@as(Limb, std.math.maxInt(c_int)) + 1));
    return 0;
}

/// Return `1` iff `0 <= op <= maxInt(c_ushort)` (`mpz_fits_ushort_p`).
pub fn fitsUnsignedShort(op: *const MpzStruct) c_int {
    if (op._mp_size < 0 or op._mp_size > 1) return 0;
    if (op._mp_size == 0) return 1;
    return @intFromBool(op._mp_d.?[0] <= std.math.maxInt(c_ushort));
}

/// Return `1` iff `minInt(c_short) <= op <= maxInt(c_short)` (`mpz_fits_sshort_p`).
pub fn fitsSignedShort(op: *const MpzStruct) c_int {
    const s = op._mp_size;
    if (s == 0) return 1;
    if (s == 1) return @intFromBool(op._mp_d.?[0] <= @as(Limb, std.math.maxInt(c_short)));
    if (s == -1) return @intFromBool(op._mp_d.?[0] <= (@as(Limb, std.math.maxInt(c_short)) + 1));
    return 0;
}

/// Return `1` iff `op` is odd (`mpz_odd_p`).
pub fn isOdd(op: *const MpzStruct) c_int {
    if (op._mp_size == 0) return 0;
    return @intCast(op._mp_d.?[0] & 1);
}

/// Return `1` iff `op` is even (`mpz_even_p`).
pub fn isEven(op: *const MpzStruct) c_int {
    return 1 - isOdd(op);
}

/// Approximate digit length in `|base_in|` (`mpz_sizeinbase`: exact or 1 larger; `1` for zero).
pub fn sizeInBase(op: *const MpzStruct, base_in: c_int) usize {
    const abs_base_u: u32 = @abs(base_in);
    const abs_base: c_int = if (abs_base_u == 0) 10 else if (abs_base_u < 2 or abs_base_u > 62) blk: {
        std.debug.assert(false);
        break :blk 10;
    } else @intCast(abs_base_u);
    if (op._mp_size == 0) return 1;
    return limbs_radix.sizeInBase(core.limbsConst(op), abs_base);
}

/// Return number of limbs in `|op|` (`0` when `op == 0`; `mpz_size`).
pub fn limbLength(op: *const MpzStruct) usize {
    return core.magnitudeLength(op);
}

/// Return limb `n` of `|op|`, or `0` if `n < 0` or `n >= size(op)` (`mpz_getlimbn`).
pub fn getLimb(op: *const MpzStruct, n: Size) Limb {
    if (n < 0) return 0;
    const idx: usize = @intCast(n);
    if (idx >= core.magnitudeLength(op)) return 0;
    return op._mp_d.?[idx];
}

/// Read-only limb pointer (`mpz_limbs_read`), returning `&dummy_zero_limb` if `_mp_d == null`.
pub fn limbsRead(x: *const MpzStruct) [*]const Limb {
    if (x._mp_d) |p| return p;
    return @as([*]const Limb, @ptrCast(&dummy_zero_limb));
}

/// Ensure `n` writable uninitialized limbs (`mpz_limbs_write`); finish with `limbsFinish`.
pub fn limbsWrite(allocator: memory.Allocator, x: *MpzStruct, n: Size) memory.Allocator.Error![*]Limb {
    return core.ensureAllocation(allocator, x, types.sizeToUsize(n));
}

/// Ensure `n` writable limbs preserving existing contents (`mpz_limbs_modify`); finish with `limbsFinish`.
pub fn limbsModify(allocator: memory.Allocator, x: *MpzStruct, n: Size) memory.Allocator.Error![*]Limb {
    return core.ensureAllocation(allocator, x, types.sizeToUsize(n));
}

/// Normalize `x` after direct `limbsWrite`/`limbsModify` writes of `|s|` limbs with sign `sgn(s)` (`mpz_limbs_finish`).
pub fn limbsFinish(x: *MpzStruct, s: Size) void {
    const neg = s < 0;
    const raw_len: usize = @intCast(if (neg) -s else s);
    core.normalize(x, raw_len, neg);
}

// C ABI wrappers

fn c_init(x: *MpzStruct) callconv(.c) void {
    init(x);
}
fn c_init2(x: *MpzStruct, n: BitCnt) callconv(.c) void {
    initCapacity(memory.mpAllocator(), x, @intCast(n)) catch |e| memory.abortOnOom(e);
}
fn c_clear(x: *MpzStruct) callconv(.c) void {
    clear(memory.mpAllocator(), x);
}
fn c_realloc2(x: *MpzStruct, n: BitCnt) callconv(.c) void {
    reallocateBits(memory.mpAllocator(), x, @intCast(n)) catch |e| memory.abortOnOom(e);
}
fn c_mpzRealloc(x: *MpzStruct, new_alloc: Size) callconv(.c) ?*anyopaque {
    return reallocateLimbs(memory.mpAllocator(), x, types.sizeToUsize(new_alloc)) catch |e| memory.abortOnOom(e);
}
fn c_roinitN(x: *MpzStruct, xp: ?[*]const Limb, xs: Size) callconv(.c) *const MpzStruct {
    return initReadOnlyLimbs(x, xp, xs);
}
fn c_arrayInit(arr: [*]MpzStruct, array_size: Size, fixed_num_bits: Size) callconv(.c) void {
    initArray(memory.mpAllocator(), arr, array_size, fixed_num_bits) catch |e| memory.abortOnOom(e);
}
fn c_set(rop: *MpzStruct, op: *const MpzStruct) callconv(.c) void {
    set(memory.mpAllocator(), rop, op) catch |e| memory.abortOnOom(e);
}
fn c_setUi(rop: *MpzStruct, op: c_ulong) callconv(.c) void {
    setU64(memory.mpAllocator(), rop, op) catch |e| memory.abortOnOom(e);
}
fn c_setSi(rop: *MpzStruct, op: c_long) callconv(.c) void {
    setI64(memory.mpAllocator(), rop, op) catch |e| memory.abortOnOom(e);
}
fn c_setD(rop: *MpzStruct, op: f64) callconv(.c) void {
    setFloat64(memory.mpAllocator(), rop, op) catch |e| memory.abortOnOom(e);
}
fn c_setStr(rop: *MpzStruct, str_ptr: [*:0]const u8, base_in: c_int) callconv(.c) c_int {
    const res = parseSlice(memory.mpAllocator(), rop, std.mem.span(str_ptr), base_in) catch |e| memory.abortOnOom(e);
    return if (res == .ok) 0 else -1;
}
fn c_swap(a: *MpzStruct, b: *MpzStruct) callconv(.c) void {
    swap(a, b);
}
fn c_initSet(rop: *MpzStruct, op: *const MpzStruct) callconv(.c) void {
    initSet(memory.mpAllocator(), rop, op) catch |e| memory.abortOnOom(e);
}
fn c_initSetUi(rop: *MpzStruct, op: c_ulong) callconv(.c) void {
    initSetU64(memory.mpAllocator(), rop, op) catch |e| memory.abortOnOom(e);
}
fn c_initSetSi(rop: *MpzStruct, op: c_long) callconv(.c) void {
    initSetI64(memory.mpAllocator(), rop, op) catch |e| memory.abortOnOom(e);
}
fn c_initSetD(rop: *MpzStruct, op: f64) callconv(.c) void {
    initSetFloat64(memory.mpAllocator(), rop, op) catch |e| memory.abortOnOom(e);
}
fn c_initSetStr(rop: *MpzStruct, str_ptr: [*:0]const u8, base: c_int) callconv(.c) c_int {
    init(rop);
    const res = parseSlice(memory.mpAllocator(), rop, std.mem.span(str_ptr), base) catch |e| memory.abortOnOom(e);
    return if (res == .ok) 0 else -1;
}
fn c_getUi(op: *const MpzStruct) callconv(.c) c_ulong {
    return getUnsignedLong(op);
}
fn c_getSi(op: *const MpzStruct) callconv(.c) c_long {
    return getSignedLong(op);
}
fn c_getD(op: *const MpzStruct) callconv(.c) f64 {
    return toFloat64(op);
}
fn c_getD2exp(exp_out: *c_long, op: *const MpzStruct) callconv(.c) f64 {
    var e: i64 = 0;
    const d = toFloat64Exponent(&e, op);
    exp_out.* = types.clampCast(c_long, e);
    return d;
}
fn c_getStr(str_opt: ?[*]u8, base_in: c_int, op: *const MpzStruct) callconv(.c) [*:0]u8 {
    return formatStringC(memory.mpAllocator(), str_opt, base_in, op) catch |e| memory.abortOnOom(e);
}
fn c_fitsUlongP(op: *const MpzStruct) callconv(.c) c_int {
    return fitsUnsignedLong(op);
}
fn c_fitsSlongP(op: *const MpzStruct) callconv(.c) c_int {
    return fitsSignedLong(op);
}
fn c_fitsUintP(op: *const MpzStruct) callconv(.c) c_int {
    return fitsUnsignedInt(op);
}
fn c_fitsSintP(op: *const MpzStruct) callconv(.c) c_int {
    return fitsSignedInt(op);
}
fn c_fitsUshortP(op: *const MpzStruct) callconv(.c) c_int {
    return fitsUnsignedShort(op);
}
fn c_fitsSshortP(op: *const MpzStruct) callconv(.c) c_int {
    return fitsSignedShort(op);
}
fn c_oddP(op: *const MpzStruct) callconv(.c) c_int {
    return isOdd(op);
}
fn c_evenP(op: *const MpzStruct) callconv(.c) c_int {
    return isEven(op);
}
fn c_sizeinbase(op: *const MpzStruct, base_in: c_int) callconv(.c) usize {
    return sizeInBase(op, base_in);
}
fn c_size(op: *const MpzStruct) callconv(.c) usize {
    return limbLength(op);
}
fn c_getlimbn(op: *const MpzStruct, n: Size) callconv(.c) Limb {
    return getLimb(op, n);
}
fn c_limbsRead(x: *const MpzStruct) callconv(.c) [*]const Limb {
    return limbsRead(x);
}
fn c_limbsWrite(x: *MpzStruct, n: Size) callconv(.c) [*]Limb {
    return limbsWrite(memory.mpAllocator(), x, n) catch |e| memory.abortOnOom(e);
}
fn c_limbsModify(x: *MpzStruct, n: Size) callconv(.c) [*]Limb {
    return limbsModify(memory.mpAllocator(), x, n) catch |e| memory.abortOnOom(e);
}
fn c_limbsFinish(x: *MpzStruct, s: Size) callconv(.c) void {
    limbsFinish(x, s);
}

/// Export C ABI `mpz_init*`, `mpz_set*`, `mpz_get*`, `mpz_fits*`, and `mpz_limbs_*` symbols.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpz_init", "__gmpz_init", c_init);
    types.exportDual("mpz_init2", "__gmpz_init2", c_init2);
    types.exportDual("mpz_clear", "__gmpz_clear", c_clear);
    types.exportDual("mpz_realloc2", "__gmpz_realloc2", c_realloc2);
    types.exportDual("_mpz_realloc", "__gmpz_realloc", c_mpzRealloc);
    types.exportDual("mpz_roinit_n", "__gmpz_roinit_n", c_roinitN);
    types.exportDual("mpz_array_init", "__gmpz_array_init", c_arrayInit);

    types.exportDual("mpz_set", "__gmpz_set", c_set);
    types.exportDual("mpz_set_ui", "__gmpz_set_ui", c_setUi);
    types.exportDual("mpz_set_si", "__gmpz_set_si", c_setSi);
    types.exportDual("mpz_set_d", "__gmpz_set_d", c_setD);
    types.exportDual("mpz_set_str", "__gmpz_set_str", c_setStr);
    types.exportDual("mpz_swap", "__gmpz_swap", c_swap);

    types.exportDual("mpz_init_set", "__gmpz_init_set", c_initSet);
    types.exportDual("mpz_init_set_ui", "__gmpz_init_set_ui", c_initSetUi);
    types.exportDual("mpz_init_set_si", "__gmpz_init_set_si", c_initSetSi);
    types.exportDual("mpz_init_set_d", "__gmpz_init_set_d", c_initSetD);
    types.exportDual("mpz_init_set_str", "__gmpz_init_set_str", c_initSetStr);

    types.exportDual("mpz_get_ui", "__gmpz_get_ui", c_getUi);
    types.exportDual("mpz_get_si", "__gmpz_get_si", c_getSi);
    types.exportDual("mpz_get_d", "__gmpz_get_d", c_getD);
    types.exportDual("mpz_get_d_2exp", "__gmpz_get_d_2exp", c_getD2exp);
    types.exportDual("mpz_get_str", "__gmpz_get_str", c_getStr);

    types.exportDual("mpz_fits_ulong_p", "__gmpz_fits_ulong_p", c_fitsUlongP);
    types.exportDual("mpz_fits_slong_p", "__gmpz_fits_slong_p", c_fitsSlongP);
    types.exportDual("mpz_fits_uint_p", "__gmpz_fits_uint_p", c_fitsUintP);
    types.exportDual("mpz_fits_sint_p", "__gmpz_fits_sint_p", c_fitsSintP);
    types.exportDual("mpz_fits_ushort_p", "__gmpz_fits_ushort_p", c_fitsUshortP);
    types.exportDual("mpz_fits_sshort_p", "__gmpz_fits_sshort_p", c_fitsSshortP);
    types.exportDual("mpz_odd_p", "__gmpz_odd_p", c_oddP);
    types.exportDual("mpz_even_p", "__gmpz_even_p", c_evenP);
    types.exportDual("mpz_sizeinbase", "__gmpz_sizeinbase", c_sizeinbase);
    types.exportDual("mpz_size", "__gmpz_size", c_size);
    types.exportDual("mpz_getlimbn", "__gmpz_getlimbn", c_getlimbn);
    types.exportDual("mpz_limbs_read", "__gmpz_limbs_read", c_limbsRead);
    types.exportDual("mpz_limbs_write", "__gmpz_limbs_write", c_limbsWrite);
    types.exportDual("mpz_limbs_modify", "__gmpz_limbs_modify", c_limbsModify);
    types.exportDual("mpz_limbs_finish", "__gmpz_limbs_finish", c_limbsFinish);
}

test "mpz set_str get_str set_d get_d_2exp and LONG_MIN" {
    const alloc = std.testing.allocator;
    var x: MpzStruct = undefined;
    init(&x);
    defer clear(alloc, &x);

    try std.testing.expectEqual(ParseResult.invalid_syntax, try parseSlice(alloc, &x, " -0x 1234_? ", 0));
    try std.testing.expectEqual(ParseResult.invalid_syntax, try parseSlice(alloc, &x, "+123", 10));
    try std.testing.expectEqual(ParseResult.ok, try parseSlice(alloc, &x, " -0x 1a2b 3c4d ", 0));
    try std.testing.expectEqual(@as(i64, -0x1a2b3c4d), getI64(&x));

    try setI64(alloc, &x, std.math.minInt(c_long));
    try std.testing.expectEqual(@as(c_int, 1), fitsSignedLong(&x));
    try std.testing.expectEqual(@as(c_int, 0), fitsUnsignedLong(&x));
    try std.testing.expectEqual(std.math.minInt(c_long), getSignedLong(&x));

    try setFloat64(alloc, &x, -123456.75);
    try std.testing.expectEqual(@as(i64, -123456), getI64(&x));
    var exp: i64 = 0;
    const d = toFloat64Exponent(&exp, &x);
    try std.testing.expectEqual(@as(i64, 17), exp);
    try std.testing.expect(d <= -0.5 and d > -1.0);
}

test "downstream shim mpzRealloc and c_mpzRealloc lifecycle" {
    const alloc = std.testing.allocator;
    var x: MpzStruct = undefined;
    init(&x);
    defer clear(alloc, &x);

    // 1. Lazy-init allocation with new_alloc == 0 clamps to 1 limb
    const p0 = try reallocateLimbs(alloc, &x, 0);
    try std.testing.expect(p0 != null);
    try std.testing.expectEqual(@as(c_int, 1), x._mp_alloc);
    try std.testing.expectEqual(@as(c_int, 0), x._mp_size);

    // 2. Growth preserving multi-limb value
    const limbs_in = [_]Limb{ 0x1111111111111111, 0x2222222222222222, 0x3333333333333333 };
    try core.setMagnitude(alloc, &x, &limbs_in, true);
    const p_grow = try reallocateLimbs(alloc, &x, 6);
    try std.testing.expect(p_grow != null);
    try std.testing.expectEqual(@as(c_int, 6), x._mp_alloc);
    try std.testing.expectEqual(@as(c_int, -3), x._mp_size);
    try std.testing.expectEqualSlices(Limb, &limbs_in, x._mp_d.?[0..3]);

    // 3. Shrink preserving value when absSize <= new_alloc
    const p_shrink_keep = try reallocateLimbs(alloc, &x, 3);
    try std.testing.expect(p_shrink_keep != null);
    try std.testing.expectEqual(@as(c_int, 3), x._mp_alloc);
    try std.testing.expectEqual(@as(c_int, -3), x._mp_size);
    try std.testing.expectEqualSlices(Limb, &limbs_in, x._mp_d.?[0..3]);

    // 4. Shrink below absSize resets x to 0
    const p_shrink_drop = try reallocateLimbs(alloc, &x, 2);
    try std.testing.expect(p_shrink_drop != null);
    try std.testing.expectEqual(@as(c_int, 2), x._mp_alloc);
    try std.testing.expectEqual(@as(c_int, 0), x._mp_size);

    // 5. C ABI wrapper c_mpzRealloc (0 clamping + growth + reset; requires libc hooks)
    if (!builtin.link_libc) return;
    var cx: MpzStruct = undefined;
    c_init(&cx);
    defer c_clear(&cx);
    try std.testing.expect(c_mpzRealloc(&cx, 0) != null);
    try std.testing.expectEqual(@as(c_int, 1), cx._mp_alloc);
    cx._mp_d.?[0] = 42;
    cx._mp_size = 1;
    try std.testing.expect(c_mpzRealloc(&cx, 4) != null);
    try std.testing.expectEqual(@as(c_int, 4), cx._mp_alloc);
    try std.testing.expectEqual(@as(c_int, 1), cx._mp_size);
    try std.testing.expectEqual(@as(Limb, 42), cx._mp_d.?[0]);
    cx._mp_d.?[1] = 99;
    cx._mp_size = 2;
    try std.testing.expect(c_mpzRealloc(&cx, 0) != null);
    try std.testing.expectEqual(@as(c_int, 1), cx._mp_alloc);
    try std.testing.expectEqual(@as(c_int, 0), cx._mp_size);
}
