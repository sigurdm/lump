// SPDX-License-Identifier: MIT OR Apache-2.0
//! Idiomatic pure-Zig arbitrary-precision floating-point (`Float`) wrapper over `MpfStruct`.
//!
//! Contracts:
//! - Each `Float` stores a radix-`2^64` mantissa rounded/truncated to its own `_mp_prec` limb
//!   precision (`>= 64` bits). Results of destination methods (`try res.add(...)`) round to `res.precision()`.
//! - **Important**: `setPrecisionRaw` temporarily narrows precision metadata without reallocating;
//!   callers MUST restore the original precision before calling `deinit` or `setPrecision`.
//! - `toDigitsAlloc` returns an owned `Digits` struct that callers must free with `d.deinit(allocator)`.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const float_core = @import("../float/core.zig");
const float_init = @import("../float/init_set.zig");
const float_arith = @import("../float/arithmetic.zig");
const Int = @import("Int.zig").Int;
const Rational = @import("Rational.zig").Rational;

const Allocator = std.mem.Allocator;

/// Arbitrary-precision floating-point number (`mpf`).
pub const Float = struct {
    raw: types.MpfStruct,

    /// Error set returned when parsing floating-point ASCII strings (`setParse`/`initParse`).
    pub const ParseError = Allocator.Error || error{ InvalidBase, InvalidSyntax, ExponentOverflow };
    /// Error set returned on floating-point division by zero.
    pub const DivError = Allocator.Error || error{DivisionByZero};
    /// Error set returned on square root of a negative float.
    pub const SqrtError = Allocator.Error || error{NegativeOperand};
    /// Invalid radix error.
    pub const BaseError = error{InvalidBase};

    /// Mantissa-and-binary-exponent pair returned by `toFloat64Exponent` (`value ~= mantissa * 2^exponent`).
    pub const Float64Exponent = Int.Float64Exponent;

    /// Owned base-`base` mantissa string returned by `toDigitsAlloc` (`value ~= (+/-)0.digits * base^exponent`).
    pub const Digits = struct {
        digits: []u8,
        is_negative: bool,
        exponent: i64,

        /// Free the heap-allocated `digits` slice with the matching allocator.
        pub fn deinit(self: Digits, allocator: Allocator) void {
            allocator.free(self.digits);
        }
    };

    // Global default precision

    /// Set process-wide default minimum precision in bits for subsequent `init` calls.
    pub fn setDefaultPrecision(bits: usize) void {
        float_init.setDefaultPrecision(bits);
    }

    /// Get current process-wide default precision in bits.
    pub fn getDefaultPrecision() usize {
        return float_init.getDefaultPrecision();
    }

    // Lifecycle & precision

    /// Allocate and initialize `Float = 0` with current default precision.
    pub fn init(allocator: Allocator) Allocator.Error!Float {
        var r: types.MpfStruct = undefined;
        try float_init.init(allocator, &r);
        return .{ .raw = r };
    }

    /// Allocate and initialize `Float = 0` with at least `prec_bits` bits of mantissa precision.
    pub fn initPrecision(allocator: Allocator, prec_bits: usize) Allocator.Error!Float {
        var r: types.MpfStruct = undefined;
        try float_init.initPrecision(allocator, &r, prec_bits);
        return .{ .raw = r };
    }

    /// Release mantissa limb buffer using the matching `allocator`.
    pub fn deinit(self: *Float, allocator: Allocator) void {
        float_init.clear(allocator, &self.raw);
    }

    /// Allocate an independent copy retaining `self`'s precision.
    pub fn clone(self: *const Float, allocator: Allocator) Allocator.Error!Float {
        var res = try Float.initPrecision(allocator, self.precision());
        res.set(self);
        return res;
    }

    /// Swap two `Float` instances (values and precisions) in $O(1)$.
    pub fn swap(a: *Float, b: *Float) void {
        float_init.swap(&a.raw, &b.raw);
    }

    /// Take ownership of an initialized C `MpfStruct`; destroy with matching allocator.
    pub fn fromRaw(raw: types.MpfStruct) Float {
        return .{ .raw = raw };
    }

    /// Transfer ownership out as C `MpfStruct` and reset `self` to null state.
    pub fn toRaw(self: *Float) types.MpfStruct {
        const r = self.raw;
        self.raw = .{ ._mp_prec = 0, ._mp_size = 0, ._mp_exp = 0, ._mp_d = null };
        return r;
    }

    /// Borrow immutable C ABI `*const MpfStruct`.
    pub fn asRaw(self: *const Float) *const types.MpfStruct {
        return &self.raw;
    }

    /// Borrow mutable C ABI `*MpfStruct`.
    pub fn asRawMutable(self: *Float) *types.MpfStruct {
        return &self.raw;
    }

    /// Return current mantissa precision of `self` in bits (`>= 64`).
    pub fn precision(self: Float) usize {
        return float_init.getPrecision(&self.raw);
    }

    /// Reallocate `self` to hold at least `prec_bits` bits (preserving top limbs).
    pub fn setPrecision(self: *Float, allocator: Allocator, prec_bits: usize) Allocator.Error!void {
        try float_init.setPrecision(allocator, &self.raw, prec_bits);
    }

    /// Narrow `_mp_prec` in place without reallocation (`mpf_set_prec_raw`).
    /// **MUST restore original precision via another `setPrecisionRaw` call BEFORE calling `deinit` or `setPrecision`.**
    pub fn setPrecisionRaw(self: *Float, prec_bits: usize) void {
        float_init.setPrecisionRaw(&self.raw, prec_bits);
    }

    // Constructors & setters

    pub fn initInt(allocator: Allocator, prec_bits: ?usize, val: *const Int) Allocator.Error!Float {
        var res = if (prec_bits) |p|
            try Float.initPrecision(allocator, p)
        else
            try Float.init(allocator);
        res.setInt(val);
        return res;
    }

    pub fn initFloat64(allocator: Allocator, prec_bits: ?usize, val: f64) Allocator.Error!Float {
        var res = if (prec_bits) |p|
            try Float.initPrecision(allocator, p)
        else
            try Float.init(allocator);
        res.setFloat64(val);
        return res;
    }

    pub fn initParse(allocator: Allocator, prec_bits: ?usize, str: []const u8, base: i8) ParseError!Float {
        var res = if (prec_bits) |p|
            try Float.initPrecision(allocator, p)
        else
            try Float.init(allocator);
        errdefer res.deinit(allocator);
        try res.setParse(allocator, str, base);
        return res;
    }

    pub fn set(self: *Float, src: *const Float) void {
        float_init.set(&self.raw, &src.raw);
    }

    pub fn setU64(self: *Float, val: u64) void {
        float_init.setU64(&self.raw, val);
    }

    pub fn setI64(self: *Float, val: i64) void {
        float_init.setI64(&self.raw, val);
    }

    pub fn setFloat64(self: *Float, val: f64) void {
        float_init.setFloat64(&self.raw, val);
    }

    pub fn setInt(self: *Float, val: *const Int) void {
        float_init.setInteger(&self.raw, &val.raw);
    }

    pub fn setRational(self: *Float, allocator: Allocator, val: *const Rational) Allocator.Error!void {
        try float_init.setRational(allocator, &self.raw, &val.raw);
    }

    pub fn setParse(self: *Float, allocator: Allocator, str: []const u8, base: i8) ParseError!void {
        switch (try float_init.parseSlice(allocator, &self.raw, str, base)) {
            .ok => {},
            .invalid_base => return error.InvalidBase,
            .invalid_syntax => return error.InvalidSyntax,
            .exponent_overflow => return error.ExponentOverflow,
        }
    }

    // Conversions

    pub fn toFloat64(self: Float) f64 {
        return float_init.toFloat64(&self.raw);
    }

    pub fn toFloat64Exponent(self: Float) Float64Exponent {
        var e: i64 = 0;
        const m = float_init.toFloat64Exponent(&e, &self.raw);
        return .{ .mantissa = m, .exponent = e };
    }

    pub fn toU64(self: Float) u64 {
        return float_init.getU64(&self.raw);
    }

    pub fn toI64(self: Float) i64 {
        return float_init.getI64(&self.raw);
    }

    pub fn toIntTruncating(self: Float, allocator: Allocator, out: *Int) Allocator.Error!void {
        try float_init.toIntegerTruncating(allocator, &out.raw, &self.raw);
    }

    /// Allocate extracted base-`base` mantissa digits and base-`base` exponent (`0` for `n_digits` chooses
    /// full precision). Caller must free with `.deinit(allocator)`.
    pub fn toDigitsAlloc(self: Float, allocator: Allocator, base: i8, n_digits: usize) (Allocator.Error || BaseError)!Digits {
        const valid = (base == 0) or (base >= 2 and base <= 62) or (base <= -2 and base >= -36);
        if (!valid) return error.InvalidBase;
        const r = try float_init.extractDigitsAlloc(allocator, base, n_digits, &self.raw);
        return .{ .digits = r.digits, .is_negative = r.neg, .exponent = r.exp };
    }

    // Formatting (std.Io.Writer)

    /// Format `self` in scientific notation to `std.Io.Writer`.
    pub fn format(self: Float, w: *std.Io.Writer) std.Io.Writer.Error!void {
        return self.formatNumber(w, .{ .mode = .scientific });
    }

    fn writeDecimalFixed(
        gpa: Allocator,
        aw: *std.Io.Writer.Allocating,
        digits_in: []const u8,
        exp_in: i64,
        is_neg: bool,
        prec_opt: ?usize,
    ) !void {
        if (is_neg) try aw.writer.writeByte('-');

        if (prec_opt) |p| {
            const keep_i128: i128 = @as(i128, exp_in) + @as(i128, p);
            if (keep_i128 < 0) {
                try aw.writer.writeByte('0');
                if (p > 0) {
                    try aw.writer.writeByte('.');
                    try aw.writer.splatByteAll('0', p);
                }
                return;
            }
            const keep: usize = if (keep_i128 > std.math.maxInt(usize))
                std.math.maxInt(usize)
            else
                @intCast(keep_i128);
            var buf: []u8 = &.{};
            var digits: []const u8 = digits_in;
            var exp = exp_in;
            defer if (buf.len > 0) gpa.free(buf);

            if (keep < digits_in.len) {
                buf = try gpa.alloc(u8, keep + 1);
                @memcpy(buf[0..keep], digits_in[0..keep]);
                if (digits_in[keep] >= '5') {
                    var idx: usize = keep;
                    var carry: u8 = 1;
                    while (idx > 0 and carry > 0) {
                        idx -= 1;
                        if (buf[idx] == '9') {
                            buf[idx] = '0';
                        } else {
                            buf[idx] += 1;
                            carry = 0;
                        }
                    }
                    if (carry > 0) {
                        buf[0] = '1';
                        digits = buf[0..1];
                        exp += 1;
                    } else {
                        digits = buf[0..keep];
                    }
                } else {
                    digits = buf[0..keep];
                }
            }

            if (exp <= 0) {
                try aw.writer.writeByte('0');
                if (p > 0) {
                    try aw.writer.writeByte('.');
                    const lead_zeros: usize = @min(p, @as(usize, @intCast(-exp)));
                    try aw.writer.splatByteAll('0', lead_zeros);
                    const avail = p - lead_zeros;
                    const take = @min(avail, digits.len);
                    try aw.writer.writeAll(digits[0..take]);
                    if (avail > take) try aw.writer.splatByteAll('0', avail - take);
                }
                return;
            }

            const exp_u: usize = @intCast(exp);
            if (exp_u <= digits.len) {
                try aw.writer.writeAll(digits[0..exp_u]);
                if (p > 0) {
                    try aw.writer.writeByte('.');
                    const rem = digits[exp_u..];
                    const take = @min(p, rem.len);
                    try aw.writer.writeAll(rem[0..take]);
                    if (p > take) try aw.writer.splatByteAll('0', p - take);
                }
            } else {
                try aw.writer.writeAll(digits);
                try aw.writer.splatByteAll('0', exp_u - digits.len);
                if (p > 0) {
                    try aw.writer.writeByte('.');
                    try aw.writer.splatByteAll('0', p);
                }
            }
            return;
        }

        // Unbounded precision decimal
        if (exp_in <= 0) {
            try aw.writer.writeAll("0.");
            try aw.writer.splatByteAll('0', @intCast(-exp_in));
            try aw.writer.writeAll(digits_in);
            return;
        }
        const exp_u: usize = @intCast(exp_in);
        if (exp_u < digits_in.len) {
            try aw.writer.writeAll(digits_in[0..exp_u]);
            try aw.writer.writeByte('.');
            try aw.writer.writeAll(digits_in[exp_u..]);
        } else {
            try aw.writer.writeAll(digits_in);
            try aw.writer.splatByteAll('0', exp_u - digits_in.len);
        }
    }

    fn writeZeroFormatted(
        w: *std.Io.Writer,
        align_opts: std.fmt.Options,
        prec: usize,
        exp_char: ?u8,
    ) std.Io.Writer.Error!void {
        const exp_len: usize = if (exp_char != null) 2 else 0;
        const content_len: usize = (if (prec > 0) 2 + prec else 1) + exp_len;
        const width = align_opts.width orelse 0;
        const pad = if (width > content_len) width - content_len else 0;
        const pre_pad: usize = switch (align_opts.alignment) {
            .left => 0,
            .center => pad / 2,
            .right => pad,
        };
        const post_pad = pad - pre_pad;
        try w.splatByteAll(align_opts.fill, pre_pad);
        if (prec > 0) {
            try w.writeAll("0.");
            try w.splatByteAll('0', prec);
        } else {
            try w.writeByte('0');
        }
        if (exp_char) |ch| {
            try w.writeByte(ch);
            try w.writeByte('0');
        }
        try w.splatByteAll(align_opts.fill, post_pad);
    }

    /// Format `self` honoring `std.fmt.Number` (scientific, decimal with auto-scientific above `1024`/below `-32`,
    /// or non-decimal radix with `@exp` for large exponents), using 8 KB stack buffer + allocator fallback.
    pub fn formatNumber(self: Float, w: *std.Io.Writer, number: std.fmt.Number) std.Io.Writer.Error!void {
        const align_opts: std.fmt.Options = .{
            .width = number.width,
            .alignment = number.alignment,
            .fill = number.fill,
        };
        if (self.isZero()) {
            return switch (number.mode) {
                .decimal => writeZeroFormatted(w, align_opts, number.precision orelse 0, null),
                .scientific => writeZeroFormatted(
                    w,
                    align_opts,
                    number.precision orelse 0,
                    if (number.case == .upper) 'E' else 'e',
                ),
                .binary, .octal, .hex => w.alignBufferOptions("0", align_opts),
            };
        }

        var stack_buf: [8192]u8 = undefined;
        var bfa = std.heap.BufferFirstAllocator.init(&stack_buf, memory.fallbackAllocator());
        const gpa = bfa.allocator();

        var aw = std.Io.Writer.Allocating.init(gpa);
        defer aw.deinit();

        const base: c_int = switch (number.mode) {
            .decimal, .scientific => 10,
            .binary => 2,
            .octal => 8,
            .hex => if (number.case == .upper) -16 else 16,
        };
        const req_digits: usize = switch (number.mode) {
            .scientific => if (number.precision) |p| p + 1 else 0,
            else => 0,
        };

        const res = float_init.extractDigitsAlloc(gpa, base, req_digits, &self.raw) catch return error.WriteFailed;
        defer gpa.free(res.digits);

        switch (number.mode) {
            .decimal => {
                if (number.precision == null and (res.exp <= -32 or res.exp > 1024)) {
                    // Very large/small values without fixed precision use normalized scientific notation.
                    if (res.neg) aw.writer.writeByte('-') catch return error.WriteFailed;
                    aw.writer.writeByte(res.digits[0]) catch return error.WriteFailed;
                    if (res.digits.len > 1) {
                        aw.writer.writeByte('.') catch return error.WriteFailed;
                        aw.writer.writeAll(res.digits[1..]) catch return error.WriteFailed;
                    }
                    aw.writer.print("{c}{d}", .{
                        if (number.case == .upper) @as(u8, 'E') else @as(u8, 'e'),
                        res.exp - 1,
                    }) catch return error.WriteFailed;
                } else {
                    writeDecimalFixed(gpa, &aw, res.digits, res.exp, res.neg, number.precision) catch return error.WriteFailed;
                }
            },
            .scientific => {
                if (res.neg) aw.writer.writeByte('-') catch return error.WriteFailed;
                aw.writer.writeByte(res.digits[0]) catch return error.WriteFailed;
                if (number.precision) |p| {
                    if (p > 0) {
                        aw.writer.writeByte('.') catch return error.WriteFailed;
                        const tail = res.digits[1..];
                        const take = @min(p, tail.len);
                        aw.writer.writeAll(tail[0..take]) catch return error.WriteFailed;
                        if (p > take) aw.writer.splatByteAll('0', p - take) catch return error.WriteFailed;
                    }
                } else if (res.digits.len > 1) {
                    aw.writer.writeByte('.') catch return error.WriteFailed;
                    aw.writer.writeAll(res.digits[1..]) catch return error.WriteFailed;
                }
                aw.writer.print("{c}{d}", .{
                    if (number.case == .upper) @as(u8, 'E') else @as(u8, 'e'),
                    res.exp - 1,
                }) catch return error.WriteFailed;
            },
            .binary, .octal, .hex => {
                if (res.neg) aw.writer.writeByte('-') catch return error.WriteFailed;
                if (res.exp > -4 and res.exp <= 64) {
                    if (res.exp <= 0) {
                        aw.writer.writeAll("0.") catch return error.WriteFailed;
                        aw.writer.splatByteAll('0', @intCast(-res.exp)) catch return error.WriteFailed;
                        aw.writer.writeAll(res.digits) catch return error.WriteFailed;
                    } else {
                        const exp_u: usize = @intCast(res.exp);
                        if (exp_u < res.digits.len) {
                            aw.writer.writeAll(res.digits[0..exp_u]) catch return error.WriteFailed;
                            aw.writer.writeByte('.') catch return error.WriteFailed;
                            aw.writer.writeAll(res.digits[exp_u..]) catch return error.WriteFailed;
                        } else {
                            aw.writer.writeAll(res.digits) catch return error.WriteFailed;
                            aw.writer.splatByteAll('0', exp_u - res.digits.len) catch return error.WriteFailed;
                        }
                    }
                } else {
                    aw.writer.writeAll("0.") catch return error.WriteFailed;
                    aw.writer.writeAll(res.digits) catch return error.WriteFailed;
                    aw.writer.print("@{d}", .{res.exp}) catch return error.WriteFailed;
                }
            },
        }

        return w.alignBufferOptions(aw.written(), align_opts);
    }

    // Comparisons & queries

    pub fn isZero(self: Float) bool {
        return self.raw._mp_size == 0;
    }

    pub fn isNegative(self: Float) bool {
        return self.raw._mp_size < 0;
    }

    pub fn isPositive(self: Float) bool {
        return self.raw._mp_size > 0;
    }

    pub fn isInteger(self: Float) bool {
        return float_arith.isInteger(&self.raw);
    }

    pub fn sign(self: Float) i2 {
        return @intCast(float_arith.sign(&self.raw));
    }

    pub fn fitsU64(self: Float) bool {
        return float_arith.fitsU64(&self.raw);
    }

    pub fn fitsI64(self: Float) bool {
        return float_arith.fitsI64(&self.raw);
    }

    fn orderFromInt(c: c_int) std.math.Order {
        if (c < 0) return .lt;
        if (c > 0) return .gt;
        return .eq;
    }

    pub fn order(self: Float, other: *const Float) std.math.Order {
        return orderFromInt(float_arith.compare(&self.raw, &other.raw));
    }

    pub fn orderInt(self: Float, rhs: *const Int) std.math.Order {
        return orderFromInt(float_arith.compareInteger(&self.raw, &rhs.raw));
    }

    pub fn orderFloat64(self: Float, rhs: f64) std.math.Order {
        return orderFromInt(float_arith.compareFloat64(&self.raw, rhs));
    }

    pub fn orderU64(self: Float, rhs: u64) std.math.Order {
        return orderFromInt(float_arith.compareU64(&self.raw, rhs));
    }

    pub fn orderI64(self: Float, rhs: i64) std.math.Order {
        return orderFromInt(float_arith.compareI64(&self.raw, rhs));
    }

    pub fn eql(self: Float, other: *const Float) bool {
        return self.order(other) == .eq;
    }

    /// Return `true` iff `self` matches `other` in sign, binade, and top `bits` significant bits (`mpf_eq`).
    pub fn approxEqual(self: Float, allocator: Allocator, other: *const Float, bits: usize) Allocator.Error!bool {
        return float_arith.approxEqual(allocator, &self.raw, &other.raw, bits);
    }

    /// Compute relative difference `self = |a - b| / |a|` (`1` if `a == 0 != b`).
    pub fn relativeDifference(self: *Float, allocator: Allocator, a: *const Float, b: *const Float) Allocator.Error!void {
        try float_arith.relativeDifference(allocator, &self.raw, &a.raw, &b.raw);
    }

    // Arithmetic & rounding

    pub fn add(self: *Float, allocator: Allocator, a: *const Float, b: *const Float) Allocator.Error!void {
        try float_arith.add(allocator, &self.raw, &a.raw, &b.raw);
    }

    pub fn addU64(self: *Float, allocator: Allocator, a: *const Float, b: u64) Allocator.Error!void {
        try float_arith.addU64(allocator, &self.raw, &a.raw, b);
    }

    pub fn sub(self: *Float, allocator: Allocator, a: *const Float, b: *const Float) Allocator.Error!void {
        try float_arith.sub(allocator, &self.raw, &a.raw, &b.raw);
    }

    pub fn subU64(self: *Float, allocator: Allocator, a: *const Float, b: u64) Allocator.Error!void {
        try float_arith.subU64(allocator, &self.raw, &a.raw, b);
    }

    pub fn u64Sub(self: *Float, allocator: Allocator, a: u64, b: *const Float) Allocator.Error!void {
        try float_arith.u64Sub(allocator, &self.raw, a, &b.raw);
    }

    pub fn mul(self: *Float, allocator: Allocator, a: *const Float, b: *const Float) Allocator.Error!void {
        try float_arith.mul(allocator, &self.raw, &a.raw, &b.raw);
    }

    pub fn mulU64(self: *Float, allocator: Allocator, a: *const Float, b: u64) Allocator.Error!void {
        try float_arith.mulU64(allocator, &self.raw, &a.raw, b);
    }

    pub fn div(self: *Float, allocator: Allocator, a: *const Float, b: *const Float) DivError!void {
        if (b.isZero()) return error.DivisionByZero;
        try float_arith.div(allocator, &self.raw, &a.raw, &b.raw);
    }

    pub fn u64Div(self: *Float, allocator: Allocator, a: u64, b: *const Float) DivError!void {
        if (b.isZero()) return error.DivisionByZero;
        try float_arith.u64Div(allocator, &self.raw, a, &b.raw);
    }

    pub fn divU64(self: *Float, allocator: Allocator, a: *const Float, b: u64) DivError!void {
        if (b == 0) return error.DivisionByZero;
        try float_arith.divU64(allocator, &self.raw, &a.raw, b);
    }

    pub fn sqrt(self: *Float, allocator: Allocator, a: *const Float) SqrtError!void {
        if (a.isNegative()) return error.NegativeOperand;
        try float_arith.sqrt(allocator, &self.raw, &a.raw);
    }

    pub fn sqrtU64(self: *Float, allocator: Allocator, a: u64) Allocator.Error!void {
        try float_arith.sqrtU64(allocator, &self.raw, a);
    }

    pub fn powU64(self: *Float, allocator: Allocator, base: *const Float, exp: u64) Allocator.Error!void {
        try float_arith.powU64(allocator, &self.raw, &base.raw, exp);
    }

    pub fn neg(self: *Float, a: *const Float) void {
        float_arith.neg(&self.raw, &a.raw);
    }

    pub fn abs(self: *Float, a: *const Float) void {
        float_arith.abs(&self.raw, &a.raw);
    }

    pub fn mul2Exp(self: *Float, allocator: Allocator, a: *const Float, bits: usize) Allocator.Error!void {
        try float_arith.mul2Exp(allocator, &self.raw, &a.raw, bits);
    }

    pub fn div2Exp(self: *Float, allocator: Allocator, a: *const Float, bits: usize) Allocator.Error!void {
        try float_arith.div2Exp(allocator, &self.raw, &a.raw, bits);
    }

    pub fn floor(self: *Float, allocator: Allocator, a: *const Float) Allocator.Error!void {
        try float_arith.floor(allocator, &self.raw, &a.raw);
    }

    pub fn ceiling(self: *Float, allocator: Allocator, a: *const Float) Allocator.Error!void {
        try float_arith.ceiling(allocator, &self.raw, &a.raw);
    }

    pub fn truncate(self: *Float, a: *const Float) void {
        float_arith.truncate(&self.raw, &a.raw);
    }
};
