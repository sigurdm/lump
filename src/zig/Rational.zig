// SPDX-License-Identifier: MIT OR Apache-2.0
//! Idiomatic pure-Zig canonical arbitrary-precision rational (`Rational`) wrapper over `MpqStruct`.
//!
//! Invariants & contracts:
//! - Standard arithmetic and constructors maintain canonical form (`den > 0`, `gcd(|num|, den) == 1`,
//!   unique zero `0/1`).
//! - **Raw component mutators `setNumerator` and `setDenominator` do NOT canonicalize automatically**; call
//!   `canonicalize` before passing modified rationals to `add`/`sub`/`mul`/`div`/`order`/`eql`.
//! - `fromRaw`/`toRaw` transfer C `MpqStruct` ownership; caller must destroy with the matching allocator.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const integer_arith = @import("../integer/arithmetic.zig");
const integer_init = @import("../integer/init_set.zig");
const rational_mod = @import("../rational/rational.zig");
const Int = @import("Int.zig").Int;
const Float = @import("Float.zig").Float;

const Allocator = std.mem.Allocator;

/// Arbitrary-precision canonical rational number (`num / den`, `den > 0`, `gcd(|num|, den) == 1`).
pub const Rational = struct {
    raw: types.MpqStruct,

    /// Error set returned when dividing by zero or setting a zero denominator.
    pub const DivError = Allocator.Error || error{DivisionByZero};
    /// Error set returned when parsing `"num"` or `"num/den"` strings.
    pub const ParseError = Allocator.Error || error{ InvalidBase, InvalidSyntax, DivisionByZero };
    /// Invalid radix for string serialization.
    pub const BaseError = Int.BaseError;

    // Lifecycle & raw interop

    /// Allocate and initialize canonical rational `0 / 1`.
    pub fn init(allocator: Allocator) Allocator.Error!Rational {
        var r: types.MpqStruct = undefined;
        try rational_mod.init(allocator, &r);
        return .{ .raw = r };
    }

    /// Free numerator and denominator limb buffers using matching `allocator`.
    pub fn deinit(self: *Rational, allocator: Allocator) void {
        rational_mod.clear(allocator, &self.raw);
    }

    /// Allocate a deep copy of `self`.
    pub fn clone(self: *const Rational, allocator: Allocator) Allocator.Error!Rational {
        var res = try Rational.init(allocator);
        errdefer res.deinit(allocator);
        try rational_mod.set(allocator, &res.raw, &self.raw);
        return res;
    }

    /// Exchange contents of two `Rational` values in $O(1)$.
    pub fn swap(a: *Rational, b: *Rational) void {
        rational_mod.swap(&a.raw, &b.raw);
    }

    /// Wrap an existing C `MpqStruct` (caller must release with the matching allocator).
    pub fn fromRaw(raw: types.MpqStruct) Rational {
        return .{ .raw = raw };
    }

    /// Relinquish ownership into a C `MpqStruct`, clearing `self`'s pointers.
    pub fn toRaw(self: *Rational) types.MpqStruct {
        const r = self.raw;
        self.raw._mp_num = .{ ._mp_alloc = 0, ._mp_size = 0, ._mp_d = null };
        self.raw._mp_den = .{ ._mp_alloc = 0, ._mp_size = 0, ._mp_d = null };
        return r;
    }

    /// Borrow immutable C ABI `*const MpqStruct` pointer.
    pub fn asRaw(self: *const Rational) *const types.MpqStruct {
        return &self.raw;
    }

    /// Borrow mutable C ABI `*MpqStruct` pointer.
    pub fn asRawMutable(self: *Rational) *types.MpqStruct {
        return &self.raw;
    }

    // Constructors & setters

    /// Initialize canonical `value / 1` from any native integer or `comptime_int`.
    pub fn initInt(allocator: Allocator, value: anytype) Allocator.Error!Rational {
        var res = try Rational.init(allocator);
        errdefer res.deinit(allocator);
        try res.setInt(allocator, value);
        return res;
    }

    /// Initialize canonical `num_val / den_val` from native integers (`error.DivisionByZero` if `den == 0`).
    pub fn initRatio(allocator: Allocator, num_val: anytype, den_val: anytype) DivError!Rational {
        var res = try Rational.init(allocator);
        errdefer res.deinit(allocator);
        try res.setRatio(allocator, num_val, den_val);
        return res;
    }

    /// Initialize canonical `num_val / den_val` from two `Int`s (`error.DivisionByZero` if `den == 0`).
    pub fn initFromInts(allocator: Allocator, num_val: *const Int, den_val: *const Int) DivError!Rational {
        var res = try Rational.init(allocator);
        errdefer res.deinit(allocator);
        try res.setFromInts(allocator, num_val, den_val);
        return res;
    }

    /// Initialize exact canonical rational equal to IEEE 754 `f64` `val` (`NaN`/`Inf` -> `0/1`).
    pub fn initFloat64(allocator: Allocator, val: f64) Allocator.Error!Rational {
        var res = try Rational.init(allocator);
        errdefer res.deinit(allocator);
        try res.setFloat64(allocator, val);
        return res;
    }

    /// Initialize canonical rational by parsing `"num"` or `"num/den"` in `base`.
    pub fn initParse(allocator: Allocator, str: []const u8, base: u8) ParseError!Rational {
        var res = try Rational.init(allocator);
        errdefer res.deinit(allocator);
        try res.setParse(allocator, str, base);
        return res;
    }

    /// Assign `self = src`.
    pub fn set(self: *Rational, allocator: Allocator, src: *const Rational) Allocator.Error!void {
        try rational_mod.set(allocator, &self.raw, &src.raw);
    }

    /// Assign canonical `value / 1`.
    pub fn setInt(self: *Rational, allocator: Allocator, value: anytype) Allocator.Error!void {
        var tmp = try Int.initInt(allocator, value);
        defer tmp.deinit(allocator);
        try rational_mod.setInteger(allocator, &self.raw, &tmp.raw);
    }

    /// Assign canonical `num_val / den_val` from integers.
    pub fn setRatio(self: *Rational, allocator: Allocator, num_val: anytype, den_val: anytype) DivError!void {
        var n = try Int.initInt(allocator, num_val);
        defer n.deinit(allocator);
        var d = try Int.initInt(allocator, den_val);
        defer d.deinit(allocator);
        try self.setFromInts(allocator, &n, &d);
    }

    /// Assign and canonicalize `num_val / den_val` (`self` remains unchanged on error).
    pub fn setFromInts(self: *Rational, allocator: Allocator, num_val: *const Int, den_val: *const Int) DivError!void {
        if (den_val.isZero()) return error.DivisionByZero;
        var tmp = try Rational.init(allocator);
        defer tmp.deinit(allocator);
        try rational_mod.setNumerator(allocator, &tmp.raw, &num_val.raw);
        try rational_mod.setDenominator(allocator, &tmp.raw, &den_val.raw);
        try rational_mod.canonicalize(allocator, &tmp.raw);
        swap(self, &tmp);
    }

    /// Convert IEEE 754 `f64` `val` into exact canonical rational.
    pub fn setFloat64(self: *Rational, allocator: Allocator, val: f64) Allocator.Error!void {
        try rational_mod.setFloat64(allocator, &self.raw, val);
    }

    /// Convert multi-precision `Float` `val` into exact canonical rational.
    pub fn setFloat(self: *Rational, allocator: Allocator, val: *const Float) Allocator.Error!void {
        try rational_mod.setFloat(allocator, &self.raw, &val.raw);
    }

    /// Parse `"num"` or `"num/den"` in `base` and canonicalize (`self` unchanged on error).
    pub fn setParse(self: *Rational, allocator: Allocator, str: []const u8, base: u8) ParseError!void {
        var tmp = try Rational.init(allocator);
        defer tmp.deinit(allocator);
        switch (try rational_mod.parseSlice(allocator, &tmp.raw, str, base)) {
            .ok => {},
            .invalid_base => return error.InvalidBase,
            .invalid_syntax => return error.InvalidSyntax,
        }
        if (tmp.denominator().isZero()) return error.DivisionByZero;
        try rational_mod.canonicalize(allocator, &tmp.raw);
        swap(self, &tmp);
    }

    // Accessors & conversions

    /// Borrow immutable non-owning `Int.Const` view of the numerator (zero allocation).
    pub fn numerator(self: *const Rational) Int.Const {
        return Int.Const.borrowRaw(self.raw._mp_num);
    }

    /// Borrow immutable non-owning `Int.Const` view of the denominator (zero allocation).
    pub fn denominator(self: *const Rational) Int.Const {
        return Int.Const.borrowRaw(self.raw._mp_den);
    }

    /// Copy numerator into owned `out`.
    pub fn getNumerator(self: *const Rational, allocator: Allocator, out: *Int) Allocator.Error!void {
        try rational_mod.getNumerator(allocator, &out.raw, &self.raw);
    }

    /// Copy denominator into owned `out`.
    pub fn getDenominator(self: *const Rational, allocator: Allocator, out: *Int) Allocator.Error!void {
        try rational_mod.getDenominator(allocator, &out.raw, &self.raw);
    }

    /// Replace numerator **without canonicalizing**; call `canonicalize` before further arithmetic.
    pub fn setNumerator(self: *Rational, allocator: Allocator, new_num: *const Int) Allocator.Error!void {
        try rational_mod.setNumerator(allocator, &self.raw, &new_num.raw);
    }

    /// Replace denominator **without canonicalizing** (`error.DivisionByZero` if zero);
    /// call `canonicalize` afterwards before further arithmetic or sign queries.
    pub fn setDenominator(self: *Rational, allocator: Allocator, new_den: *const Int) DivError!void {
        if (new_den.isZero()) return error.DivisionByZero;
        try rational_mod.setDenominator(allocator, &self.raw, &new_den.raw);
    }

    /// Enforce canonical invariants (`den > 0`, `gcd(|num|, den) == 1`, `0 -> 0/1`).
    pub fn canonicalize(self: *Rational, allocator: Allocator) Allocator.Error!void {
        try rational_mod.canonicalize(allocator, &self.raw);
    }

    /// Convert to IEEE 754 `f64` truncated toward zero.
    pub fn toFloat64(self: *const Rational, allocator: Allocator) Allocator.Error!f64 {
        return rational_mod.toFloat64(allocator, &self.raw);
    }

    /// Truncate toward zero into integer `out`.
    pub fn toIntTruncating(self: *const Rational, allocator: Allocator, out: *Int) Allocator.Error!void {
        try rational_mod.toIntegerTruncating(allocator, &out.raw, &self.raw);
    }

    /// Format as owned ASCII `"num/den"` (or `"num"` if integer) in `base`; caller frees with `allocator.free`.
    pub fn toStringAlloc(self: *const Rational, allocator: Allocator, base: i8) (Allocator.Error || BaseError)![]u8 {
        const valid = (base == 0) or (base >= 2 and base <= 62) or (base <= -2 and base >= -36);
        if (!valid) return error.InvalidBase;
        return rational_mod.formatStringAlloc(allocator, base, &self.raw);
    }

    // Formatting

    /// Format `self` in decimal to `std.Io.Writer`.
    pub fn format(self: Rational, w: *std.Io.Writer) std.Io.Writer.Error!void {
        return self.formatNumber(w, .{ .mode = .decimal });
    }

    /// Format `self` to `std.Io.Writer` with optional width/alignment and radix `number.mode`.
    pub fn formatNumber(self: Rational, w: *std.Io.Writer, number: std.fmt.Number) std.Io.Writer.Error!void {
        if (integer_arith.compareU64(&self.raw._mp_den, 1) == 0) {
            return self.numerator().formatNumber(w, number);
        }
        if (number.width == null) {
            const elem_fmt: std.fmt.Number = .{
                .mode = number.mode,
                .case = number.case,
            };
            try self.numerator().formatNumber(w, elem_fmt);
            try w.writeByte('/');
            try self.denominator().formatNumber(w, elem_fmt);
            return;
        }

        const base: c_int = switch (number.mode) {
            .binary => 2,
            .octal => 8,
            .hex => if (number.case == .upper) -16 else 16,
            .decimal, .scientific => 10,
        };
        var stack_buf: [8192]u8 = undefined;
        var bfa = std.heap.BufferFirstAllocator.init(&stack_buf, memory.fallbackAllocator());
        const gpa = bfa.allocator();
        const s = rational_mod.formatStringAlloc(gpa, base, &self.raw) catch return error.WriteFailed;
        defer gpa.free(s);
        return w.alignBufferOptions(s, .{
            .width = number.width,
            .alignment = number.alignment,
            .fill = number.fill,
        });
    }

    // Comparisons

    /// Return `true` iff `self == 0`.
    pub fn isZero(self: Rational) bool {
        return self.raw._mp_num._mp_size == 0;
    }

    /// Return `true` iff `num < 0` (assumes canonical positive denominator).
    pub fn isNegative(self: Rational) bool {
        return self.raw._mp_num._mp_size < 0;
    }

    /// Return `true` iff `num > 0` (assumes canonical positive denominator).
    pub fn isPositive(self: Rational) bool {
        return self.raw._mp_num._mp_size > 0;
    }

    /// Return `true` iff canonical denominator equals `1`.
    pub fn isInteger(self: Rational) bool {
        return integer_arith.compareU64(&self.raw._mp_den, 1) == 0;
    }

    /// Return `-1`, `0`, or `+1` assuming canonical denominator `den > 0`.
    pub fn sign(self: Rational) i2 {
        return @intCast(rational_mod.sign(&self.raw));
    }

    /// Fast canonical equality check (`num` and `den` equal without reduction; assumes canonical inputs).
    pub fn eql(self: Rational, other: *const Rational) bool {
        return rational_mod.equal(&self.raw, &other.raw);
    }

    /// Exact ordering comparison `self` vs `other`.
    pub fn order(self: *const Rational, allocator: Allocator, other: *const Rational) Allocator.Error!std.math.Order {
        const c = try rational_mod.compare(allocator, &self.raw, &other.raw);
        if (c < 0) return .lt;
        if (c > 0) return .gt;
        return .eq;
    }

    /// Exact ordering comparison `self` vs integer `rhs`.
    pub fn orderInt(self: *const Rational, allocator: Allocator, rhs: *const Int) Allocator.Error!std.math.Order {
        const c = try rational_mod.compareInteger(allocator, &self.raw, &rhs.raw);
        if (c < 0) return .lt;
        if (c > 0) return .gt;
        return .eq;
    }

    /// Exact ordering comparison `self` vs signed ratio `num_val / den_val`.
    pub fn orderRatio(self: *const Rational, allocator: Allocator, num_val: i64, den_val: u64) DivError!std.math.Order {
        if (den_val == 0) return error.DivisionByZero;
        const c = try rational_mod.compareI64(allocator, &self.raw, num_val, den_val);
        if (c < 0) return .lt;
        if (c > 0) return .gt;
        return .eq;
    }

    // Arithmetic

    /// Compute canonical sum `self = a + b`.
    pub fn add(self: *Rational, allocator: Allocator, a: *const Rational, b: *const Rational) Allocator.Error!void {
        try rational_mod.add(allocator, &self.raw, &a.raw, &b.raw);
    }

    /// Compute canonical difference `self = a - b`.
    pub fn sub(self: *Rational, allocator: Allocator, a: *const Rational, b: *const Rational) Allocator.Error!void {
        try rational_mod.sub(allocator, &self.raw, &a.raw, &b.raw);
    }

    /// Compute canonical product `self = a * b`.
    pub fn mul(self: *Rational, allocator: Allocator, a: *const Rational, b: *const Rational) Allocator.Error!void {
        try rational_mod.mul(allocator, &self.raw, &a.raw, &b.raw);
    }

    /// Compute canonical quotient `self = a / b` (`error.DivisionByZero` if `b == 0`).
    pub fn div(self: *Rational, allocator: Allocator, a: *const Rational, b: *const Rational) DivError!void {
        if (b.isZero()) return error.DivisionByZero;
        try rational_mod.div(allocator, &self.raw, &a.raw, &b.raw);
    }

    /// Compute canonical reciprocal `self = 1 / a` (`error.DivisionByZero` if `a == 0`).
    pub fn invert(self: *Rational, allocator: Allocator, a: *const Rational) DivError!void {
        if (a.isZero()) return error.DivisionByZero;
        try rational_mod.invert(allocator, &self.raw, &a.raw);
    }

    /// Assign `self = -a`.
    pub fn neg(self: *Rational, allocator: Allocator, a: *const Rational) Allocator.Error!void {
        try rational_mod.neg(allocator, &self.raw, &a.raw);
    }

    /// Assign `self = |a|`.
    pub fn abs(self: *Rational, allocator: Allocator, a: *const Rational) Allocator.Error!void {
        try rational_mod.abs(allocator, &self.raw, &a.raw);
    }

    /// Canonical scaling `self = a * 2^bits`.
    pub fn mul2Exp(self: *Rational, allocator: Allocator, a: *const Rational, bits: usize) Allocator.Error!void {
        try rational_mod.mul2Exp(allocator, &self.raw, &a.raw, bits);
    }

    /// Canonical scaling `self = a / 2^bits`.
    pub fn div2Exp(self: *Rational, allocator: Allocator, a: *const Rational, bits: usize) Allocator.Error!void {
        try rational_mod.div2Exp(allocator, &self.raw, &a.raw, bits);
    }
};
