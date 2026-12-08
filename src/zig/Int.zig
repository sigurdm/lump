// SPDX-License-Identifier: MIT OR Apache-2.0
//! Idiomatic pure-Zig arbitrary-precision signed integer (`Int`) wrapper over `MpzStruct`.
//!
//! Design contracts:
//! - Explicit `std.mem.Allocator` on all allocating/mutating operations; safe under allocator OOM
//!   failure (see `tests.zig` `checkAllAllocationFailures` coverage).
//! - Destination-passing style (`try res.add(allocator, &a, &b)`) with full aliasing support
//!   (`try a.add(allocator, &a, &b)`).
//! - Zero-cost borrowed read-only views via `Int.Const` / `Const.fromLimbs` (`_mp_alloc = 0`).
//! - Raw C-struct ownership transfer via `fromRaw`/`toRaw`: caller MUST pass the matching allocator
//!   that allocated `_mp_d` (e.g. `lump.c.mpAllocator()` for structs obtained from C code).

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const limbs_radix = @import("../limbs/radix_conversion.zig");
const integer_core = @import("../integer/core.zig");
const integer_init = @import("../integer/init_set.zig");
const integer_arith = @import("../integer/arithmetic.zig");
const integer_div = @import("../integer/division.zig");
const integer_pow = @import("../integer/power_root.zig");
const integer_nt = @import("../integer/number_theory.zig");
const integer_bit = @import("../integer/bitwise.zig");

const Allocator = std.mem.Allocator;
pub const Limb = types.Limb;

/// Arbitrary-precision signed integer backed by an explicit `std.mem.Allocator`.
///
/// Value operations follow destination-style passing (`try res.add(allocator, &a, &b)`)
/// and support operand aliasing (`try a.add(allocator, &a, &b)`).
pub const Int = struct {
    raw: types.MpzStruct = .{
        ._mp_alloc = 0,
        ._mp_size = 0,
        ._mp_d = null,
    },

    /// Constant canonical zero (`_mp_alloc = 0, _mp_size = 0, _mp_d = null`); no `deinit` needed
    /// until mutated by an allocating method.
    pub const zero: Int = .{};

    /// Error set returned when parsing ASCII integer strings.
    pub const ParseError = Allocator.Error || error{ InvalidBase, InvalidSyntax };
    /// Error set returned by fixed-width integer conversion `toInt`.
    pub const ToIntError = error{ NegativeIntoUnsigned, Overflow };
    /// Error set returned by integer division/modulo operations on zero divisor.
    pub const DivError = Allocator.Error || error{DivisionByZero};
    /// Error set returned by square-root operations on negative input.
    pub const SqrtError = Allocator.Error || error{NegativeOperand};
    /// Error set returned by modular exponentiation `powMod` (`modulus == 0`, or `exp < 0` and non-invertible).
    pub const PowModError = Allocator.Error || error{ NotInvertible, DivisionByZero };
    /// Error set returned by constant-time `powModConstantTime` (`exp <= 0`, or `modulus <= 0` / even).
    pub const PowModConstantTimeError = Allocator.Error || error{ NonPositiveExponent, InvalidModulus };
    /// Error set returned by modular inversion `invertMod`.
    pub const InvertError = Allocator.Error || error{NotInvertible};
    /// Error set returned by $n$-th root methods (`n == 0` or even root of a negative integer).
    pub const RootError = Allocator.Error || error{ NegativeEvenRoot, ZeroDegree };
    /// Invalid string formatting base (valid range: `0`, `2..=62`, or `-36..=-2`).
    pub const BaseError = error{InvalidBase};

    /// Mantissa-and-binary-exponent pair returned by `toFloat64Exponent` (`value ~= mantissa * 2^exponent`).
    pub const Float64Exponent = struct {
        mantissa: f64,
        exponent: i64,
    };

    /// Result of `isProbablePrime` classification matching public GMP `mpz_probab_prime_p`.
    pub const Primality = enum {
        composite,
        probable_prime,
        prime,
    };

    /// Non-owning read-only view of an integer (for stack limb arrays or borrowed `MpzStruct`).
    /// The underlying `Int` is encapsulated behind `inner` so external callers must go through
    /// read-only `Const` methods or `asInt() -> *const Int` (`_mp_alloc == 0`).
    pub const Const = struct {
        inner: Int,

        /// Expose immutable pointer `*const Int` backed by this view (no heap allocation).
        pub fn asInt(self: *const Const) *const Int {
            return &self.inner;
        }

        /// Borrow a raw `MpzStruct` as a read-only `Const` (`_mp_alloc = 0`).
        pub fn borrowRaw(raw: types.MpzStruct) Const {
            return .{
                .inner = .{
                    .raw = .{
                        ._mp_alloc = 0,
                        ._mp_size = raw._mp_size,
                        ._mp_d = raw._mp_d,
                    },
                },
            };
        }

        /// Construct a non-owning constant `Int.Const` over normalized or unnormalized caller
        /// limbs `mag` (LSW-first). Trailing zero limbs are trimmed; caller retains ownership of `mag`.
        pub fn fromLimbs(mag: []const Limb, is_neg: bool) Const {
            var len = mag.len;
            while (len > 0 and mag[len - 1] == 0) len -= 1;
            if (len > std.math.maxInt(c_int)) @panic("limb count overflows c_int");
            const sz: c_int = @intCast(len);
            return .{
                .inner = .{
                    .raw = .{
                        ._mp_alloc = 0,
                        ._mp_size = if (len == 0) 0 else if (is_neg) -sz else sz,
                        ._mp_d = if (len == 0) null else @constCast(mag.ptr),
                    },
                },
            };
        }

        pub fn isZero(self: Const) bool {
            return self.inner.isZero();
        }
        pub fn isNegative(self: Const) bool {
            return self.inner.isNegative();
        }
        pub fn isPositive(self: Const) bool {
            return self.inner.isPositive();
        }
        pub fn isOdd(self: Const) bool {
            return self.inner.isOdd();
        }
        pub fn isEven(self: Const) bool {
            return self.inner.isEven();
        }
        pub fn sign(self: Const) i2 {
            return self.inner.sign();
        }
        pub fn bitLength(self: Const) usize {
            return self.inner.bitLength();
        }
        pub fn limbLength(self: Const) usize {
            return self.inner.limbLength();
        }
        pub fn limbs(self: Const) []const Limb {
            return self.inner.limbs();
        }
        pub fn sizeInBase(self: Const, base: u8) usize {
            return self.inner.sizeInBase(base);
        }
        pub fn order(self: Const, other: *const Int) std.math.Order {
            return self.inner.order(other);
        }
        pub fn orderAbs(self: Const, other: *const Int) std.math.Order {
            return self.inner.orderAbs(other);
        }
        pub fn eql(self: Const, other: *const Int) bool {
            return self.inner.eql(other);
        }
        pub fn orderInt(self: Const, rhs: anytype) std.math.Order {
            return self.inner.orderInt(rhs);
        }
        pub fn orderFloat64(self: Const, rhs: f64) std.math.Order {
            return self.inner.orderFloat64(rhs);
        }
        pub fn toInt(self: Const, comptime T: type) ToIntError!T {
            return self.inner.toInt(T);
        }
        pub fn toFloat64(self: Const) f64 {
            return self.inner.toFloat64();
        }
        pub fn toFloat64Exponent(self: Const) Float64Exponent {
            return self.inner.toFloat64Exponent();
        }
        pub fn byteLength(self: Const) usize {
            return self.inner.byteLength();
        }
        pub fn toBytesAlloc(self: Const, allocator: Allocator, endian: std.builtin.Endian) Allocator.Error![]u8 {
            return self.inner.toBytesAlloc(allocator, endian);
        }
        pub fn writeBytes(self: Const, out: []u8, endian: std.builtin.Endian) error{NoSpaceLeft}!usize {
            return self.inner.writeBytes(out, endian);
        }
        pub fn toStringAlloc(self: Const, allocator: Allocator, base: i8) (Allocator.Error || BaseError)![]u8 {
            return self.inner.toStringAlloc(allocator, base);
        }
        pub fn popCount(self: Const) ?usize {
            return self.inner.popCount();
        }
        pub fn testBit(self: Const, bit_index: usize) bool {
            return self.inner.testBit(bit_index);
        }
        pub fn format(self: Const, w: *std.Io.Writer) std.Io.Writer.Error!void {
            return self.inner.format(w);
        }
        pub fn formatNumber(self: Const, w: *std.Io.Writer, number: std.fmt.Number) std.Io.Writer.Error!void {
            return self.inner.formatNumber(w, number);
        }
    };

    // Lifecycle & raw interop

    /// Return lazy zero integer with no heap allocation (`deinit` optional while untouched).
    pub fn init() Int {
        return .{};
    }

    /// Initialize zero integer with preallocated storage for at least `bits` bits.
    pub fn initCapacity(allocator: Allocator, bits: usize) Allocator.Error!Int {
        var res = Int.zero;
        try integer_init.initCapacity(allocator, &res.raw, bits);
        return res;
    }

    /// Release owned limb storage using the same `allocator` used to allocate/mutate `self`.
    pub fn deinit(self: *Int, allocator: Allocator) void {
        integer_init.clear(allocator, &self.raw);
    }

    /// Allocate a deep copy of `self`.
    pub fn clone(self: *const Int, allocator: Allocator) Allocator.Error!Int {
        var res = Int.zero;
        errdefer res.deinit(allocator);
        try integer_init.set(allocator, &res.raw, &self.raw);
        return res;
    }

    /// Preallocate storage for at least `bits` bits without changing numeric value.
    pub fn ensureBitCapacity(self: *Int, allocator: Allocator, bits: usize) Allocator.Error!void {
        const needed = types.bitsToLimbs(bits);
        _ = try integer_core.ensureAllocation(allocator, &self.raw, needed);
    }

    /// Exchange contents of two `Int` values in $O(1)$.
    pub fn swap(a: *Int, b: *Int) void {
        integer_init.swap(&a.raw, &b.raw);
    }

    /// Return a borrowed non-owning `Const` view (`_mp_alloc = 0`) tied to `self`'s lifetime.
    pub fn toConst(self: *const Int) Const {
        return Const.borrowRaw(self.raw);
    }

    /// Take ownership of an initialized `MpzStruct`. Caller must later call `deinit` with the
    /// matching allocator that allocated `raw._mp_d` (`lump.c.mpAllocator()` for C-originated structs).
    pub fn fromRaw(raw: types.MpzStruct) Int {
        return .{ .raw = raw };
    }

    /// Relinquish ownership into a C `MpzStruct` and reset `self` to `Int.zero`.
    /// Free with matching allocator or `mpz_clear` if allocated with `lump.c.mpAllocator()`.
    pub fn toRaw(self: *Int) types.MpzStruct {
        const r = self.raw;
        self.raw = .{ ._mp_alloc = 0, ._mp_size = 0, ._mp_d = null };
        return r;
    }

    /// Borrow immutable C ABI `*const MpzStruct` pointer tied to `self`'s lifetime.
    pub fn asRaw(self: *const Int) *const types.MpzStruct {
        return &self.raw;
    }

    /// Borrow mutable C ABI `*MpzStruct` pointer (caller must ensure matching allocator semantics).
    pub fn asRawMutable(self: *Int) *types.MpzStruct {
        return &self.raw;
    }

    // Constructors & setters

    /// Initialize from any native integer or `comptime_int` (arbitrary bit width).
    pub fn initInt(allocator: Allocator, value: anytype) Allocator.Error!Int {
        var res = Int.zero;
        errdefer res.deinit(allocator);
        try res.setInt(allocator, value);
        return res;
    }

    /// Initialize from `f64`, truncating fractional bits toward zero (`NaN`/`Inf` -> `0`).
    pub fn initFloat64(allocator: Allocator, val: f64) Allocator.Error!Int {
        var res = Int.zero;
        errdefer res.deinit(allocator);
        try res.setFloat64(allocator, val);
        return res;
    }

    /// Initialize by parsing ASCII digits in `base` (`0` for `0x`/`0b`/`0` auto-detect, else `2..=62`).
    pub fn initParse(allocator: Allocator, str: []const u8, base: u8) ParseError!Int {
        var res = Int.zero;
        errdefer res.deinit(allocator);
        try res.setParse(allocator, str, base);
        return res;
    }

    /// Initialize non-negative `Int` from unsigned byte slice in specified `endian` byte order.
    pub fn initFromBytes(allocator: Allocator, bytes: []const u8, endian: std.builtin.Endian) Allocator.Error!Int {
        var res = Int.zero;
        errdefer res.deinit(allocator);
        try res.setFromBytes(allocator, bytes, endian);
        return res;
    }

    /// Assign `self = src`.
    pub fn set(self: *Int, allocator: Allocator, src: *const Int) Allocator.Error!void {
        try integer_init.set(allocator, &self.raw, &src.raw);
    }

    /// Assign from normalized or unnormalized LSW-first magnitude limbs `mag` and sign `is_neg`.
    pub fn setLimbs(self: *Int, allocator: Allocator, mag: []const Limb, is_neg: bool) Allocator.Error!void {
        try integer_core.setMagnitude(allocator, &self.raw, mag, is_neg);
    }

    /// Assign any Zig integer type or `comptime_int` (handles `0`-bit, signed, unsigned, and >64-bit types).
    pub fn setInt(self: *Int, allocator: Allocator, value: anytype) Allocator.Error!void {
        const T = @TypeOf(value);
        switch (@typeInfo(T)) {
            .comptime_int => {
                if (value == 0) {
                    self.raw._mp_size = 0;
                    return;
                }
                const is_neg = value < 0;
                comptime var mag = if (value < 0) -value else value;
                comptime var count: usize = 0;
                comptime var tmp = mag;
                inline while (tmp > 0) : (tmp >>= 64) {
                    count += 1;
                }
                var buf: [count]Limb = undefined;
                inline for (0..count) |i| {
                    buf[i] = @truncate(mag);
                    mag >>= 64;
                }
                try integer_core.setMagnitude(allocator, &self.raw, &buf, is_neg);
            },
            .int => |info| {
                if (info.bits == 0 or value == 0) {
                    self.raw._mp_size = 0;
                    return;
                }
                if (comptime info.bits <= 64) {
                    if (info.signedness == .signed) {
                        try integer_init.setI64(allocator, &self.raw, @as(i64, value));
                    } else {
                        try integer_init.setU64(allocator, &self.raw, @as(u64, value));
                    }
                    return;
                }
                const is_neg = if (info.signedness == .signed) value < 0 else false;
                const MagT = @Int(.unsigned, info.bits);
                var mag: MagT = if (info.signedness == .signed) @abs(value) else value;
                const max_limbs = (info.bits + 63) / 64;
                var buf: [max_limbs]Limb = undefined;
                var len: usize = 0;
                while (mag != 0) : (len += 1) {
                    buf[len] = @truncate(mag);
                    mag >>= 64;
                }
                try integer_core.setMagnitude(allocator, &self.raw, buf[0..len], is_neg);
            },
            else => @compileError("setInt requires an integer type, got " ++ @typeName(T)),
        }
    }

    /// Assign truncated integer part of IEEE 754 `f64` toward zero (`NaN`/`Inf` -> `0`).
    pub fn setFloat64(self: *Int, allocator: Allocator, val: f64) Allocator.Error!void {
        try integer_init.setFloat64(allocator, &self.raw, val);
    }

    /// Parse ASCII string `str` in `base` (`0` or `2..=62`; skips whitespace, rejects unary `+`).
    pub fn setParse(self: *Int, allocator: Allocator, str: []const u8, base: u8) ParseError!void {
        switch (try integer_init.parseSlice(allocator, &self.raw, str, base)) {
            .ok => {},
            .invalid_base => return error.InvalidBase,
            .invalid_syntax => return error.InvalidSyntax,
        }
    }

    /// Assign non-negative magnitude from raw byte array `bytes` in specified `endian` byte order.
    pub fn setFromBytes(self: *Int, allocator: Allocator, bytes: []const u8, endian: std.builtin.Endian) Allocator.Error!void {
        if (bytes.len == 0) {
            self.raw._mp_size = 0;
            return;
        }
        const limbs_needed = ((bytes.len - 1) >> 3) + 1;
        const dst = try integer_core.ensureAllocation(allocator, &self.raw, limbs_needed);
        @memset(dst[0..limbs_needed], 0);
        for (bytes, 0..) |byte, idx| {
            const le_byte_idx = if (endian == .little) idx else (bytes.len - 1 - idx);
            const limb_idx = le_byte_idx / 8;
            const shift: u6 = @intCast((le_byte_idx % 8) * 8);
            dst[limb_idx] |= @as(Limb, byte) << shift;
        }
        integer_core.normalize(&self.raw, limbs_needed, false);
    }

    // Conversions & serialization

    /// Exact conversion to any native signed or unsigned integer type `T`, returning
    /// `error.NegativeIntoUnsigned` or `error.Overflow` if out of range.
    pub fn toInt(self: Int, comptime T: type) ToIntError!T {
        const info = @typeInfo(T);
        if (info != .int) @compileError("toInt requires an integer type, got " ++ @typeName(T));
        const ii = info.int;

        if (self.isZero()) return 0;
        if (ii.bits == 0) {
            if (ii.signedness == .unsigned and self.isNegative()) return error.NegativeIntoUnsigned;
            return error.Overflow;
        }

        const bl = self.bitLength();
        const src = self.limbs();

        if (ii.signedness == .unsigned) {
            if (self.isNegative()) return error.NegativeIntoUnsigned;
            if (bl > ii.bits) return error.Overflow;
            if (comptime ii.bits <= 64) {
                return @intCast(src[0]);
            }
            var acc: T = 0;
            for (src, 0..) |w, i| {
                acc |= @as(T, w) << @intCast(i * 64);
            }
            return acc;
        }

        // Signed
        const MagT = @Int(.unsigned, ii.bits);
        if (!self.isNegative()) {
            if (bl > ii.bits - 1) return error.Overflow;
            if (comptime ii.bits <= 64) {
                return @intCast(src[0]);
            }
            var acc: MagT = 0;
            for (src, 0..) |w, i| {
                acc |= @as(MagT, w) << @intCast(i * 64);
            }
            return @intCast(acc);
        }

        if (bl > ii.bits) return error.Overflow;
        if (comptime ii.bits <= 64) {
            const w: u64 = src[0];
            const min_mag: u64 = @as(u64, 1) << @intCast(ii.bits - 1);
            if (w > min_mag) return error.Overflow;
            if (w == min_mag) return std.math.minInt(T);
            return -@as(T, @intCast(w));
        }

        var mag: MagT = 0;
        for (src, 0..) |w, i| {
            mag |= @as(MagT, w) << @intCast(i * 64);
        }
        const min_mag = @as(MagT, 1) << @intCast(ii.bits - 1);
        if (mag > min_mag) return error.Overflow;
        if (mag == min_mag) return std.math.minInt(T);
        return -@as(T, @intCast(mag));
    }

    /// Convert to `f64` truncated toward zero (`+/-inf` on overflow above `2^1024 - 2^971`).
    pub fn toFloat64(self: Int) f64 {
        return integer_init.toFloat64(&self.raw);
    }

    /// Decompose `self ~= mantissa * 2^exponent` with `0.5 <= |mantissa| < 1.0` (or `(0.0, 0)` if zero).
    pub fn toFloat64Exponent(self: Int) Float64Exponent {
        var e: i64 = 0;
        const m = integer_init.toFloat64Exponent(&e, &self.raw);
        return .{ .mantissa = m, .exponent = e };
    }

    /// Minimum number of bytes required to serialize `|self|` (`0` when `self == 0`).
    pub fn byteLength(self: Int) usize {
        if (self.isZero()) return 0;
        return (self.bitLength() + 7) / 8;
    }

    /// Serialize `|self|` into caller buffer `out` in `endian` order, returning bytes written.
    pub fn writeBytes(self: Int, out: []u8, endian: std.builtin.Endian) error{NoSpaceLeft}!usize {
        const needed = self.byteLength();
        if (out.len < needed) return error.NoSpaceLeft;
        const ls = self.limbs();
        for (0..needed) |i| {
            const limb = ls[i / 8];
            const byte: u8 = @truncate(limb >> @intCast((i % 8) * 8));
            const dst_idx = if (endian == .little) i else (needed - 1 - i);
            out[dst_idx] = byte;
        }
        return needed;
    }

    /// Allocate and serialize `|self|` as unsigned bytes in `endian` order; caller frees with `allocator.free`.
    pub fn toBytesAlloc(self: Int, allocator: Allocator, endian: std.builtin.Endian) Allocator.Error![]u8 {
        const needed = self.byteLength();
        const buf = try allocator.alloc(u8, needed);
        _ = self.writeBytes(buf, endian) catch unreachable;
        return buf;
    }

    /// Format `self` into an owned ASCII byte slice in `base` (`0`, `2..=62`, or `-36..=-2` for uppercase).
    /// Caller owns returned slice and frees with `allocator.free`.
    pub fn toStringAlloc(self: Int, allocator: Allocator, base: i8) (Allocator.Error || BaseError)![]u8 {
        const valid = (base == 0) or (base >= 2 and base <= 62) or (base <= -2 and base >= -36);
        if (!valid) return error.InvalidBase;
        return integer_init.formatStringAlloc(allocator, base, &self.raw);
    }

    // Formatting (std.Io.Writer `{f}`, `{d}`, `{b}`, `{o}`, `{x}`, `{X}`)

    /// Format `self` as signed base-10 decimal to `std.Io.Writer` (`std.fmt` `{f}` / `{}`).
    pub fn format(self: Int, w: *std.Io.Writer) std.Io.Writer.Error!void {
        return self.formatNumber(w, .{ .mode = .decimal });
    }

    inline fn extractBits(ls: []const Limb, bit_idx: usize, comptime width: u6) u8 {
        const word = bit_idx / 64;
        const off: u6 = @intCast(bit_idx % 64);
        var val: u64 = ls[word] >> off;
        if (@as(usize, off) + width > 64 and word + 1 < ls.len) {
            val |= ls[word + 1] << @intCast(64 - @as(u7, off));
        }
        return @intCast(val & ((@as(u64, 1) << width) - 1));
    }

    fn writeAlignedPow2(
        self: Int,
        w: *std.Io.Writer,
        number: std.fmt.Number,
        comptime bits_per_digit: u6,
    ) std.Io.Writer.Error!void {
        if (self.isZero()) {
            return w.alignBufferOptions("0", .{
                .width = number.width,
                .alignment = number.alignment,
                .fill = number.fill,
            });
        }

        const bl = self.bitLength();
        const n_digits = (bl + bits_per_digit - 1) / bits_per_digit;
        const sign_len: usize = @intFromBool(self.isNegative());
        const content_len = sign_len + n_digits;

        const width = number.width orelse content_len;
        const padding = if (content_len < width) width - content_len else 0;
        const left_pad = switch (number.alignment) {
            .left => 0,
            .center => padding / 2,
            .right => padding,
        };
        const right_pad = padding - left_pad;

        if (left_pad > 0) try w.splatByteAll(number.fill, left_pad);
        if (sign_len != 0) try w.writeByte('-');

        const ls = self.limbs();
        const digits_tbl = if (number.case == .upper) "0123456789ABCDEF" else "0123456789abcdef";
        var d_idx: usize = n_digits;
        while (d_idx > 0) {
            d_idx -= 1;
            const d = extractBits(ls, d_idx * bits_per_digit, bits_per_digit);
            try w.writeByte(digits_tbl[d]);
        }

        if (right_pad > 0) try w.splatByteAll(number.fill, right_pad);
    }

    /// Format `self` to `std.Io.Writer` honoring `std.fmt.Number` (binary/octal/hex/decimal + width/alignment).
    /// Uses stack workspace for integers up to 128 limbs and falls back to `std.heap.page_allocator` above.
    pub fn formatNumber(self: Int, w: *std.Io.Writer, number: std.fmt.Number) std.Io.Writer.Error!void {
        const align_opts: std.fmt.Options = .{
            .width = number.width,
            .alignment = number.alignment,
            .fill = number.fill,
        };
        switch (number.mode) {
            .binary => return self.writeAlignedPow2(w, number, 1),
            .octal => return self.writeAlignedPow2(w, number, 3),
            .hex => return self.writeAlignedPow2(w, number, 4),
            .decimal, .scientific => {
                if (self.isZero()) return w.alignBufferOptions("0", align_opts);
                const ls = self.limbs();
                if (ls.len <= 128) {
                    var work: [128]Limb = undefined;
                    @memcpy(work[0..ls.len], ls);
                    // 128 limbs * 64 bits * log10(2) <= 2467 digits + sign
                    var out_buf: [2600]u8 = undefined;
                    var start: usize = 0;
                    if (self.isNegative()) {
                        out_buf[0] = '-';
                        start = 1;
                    }
                    const nd = limbs_radix.formatDigitsBasecase(out_buf[start..].ptr, 10, work[0..ls.len]);
                    for (out_buf[start .. start + nd]) |*ch| ch.* += '0';
                    return w.alignBufferOptions(out_buf[0 .. start + nd], align_opts);
                }
                const fb_alloc = memory.fallbackAllocator();
                const s = integer_init.formatStringAlloc(fb_alloc, 10, &self.raw) catch {
                    return error.WriteFailed;
                };
                defer fb_alloc.free(s);
                return w.alignBufferOptions(s, align_opts);
            },
        }
    }

    // Queries & comparisons

    /// Return `true` iff `self == 0`.
    pub fn isZero(self: Int) bool {
        return self.raw._mp_size == 0;
    }

    /// Return `true` iff `self < 0`.
    pub fn isNegative(self: Int) bool {
        return self.raw._mp_size < 0;
    }

    /// Return `true` iff `self > 0`.
    pub fn isPositive(self: Int) bool {
        return self.raw._mp_size > 0;
    }

    /// Return `true` iff `self` is odd.
    pub fn isOdd(self: Int) bool {
        return integer_init.isOdd(&self.raw) != 0;
    }

    /// Return `true` iff `self` is even.
    pub fn isEven(self: Int) bool {
        return integer_init.isEven(&self.raw) != 0;
    }

    /// Return `-1`, `0`, or `1` indicating sign of `self`.
    pub fn sign(self: Int) i2 {
        return @intCast(integer_arith.sign(&self.raw));
    }

    /// Return `ceil(log2(|self| + 1))` (`0` if `self == 0`).
    pub fn bitLength(self: Int) usize {
        return integer_core.bitLength(&self.raw);
    }

    /// Return normalized limb count of `|self|` (`0` if zero).
    pub fn limbLength(self: Int) usize {
        return integer_core.magnitudeLength(&self.raw);
    }

    /// Borrow immutable LSW-first normalized magnitude limbs (empty slice if zero).
    pub fn limbs(self: Int) []const Limb {
        return integer_core.limbsConst(&self.raw);
    }

    /// Estimated digit count in `base` (`2..=62`; `1` for zero; exact or `exact + 1`).
    pub fn sizeInBase(self: Int, base: u8) usize {
        if (base < 2 or base > 62) @panic("Int.sizeInBase: base must be in 2..=62");
        return integer_init.sizeInBase(&self.raw, base);
    }

    /// Signed ordering comparison against `other`.
    pub fn order(self: Int, other: *const Int) std.math.Order {
        const c = integer_arith.compare(&self.raw, &other.raw);
        if (c < 0) return .lt;
        if (c > 0) return .gt;
        return .eq;
    }

    /// Magnitude comparison `|self|` vs `|other|`.
    pub fn orderAbs(self: Int, other: *const Int) std.math.Order {
        const c = integer_arith.compareAbs(&self.raw, &other.raw);
        if (c < 0) return .lt;
        if (c > 0) return .gt;
        return .eq;
    }

    /// Exact equality predicate `self == other`.
    pub fn eql(self: Int, other: *const Int) bool {
        return self.order(other) == .eq;
    }

    /// Exact signed comparison against any native integer type or `comptime_int`.
    pub fn orderInt(self: Int, rhs: anytype) std.math.Order {
        const T = @TypeOf(rhs);
        switch (@typeInfo(T)) {
            .comptime_int => {
                if (rhs == 0) {
                    return switch (self.sign()) {
                        -1 => .lt,
                        0 => .eq,
                        1 => .gt,
                    };
                }
                const is_neg = rhs < 0;
                comptime var mag = if (rhs < 0) -rhs else rhs;
                comptime var count: usize = 0;
                comptime var tmp = mag;
                inline while (tmp > 0) : (tmp >>= 64) {
                    count += 1;
                }
                var buf: [count]Limb = undefined;
                inline for (0..count) |i| {
                    buf[i] = @truncate(mag);
                    mag >>= 64;
                }
                const rhs_c = Const.fromLimbs(&buf, is_neg);
                return self.order(rhs_c.asInt());
            },
            .int => |info| {
                if (info.bits == 0) {
                    return switch (self.sign()) {
                        -1 => .lt,
                        0 => .eq,
                        1 => .gt,
                    };
                }
                if (comptime info.bits <= 64) {
                    const c = if (info.signedness == .signed)
                        integer_arith.compareI64(&self.raw, @as(i64, rhs))
                    else
                        integer_arith.compareU64(&self.raw, @as(u64, rhs));
                    if (c < 0) return .lt;
                    if (c > 0) return .gt;
                    return .eq;
                }
                if (rhs == 0) {
                    return switch (self.sign()) {
                        -1 => .lt,
                        0 => .eq,
                        1 => .gt,
                    };
                }
                const is_neg = if (info.signedness == .signed) rhs < 0 else false;
                const MagT = @Int(.unsigned, info.bits);
                var mag: MagT = if (info.signedness == .signed) @abs(rhs) else rhs;
                const max_limbs = (info.bits + 63) / 64;
                var buf: [max_limbs]Limb = undefined;
                var len: usize = 0;
                while (mag != 0) : (len += 1) {
                    buf[len] = @truncate(mag);
                    mag >>= 64;
                }
                const rhs_c = Const.fromLimbs(buf[0..len], is_neg);
                return self.order(rhs_c.asInt());
            },
            else => @compileError("orderInt requires an integer type, got " ++ @typeName(T)),
        }
    }

    /// Exact comparison against IEEE 754 `f64` (`mpz_cmp_d`; `.eq` on `NaN`).
    pub fn orderFloat64(self: Int, rhs: f64) std.math.Order {
        const c = integer_arith.compareFloat64(&self.raw, rhs);
        if (c < 0) return .lt;
        if (c > 0) return .gt;
        return .eq;
    }

    // Arithmetic

    pub fn add(self: *Int, allocator: Allocator, a: *const Int, b: *const Int) Allocator.Error!void {
        try integer_arith.add(allocator, &self.raw, &a.raw, &b.raw);
    }

    pub fn addU64(self: *Int, allocator: Allocator, a: *const Int, b: u64) Allocator.Error!void {
        try integer_arith.addU64(allocator, &self.raw, &a.raw, b);
    }

    pub fn sub(self: *Int, allocator: Allocator, a: *const Int, b: *const Int) Allocator.Error!void {
        try integer_arith.sub(allocator, &self.raw, &a.raw, &b.raw);
    }

    pub fn subU64(self: *Int, allocator: Allocator, a: *const Int, b: u64) Allocator.Error!void {
        try integer_arith.subU64(allocator, &self.raw, &a.raw, b);
    }

    pub fn u64Sub(self: *Int, allocator: Allocator, a: u64, b: *const Int) Allocator.Error!void {
        try integer_arith.u64Sub(allocator, &self.raw, a, &b.raw);
    }

    pub fn mul(self: *Int, allocator: Allocator, a: *const Int, b: *const Int) Allocator.Error!void {
        try integer_arith.mul(allocator, &self.raw, &a.raw, &b.raw);
    }

    pub fn mulU64(self: *Int, allocator: Allocator, a: *const Int, b: u64) Allocator.Error!void {
        try integer_arith.mulU64(allocator, &self.raw, &a.raw, b);
    }

    pub fn mulI64(self: *Int, allocator: Allocator, a: *const Int, b: i64) Allocator.Error!void {
        try integer_arith.mulI64(allocator, &self.raw, &a.raw, b);
    }

    pub fn addMul(self: *Int, allocator: Allocator, a: *const Int, b: *const Int) Allocator.Error!void {
        try integer_arith.addMul(allocator, &self.raw, &a.raw, &b.raw);
    }

    pub fn addMulU64(self: *Int, allocator: Allocator, a: *const Int, b: u64) Allocator.Error!void {
        try integer_arith.addMulU64(allocator, &self.raw, &a.raw, b);
    }

    pub fn subMul(self: *Int, allocator: Allocator, a: *const Int, b: *const Int) Allocator.Error!void {
        try integer_arith.subMul(allocator, &self.raw, &a.raw, &b.raw);
    }

    pub fn subMulU64(self: *Int, allocator: Allocator, a: *const Int, b: u64) Allocator.Error!void {
        try integer_arith.subMulU64(allocator, &self.raw, &a.raw, b);
    }

    pub fn shiftLeft(self: *Int, allocator: Allocator, a: *const Int, bits: usize) Allocator.Error!void {
        try integer_arith.mul2Exp(allocator, &self.raw, &a.raw, bits);
    }

    pub fn negate(self: *Int) void {
        self.raw._mp_size = -self.raw._mp_size;
    }

    pub fn neg(self: *Int, allocator: Allocator, a: *const Int) Allocator.Error!void {
        try integer_arith.neg(allocator, &self.raw, &a.raw);
    }

    pub fn absInPlace(self: *Int) void {
        if (self.raw._mp_size < 0) self.raw._mp_size = -self.raw._mp_size;
    }

    pub fn abs(self: *Int, allocator: Allocator, a: *const Int) Allocator.Error!void {
        try integer_arith.abs(allocator, &self.raw, &a.raw);
    }

    // Division & divisibility

    pub fn divTruncating(self: *Int, allocator: Allocator, n: *const Int, d: *const Int) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        try integer_div.divTruncating(allocator, &self.raw, &n.raw, &d.raw);
    }
    pub fn remTruncating(self: *Int, allocator: Allocator, n: *const Int, d: *const Int) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        try integer_div.remTruncating(allocator, &self.raw, &n.raw, &d.raw);
    }
    pub fn divRemTruncating(q: *Int, allocator: Allocator, r: *Int, n: *const Int, d: *const Int) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        try integer_div.divRemTruncating(allocator, &q.raw, &r.raw, &n.raw, &d.raw);
    }

    pub fn divFloor(self: *Int, allocator: Allocator, n: *const Int, d: *const Int) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        try integer_div.divFloor(allocator, &self.raw, &n.raw, &d.raw);
    }
    pub fn remFloor(self: *Int, allocator: Allocator, n: *const Int, d: *const Int) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        try integer_div.remFloor(allocator, &self.raw, &n.raw, &d.raw);
    }
    pub fn divRemFloor(q: *Int, allocator: Allocator, r: *Int, n: *const Int, d: *const Int) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        try integer_div.divRemFloor(allocator, &q.raw, &r.raw, &n.raw, &d.raw);
    }

    pub fn divCeiling(self: *Int, allocator: Allocator, n: *const Int, d: *const Int) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        try integer_div.divCeiling(allocator, &self.raw, &n.raw, &d.raw);
    }
    pub fn remCeiling(self: *Int, allocator: Allocator, n: *const Int, d: *const Int) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        try integer_div.remCeiling(allocator, &self.raw, &n.raw, &d.raw);
    }
    pub fn divRemCeiling(q: *Int, allocator: Allocator, r: *Int, n: *const Int, d: *const Int) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        try integer_div.divRemCeiling(allocator, &q.raw, &r.raw, &n.raw, &d.raw);
    }

    pub fn mod(self: *Int, allocator: Allocator, n: *const Int, d: *const Int) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        try integer_div.mod(allocator, &self.raw, &n.raw, &d.raw);
    }

    pub fn divExact(self: *Int, allocator: Allocator, n: *const Int, d: *const Int) DivError!void {
        if (d.isZero()) return error.DivisionByZero;
        try integer_div.divExact(allocator, &self.raw, &n.raw, &d.raw);
    }
    pub fn divExactU64(self: *Int, allocator: Allocator, n: *const Int, d: u64) DivError!void {
        if (d == 0) return error.DivisionByZero;
        try integer_div.divExactU64(allocator, &self.raw, &n.raw, d);
    }

    pub fn divTruncatingU64(self: *Int, allocator: Allocator, n: *const Int, d: u64) DivError!u64 {
        if (d == 0) return error.DivisionByZero;
        return integer_div.divTruncatingU64(allocator, &self.raw, &n.raw, d);
    }
    pub fn divFloorU64(self: *Int, allocator: Allocator, n: *const Int, d: u64) DivError!u64 {
        if (d == 0) return error.DivisionByZero;
        return integer_div.divFloorU64(allocator, &self.raw, &n.raw, d);
    }
    pub fn divCeilingU64(self: *Int, allocator: Allocator, n: *const Int, d: u64) DivError!u64 {
        if (d == 0) return error.DivisionByZero;
        return integer_div.divCeilingU64(allocator, &self.raw, &n.raw, d);
    }
    pub fn modU64(self: Int, d: u64) error{DivisionByZero}!u64 {
        if (d == 0) return error.DivisionByZero;
        return integer_div.modFloorU64(&self.raw, d);
    }

    pub fn shiftRightTruncating(self: *Int, allocator: Allocator, n: *const Int, bits: usize) Allocator.Error!void {
        try integer_div.divTruncating2Exp(allocator, &self.raw, &n.raw, bits);
    }
    pub fn remTruncating2Exp(self: *Int, allocator: Allocator, n: *const Int, bits: usize) Allocator.Error!void {
        try integer_div.remTruncating2Exp(allocator, &self.raw, &n.raw, bits);
    }
    pub fn shiftRightFloor(self: *Int, allocator: Allocator, n: *const Int, bits: usize) Allocator.Error!void {
        try integer_div.divFloor2Exp(allocator, &self.raw, &n.raw, bits);
    }
    pub fn remFloor2Exp(self: *Int, allocator: Allocator, n: *const Int, bits: usize) Allocator.Error!void {
        try integer_div.remFloor2Exp(allocator, &self.raw, &n.raw, bits);
    }
    pub fn shiftRightCeiling(self: *Int, allocator: Allocator, n: *const Int, bits: usize) Allocator.Error!void {
        try integer_div.divCeiling2Exp(allocator, &self.raw, &n.raw, bits);
    }
    pub fn remCeiling2Exp(self: *Int, allocator: Allocator, n: *const Int, bits: usize) Allocator.Error!void {
        try integer_div.remCeiling2Exp(allocator, &self.raw, &n.raw, bits);
    }

    pub fn isDivisibleBy(self: Int, allocator: Allocator, d: *const Int) Allocator.Error!bool {
        return integer_div.isDivisible(allocator, &self.raw, &d.raw);
    }
    pub fn isDivisibleByU64(self: Int, d: u64) bool {
        return integer_div.isDivisibleU64(&self.raw, d);
    }
    pub fn isDivisibleBy2Exp(self: Int, bits: usize) bool {
        return integer_div.isDivisible2Exp(&self.raw, bits);
    }
    pub fn isCongruent(self: Int, allocator: Allocator, c: *const Int, d: *const Int) Allocator.Error!bool {
        return integer_div.isCongruent(allocator, &self.raw, &c.raw, &d.raw);
    }
    pub fn isCongruentU64(self: Int, c: u64, d: u64) bool {
        return integer_div.isCongruentU64(&self.raw, c, d);
    }
    pub fn isCongruent2Exp(self: Int, allocator: Allocator, c: *const Int, bits: usize) Allocator.Error!bool {
        return integer_div.isCongruent2Exp(allocator, &self.raw, &c.raw, bits);
    }

    // Powers & roots

    pub fn pow(self: *Int, allocator: Allocator, base: *const Int, exp: u64) Allocator.Error!void {
        try integer_pow.powU64(allocator, &self.raw, &base.raw, exp);
    }

    pub fn powU64(self: *Int, allocator: Allocator, base: u64, exp: u64) Allocator.Error!void {
        try integer_pow.u64PowU64(allocator, &self.raw, base, exp);
    }

    pub fn powMod(self: *Int, allocator: Allocator, base: *const Int, exp: *const Int, modulus: *const Int) PowModError!void {
        if (modulus.isZero()) return error.DivisionByZero;
        if (!(try integer_pow.powMod(allocator, &self.raw, &base.raw, &exp.raw, &modulus.raw))) {
            return error.NotInvertible;
        }
    }

    pub fn powModU64(self: *Int, allocator: Allocator, base: *const Int, exp: u64, modulus: *const Int) DivError!void {
        if (modulus.isZero()) return error.DivisionByZero;
        try integer_pow.powModU64(allocator, &self.raw, &base.raw, exp, &modulus.raw);
    }

    pub fn powModConstantTime(self: *Int, allocator: Allocator, base: *const Int, exp: *const Int, modulus: *const Int) PowModConstantTimeError!void {
        if (!exp.isPositive()) return error.NonPositiveExponent;
        if (!modulus.isPositive() or modulus.isEven()) return error.InvalidModulus;
        try integer_pow.powModConstantTime(allocator, &self.raw, &base.raw, &exp.raw, &modulus.raw);
    }

    pub fn sqrt(self: *Int, allocator: Allocator, a: *const Int) SqrtError!void {
        if (a.isNegative()) return error.NegativeOperand;
        try integer_pow.sqrt(allocator, &self.raw, &a.raw);
    }

    pub fn sqrtRem(self: *Int, allocator: Allocator, rem: *Int, a: *const Int) SqrtError!void {
        if (a.isNegative()) return error.NegativeOperand;
        try integer_pow.sqrtRem(allocator, &self.raw, &rem.raw, &a.raw);
    }

    pub fn root(self: *Int, allocator: Allocator, op: *const Int, n: u64) RootError!bool {
        if (n == 0) return error.ZeroDegree;
        if (op.isNegative() and (n & 1) == 0) return error.NegativeEvenRoot;
        return integer_pow.root(allocator, &self.raw, &op.raw, n);
    }

    pub fn rootRem(self: *Int, allocator: Allocator, rem: *Int, op: *const Int, n: u64) RootError!bool {
        if (n == 0) return error.ZeroDegree;
        if (op.isNegative() and (n & 1) == 0) return error.NegativeEvenRoot;
        return integer_pow.rootRem(allocator, &self.raw, &rem.raw, &op.raw, n);
    }

    pub fn isPerfectSquare(self: Int, allocator: Allocator) Allocator.Error!bool {
        return integer_pow.isPerfectSquare(allocator, &self.raw);
    }

    pub fn isPerfectPower(self: Int, allocator: Allocator) Allocator.Error!bool {
        return integer_pow.isPerfectPower(allocator, &self.raw);
    }

    // Number theory

    pub fn gcd(self: *Int, allocator: Allocator, a: *const Int, b: *const Int) Allocator.Error!void {
        try integer_nt.gcd(allocator, &self.raw, &a.raw, &b.raw);
    }

    pub fn gcdU64(rop: ?*Int, allocator: Allocator, a: *const Int, b: u64) Allocator.Error!u64 {
        return integer_nt.gcdU64(allocator, if (rop) |r| &r.raw else null, &a.raw, b);
    }

    pub fn extendedGcd(self: *Int, allocator: Allocator, s: ?*Int, t: ?*Int, a: *const Int, b: *const Int) Allocator.Error!void {
        try integer_nt.extendedGcd(
            allocator,
            &self.raw,
            if (s) |sp| &sp.raw else null,
            if (t) |tp| &tp.raw else null,
            &a.raw,
            &b.raw,
        );
    }

    pub fn lcm(self: *Int, allocator: Allocator, a: *const Int, b: *const Int) Allocator.Error!void {
        try integer_nt.lcm(allocator, &self.raw, &a.raw, &b.raw);
    }

    pub fn lcmU64(self: *Int, allocator: Allocator, a: *const Int, b: u64) Allocator.Error!void {
        try integer_nt.lcmU64(allocator, &self.raw, &a.raw, b);
    }

    pub fn invertMod(self: *Int, allocator: Allocator, a: *const Int, m: *const Int) InvertError!void {
        if (!(try integer_nt.invert(allocator, &self.raw, &a.raw, &m.raw))) {
            return error.NotInvertible;
        }
    }

    pub fn jacobi(a: *const Int, allocator: Allocator, b: *const Int) Allocator.Error!i2 {
        return @intCast(try integer_nt.jacobi(allocator, &a.raw, &b.raw));
    }

    pub fn legendre(a: *const Int, allocator: Allocator, p: *const Int) Allocator.Error!i2 {
        return @intCast(try integer_nt.legendre(allocator, &a.raw, &p.raw));
    }

    pub fn kronecker(a: *const Int, allocator: Allocator, b: *const Int) Allocator.Error!i2 {
        return @intCast(try integer_nt.kronecker(allocator, &a.raw, &b.raw));
    }

    pub fn kroneckerI64(a: *const Int, allocator: Allocator, b: i64) Allocator.Error!i2 {
        return @intCast(try integer_nt.kroneckerI64(allocator, &a.raw, b));
    }

    pub fn kroneckerU64(a: *const Int, allocator: Allocator, b: u64) Allocator.Error!i2 {
        return @intCast(try integer_nt.kroneckerU64(allocator, &a.raw, b));
    }

    pub fn removeFactor(self: *Int, allocator: Allocator, op: *const Int, factor: *const Int) Allocator.Error!usize {
        return integer_nt.removeFactor(allocator, &self.raw, &op.raw, &factor.raw);
    }

    pub fn isProbablePrime(self: *const Int, allocator: Allocator, reps: u32) Allocator.Error!Primality {
        const clamped_reps: c_int = @intCast(@min(reps, @as(u32, std.math.maxInt(c_int))));
        const res = try integer_nt.isProbablePrime(allocator, &self.raw, clamped_reps);
        return switch (res) {
            2 => .prime,
            1 => .probable_prime,
            else => .composite,
        };
    }

    pub fn nextPrime(self: *Int, allocator: Allocator, op: *const Int) Allocator.Error!void {
        try integer_nt.nextPrime(allocator, &self.raw, &op.raw);
    }

    pub fn previousPrime(self: *Int, allocator: Allocator, op: *const Int) Allocator.Error!bool {
        return (try integer_nt.previousPrime(allocator, &self.raw, &op.raw)) != 0;
    }

    pub fn factorial(self: *Int, allocator: Allocator, n: u64) Allocator.Error!void {
        try integer_nt.factorialU64(allocator, &self.raw, n);
    }

    pub fn doubleFactorial(self: *Int, allocator: Allocator, n: u64) Allocator.Error!void {
        try integer_nt.doubleFactorialU64(allocator, &self.raw, n);
    }

    pub fn multiFactorial(self: *Int, allocator: Allocator, n: u64, m: u64) Allocator.Error!void {
        try integer_nt.multiFactorialU64(allocator, &self.raw, n, m);
    }

    pub fn primorial(self: *Int, allocator: Allocator, n: u64) Allocator.Error!void {
        try integer_nt.primorialU64(allocator, &self.raw, n);
    }

    pub fn binomial(self: *Int, allocator: Allocator, n: *const Int, k: u64) Allocator.Error!void {
        try integer_nt.binomialU64(allocator, &self.raw, &n.raw, k);
    }

    pub fn binomialU64(self: *Int, allocator: Allocator, n: u64, k: u64) Allocator.Error!void {
        try integer_nt.binomialU64U64(allocator, &self.raw, n, k);
    }

    pub fn fibonacci(self: *Int, allocator: Allocator, n: u64) Allocator.Error!void {
        try integer_nt.fibonacciU64(allocator, &self.raw, n);
    }

    pub fn fibonacci2(f_n: *Int, allocator: Allocator, f_n_minus_1: *Int, n: u64) Allocator.Error!void {
        try integer_nt.fibonacci2U64(allocator, &f_n.raw, &f_n_minus_1.raw, n);
    }

    pub fn lucas(self: *Int, allocator: Allocator, n: u64) Allocator.Error!void {
        try integer_nt.lucasU64(allocator, &self.raw, n);
    }

    pub fn lucas2(l_n: *Int, allocator: Allocator, l_n_minus_1: *Int, n: u64) Allocator.Error!void {
        try integer_nt.lucas2U64(allocator, &l_n.raw, &l_n_minus_1.raw, n);
    }

    // Bitwise

    pub fn bitAnd(self: *Int, allocator: Allocator, a: *const Int, b: *const Int) Allocator.Error!void {
        try integer_bit.bitAnd(allocator, &self.raw, &a.raw, &b.raw);
    }

    pub fn bitOr(self: *Int, allocator: Allocator, a: *const Int, b: *const Int) Allocator.Error!void {
        try integer_bit.bitOr(allocator, &self.raw, &a.raw, &b.raw);
    }

    pub fn bitXor(self: *Int, allocator: Allocator, a: *const Int, b: *const Int) Allocator.Error!void {
        try integer_bit.bitXor(allocator, &self.raw, &a.raw, &b.raw);
    }

    pub fn bitNot(self: *Int, allocator: Allocator, a: *const Int) Allocator.Error!void {
        try integer_bit.bitNot(allocator, &self.raw, &a.raw);
    }

    pub fn popCount(self: Int) ?usize {
        return integer_bit.popCount(&self.raw);
    }

    pub fn hammingDistance(self: Int, allocator: Allocator, other: *const Int) Allocator.Error!?usize {
        return integer_bit.hammingDistance(allocator, &self.raw, &other.raw);
    }

    pub fn scan0(self: Int, allocator: Allocator, starting_bit: usize) Allocator.Error!?usize {
        return integer_bit.scan0(allocator, &self.raw, starting_bit);
    }

    pub fn scan1(self: Int, allocator: Allocator, starting_bit: usize) Allocator.Error!?usize {
        return integer_bit.scan1(allocator, &self.raw, starting_bit);
    }

    pub fn testBit(self: Int, bit_index: usize) bool {
        return integer_bit.testBit(&self.raw, bit_index);
    }

    pub fn setBit(self: *Int, allocator: Allocator, bit_index: usize) Allocator.Error!void {
        try integer_bit.setBit(allocator, &self.raw, bit_index);
    }

    pub fn clearBit(self: *Int, allocator: Allocator, bit_index: usize) Allocator.Error!void {
        try integer_bit.clearBit(allocator, &self.raw, bit_index);
    }

    pub fn toggleBit(self: *Int, allocator: Allocator, bit_index: usize) Allocator.Error!void {
        try integer_bit.toggleBit(allocator, &self.raw, bit_index);
    }
};
