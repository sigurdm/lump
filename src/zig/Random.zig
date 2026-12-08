// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Zig pseudo-random number generator (`Random`) wrapping `RandStateStruct`.
//!
//! **WARNING**: Wraps Mersenne Twister (`MT19937`) and linear congruential (`LCG`) generators
//! which are strictly deterministic simulation/testing PRNGs — **NOT cryptographically secure**.
//! Do not use for key generation, nonces, or security-sensitive randomness.

const std = @import("std");
const types = @import("../types.zig");
const random_mod = @import("../random/random.zig");
const Int = @import("Int.zig").Int;
const Float = @import("Float.zig").Float;

const Allocator = std.mem.Allocator;

/// Deterministic pseudo-random number generator (`MT19937` or power-of-two LCG).
/// Not cryptographically secure.
pub const Random = struct {
    raw: types.RandStateStruct,

    /// Error set returned by `initLinearCongruential2ExpSize` (`error.InvalidSize` when requested step bits > 128).
    pub const InitError = Allocator.Error || error{InvalidSize};
    /// Error set returned by uniform range sampling (`belowU64`/`fillIntBelow`/`intBelow`) on non-positive bound.
    pub const RangeError = Allocator.Error || error{InvalidUpperBound};

    /// Initialize default PRNG (Mersenne Twister MT19937, seeded to `5489`).
    pub fn initDefault(allocator: Allocator) Allocator.Error!Random {
        var s: types.RandStateStruct = undefined;
        try random_mod.initDefault(allocator, &s);
        return .{ .raw = s };
    }

    /// Initialize Mersenne Twister (`MT19937`) generator.
    pub fn initMersenneTwister(allocator: Allocator) Allocator.Error!Random {
        var s: types.RandStateStruct = undefined;
        try random_mod.initMersenneTwister(allocator, &s);
        return .{ .raw = s };
    }

    /// Initialize custom linear congruential generator `X_{n+1} = (a * X_n + c) mod 2^m2exp`.
    pub fn initLinearCongruential2Exp(allocator: Allocator, a: *const Int, c: u64, m2exp: usize) Allocator.Error!Random {
        var s: types.RandStateStruct = undefined;
        try random_mod.initLinearCongruential2Exp(allocator, &s, &a.raw, c, m2exp);
        return .{ .raw = s };
    }

    /// Initialize Hull–Dobell full-period LCG emitting `>= size` bits per step (`error.InvalidSize` if `> 128`).
    pub fn initLinearCongruential2ExpSize(allocator: Allocator, size: usize) InitError!Random {
        var s: types.RandStateStruct = undefined;
        if (!(try random_mod.initLinearCongruential2ExpSize(allocator, &s, size))) {
            return error.InvalidSize;
        }
        return .{ .raw = s };
    }

    /// Allocate an independent clone capturing the exact internal state of `self`.
    pub fn clone(self: *const Random, allocator: Allocator) Allocator.Error!Random {
        var s: types.RandStateStruct = undefined;
        try random_mod.initClone(allocator, &s, &self.raw);
        return .{ .raw = s };
    }

    /// Release internal generator state with the matching `allocator`.
    pub fn deinit(self: *Random, allocator: Allocator) void {
        random_mod.clear(allocator, &self.raw);
    }

    /// Seed generator from an unsigned 64-bit integer.
    pub fn seedU64(self: *Random, allocator: Allocator, seed: u64) Allocator.Error!void {
        try random_mod.seedU64(allocator, &self.raw, seed);
    }

    /// Seed generator from an arbitrary-precision `Int`.
    pub fn seedInt(self: *Random, allocator: Allocator, seed: *const Int) Allocator.Error!void {
        try random_mod.seedInteger(allocator, &self.raw, &seed.raw);
    }

    /// Generate uniform `nbits`-bit unsigned value in `[0, 2^nbits - 1]` (`nbits <= 64`).
    pub fn bitsU64(self: *Random, allocator: Allocator, nbits: usize) Allocator.Error!u64 {
        return random_mod.bitsU64(allocator, &self.raw, nbits);
    }

    /// Generate unbiased uniform value in `[0, upper_bound - 1]` via rejection sampling.
    pub fn belowU64(self: *Random, allocator: Allocator, upper_bound: u64) RangeError!u64 {
        if (upper_bound == 0) return error.InvalidUpperBound;
        return random_mod.belowU64(allocator, &self.raw, upper_bound);
    }

    /// Fill `out` with a uniformly distributed integer in `[0, 2^bits - 1]`.
    pub fn fillIntBits(self: *Random, allocator: Allocator, out: *Int, bits: usize) Allocator.Error!void {
        try random_mod.fillIntegerBits(allocator, &out.raw, &self.raw, bits);
    }

    /// Fill `out` with an unbiased uniform integer in `[0, upper_bound - 1]`.
    pub fn fillIntBelow(self: *Random, allocator: Allocator, out: *Int, upper_bound: *const Int) RangeError!void {
        if (!upper_bound.isPositive()) return error.InvalidUpperBound;
        try random_mod.fillIntegerBelow(allocator, &out.raw, &self.raw, &upper_bound.raw);
    }

    /// Fill `out` with a `bits`-bit adversarial bit-run integer (`MSB == 1`, runs of length `1..=32`).
    pub fn fillIntBitRuns(self: *Random, allocator: Allocator, out: *Int, bits: usize) Allocator.Error!void {
        try random_mod.fillIntegerBitRuns(allocator, &out.raw, &self.raw, bits);
    }

    /// Fill `out` with a uniform random `Float` in `[0, 1)` having `bits` random mantissa bits.
    pub fn fillFloatUnit(self: *Random, allocator: Allocator, out: *Float, bits: usize) Allocator.Error!void {
        try random_mod.fillFloatBits(allocator, &out.raw, &self.raw, bits);
    }

    /// Allocate and return a uniform random integer in `[0, 2^bits - 1]`.
    pub fn intBits(self: *Random, allocator: Allocator, bits: usize) Allocator.Error!Int {
        var res = Int.zero;
        errdefer res.deinit(allocator);
        try self.fillIntBits(allocator, &res, bits);
        return res;
    }

    /// Allocate and return an unbiased uniform random integer in `[0, upper_bound - 1]`.
    pub fn intBelow(self: *Random, allocator: Allocator, upper_bound: *const Int) RangeError!Int {
        var res = Int.zero;
        errdefer res.deinit(allocator);
        try self.fillIntBelow(allocator, &res, upper_bound);
        return res;
    }

    /// Allocate and return a `bits`-bit bit-run test integer (`mpz_rrandomb`).
    pub fn intBitRuns(self: *Random, allocator: Allocator, bits: usize) Allocator.Error!Int {
        var res = Int.zero;
        errdefer res.deinit(allocator);
        try self.fillIntBitRuns(allocator, &res, bits);
        return res;
    }

    /// Allocate and return a uniform `Float` in `[0, 1)` with precision `prec_bits` and `bits` random bits.
    pub fn floatUnit(self: *Random, allocator: Allocator, prec_bits: usize, bits: usize) Allocator.Error!Float {
        var res = try Float.initPrecision(allocator, prec_bits);
        errdefer res.deinit(allocator);
        try self.fillFloatUnit(allocator, &res, bits);
        return res;
    }
};
