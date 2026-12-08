// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pseudo-random state initialization, seeding, and uniform/bit-run variates (`gmp_randstate_t`,
//! `mpz_*random*`, `mpf_urandomb`).
//!
//! Algorithms and literature:
//! - Mersenne Twister (`MT19937`, `MtState`): Makoto Matsumoto and Takuji Nishimura,
//!   "Mersenne Twister: A 623-Dimensionally Equidistributed Uniform Pseudo-Random Number
//!   Generator", ACM TOMACS 8(1), 1998, pp. 3–30, with the 2002 `mt19937ar` initialization
//!   (`1812433253`, `init_by_array` / `19650218`). Note: clean-room implementation uses standard
//!   `mt19937ar` seeding directly rather than GMP's custom initialization sequence.
//! - Power-of-two linear congruential generators (`LcState`, `randinitLc2exp*`):
//!   T. E. Hull and A. R. Dobell, "Random Number Generators", SIAM Review 4(3), 1962
//!   (full period `a ≡ 5 mod 8` and odd `c`); Pierre L'Ecuyer, "Tables of Linear Congruential
//!   Generators of Different Sizes and Good Lattice Structure", Math. Comp. 68(225), 1999;
//!   Donald E. Knuth, *TAOCP*, Vol. 2, Chapter 3.
//!
//! **WARNING**: MT19937 and LCGs are strictly non-cryptographic PRNGs whose internal state can be
//! reconstructed from observed outputs. Never use for keys, nonces, tokens, or secret scalars.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const limbs_ct = @import("../limbs/constant_time.zig");
const integer_core = @import("../integer/core.zig");
const integer_init = @import("../integer/init_set.zig");
const integer_arith = @import("../integer/arithmetic.zig");
const integer_div = @import("../integer/division.zig");
const float_core = @import("../float/core.zig");
const float_init = @import("../float/init_set.zig");

const Allocator = std.mem.Allocator;
const Limb = types.Limb;
const Size = types.Size;
const BitCnt = types.BitCount;
const MpzStruct = types.MpzStruct;
const MpfStruct = types.MpfStruct;
const RandStateStruct = types.RandStateStruct;

/// MT19937 state size `N = 624` 32-bit words and middle offset `M = 397`.
const MT_N: usize = 624;
const MT_M: usize = 397;

/// Standard 32-bit MT19937 state with 2002 `mt19937ar` scalar/array seeding and tempering.
const MtState = struct {
    mt: [MT_N]u32,
    index: usize,

    fn seedU32(self: *MtState, s: u32) void {
        self.mt[0] = s;
        for (1..MT_N) |i| {
            const prev = self.mt[i - 1];
            self.mt[i] = 1812433253 *% (prev ^ (prev >> 30)) +% @as(u32, @intCast(i));
        }
        self.index = MT_N;
    }

    fn seedArray(self: *MtState, key: []const u32) void {
        self.seedU32(19650218);
        var i: usize = 1;
        var j: usize = 0;
        var k: usize = @max(MT_N, key.len);
        while (k > 0) : (k -= 1) {
            const prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ ((prev ^ (prev >> 30)) *% 1664525)) +% key[j] +% @as(u32, @intCast(j));
            i += 1;
            j += 1;
            if (i >= MT_N) {
                self.mt[0] = self.mt[MT_N - 1];
                i = 1;
            }
            if (j >= key.len) j = 0;
        }
        k = MT_N - 1;
        while (k > 0) : (k -= 1) {
            const prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ ((prev ^ (prev >> 30)) *% 1566083941)) -% @as(u32, @intCast(i));
            i += 1;
            if (i >= MT_N) {
                self.mt[0] = self.mt[MT_N - 1];
                i = 1;
            }
        }
        self.mt[0] = 0x80000000;
        self.index = MT_N;
    }

    fn twist(self: *MtState) void {
        const upper_mask: u32 = 0x80000000;
        const lower_mask: u32 = 0x7fffffff;
        const matrix_a: u32 = 0x9908b0df;
        for (0..MT_N) |i| {
            const y = (self.mt[i] & upper_mask) | (self.mt[(i + 1) % MT_N] & lower_mask);
            var xA = y >> 1;
            if ((y & 1) != 0) xA ^= matrix_a;
            self.mt[i] = self.mt[(i + MT_M) % MT_N] ^ xA;
        }
        self.index = 0;
    }

    fn nextU32(self: *MtState) u32 {
        if (self.index >= MT_N) {
            self.twist();
        }
        var y = self.mt[self.index];
        self.index += 1;
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= (y >> 18);
        return y;
    }
};

/// Power-of-two linear congruential generator state: `X_{n+1} = (a * X_n + c) mod 2^m2exp`,
/// emitting the top `out_bits = max(1, ceil(m2exp / 2))` bits per step.
/// Arbitrary-precision linear congruential PRNG `X_{n+1} = (a * X_n + c) mod 2^m2exp`
/// yielding the top `out_bits = m2exp - m2exp / 2` bits per step with full multi-limb streaming
/// and zero bit discarding across `u32` pulls (`m2exp == 0` yields `0` without underflow).
const LcState = struct {
    a: MpzStruct,
    c: u64,
    m2exp: usize,
    x: MpzStruct,
    high: MpzStruct,
    out_bits: usize,
    high_bit_pos: usize,
    high_rem_bits: usize,

    fn stepHigh(self: *LcState, allocator: Allocator) Allocator.Error!void {
        // X = (a * X + c) mod 2^m2exp; output high out_bits
        try integer_arith.mul(allocator, &self.x, &self.x, &self.a);
        try integer_arith.addU64(allocator, &self.x, &self.x, self.c);
        try integer_div.remFloor2Exp(allocator, &self.x, &self.x, self.m2exp);

        const drop_bits = self.m2exp - self.out_bits;
        try integer_div.divTruncating2Exp(allocator, &self.high, &self.x, drop_bits);
        self.high_bit_pos = 0;
        self.high_rem_bits = self.out_bits;
    }

    fn nextU32(self: *LcState, allocator: Allocator) Allocator.Error!u32 {
        if (self.out_bits == 0) return 0;
        var acc: u32 = 0;
        var got: usize = 0;
        while (got < 32) {
            if (self.high_rem_bits == 0) {
                try self.stepHigh(allocator);
            }
            const limb_idx = self.high_bit_pos / 64;
            const bit_off: u6 = @intCast(self.high_bit_pos % 64);
            const take = @min(@as(usize, 32) - got, @min(self.high_rem_bits, @as(usize, 64) - @as(usize, bit_off)));
            const limb_val = integer_init.getLimb(&self.high, types.clampCast(types.Size, limb_idx));
            const mask: u64 = if (take == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(take)) - 1;
            const chunk = (limb_val >> bit_off) & mask;
            acc |= @as(u32, @truncate(chunk)) << @intCast(got);
            got += take;
            self.high_bit_pos += take;
            self.high_rem_bits -= take;
        }
        return acc;
    }
};

/// Tagged PRNG implementation heap-owned behind `RandStateStruct._mp_state`.
const RandImpl = union(enum) {
    mt: MtState,
    lc: LcState,
};

fn allocImpl(allocator: Allocator, val: RandImpl) Allocator.Error!*RandImpl {
    const ptr = try allocator.create(RandImpl);
    ptr.* = val;
    return ptr;
}

fn getImpl(state: *RandStateStruct) *RandImpl {
    return @ptrCast(@alignCast(state._mp_state.?));
}

fn getImplConst(state: *const RandStateStruct) *const RandImpl {
    return @ptrCast(@alignCast(state._mp_state.?));
}

fn nextU32(allocator: Allocator, impl: *RandImpl) Allocator.Error!u32 {
    return switch (impl.*) {
        .mt => |*m| m.nextU32(),
        .lc => |*l| l.nextU32(allocator),
    };
}

fn nextU64(allocator: Allocator, impl: *RandImpl) Allocator.Error!u64 {
    const lo: u64 = try nextU32(allocator, impl);
    const hi: u64 = try nextU32(allocator, impl);
    return lo | (hi << 32);
}

// Public Zig API

/// Initialize `state` with Mersenne Twister (`gmp_randinit_mt`), default-seeded to `5489`.
pub fn initMersenneTwister(allocator: Allocator, state: *RandStateStruct) Allocator.Error!void {
    state._mp_reserved = .{ 0, 0, 0 };
    var mt: MtState = undefined;
    mt.seedU32(5489);
    state._mp_state = try allocImpl(allocator, .{ .mt = mt });
}

/// Initialize `state` with default PRNG algorithm (MT19937; `gmp_randinit_default`).
pub fn initDefault(allocator: Allocator, state: *RandStateStruct) Allocator.Error!void {
    try initMersenneTwister(allocator, state);
}

/// Initialize custom LCG `X = (a * X + c) mod 2^m2exp` (`gmp_randinit_lc_2exp`).
pub fn initLinearCongruential2Exp(
    allocator: Allocator,
    state: *RandStateStruct,
    a: *const MpzStruct,
    c: u64,
    m2exp: usize,
) Allocator.Error!void {
    state._mp_reserved = .{ 0, 0, 0 };
    var lc = LcState{
        .a = undefined,
        .c = c,
        .m2exp = m2exp,
        .x = undefined,
        .high = undefined,
        .out_bits = m2exp - (m2exp / 2),
        .high_bit_pos = 0,
        .high_rem_bits = 0,
    };
    integer_init.init(&lc.a);
    errdefer integer_init.clear(allocator, &lc.a);
    try integer_init.set(allocator, &lc.a, a);
    try integer_div.remFloor2Exp(allocator, &lc.a, &lc.a, m2exp);

    integer_init.init(&lc.x);
    errdefer integer_init.clear(allocator, &lc.x);
    try integer_init.setU64(allocator, &lc.x, 1);

    integer_init.init(&lc.high);
    errdefer integer_init.clear(allocator, &lc.high);

    state._mp_state = try allocImpl(allocator, .{ .lc = lc });
}

/// Initialize full-period Hull–Dobell LCG guaranteeing at least `size` output bits per step
/// (`gmp_randinit_lc_2exp_size`): selects 64-bit (L'Ecuyer 1999), 128-bit, or 256-bit modulus
/// for `size <= 128`, or returns `false` (`0` in C) when `size > 128`.
pub fn initLinearCongruential2ExpSize(allocator: Allocator, state: *RandStateStruct, size: usize) Allocator.Error!bool {
    if (size > 128) return false;
    var a: MpzStruct = undefined;
    integer_init.init(&a);
    defer integer_init.clear(allocator, &a);

    if (size <= 32) {
        // 64-bit full-period LCG (Hull-Dobell: a == 5 mod 8, odd c, m = 2^64);
        // multiplier from L'Ecuyer (1999), Tables of Linear Congruential Generators.
        _ = try integer_init.parseSlice(allocator, &a, "2862933555777941757", 10);
        try initLinearCongruential2Exp(allocator, state, &a, 3037000493, 64);
    } else if (size <= 64) {
        // 128-bit full-period LCG (Hull-Dobell: a == 5 mod 8, c = 1, m = 2^128).
        _ = try integer_init.parseSlice(allocator, &a, "279884122761094575234538834000741956109", 10);
        try initLinearCongruential2Exp(allocator, state, &a, 1, 128);
    } else {
        // 256-bit full-period LCG (Hull-Dobell: a = 2^256 - 547 == 5 mod 8, c = 1, m = 2^256).
        _ = try integer_init.parseSlice(allocator, &a, "115792089237316195423570985008687907853269984665640564039457584007913129639389", 10);
        try initLinearCongruential2Exp(allocator, state, &a, 1, 256);
    }
    return true;
}

/// Deep-copy PRNG state `op` into newly initialized `rop` (`gmp_randinit_set`).
pub fn initClone(allocator: Allocator, rop: *RandStateStruct, op: *const RandStateStruct) Allocator.Error!void {
    rop._mp_reserved = .{ 0, 0, 0 };
    const src = getImplConst(op);
    switch (src.*) {
        .mt => |m| rop._mp_state = try allocImpl(allocator, .{ .mt = m }),
        .lc => |l| {
            var copy_lc = LcState{
                .a = undefined,
                .c = l.c,
                .m2exp = l.m2exp,
                .x = undefined,
                .high = undefined,
                .out_bits = l.out_bits,
                .high_bit_pos = l.high_bit_pos,
                .high_rem_bits = l.high_rem_bits,
            };
            integer_init.init(&copy_lc.a);
            errdefer integer_init.clear(allocator, &copy_lc.a);
            try integer_init.set(allocator, &copy_lc.a, &l.a);

            integer_init.init(&copy_lc.x);
            errdefer integer_init.clear(allocator, &copy_lc.x);
            try integer_init.set(allocator, &copy_lc.x, &l.x);

            integer_init.init(&copy_lc.high);
            errdefer integer_init.clear(allocator, &copy_lc.high);
            try integer_init.set(allocator, &copy_lc.high, &l.high);

            rop._mp_state = try allocImpl(allocator, .{ .lc = copy_lc });
        },
    }
}

/// Release heap state associated with `state` (`gmp_randclear`).
pub fn clear(allocator: Allocator, state: *RandStateStruct) void {
    if (state._mp_state) |raw| {
        const impl: *RandImpl = @ptrCast(@alignCast(raw));
        switch (impl.*) {
            .mt => {},
            .lc => |*l| {
                integer_init.clear(allocator, &l.a);
                integer_init.clear(allocator, &l.x);
                integer_init.clear(allocator, &l.high);
            },
        }
        allocator.destroy(impl);
        state._mp_state = null;
        state._mp_reserved = .{ 0, 0, 0 };
    }
}

/// Seed `state` from multi-precision integer `seed` (`gmp_randseed`; `0` re-seeds MT with `5489`).
pub fn seedInteger(allocator: Allocator, state: *RandStateStruct, seed: *const MpzStruct) Allocator.Error!void {
    const impl = getImpl(state);
    switch (impl.*) {
        .mt => |*m| {
            var stack_words: [64]u32 = undefined;
            const limbs = integer_core.limbsConst(seed);
            const wlen = limbs.len * 2;
            const heap_words: ?[]Limb = if (seed._mp_size != 0 and wlen > stack_words.len)
                try memory.allocLimbs(allocator, limbs.len)
            else
                null;
            defer if (heap_words) |hw| memory.freeLimbs(allocator, hw);

            if (seed._mp_size == 0) {
                m.seedU32(5489);
            } else {
                const words: [*]u32 = if (heap_words) |hw| @ptrCast(hw.ptr) else &stack_words;
                for (limbs, 0..) |w, i| {
                    words[2 * i] = @truncate(w);
                    words[2 * i + 1] = @truncate(w >> 32);
                }
                const used = if (words[wlen - 1] == 0) wlen - 1 else wlen;
                m.seedArray(words[0..used]);
            }
        },
        .lc => |*l| {
            try integer_div.remFloor2Exp(allocator, &l.x, seed, l.m2exp);
            l.high._mp_size = 0;
            l.high_bit_pos = 0;
            l.high_rem_bits = 0;
        },
    }
}

/// Seed `state` from unsigned 64-bit integer `seed` (`gmp_randseed_ui`).
pub fn seedU64(allocator: Allocator, state: *RandStateStruct, seed: u64) Allocator.Error!void {
    const limb = [_]Limb{seed};
    const sz = MpzStruct{
        ._mp_alloc = 0,
        ._mp_size = if (seed == 0) 0 else 1,
        ._mp_d = @constCast(&limb),
    };
    try seedInteger(allocator, state, &sz);
}

/// Generate uniformly distributed `n`-bit integer in `[0, 2^n - 1]` (`n <= 64`).
pub fn bitsU64(allocator: Allocator, state: *RandStateStruct, n: usize) Allocator.Error!u64 {
    if (n == 0) return 0;
    const impl = getImpl(state);
    const val: u64 = if (n <= 32) try nextU32(allocator, impl) else try nextU64(allocator, impl);
    if (n >= 64) return val;
    const mask = (@as(u64, 1) << @intCast(n)) - 1;
    return val & mask;
}

/// Generate unbiased uniform `u64` in `[0, n - 1]` via rejection sampling (`gmp_urandomm_ui`).
pub fn belowU64(allocator: Allocator, state: *RandStateStruct, n: u64) Allocator.Error!u64 {
    std.debug.assert(n > 0);
    if (n == 1) return 0;
    const impl = getImpl(state);
    const bits: usize = 64 - @as(usize, @clz(n - 1));
    const mask: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
    while (true) {
        const raw: u64 = if (bits <= 32) try nextU32(allocator, impl) else try nextU64(allocator, impl);
        const r = raw & mask;
        if (r < n) return r;
    }
}

/// Generate uniformly distributed integer in `[0, 2^n - 1]` (`mpz_urandomb`).
pub fn fillIntegerBits(allocator: Allocator, rop: *MpzStruct, state: *RandStateStruct, n: usize) Allocator.Error!void {
    if (n == 0) {
        rop._mp_size = 0;
        return;
    }
    const impl = getImpl(state);
    const nlimbs = types.bitsToLimbs(n);
    const dst = try integer_core.ensureAllocation(allocator, rop, nlimbs);
    for (0..nlimbs) |i| {
        dst[i] = try nextU64(allocator, impl);
    }
    const rem: u6 = @intCast(n % 64);
    if (rem > 0) {
        dst[nlimbs - 1] &= (@as(u64, 1) << rem) - 1;
    }
    integer_core.normalize(rop, nlimbs, false);
}

/// Generate unbiased uniform integer in `[0, n_in - 1]` via rejection sampling (`mpz_urandomm`).
pub fn fillIntegerBelow(allocator: Allocator, rop: *MpzStruct, state: *RandStateStruct, n_in: *const MpzStruct) Allocator.Error!void {
    std.debug.assert(n_in._mp_size > 0);
    if (integer_arith.compareU64(n_in, 1) == 0) {
        rop._mp_size = 0;
        return;
    }

    var n_copy = try integer_core.copyToTemporary(allocator, n_in);
    defer integer_init.clear(allocator, &n_copy);
    const n_limbs = integer_core.limbsConst(&n_copy);
    const top = n_limbs[n_limbs.len - 1];
    var is_pow2 = (top & (top - 1)) == 0;
    if (is_pow2) {
        for (n_limbs[0 .. n_limbs.len - 1]) |w| {
            if (w != 0) {
                is_pow2 = false;
                break;
            }
        }
    }
    const bits = integer_core.bitLength(&n_copy) - @as(usize, @intFromBool(is_pow2));

    if (is_pow2) {
        try fillIntegerBits(allocator, rop, state, bits);
        return;
    }

    while (true) {
        try fillIntegerBits(allocator, rop, state, bits);
        if (integer_arith.compare(rop, &n_copy) < 0) return;
    }
}

/// Generate `n`-bit integer with MSB = `1` composed of alternating `1..=32`-bit constant runs
/// (`mpz_rrandomb`), ideal for testing division/GCD boundary bit patterns.
pub fn fillIntegerBitRuns(allocator: Allocator, rop: *MpzStruct, state: *RandStateStruct, n: usize) Allocator.Error!void {
    if (n == 0) {
        rop._mp_size = 0;
        return;
    }
    const impl = getImpl(state);
    const nlimbs = types.bitsToLimbs(n);
    const dst = try integer_core.ensureAllocation(allocator, rop, nlimbs);
    @memset(dst[0..nlimbs], 0);

    var bit_pos: usize = n;
    var cur_bit: u64 = 1;
    while (bit_pos > 0) {
        const run_len = 1 + @as(usize, @intCast((try nextU32(allocator, impl)) % 32));
        const take = @min(run_len, bit_pos);
        if (cur_bit == 1) {
            var k: usize = 0;
            while (k < take) : (k += 1) {
                const idx = bit_pos - 1 - k;
                dst[idx / 64] |= @as(u64, 1) << @as(u6, @intCast(idx % 64));
            }
        }
        bit_pos -= take;
        cur_bit ^= 1;
    }
    integer_core.normalize(rop, nlimbs, false);
}

/// Generate legacy pseudo-random multi-limb integer (`mpz_random`) via `mpn_sec.random`.
pub fn fillIntegerRandomLimbs(allocator: Allocator, rop: *MpzStruct, max_size: isize) Allocator.Error!void {
    if (max_size == 0) {
        rop._mp_size = 0;
        return;
    }
    const neg = max_size < 0;
    const n: usize = @intCast(if (neg) -max_size else max_size);
    const dst = try integer_core.ensureAllocation(allocator, rop, n);
    limbs_ct.random(dst[0..n]);
    integer_core.normalize(rop, n, neg);
}

/// Generate legacy alternating bit-run integer (`mpz_random2`) via `mpn_sec.random2`.
pub fn fillIntegerRandomRuns(allocator: Allocator, rop: *MpzStruct, max_size: isize) Allocator.Error!void {
    if (max_size == 0) {
        rop._mp_size = 0;
        return;
    }
    const neg = max_size < 0;
    const n: usize = @intCast(if (neg) -max_size else max_size);
    const dst = try integer_core.ensureAllocation(allocator, rop, n);
    limbs_ct.random2(dst[0..n]);
    integer_core.normalize(rop, n, neg);
}

/// Generate uniformly distributed float in `[0, 1)` with `nbits` random mantissa bits (`mpf_urandomb`),
/// setting `_mp_exp = 0` after masking low unused bits in LSW.
pub fn fillFloatBits(allocator: Allocator, rop: *MpfStruct, state: *RandStateStruct, nbits: usize) Allocator.Error!void {
    if (nbits == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }
    const impl = getImpl(state);
    const nlimbs = types.bitsToLimbs(nbits);
    var scratch = memory.ScratchBuffer(128).init(allocator);
    defer scratch.deinit();
    const buf = try scratch.slice(nlimbs);
    for (0..nlimbs) |i| {
        buf[i] = try nextU64(allocator, impl);
    }
    const rem = nbits % 64;
    if (rem > 0) {
        const drop: u6 = @intCast(64 - rem);
        buf[0] &= ~((@as(u64, 1) << drop) - 1);
    }
    float_core.setNormalizedLimbs(rop, buf, 0, false);
}

// Public C ABI wrappers

fn c_randinitMt(state: *RandStateStruct) callconv(.c) void {
    initMersenneTwister(memory.mpAllocator(), state) catch |err| memory.abortOnOom(err);
}
fn c_randinitDefault(state: *RandStateStruct) callconv(.c) void {
    initDefault(memory.mpAllocator(), state) catch |err| memory.abortOnOom(err);
}
fn c_randinitLc2exp(state: *RandStateStruct, a: *const MpzStruct, c: c_ulong, m2exp: BitCnt) callconv(.c) void {
    initLinearCongruential2Exp(memory.mpAllocator(), state, a, c, @intCast(m2exp)) catch |err| memory.abortOnOom(err);
}
fn c_randinitLc2expSize(state: *RandStateStruct, size: BitCnt) callconv(.c) c_int {
    return @intFromBool(initLinearCongruential2ExpSize(memory.mpAllocator(), state, @intCast(size)) catch |err| memory.abortOnOom(err));
}
fn c_randinitSet(rop: *RandStateStruct, op: *const RandStateStruct) callconv(.c) void {
    initClone(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_randclear(state: *RandStateStruct) callconv(.c) void {
    clear(memory.mpAllocator(), state);
}
fn c_randseed(state: *RandStateStruct, seed: *const MpzStruct) callconv(.c) void {
    seedInteger(memory.mpAllocator(), state, seed) catch |err| memory.abortOnOom(err);
}
fn c_randseedUi(state: *RandStateStruct, seed: c_ulong) callconv(.c) void {
    seedU64(memory.mpAllocator(), state, seed) catch |err| memory.abortOnOom(err);
}
fn c_urandombUi(state: *RandStateStruct, n: c_ulong) callconv(.c) c_ulong {
    const val = bitsU64(memory.mpAllocator(), state, @intCast(n)) catch |err| memory.abortOnOom(err);
    const ul_bits: usize = @bitSizeOf(c_ulong);
    if (ul_bits < 64) {
        const mask = (@as(u64, 1) << @intCast(ul_bits)) - 1;
        return @truncate(val & mask);
    }
    return @truncate(val);
}
fn c_urandommUi(state: *RandStateStruct, n: c_ulong) callconv(.c) c_ulong {
    return @intCast(belowU64(memory.mpAllocator(), state, n) catch |err| memory.abortOnOom(err));
}
fn c_mpzUrandomb(rop: *MpzStruct, state: *RandStateStruct, n_in: BitCnt) callconv(.c) void {
    fillIntegerBits(memory.mpAllocator(), rop, state, @intCast(n_in)) catch |err| memory.abortOnOom(err);
}
fn c_mpzUrandomm(rop: *MpzStruct, state: *RandStateStruct, n_in: *const MpzStruct) callconv(.c) void {
    fillIntegerBelow(memory.mpAllocator(), rop, state, n_in) catch |err| memory.abortOnOom(err);
}
fn c_mpzRrandomb(rop: *MpzStruct, state: *RandStateStruct, n_in: BitCnt) callconv(.c) void {
    fillIntegerBitRuns(memory.mpAllocator(), rop, state, @intCast(n_in)) catch |err| memory.abortOnOom(err);
}
fn c_mpzRandom(rop: *MpzStruct, max_size: Size) callconv(.c) void {
    fillIntegerRandomLimbs(memory.mpAllocator(), rop, @intCast(max_size)) catch |err| memory.abortOnOom(err);
}
fn c_mpzRandom2(rop: *MpzStruct, max_size: Size) callconv(.c) void {
    fillIntegerRandomRuns(memory.mpAllocator(), rop, @intCast(max_size)) catch |err| memory.abortOnOom(err);
}
fn c_mpfUrandomb(rop: *MpfStruct, state: *RandStateStruct, nbits_in: BitCnt) callconv(.c) void {
    fillFloatBits(memory.mpAllocator(), rop, state, @intCast(nbits_in)) catch |err| memory.abortOnOom(err);
}

/// Export C ABI `gmp_rand*`, `mpz_*random*`, and `mpf_urandomb` symbols into the link unit.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("gmp_randinit_default", "__gmp_randinit_default", c_randinitDefault);
    types.exportDual("gmp_randinit_mt", "__gmp_randinit_mt", c_randinitMt);
    types.exportDual("gmp_randinit_lc_2exp", "__gmp_randinit_lc_2exp", c_randinitLc2exp);
    types.exportDual("gmp_randinit_lc_2exp_size", "__gmp_randinit_lc_2exp_size", c_randinitLc2expSize);
    types.exportDual("gmp_randinit_set", "__gmp_randinit_set", c_randinitSet);
    types.exportDual("gmp_randclear", "__gmp_randclear", c_randclear);
    types.exportDual("gmp_randseed", "__gmp_randseed", c_randseed);
    types.exportDual("gmp_randseed_ui", "__gmp_randseed_ui", c_randseedUi);
    types.exportDual("gmp_urandomb_ui", "__gmp_urandomb_ui", c_urandombUi);
    types.exportDual("gmp_urandomm_ui", "__gmp_urandomm_ui", c_urandommUi);

    types.exportDual("mpz_urandomb", "__gmpz_urandomb", c_mpzUrandomb);
    types.exportDual("mpz_urandomm", "__gmpz_urandomm", c_mpzUrandomm);
    types.exportDual("mpz_rrandomb", "__gmpz_rrandomb", c_mpzRrandomb);
    types.exportDual("mpz_random", "__gmpz_random", c_mpzRandom);
    types.exportDual("mpz_random2", "__gmpz_random2", c_mpzRandom2);
    types.exportDual("mpf_urandomb", "__gmpf_urandomb", c_mpfUrandomb);
}

test "randstate determinism, copy, and ranges" {
    const allocator = std.testing.allocator;
    var st1: types.RandStateStruct = undefined;
    var st2: types.RandStateStruct = undefined;
    try initDefault(allocator, &st1);
    defer clear(allocator, &st1);

    try seedU64(allocator, &st1, 123456);
    try initClone(allocator, &st2, &st1);
    defer clear(allocator, &st2);

    var a: MpzStruct = undefined;
    var b: MpzStruct = undefined;
    var n: MpzStruct = undefined;
    integer_init.init(&a);
    defer integer_init.clear(allocator, &a);
    integer_init.init(&b);
    defer integer_init.clear(allocator, &b);
    try integer_init.initSetU64(allocator, &n, 1000);
    defer integer_init.clear(allocator, &n);

    try fillIntegerBelow(allocator, &a, &st1, &n);
    try fillIntegerBelow(allocator, &b, &st2, &n);
    try std.testing.expectEqual(@as(c_int, 0), integer_arith.compare(&a, &b));
    try std.testing.expect(integer_arith.compare(&a, &n) < 0);

    try fillIntegerBitRuns(allocator, &a, &st1, 130);
    try std.testing.expectEqual(@as(usize, 130), integer_core.bitLength(&a));

    var f: MpfStruct = undefined;
    try float_init.initPrecision(allocator, &f, 128);
    defer float_init.clear(allocator, &f);
    try fillFloatBits(allocator, &f, &st1, 128);
    try std.testing.expect(float_init.toFloat64(&f) >= 0.0 and float_init.toFloat64(&f) < 1.0);

    // Power-of-2 modulus draws exact k = bitLen(n - 1) bits without rejection
    var pow2: MpzStruct = undefined;
    integer_init.init(&pow2);
    defer integer_init.clear(allocator, &pow2);
    try integer_init.setU64(allocator, &pow2, 1);
    try integer_arith.mul2Exp(allocator, &pow2, &pow2, 193);
    try seedU64(allocator, &st1, 777);
    try seedU64(allocator, &st2, 777);
    try fillIntegerBelow(allocator, &a, &st1, &pow2);
    try fillIntegerBits(allocator, &b, &st2, 193);
    try std.testing.expectEqual(@as(c_int, 0), integer_arith.compare(&a, &b));
    try std.testing.expect(integer_arith.compare(&a, &pow2) < 0);

    // Near power-of-2 modulus (2^193 + 1) still stays strictly < n
    try integer_arith.addU64(allocator, &pow2, &pow2, 1);
    try fillIntegerBelow(allocator, &a, &st1, &pow2);
    try std.testing.expect(integer_arith.compare(&a, &pow2) < 0);
}

test "LcState handles m2exp=0, size=128 top bits 192..255, and odd out_bits without bit drops" {
    const allocator = std.testing.allocator;
    var a: MpzStruct = undefined;
    integer_init.init(&a);
    defer integer_init.clear(allocator, &a);
    try integer_init.setU64(allocator, &a, 5);

    // 1. m2exp == 0 must not underflow
    var st0: types.RandStateStruct = undefined;
    try initLinearCongruential2Exp(allocator, &st0, &a, 1, 0);
    defer clear(allocator, &st0);
    try std.testing.expectEqual(@as(u64, 0), try bitsU64(allocator, &st0, 32));

    // 2. m2exp == 1
    var st1: types.RandStateStruct = undefined;
    try initLinearCongruential2Exp(allocator, &st1, &a, 1, 1);
    defer clear(allocator, &st1);
    const r1 = try bitsU64(allocator, &st1, 4);
    try std.testing.expectEqual(@as(u64, 0b1010), r1);

    // 3. size=128 (m2exp=256) uses high bits 192..255 across 64-bit chunks
    var st128: types.RandStateStruct = undefined;
    try std.testing.expect(try initLinearCongruential2ExpSize(allocator, &st128, 128));
    defer clear(allocator, &st128);
    var big_seed: MpzStruct = undefined;
    var big1: MpzStruct = undefined;
    var exp128: MpzStruct = undefined;
    integer_init.init(&big_seed);
    integer_init.init(&big1);
    integer_init.init(&exp128);
    defer integer_init.clear(allocator, &big_seed);
    defer integer_init.clear(allocator, &big1);
    defer integer_init.clear(allocator, &exp128);
    try integer_core.setMagnitude(allocator, &big_seed, &.{ 0x11, 0x22, 0x33, 0x44 }, false);
    try seedInteger(allocator, &st128, &big_seed);
    try fillIntegerBits(allocator, &big1, &st128, 128);
    const l1 = integer_core.limbsConst(&big1);
    try std.testing.expectEqual(@as(usize, 2), l1.len);

    // Independently check first LCG step (a*seed + 1 mod 2^256) >> 128 matches big1
    var mult_a: MpzStruct = undefined;
    integer_init.init(&mult_a);
    defer integer_init.clear(allocator, &mult_a);
    _ = try integer_init.parseSlice(allocator, &mult_a, "115792089237316195423570985008687907853269984665640564039457584007913129639389", 10);
    try integer_arith.mul(allocator, &exp128, &big_seed, &mult_a);
    try integer_arith.addU64(allocator, &exp128, &exp128, 1);
    try integer_div.remFloor2Exp(allocator, &exp128, &exp128, 256);
    try integer_div.divTruncating2Exp(allocator, &exp128, &exp128, 128);
    try std.testing.expectEqual(@as(c_int, 0), integer_arith.compare(&big1, &exp128));
    try std.testing.expect(l1[1] != 0 and l1[1] != l1[0]);

    // 4. m2exp = 96 -> out_bits = 48: 2 steps = 96 bits = 3 exact u32s without losing 8-bit remainders
    var st96: types.RandStateStruct = undefined;
    _ = try integer_init.parseSlice(allocator, &a, "6364136223846793005", 10);
    try initLinearCongruential2Exp(allocator, &st96, &a, 1, 96);
    defer clear(allocator, &st96);
    try seedU64(allocator, &st96, 777);
    const w0: u32 = @intCast(try bitsU64(allocator, &st96, 32));
    const w1: u32 = @intCast(try bitsU64(allocator, &st96, 32));
    const w2: u32 = @intCast(try bitsU64(allocator, &st96, 32));

    // Recompute first two X states independently mod 2^96 and verify 96 concatenated bits match
    var mod96: MpzStruct = undefined;
    var x_chk: MpzStruct = undefined;
    var h0: MpzStruct = undefined;
    var h1: MpzStruct = undefined;
    integer_init.init(&mod96);
    integer_init.init(&x_chk);
    integer_init.init(&h0);
    integer_init.init(&h1);
    defer integer_init.clear(allocator, &mod96);
    defer integer_init.clear(allocator, &x_chk);
    defer integer_init.clear(allocator, &h0);
    defer integer_init.clear(allocator, &h1);
    try integer_init.setU64(allocator, &x_chk, 777);
    try integer_arith.mul(allocator, &x_chk, &x_chk, &a);
    try integer_arith.addU64(allocator, &x_chk, &x_chk, 1);
    try integer_div.remFloor2Exp(allocator, &x_chk, &x_chk, 96);
    try integer_div.divTruncating2Exp(allocator, &h0, &x_chk, 48);
    try integer_arith.mul(allocator, &x_chk, &x_chk, &a);
    try integer_arith.addU64(allocator, &x_chk, &x_chk, 1);
    try integer_div.remFloor2Exp(allocator, &x_chk, &x_chk, 96);
    try integer_div.divTruncating2Exp(allocator, &h1, &x_chk, 48);
    const expected_96: u128 = @as(u128, integer_init.getU64(&h0)) | (@as(u128, integer_init.getU64(&h1)) << 48);
    const actual_96: u128 = @as(u128, w0) | (@as(u128, w1) << 32) | (@as(u128, w2) << 64);
    try std.testing.expectEqual(expected_96, actual_96);
}
