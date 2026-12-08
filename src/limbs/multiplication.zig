// SPDX-License-Identifier: MIT OR Apache-2.0
//! Public MPN multiplication and squaring facade (`mpn`).
//!
//! Forwards limb/basecase primitives to `kernels.zig`, dispatches general
//! multiplication and squaring across schoolbook / Karatsuba / Toom-3 / Toom-4 /
//! Schönhage–Strassen FFT (`schonhage_strassen.zig`) via `multiplication_fast.zig`, and exports dual `mpn_*` /
//! `__gmpn_*` C-ABI symbols matching the public GNU MP manual (plus link-only
//! downstream shim `mpn_mul_basecase` governed by `CLEANROOM.md`).

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const shift_bit = @import("shift_bit.zig");
const thresholds = @import("thresholds.zig");
const mul_fast = @import("multiplication_fast.zig");
const kernels = @import("kernels.zig");

const Limb = types.Limb;
const DoubleLimb = types.DoubleLimb;
const Size = types.Size;

/// Single-limb multiply `rp = s1 * s2limb` (`rp.len == s1.len`), returning carry-out limb.
/// Safe for disjoint `rp`/`s1`, `rp == s1`, or `rp <= s1`.
pub inline fn mulLimb(rp: []Limb, s1: []const Limb, s2limb: Limb) Limb {
    return kernels.mulLimb(rp, s1, s2limb);
}

/// Single-limb multiply-accumulate `rp += s1 * s2limb` (`rp.len == s1.len`), returning carry-out.
/// Output `rp` must not overlap `s1`.
pub inline fn addMulLimb(rp: []Limb, s1: []const Limb, s2limb: Limb) Limb {
    return kernels.addMulLimb(rp, s1, s2limb);
}

/// Single-limb multiply-subtract `rp -= s1 * s2limb` (`rp.len == s1.len`), returning borrow-out.
/// Output `rp` must not overlap `s1`.
pub inline fn subMulLimb(rp: []Limb, s1: []const Limb, s2limb: Limb) Limb {
    return kernels.subMulLimb(rp, s1, s2limb);
}

/// 2-limb multiply-accumulate `rp + carry*B^n = rp + s1*(v0 + v1*B) + init_c0`.
/// Requires `rp.len == s1.len` and disjoint slices; returns `init_c0` when empty.
pub inline fn addMulTwoLimbs(rp: []Limb, s1: []const Limb, v0: Limb, v1: Limb, init_c0: Limb) DoubleLimb {
    return kernels.addMulTwoLimbs(rp, s1, v0, v1, init_c0);
}

/// Schoolbook multiplication `rp = s1 * s2`, returning MSW limb.
/// Requires `s1.len >= s2.len >= 1`, `rp.len == s1.len + s2.len`, and disjoint `rp`.
pub fn mulBasecase(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    return kernels.mulBasecase(rp, s1, s2);
}

/// Schoolbook squaring `rp = s1^2`, requiring `rp.len == 2 * s1.len` and disjoint `rp`.
pub fn squareBasecase(rp: []Limb, s1: []const Limb) void {
    kernels.squareBasecase(rp, s1);
}

/// General multiplication `rp = s1 * s2`, returning MSW limb `rp[s1.len + s2.len - 1]`.
/// Requires `s1.len >= s2.len >= 1`, `rp.len == s1.len + s2.len`, and disjoint `rp`.
pub fn mul(allocator: memory.Allocator, rp: []Limb, s1: []const Limb, s2: []const Limb) memory.Allocator.Error!Limb {
    return mul_fast.mulDispatch(allocator, rp, s1, s2);
}

/// General squaring `rp = s1^2` (`rp.len == 2 * s1.len`); `rp` must be disjoint from `s1`.
pub fn square(allocator: memory.Allocator, rp: []Limb, s1: []const Limb) memory.Allocator.Error!void {
    return mul_fast.squareDispatch(allocator, rp, s1);
}

/// Equal-length multiplication `rp = s1 * s2` (`rp.len == 2 * s1.len`, `s1.len == s2.len`).
/// Automatically promotes `s1.ptr == s2.ptr` to squaring; `rp` must be disjoint from inputs.
pub fn mulEqual(allocator: memory.Allocator, rp: []Limb, s1: []const Limb, s2: []const Limb) memory.Allocator.Error!void {
    return mul_fast.mulEqualDispatch(allocator, rp, s1, s2);
}

/// Low half-product `rp[0..n] = (a[0..n] * b[0..n]) mod B^n` via Mulders short product (`multiplication_fast.zig`).
pub fn mulLow(allocator: memory.Allocator, rp: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    return mul_fast.mulLow(allocator, rp, a, b);
}

/// Approximate high half-product `rp[0..n] <= floor((a[0..n] * b[0..n]) / B^n)` (`multiplication_fast.zig`).
pub fn mulHigh(allocator: memory.Allocator, rp: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    return mul_fast.mulHigh(allocator, rp, a, b);
}

/// Hensel/Newton inverse `inv = m^(-1) mod B^n` for odd `m[0..n]` (`multiplication_fast.zig`).
pub fn invertModBasePower(allocator: memory.Allocator, inv: []Limb, m: []const Limb) memory.Allocator.Error!void {
    return mul_fast.invertModBasePower(allocator, inv, m);
}

/// Negated Hensel/Newton inverse `neg_inv = -m^(-1) mod B^n` for odd `m[0..n]` (`multiplication_fast.zig`).
pub fn negateInvertModBasePower(allocator: memory.Allocator, neg_inv: []Limb, m: []const Limb) memory.Allocator.Error!void {
    return mul_fast.negateInvertModBasePower(allocator, neg_inv, m);
}

// C ABI wrappers

fn c_mpn_mul_1(rp: [*]Limb, s1p: [*]const Limb, n: Size, s2limb: Limb) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    if (len == 0) return 0;
    return mulLimb(rp[0..len], s1p[0..len], s2limb);
}

fn c_mpn_addmul_1(rp: [*]Limb, s1p: [*]const Limb, n: Size, s2limb: Limb) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    if (len == 0) return 0;
    return addMulLimb(rp[0..len], s1p[0..len], s2limb);
}

fn c_mpn_submul_1(rp: [*]Limb, s1p: [*]const Limb, n: Size, s2limb: Limb) callconv(.c) Limb {
    const len = types.sizeToUsize(n);
    if (len == 0) return 0;
    return subMulLimb(rp[0..len], s1p[0..len], s2limb);
}

fn c_mpn_mul_n(rp: [*]Limb, s1p: [*]const Limb, s2p: [*]const Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    if (len == 0) return;
    if (len < thresholds.mul_karatsuba_min) {
        if (s1p == s2p) {
            kernels.squareBasecase(rp[0 .. 2 * len], s1p[0..len]);
        } else {
            _ = kernels.mulBasecase(rp[0 .. 2 * len], s1p[0..len], s2p[0..len]);
        }
        return;
    }
    mulEqual(memory.mpAllocator(), rp[0 .. 2 * len], s1p[0..len], s2p[0..len]) catch |e| memory.abortOnOom(e);
}

fn c_mpn_mul(rp: [*]Limb, s1p: [*]const Limb, s1n: Size, s2p: [*]const Limb, s2n: Size) callconv(.c) Limb {
    const l1 = types.sizeToUsize(s1n);
    const l2 = types.sizeToUsize(s2n);
    return mul(memory.mpAllocator(), rp[0 .. l1 + l2], s1p[0..l1], s2p[0..l2]) catch |e| memory.abortOnOom(e);
}

// Downstream FLINT compatibility export: normalizes order by swapping if `l1 < l2`,
// unlike `c_mpn_mul` which requires `s1n >= s2n >= 1` per the public GMP manual.
fn c_mpn_mul_basecase(rp: [*]Limb, s1p: [*]const Limb, s1n: Size, s2p: [*]const Limb, s2n: Size) callconv(.c) void {
    const l1 = types.sizeToUsize(s1n);
    const l2 = types.sizeToUsize(s2n);
    if (l1 == 0 or l2 == 0) return;
    if (l1 >= l2) {
        _ = mulBasecase(rp[0 .. l1 + l2], s1p[0..l1], s2p[0..l2]);
    } else {
        _ = mulBasecase(rp[0 .. l1 + l2], s2p[0..l2], s1p[0..l1]);
    }
}

fn c_mpn_sqr(rp: [*]Limb, s1p: [*]const Limb, n: Size) callconv(.c) void {
    const len = types.sizeToUsize(n);
    if (len == 0) return;
    if (len < thresholds.square_karatsuba_min) {
        kernels.squareBasecase(rp[0 .. 2 * len], s1p[0..len]);
        return;
    }
    square(memory.mpAllocator(), rp[0 .. 2 * len], s1p[0..len]) catch |e| memory.abortOnOom(e);
}

/// Registers `mpn_mul_1`, `mpn_addmul_1`, `mpn_submul_1`, `mpn_mul_n`, `mpn_mul`,
/// `mpn_mul_basecase`, and `mpn_sqr` dual C-ABI exports (aborting on OOM).
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpn_mul_1", "__gmpn_mul_1", c_mpn_mul_1);
    types.exportDual("mpn_addmul_1", "__gmpn_addmul_1", c_mpn_addmul_1);
    types.exportDual("mpn_submul_1", "__gmpn_submul_1", c_mpn_submul_1);
    types.exportDual("mpn_mul_n", "__gmpn_mul_n", c_mpn_mul_n);
    types.exportDual("mpn_mul", "__gmpn_mul", c_mpn_mul);
    types.exportDual("mpn_mul_basecase", "__gmpn_mul_basecase", c_mpn_mul_basecase);
    types.exportDual("mpn_sqr", "__gmpn_sqr", c_mpn_sqr);
}

test "sqr matches mul_n on extreme limbs" {
    const max = std.math.maxInt(Limb);
    const a = [_]Limb{ max, max, max, max };
    var p_mul: [8]Limb = undefined;
    var p_sqr: [8]Limb = undefined;
    _ = try mul(std.testing.allocator, &p_mul, &a, &a);
    try square(std.testing.allocator, &p_sqr, &a);
    try std.testing.expectEqualSlices(Limb, &p_mul, &p_sqr);

    const b = [_]Limb{ 0x123456789abcdef0, 0xfedcba9876543210, 1 };
    var b_mul: [6]Limb = undefined;
    var b_sqr: [6]Limb = undefined;
    _ = try mul(std.testing.allocator, &b_mul, &b, &b);
    try square(std.testing.allocator, &b_sqr, &b);
    try std.testing.expectEqualSlices(Limb, &b_mul, &b_sqr);
}

test "C ABI downstream shim c_mpn_mul_basecase handles both operand orders" {
    const a = [_]Limb{ 0x123456789abcdef1, 0xfedcba9876543210, 0x0f0e0d0c0b0a0908 };
    const b = [_]Limb{ 0x9e3779b97f4a7c15, 0xbf58476d1ce4e5b9 };
    var prod_ref: [5]Limb = undefined;
    _ = mulBasecase(&prod_ref, &a, &b);

    var prod_ge: [5]Limb = undefined;
    c_mpn_mul_basecase(&prod_ge, &a, 3, &b, 2);
    try std.testing.expectEqualSlices(Limb, &prod_ref, &prod_ge);

    var prod_lt: [5]Limb = undefined;
    c_mpn_mul_basecase(&prod_lt, &b, 2, &a, 3);
    try std.testing.expectEqualSlices(Limb, &prod_ref, &prod_lt);
}
