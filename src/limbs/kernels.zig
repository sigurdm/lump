// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Zig inner-loop kernel dispatcher with x86-64 BMI2+ADX runtime dispatch.
//!
//! Architecture:
//! - When compiled with x86-64 `+bmi2,+adx` target features (`compile_time_bmi2`),
//!   all kernels invoke `kernels_implementation.zig` inline with zero dispatch overhead.
//! - On baseline x86-64 targets, multiply-accumulate kernels probe CPUID once
//!   (cached atomically) and dispatch to the hidden-visibility `lump_kernels_bmi2`
//!   auxiliary object (`kernels_bmi2.zig`, compiled with `+bmi2,+adx` in `build.zig`).
//! - On AArch64 and other architectures, kernels call pure-Zig `kernels_implementation.zig` directly.
//! - `addEqual` and `subEqual` never dispatch to BMI2+ADX because baseline `add`/`adc` and
//!   `sub`/`sbb` carry chains do not use `MULX`, `ADCX`, or `ADOX`.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../types.zig");
const impl = @import("kernels_implementation.zig");

const Limb = types.Limb;
const DoubleLimb = types.DoubleLimb;

const is_x86_64: bool = builtin.cpu.arch == .x86_64;
const compile_time_bmi2: bool = is_x86_64 and
    std.Target.x86.featureSetHas(builtin.cpu.features, .bmi2) and
    std.Target.x86.featureSetHas(builtin.cpu.features, .adx);

// Hidden symbols linked from `lump_kernels_bmi2` (`src/limbs/kernels_bmi2.zig`).
const x86 = if (is_x86_64) struct {
    extern fn lump_zig_mul_1_bmi2(rp: [*]Limb, s1: [*]const Limb, n: usize, v: Limb) callconv(.c) Limb;
    extern fn lump_zig_mul_1_disjoint_bmi2(rp: [*]Limb, s1: [*]const Limb, n: usize, v: Limb) callconv(.c) Limb;
    extern fn lump_zig_mul_1_add_carry_bmi2(rp: [*]Limb, s1: [*]const Limb, n: usize, v: Limb, init_carry: Limb) callconv(.c) Limb;
    extern fn lump_zig_addmul_1_bmi2(rp: [*]Limb, s1: [*]const Limb, n: usize, v: Limb) callconv(.c) Limb;
    extern fn lump_zig_submul_1_bmi2(rp: [*]Limb, s1: [*]const Limb, n: usize, v: Limb) callconv(.c) Limb;
    // Split u128 carry into return value (lo) and pointer (out_hi) because `callconv(.c)`
    // handles 128-bit integer returns inconsistently between SysV and Windows x64 ABIs.
    extern fn lump_zig_addmul_2_bmi2(rp: [*]Limb, s1: [*]const Limb, n: usize, v0: Limb, v1: Limb, init_c0: Limb, out_hi: *Limb) callconv(.c) Limb;
    extern fn lump_zig_mul_basecase_bmi2(rp: [*]Limb, s1: [*]const Limb, s1n: usize, s2: [*]const Limb, s2n: usize) callconv(.c) Limb;
    extern fn lump_zig_sqr_basecase_bmi2(rp: [*]Limb, s1: [*]const Limb, n: usize) callconv(.c) void;
    extern fn lump_zig_mont_redc1_bmi2(res: [*]Limb, t: [*]Limb, m: [*]const Limb, n: usize, m_inv: Limb) callconv(.c) void;
    extern fn lump_zig_mont_redc1_ct_bmi2(res: [*]Limb, t: [*]Limb, m: [*]const Limb, n: usize, m_inv: Limb) callconv(.c) void;

    // 3-state lazy initialization flag: 0 = uninitialized, 1 = unsupported, 2 = BMI2+ADX supported.
    var bmi2_state: std.atomic.Value(u8) = .init(0);

    // Architectural CPUID query (sole permitted inline asm in library; see CLEANROOM.md).
    fn cpuid(leaf: u32, subleaf: u32) struct { eax: u32, ebx: u32, ecx: u32, edx: u32 } {
        var eax: u32 = undefined;
        var ebx: u32 = undefined;
        var ecx: u32 = undefined;
        var edx: u32 = undefined;
        asm volatile ("cpuid"
            : [eax] "={eax}" (eax),
              [ebx] "={ebx}" (ebx),
              [ecx] "={ecx}" (ecx),
              [edx] "={edx}" (edx),
            : [in_eax] "{eax}" (leaf),
              [in_ecx] "{ecx}" (subleaf),
        );
        return .{ .eax = eax, .ebx = ebx, .ecx = ecx, .edx = edx };
    }

    /// Probes CPUID leaf `07H` sub-leaf `0` EBX bits 8 (BMI2) and 19 (ADX) per Intel SDM Vol. 2A.
    pub fn hasBmi2() bool {
        const cur = bmi2_state.load(.acquire);
        if (cur != 0) return cur == 2;

        const max_leaf = cpuid(0, 0).eax;
        var supported = false;
        if (max_leaf >= 7) {
            const feats = cpuid(7, 0).ebx;
            const mask: u32 = (1 << 8) | (1 << 19); // BMI2 (bit 8) + ADX (bit 19)
            supported = (feats & mask) == mask;
        }
        bmi2_state.store(if (supported) 2 else 1, .release);
        return supported;
    }
} else struct {};

/// Multi-limb addition: `rp = s1 + s2`, returning carry-out (`0` or `1`).
/// Requires `rp.len == s1.len == s2.len`. Safe for disjoint, `rp == s1`, `rp == s2`,
/// `s1 == s2`, or `rp <= s1`/`rp <= s2`; returns `0` when `rp.len == 0`.
pub inline fn addEqual(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    std.debug.assert(rp.len == s1.len and s1.len == s2.len);
    if (rp.len == 0) return 0;
    return impl.addEqual(rp.ptr, s1.ptr, s2.ptr, rp.len);
}

/// Multi-limb subtraction: `rp = s1 - s2`, returning borrow-out (`0` or `1`).
/// Requires `rp.len == s1.len == s2.len`. Safe for disjoint, `rp == s1`, `rp == s2`,
/// `s1 == s2`, or `rp <= s1`/`rp <= s2`; returns `0` when `rp.len == 0`.
pub inline fn subEqual(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    std.debug.assert(rp.len == s1.len and s1.len == s2.len);
    if (rp.len == 0) return 0;
    return impl.subEqual(rp.ptr, s1.ptr, s2.ptr, rp.len);
}

/// Limb multiplication `rp = s1 * s2limb`, returning carry-out limb (`0` if `rp.len == 0`).
/// Requires `rp.len == s1.len`. Safe for disjoint `rp`, `rp == s1`, or `rp <= s1`.
pub inline fn mulLimb(rp: []Limb, s1: []const Limb, s2limb: Limb) Limb {
    std.debug.assert(rp.len == s1.len);
    if (rp.len == 0) return 0;
    if (comptime compile_time_bmi2) {
        return impl.mulLimb(rp.ptr, s1.ptr, rp.len, s2limb);
    } else if (comptime is_x86_64) {
        if (x86.hasBmi2()) return x86.lump_zig_mul_1_bmi2(rp.ptr, s1.ptr, rp.len, s2limb);
    }
    return impl.mulLimb(rp.ptr, s1.ptr, rp.len, s2limb);
}

/// `noalias` fast path for `mul1` requiring `rp` and `s1` to be disjoint (`0` if empty).
pub inline fn mulLimbDisjoint(rp: []Limb, s1: []const Limb, s2limb: Limb) Limb {
    std.debug.assert(rp.len == s1.len);
    if (rp.len == 0) return 0;
    if (comptime compile_time_bmi2) {
        return impl.mulLimbDisjoint(rp.ptr, s1.ptr, rp.len, s2limb);
    } else if (comptime is_x86_64) {
        if (x86.hasBmi2()) return x86.lump_zig_mul_1_disjoint_bmi2(rp.ptr, s1.ptr, rp.len, s2limb);
    }
    return impl.mulLimbDisjoint(rp.ptr, s1.ptr, rp.len, s2limb);
}

/// Fused multiply-and-add-scalar `rp + carry*B^n = s1 * s2limb + init_carry` (returns `init_carry` if empty).
/// Requires `rp.len == s1.len`. Safe for disjoint `rp`, `rp == s1`, or `rp <= s1`.
pub inline fn mulLimbAddCarry(rp: []Limb, s1: []const Limb, s2limb: Limb, init_carry: Limb) Limb {
    std.debug.assert(rp.len == s1.len);
    if (rp.len == 0) return init_carry;
    if (comptime compile_time_bmi2) {
        return impl.mulLimbAddCarry(rp.ptr, s1.ptr, rp.len, s2limb, init_carry);
    } else if (comptime is_x86_64) {
        if (x86.hasBmi2()) return x86.lump_zig_mul_1_add_carry_bmi2(rp.ptr, s1.ptr, rp.len, s2limb, init_carry);
    }
    return impl.mulLimbAddCarry(rp.ptr, s1.ptr, rp.len, s2limb, init_carry);
}

/// Multiply-accumulate `rp += s1 * s2limb`, returning carry-out limb (`0` if empty).
/// Requires `rp.len == s1.len` and `rp` disjoint from `s1`.
pub inline fn addMulLimb(rp: []Limb, s1: []const Limb, s2limb: Limb) Limb {
    std.debug.assert(rp.len == s1.len);
    if (rp.len == 0) return 0;
    if (comptime compile_time_bmi2) {
        return impl.addMulLimb(rp.ptr, s1.ptr, rp.len, s2limb);
    } else if (comptime is_x86_64) {
        if (x86.hasBmi2()) return x86.lump_zig_addmul_1_bmi2(rp.ptr, s1.ptr, rp.len, s2limb);
    }
    return impl.addMulLimb(rp.ptr, s1.ptr, rp.len, s2limb);
}

/// Multiply-subtract `rp -= s1 * s2limb`, returning borrow-out limb (`0` if empty).
/// Requires `rp.len == s1.len` and `rp` disjoint from `s1`.
pub inline fn subMulLimb(rp: []Limb, s1: []const Limb, s2limb: Limb) Limb {
    std.debug.assert(rp.len == s1.len);
    if (rp.len == 0) return 0;
    if (comptime compile_time_bmi2) {
        return impl.subMulLimb(rp.ptr, s1.ptr, rp.len, s2limb);
    } else if (comptime is_x86_64) {
        if (x86.hasBmi2()) return x86.lump_zig_submul_1_bmi2(rp.ptr, s1.ptr, rp.len, s2limb);
    }
    return impl.subMulLimb(rp.ptr, s1.ptr, rp.len, s2limb);
}

/// 2-limb multiply-accumulate `rp + carry*B^n = rp + s1*(v0 + v1*B) + init_c0`.
/// Requires `rp.len == s1.len` and disjoint slices; returns `init_c0` when `rp.len == 0`.
pub inline fn addMulTwoLimbs(rp: []Limb, s1: []const Limb, v0: Limb, v1: Limb, init_c0: Limb) DoubleLimb {
    std.debug.assert(rp.len == s1.len);
    if (rp.len == 0) return init_c0;
    if (comptime compile_time_bmi2) {
        return impl.addMulTwoLimbs(rp.ptr, s1.ptr, rp.len, v0, v1, init_c0);
    } else if (comptime is_x86_64) {
        if (x86.hasBmi2()) {
            var hi: Limb = undefined;
            const lo = x86.lump_zig_addmul_2_bmi2(rp.ptr, s1.ptr, rp.len, v0, v1, init_c0, &hi);
            return (@as(DoubleLimb, hi) << 64) | lo;
        }
    }
    return impl.addMulTwoLimbs(rp.ptr, s1.ptr, rp.len, v0, v1, init_c0);
}

/// Schoolbook multiplication `rp = s1 * s2`, returning MSW limb `rp[s1.len + s2.len - 1]`.
/// Requires `s1.len >= s2.len >= 1`, `rp.len == s1.len + s2.len`, and `rp` disjoint from inputs.
pub inline fn mulBasecase(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    std.debug.assert(s1.len >= s2.len and s2.len >= 1 and rp.len == s1.len + s2.len);
    if (comptime compile_time_bmi2) {
        return impl.mulBasecase(rp.ptr, s1.ptr, s1.len, s2.ptr, s2.len);
    } else if (comptime is_x86_64) {
        if (x86.hasBmi2()) return x86.lump_zig_mul_basecase_bmi2(rp.ptr, s1.ptr, s1.len, s2.ptr, s2.len);
    }
    return impl.mulBasecase(rp.ptr, s1.ptr, s1.len, s2.ptr, s2.len);
}

/// Schoolbook squaring `rp = s1^2`, requiring `rp.len == 2 * s1.len` and `rp` disjoint from `s1`.
pub inline fn squareBasecase(rp: []Limb, s1: []const Limb) void {
    std.debug.assert(rp.len == 2 * s1.len);
    if (s1.len == 0) return;
    if (comptime compile_time_bmi2) {
        impl.squareBasecase(rp.ptr, s1.ptr, s1.len);
        return;
    } else if (comptime is_x86_64) {
        if (x86.hasBmi2()) {
            x86.lump_zig_sqr_basecase_bmi2(rp.ptr, s1.ptr, s1.len);
            return;
        }
    }
    impl.squareBasecase(rp.ptr, s1.ptr, s1.len);
}

/// Basecase Montgomery reduction (`REDC_1`): computes `res = t * B^(-n) mod m`.
/// Requires odd modulus `m`, `m_inv = -m[0]^(-1) mod 2^64`, `t < B^n * m` (`t.len >= 2*n`),
/// `res.len == m.len`, and mutually disjoint buffers (`t[0..2*n]` is clobbered).
pub inline fn montgomeryReduce1(res: []Limb, t: []Limb, m: []const Limb, m_inv: Limb) void {
    std.debug.assert(res.len == m.len and t.len >= 2 * m.len);
    if (m.len == 0) return;
    if (comptime compile_time_bmi2) {
        impl.montgomeryReduce1(res.ptr, t.ptr, m.ptr, m.len, m_inv);
        return;
    } else if (comptime is_x86_64) {
        if (x86.hasBmi2()) {
            x86.lump_zig_mont_redc1_bmi2(res.ptr, t.ptr, m.ptr, m.len, m_inv);
            return;
        }
    }
    impl.montgomeryReduce1(res.ptr, t.ptr, m.ptr, m.len, m_inv);
}

pub inline fn montgomeryReduce1ConstantTime(res: []Limb, t: []Limb, m: []const Limb, m_inv: Limb) void {
    std.debug.assert(res.len == m.len and t.len >= 2 * m.len);
    if (m.len == 0) return;
    if (comptime compile_time_bmi2) {
        impl.montgomeryReduce1ConstantTime(res.ptr, t.ptr, m.ptr, m.len, m_inv);
        return;
    } else if (comptime is_x86_64) {
        if (x86.hasBmi2()) {
            x86.lump_zig_mont_redc1_ct_bmi2(res.ptr, t.ptr, m.ptr, m.len, m_inv);
            return;
        }
    }
    impl.montgomeryReduce1ConstantTime(res.ptr, t.ptr, m.ptr, m.len, m_inv);
}

fn referenceAddN(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    var carry: Limb = 0;
    for (0..s1.len) |i| {
        const sum1 = @addWithOverflow(s1[i], s2[i]);
        const sum2 = @addWithOverflow(sum1[0], carry);
        rp[i] = sum2[0];
        carry = @as(Limb, sum1[1]) | @as(Limb, sum2[1]);
    }
    return carry;
}

fn referenceSubN(rp: []Limb, s1: []const Limb, s2: []const Limb) Limb {
    var borrow: Limb = 0;
    for (0..s1.len) |i| {
        const diff1 = @subWithOverflow(s1[i], s2[i]);
        const diff2 = @subWithOverflow(diff1[0], borrow);
        rp[i] = diff2[0];
        borrow = @as(Limb, diff1[1]) | @as(Limb, diff2[1]);
    }
    return borrow;
}

fn referenceMul1(rp: []Limb, s1: []const Limb, s2limb: Limb) Limb {
    var carry: Limb = 0;
    for (0..s1.len) |i| {
        const prod: DoubleLimb = @as(DoubleLimb, s1[i]) * s2limb + carry;
        rp[i] = @truncate(prod);
        carry = @truncate(prod >> 64);
    }
    return carry;
}

fn referenceAddmul1(rp: []Limb, s1: []const Limb, s2limb: Limb) Limb {
    var carry: Limb = 0;
    for (0..s1.len) |i| {
        const prod: DoubleLimb = @as(DoubleLimb, s1[i]) * s2limb + rp[i] + carry;
        rp[i] = @truncate(prod);
        carry = @truncate(prod >> 64);
    }
    return carry;
}

fn referenceSubmul1(rp: []Limb, s1: []const Limb, s2limb: Limb) Limb {
    var borrow: Limb = 0;
    for (0..s1.len) |i| {
        const prod: DoubleLimb = @as(DoubleLimb, s1[i]) * s2limb + borrow;
        const lo: Limb = @truncate(prod);
        const hi: Limb = @truncate(prod >> 64);
        const sub_res = @subWithOverflow(rp[i], lo);
        rp[i] = sub_res[0];
        borrow = hi + sub_res[1];
    }
    return borrow;
}

test "pure-Zig wide-integer kernels match scalar reference across sizes, extremes, and aliasing" {
    const sizes = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 14, 15, 16, 17, 28, 32, 63, 64, 65 };
    const max = std.math.maxInt(Limb);
    var prng = std.Random.DefaultPrng.init(0xcafebabe12345678);
    const rnd = prng.random();

    for (sizes) |n| {
        var s1: [65]Limb = undefined;
        var s2: [65]Limb = undefined;
        var rp_ref: [65]Limb = undefined;
        var rp_test: [65]Limb = undefined;
        var rp_base_init: [65]Limb = undefined;

        for (0..n) |i| {
            s1[i] = if (i % 3 == 0) max else rnd.int(Limb);
            s2[i] = if (i % 5 == 0) max else rnd.int(Limb);
            rp_base_init[i] = if (i % 2 == 0) max else rnd.int(Limb);
        }
        const v: Limb = if ((n & 1) == 1) max else rnd.int(Limb);

        // addN + in-place aliasing rp == s1, rp == s2, s1 == s2
        const c_ref_add = referenceAddN(rp_ref[0..n], s1[0..n], s2[0..n]);
        const c_ker_add = addEqual(rp_test[0..n], s1[0..n], s2[0..n]);
        try std.testing.expectEqual(c_ref_add, c_ker_add);
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        @memcpy(rp_test[0..n], s1[0..n]);
        try std.testing.expectEqual(c_ref_add, addEqual(rp_test[0..n], rp_test[0..n], s2[0..n]));
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        @memcpy(rp_test[0..n], s2[0..n]);
        try std.testing.expectEqual(c_ref_add, addEqual(rp_test[0..n], s1[0..n], rp_test[0..n]));
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        const c_dbl_ref = referenceAddN(rp_ref[0..n], s1[0..n], s1[0..n]);
        const c_dbl_ker = addEqual(rp_test[0..n], s1[0..n], s1[0..n]);
        try std.testing.expectEqual(c_dbl_ref, c_dbl_ker);
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        // subN + aliasing
        const b_ref_sub = referenceSubN(rp_ref[0..n], s1[0..n], s2[0..n]);
        const b_ker_sub = subEqual(rp_test[0..n], s1[0..n], s2[0..n]);
        try std.testing.expectEqual(b_ref_sub, b_ker_sub);
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        @memcpy(rp_test[0..n], s1[0..n]);
        try std.testing.expectEqual(b_ref_sub, subEqual(rp_test[0..n], rp_test[0..n], s2[0..n]));
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        // Overlapping rp < s1 for addN / subN (forward-safe window)
        var overlap_add_ref: [66]Limb = undefined;
        var overlap_add_test: [66]Limb = undefined;
        for (0..n + 1) |i| {
            overlap_add_ref[i] = if (i % 4 == 0) max else rnd.int(Limb);
            overlap_add_test[i] = overlap_add_ref[i];
        }
        try std.testing.expectEqual(
            referenceAddN(overlap_add_ref[0..n], overlap_add_ref[1 .. n + 1], s2[0..n]),
            addEqual(overlap_add_test[0..n], overlap_add_test[1 .. n + 1], s2[0..n]),
        );
        try std.testing.expectEqualSlices(Limb, overlap_add_ref[0..n], overlap_add_test[0..n]);

        for (0..n + 1) |i| {
            overlap_add_ref[i] = if (i % 4 == 0) max else rnd.int(Limb);
            overlap_add_test[i] = overlap_add_ref[i];
        }
        try std.testing.expectEqual(
            referenceSubN(overlap_add_ref[0..n], overlap_add_ref[1 .. n + 1], s2[0..n]),
            subEqual(overlap_add_test[0..n], overlap_add_test[1 .. n + 1], s2[0..n]),
        );
        try std.testing.expectEqualSlices(Limb, overlap_add_ref[0..n], overlap_add_test[0..n]);

        // mul1 / addmul1 / submul1 (disjoint + in-place + direct impl)
        const cm_ref = referenceMul1(rp_ref[0..n], s1[0..n], v);
        const cm_ker = mulLimb(rp_test[0..n], s1[0..n], v);
        try std.testing.expectEqual(cm_ref, cm_ker);
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        try std.testing.expectEqual(cm_ref, mulLimbDisjoint(rp_test[0..n], s1[0..n], v));
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        try std.testing.expectEqual(cm_ref, impl.mulLimb(&rp_test, &s1, n, v));
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        @memcpy(rp_test[0..n], s1[0..n]);
        try std.testing.expectEqual(cm_ref, mulLimb(rp_test[0..n], rp_test[0..n], v));
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        @memcpy(rp_ref[0..n], rp_base_init[0..n]);
        @memcpy(rp_test[0..n], rp_base_init[0..n]);
        const ca_ref = referenceAddmul1(rp_ref[0..n], s1[0..n], v);
        const ca_ker = addMulLimb(rp_test[0..n], s1[0..n], v);
        try std.testing.expectEqual(ca_ref, ca_ker);
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        @memcpy(rp_test[0..n], rp_base_init[0..n]);
        try std.testing.expectEqual(ca_ref, impl.addMulLimb(&rp_test, &s1, n, v));
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        @memcpy(rp_ref[0..n], rp_base_init[0..n]);
        @memcpy(rp_test[0..n], rp_base_init[0..n]);
        const cs_ref = referenceSubmul1(rp_ref[0..n], s1[0..n], v);
        const cs_ker = subMulLimb(rp_test[0..n], s1[0..n], v);
        try std.testing.expectEqual(cs_ref, cs_ker);
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        @memcpy(rp_test[0..n], rp_base_init[0..n]);
        try std.testing.expectEqual(cs_ref, impl.subMulLimb(&rp_test, &s1, n, v));
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        // Stress all-maxInt(Limb) inputs (carry/borrow saturation in Debug overflow-check builds)
        var all_max_s1: [65]Limb = undefined;
        @memset(all_max_s1[0..n], max);

        @memset(rp_ref[0..n], 0);
        @memset(rp_test[0..n], 0);
        try std.testing.expectEqual(
            referenceAddmul1(rp_ref[0..n], all_max_s1[0..n], max),
            addMulLimb(rp_test[0..n], all_max_s1[0..n], max),
        );
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        @memset(rp_ref[0..n], max);
        @memset(rp_test[0..n], max);
        try std.testing.expectEqual(
            referenceAddmul1(rp_ref[0..n], all_max_s1[0..n], max),
            addMulLimb(rp_test[0..n], all_max_s1[0..n], max),
        );
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        @memset(rp_ref[0..n], 0);
        @memset(rp_test[0..n], 0);
        try std.testing.expectEqual(
            referenceSubmul1(rp_ref[0..n], all_max_s1[0..n], max),
            subMulLimb(rp_test[0..n], all_max_s1[0..n], max),
        );
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        @memset(rp_ref[0..n], max);
        @memset(rp_test[0..n], max);
        try std.testing.expectEqual(
            referenceSubmul1(rp_ref[0..n], all_max_s1[0..n], max),
            subMulLimb(rp_test[0..n], all_max_s1[0..n], max),
        );
        try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

        if (comptime is_x86_64) {
            if (x86.hasBmi2()) {
                try std.testing.expectEqual(cm_ref, x86.lump_zig_mul_1_bmi2(rp_test[0..n].ptr, s1[0..n].ptr, n, v));
                _ = referenceMul1(rp_ref[0..n], s1[0..n], v);
                try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

                @memcpy(rp_test[0..n], s1[0..n]);
                try std.testing.expectEqual(cm_ref, x86.lump_zig_mul_1_bmi2(rp_test[0..n].ptr, rp_test[0..n].ptr, n, v));
                try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

                @memcpy(rp_test[0..n], rp_base_init[0..n]);
                try std.testing.expectEqual(ca_ref, x86.lump_zig_addmul_1_bmi2(rp_test[0..n].ptr, s1[0..n].ptr, n, v));
                @memcpy(rp_ref[0..n], rp_base_init[0..n]);
                _ = referenceAddmul1(rp_ref[0..n], s1[0..n], v);
                try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);

                @memcpy(rp_test[0..n], rp_base_init[0..n]);
                try std.testing.expectEqual(cs_ref, x86.lump_zig_submul_1_bmi2(rp_test[0..n].ptr, s1[0..n].ptr, n, v));
                @memcpy(rp_ref[0..n], rp_base_init[0..n]);
                _ = referenceSubmul1(rp_ref[0..n], s1[0..n], v);
                try std.testing.expectEqualSlices(Limb, rp_ref[0..n], rp_test[0..n]);
            }
        }

        // addmul2 + mulBasecase + sqrBasecase across random and all-maxInt extremes
        {
            const v0: Limb = if ((n & 1) == 1) max else rnd.int(Limb);
            const v1: Limb = if ((n & 2) != 0) max else rnd.int(Limb);
            const init_c0: Limb = if ((n & 4) != 0) max else rnd.int(Limb);
            var rp_a2_ref: [67]Limb = undefined;
            var rp_a2_test: [67]Limb = undefined;
            @memcpy(rp_a2_ref[0..n], rp_base_init[0..n]);
            @memcpy(rp_a2_test[0..n], rp_base_init[0..n]);
            const c_a2 = addMulTwoLimbs(rp_a2_test[0..n], s1[0..n], v0, v1, init_c0);
            rp_a2_test[n] = @truncate(c_a2);
            rp_a2_test[n + 1] = @truncate(c_a2 >> 64);

            // Reference: add init_c0, then addmul1(v0), then addmul1(v1) shifted by 1
            var c_init: Limb = init_c0;
            for (0..n) |idx| {
                const s = @addWithOverflow(rp_a2_ref[idx], c_init);
                rp_a2_ref[idx] = s[0];
                c_init = s[1];
            }
            const r_c0 = referenceAddmul1(rp_a2_ref[0..n], s1[0..n], v0) + c_init;
            rp_a2_ref[n] = r_c0;
            const r_c1 = referenceAddmul1(rp_a2_ref[1 .. n + 1], s1[0..n], v1);
            rp_a2_ref[n + 1] = r_c1;
            try std.testing.expectEqualSlices(Limb, rp_a2_ref[0 .. n + 2], rp_a2_test[0 .. n + 2]);

            // All-max saturation test for addmul2:
            // (B^n - 1) + (B^n - 1)*(B^2 - 1) + (B - 1) = (B^n - 1)*B^2 + (B - 1)
            var max_rp: [65]Limb = undefined;
            @memset(max_rp[0..n], max);
            const c_sat = addMulTwoLimbs(max_rp[0..n], all_max_s1[0..n], max, max, max);
            if (n == 1) {
                try std.testing.expectEqual(@as(DoubleLimb, max) << 64, c_sat);
                try std.testing.expectEqual(max, max_rp[0]);
            } else {
                try std.testing.expectEqual(std.math.maxInt(DoubleLimb), c_sat);
                try std.testing.expectEqual(max, max_rp[0]);
                try std.testing.expectEqual(@as(Limb, 0), max_rp[1]);
                for (2..n) |idx| try std.testing.expectEqual(max, max_rp[idx]);
            }

            // mulBasecase & sqrBasecase vs scalar reference
            var p_ref: [130]Limb = undefined;
            var p_mul: [130]Limb = undefined;
            var p_sqr: [130]Limb = undefined;
            @memset(p_ref[0 .. 2 * n], 0);
            for (0..n) |j| p_ref[j + n] = referenceAddmul1(p_ref[j .. j + n], s1[0..n], s2[j]);
            _ = mulBasecase(p_mul[0 .. 2 * n], s1[0..n], s2[0..n]);
            try std.testing.expectEqualSlices(Limb, p_ref[0 .. 2 * n], p_mul[0 .. 2 * n]);

            @memset(p_ref[0 .. 2 * n], 0);
            for (0..n) |j| p_ref[j + n] = referenceAddmul1(p_ref[j .. j + n], s1[0..n], s1[j]);
            squareBasecase(p_sqr[0 .. 2 * n], s1[0..n]);
            try std.testing.expectEqualSlices(Limb, p_ref[0 .. 2 * n], p_sqr[0 .. 2 * n]);
        }
    }
}
