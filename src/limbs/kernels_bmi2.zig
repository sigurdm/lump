// SPDX-License-Identifier: MIT OR Apache-2.0
//! Auxiliary x86-64 `+bmi2,+adx` compilation unit for runtime `cpuid` dispatch.
//!
//! Compiled as a separate object (`lump_kernels_bmi2` in `build.zig:addBmi2Object`)
//! with `+bmi2,+adx` target features enabled so LLVM lowers `kernels_implementation.zig`'s
//! wide-integer loops to `mulx`/`adcx`/`adox` instructions without duplicating source
//! or writing assembly. Symbols use hidden visibility (`.visibility = .hidden`) so
//! they stay internal to `libgmp`; `addN`/`subN` are omitted as they gain nothing
//! from BMI2+ADX.

const impl = @import("kernels_implementation.zig");

const Limb = impl.Limb;

fn mul1Bmi2(rp: [*]Limb, s1: [*]const Limb, n: usize, v: Limb) align(64) callconv(.c) Limb {
    return impl.mulLimb(rp, s1, n, v);
}

fn mul1DisjointBmi2(rp: [*]Limb, s1: [*]const Limb, n: usize, v: Limb) align(64) callconv(.c) Limb {
    return impl.mulLimbDisjoint(rp, s1, n, v);
}

fn mul1AddCarryBmi2(rp: [*]Limb, s1: [*]const Limb, n: usize, v: Limb, init_carry: Limb) align(64) callconv(.c) Limb {
    return impl.mulLimbAddCarry(rp, s1, n, v, init_carry);
}

fn addmul1Bmi2(rp: [*]Limb, s1: [*]const Limb, n: usize, v: Limb) align(64) callconv(.c) Limb {
    return impl.addMulLimb(rp, s1, n, v);
}

fn submul1Bmi2(rp: [*]Limb, s1: [*]const Limb, n: usize, v: Limb) align(64) callconv(.c) Limb {
    return impl.subMulLimb(rp, s1, n, v);
}

// Split u128 carry across return (low) + out_hi pointer for uniform C ABI across SysV/Win64.
fn addmul2Bmi2(rp: [*]Limb, s1: [*]const Limb, n: usize, v0: Limb, v1: Limb, init_c0: Limb, out_hi: *Limb) align(64) callconv(.c) Limb {
    const c = impl.addMulTwoLimbs(rp, s1, n, v0, v1, init_c0);
    out_hi.* = @truncate(c >> 64);
    return @truncate(c);
}

fn mulBasecaseBmi2(rp: [*]Limb, s1: [*]const Limb, s1n: usize, s2: [*]const Limb, s2n: usize) align(64) callconv(.c) Limb {
    return impl.mulBasecase(rp, s1, s1n, s2, s2n);
}

fn sqrBasecaseBmi2(rp: [*]Limb, s1: [*]const Limb, n: usize) align(64) callconv(.c) void {
    impl.squareBasecase(rp, s1, n);
}

fn montRedc1Bmi2(res: [*]Limb, t: [*]Limb, m: [*]const Limb, n: usize, m_inv: Limb) align(64) callconv(.c) void {
    impl.montgomeryReduce1(res, t, m, n, m_inv);
}

fn montRedc1CtBmi2(res: [*]Limb, t: [*]Limb, m: [*]const Limb, n: usize, m_inv: Limb) align(64) callconv(.c) void {
    impl.montgomeryReduce1ConstantTime(res, t, m, n, m_inv);
}

comptime {
    @export(&mul1Bmi2, .{ .name = "lump_zig_mul_1_bmi2", .visibility = .hidden });
    @export(&mul1DisjointBmi2, .{ .name = "lump_zig_mul_1_disjoint_bmi2", .visibility = .hidden });
    @export(&mul1AddCarryBmi2, .{ .name = "lump_zig_mul_1_add_carry_bmi2", .visibility = .hidden });
    @export(&addmul1Bmi2, .{ .name = "lump_zig_addmul_1_bmi2", .visibility = .hidden });
    @export(&submul1Bmi2, .{ .name = "lump_zig_submul_1_bmi2", .visibility = .hidden });
    @export(&addmul2Bmi2, .{ .name = "lump_zig_addmul_2_bmi2", .visibility = .hidden });
    @export(&mulBasecaseBmi2, .{ .name = "lump_zig_mul_basecase_bmi2", .visibility = .hidden });
    @export(&sqrBasecaseBmi2, .{ .name = "lump_zig_sqr_basecase_bmi2", .visibility = .hidden });
    @export(&montRedc1Bmi2, .{ .name = "lump_zig_mont_redc1_bmi2", .visibility = .hidden });
    @export(&montRedc1CtBmi2, .{ .name = "lump_zig_mont_redc1_ct_bmi2", .visibility = .hidden });
}
