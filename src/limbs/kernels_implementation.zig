// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Zig wide-integer (`u512`, `u256`, `u192`) inner-loop MPN kernels.
//!
//! Arbitrary-width Zig integers lower directly to native carry chains (`adc`/`sbb`,
//! `adcx`/`adox`/`mulx` via `kernels_bmi2.zig`, or `adds`/`adcs`/`umulh` on AArch64)
//! with zero inline arithmetic assembly.
//!
//! Invariants:
//! - Little-endian limb order (`s1[0]` is least significant, radix $B = 2^{64}$).
//! - `@bitCast([k]Limb <-> u(64*k))` assumes little-endian host byte order.

const std = @import("std");
const builtin = @import("builtin");

comptime {
    if (builtin.cpu.arch.endian() != .little) {
        @compileError("kernels_implementation.zig requires a little-endian target for wide-integer @bitCast");
    }
    if (@bitSizeOf(usize) != 64 and builtin.cpu.arch != .wasm32) {
        @compileError("kernels_implementation.zig requires a 64-bit target or wasm32");
    }
}

pub const Limb = u64;
pub const DoubleLimb = u128;

// Align hot MPN inner-loop kernels to a 64-byte cache line on x86-64/AArch64 so code-size
// changes elsewhere cannot randomly shift hot loops across 32/64-byte fetch/DSB boundaries.
const kernel_align: usize = if (builtin.cpu.arch == .x86_64 or builtin.cpu.arch == .aarch64) 64 else 1;

// Returns true iff `rp[0..n]` and `s1[0..n]` do not overlap (`@sizeOf(Limb) == 8 = 2^3`).
inline fn isDisjoint(rp: [*]const Limb, s1: [*]const Limb, n: usize) bool {
    const rp_addr = @intFromPtr(rp);
    const s1_addr = @intFromPtr(s1);
    const dist = if (rp_addr < s1_addr) s1_addr - rp_addr else rp_addr - s1_addr;
    return (dist >> 3) >= n;
}

/// Multi-limb addition: `rp[0..n] = s1[0..n] + s2[0..n]`, returning carry-out (0 or 1).
/// Safe when `rp == s1`, `rp == s2`, `s1 == s2`, or `rp <= s1` / `rp <= s2` (because all
/// 7 limbs of each chunk are loaded before writing); unsafe for `s1 < rp < s1 + n`.
pub fn addEqual(rp: [*]Limb, s1: [*]const Limb, s2: [*]const Limb, n: usize) align(kernel_align) Limb {
    var carry: u1 = 0;
    var i: usize = 0;
    if (comptime builtin.cpu.arch == .aarch64) {
        // 8-limb (64-byte) stride keeps AArch64 16-byte ldp/stp pairs aligned with zero spills.
        while (i + 8 <= n) : (i += 8) {
            const a: u576 = @bitCast([9]Limb{
                carry,
                s1[i + 0],
                s1[i + 1],
                s1[i + 2],
                s1[i + 3],
                s1[i + 4],
                s1[i + 5],
                s1[i + 6],
                s1[i + 7],
            });
            const b: u576 = @bitCast([9]Limb{
                std.math.maxInt(Limb),
                s2[i + 0],
                s2[i + 1],
                s2[i + 2],
                s2[i + 3],
                s2[i + 4],
                s2[i + 5],
                s2[i + 6],
                s2[i + 7],
            });
            const sum = @addWithOverflow(a, b);
            const out: [9]Limb = @bitCast(sum[0]);
            rp[i..][0..8].* = out[1..9].*;
            carry = sum[1];
        }
    } else {
        while (i + 7 <= n) : (i += 7) {
            // Inject incoming carry into lane 0 via `carry + (B - 1)`: carries into lane 1
            // iff `carry == 1`. Lanes 1..7 then perform an exact 7-limb addition with carry-out.
            const a: u512 = @bitCast([8]Limb{
                carry,
                s1[i + 0],
                s1[i + 1],
                s1[i + 2],
                s1[i + 3],
                s1[i + 4],
                s1[i + 5],
                s1[i + 6],
            });
            const b: u512 = @bitCast([8]Limb{
                std.math.maxInt(Limb),
                s2[i + 0],
                s2[i + 1],
                s2[i + 2],
                s2[i + 3],
                s2[i + 4],
                s2[i + 5],
                s2[i + 6],
            });
            const sum = @addWithOverflow(a, b);
            const out: [8]Limb = @bitCast(sum[0]);
            rp[i..][0..7].* = out[1..8].*;
            carry = sum[1];
        }
    }
    while (i < n) : (i += 1) {
        const s1r = @addWithOverflow(s1[i], s2[i]);
        const s2r = @addWithOverflow(s1r[0], @as(Limb, carry));
        rp[i] = s2r[0];
        carry = s1r[1] | s2r[1];
    }
    return carry;
}

/// Multi-limb subtraction: `rp[0..n] = s1[0..n] - s2[0..n]`, returning borrow-out (0 or 1).
/// Safe when `rp == s1`, `rp == s2`, `s1 == s2`, or `rp <= s1` / `rp <= s2`; unsafe for `s1 < rp < s1 + n`.
pub fn subEqual(rp: [*]Limb, s1: [*]const Limb, s2: [*]const Limb, n: usize) align(kernel_align) Limb {
    var borrow: u1 = 0;
    var i: usize = 0;
    if (comptime builtin.cpu.arch == .aarch64) {
        while (i + 8 <= n) : (i += 8) {
            const a: u576 = @bitCast([9]Limb{
                0,
                s1[i + 0],
                s1[i + 1],
                s1[i + 2],
                s1[i + 3],
                s1[i + 4],
                s1[i + 5],
                s1[i + 6],
                s1[i + 7],
            });
            const b: u576 = @bitCast([9]Limb{
                borrow,
                s2[i + 0],
                s2[i + 1],
                s2[i + 2],
                s2[i + 3],
                s2[i + 4],
                s2[i + 5],
                s2[i + 6],
                s2[i + 7],
            });
            const diff = @subWithOverflow(a, b);
            const out: [9]Limb = @bitCast(diff[0]);
            rp[i..][0..8].* = out[1..9].*;
            borrow = diff[1];
        }
    } else {
        while (i + 7 <= n) : (i += 7) {
            // Inject incoming borrow via `0 - borrow` in lane 0: borrows from lane 1 iff `borrow == 1`.
            const a: u512 = @bitCast([8]Limb{
                0,
                s1[i + 0],
                s1[i + 1],
                s1[i + 2],
                s1[i + 3],
                s1[i + 4],
                s1[i + 5],
                s1[i + 6],
            });
            const b: u512 = @bitCast([8]Limb{
                borrow,
                s2[i + 0],
                s2[i + 1],
                s2[i + 2],
                s2[i + 3],
                s2[i + 4],
                s2[i + 5],
                s2[i + 6],
            });
            const diff = @subWithOverflow(a, b);
            const out: [8]Limb = @bitCast(diff[0]);
            rp[i..][0..7].* = out[1..8].*;
            borrow = diff[1];
        }
    }
    while (i < n) : (i += 1) {
        const d1 = @subWithOverflow(s1[i], s2[i]);
        const d2 = @subWithOverflow(d1[0], @as(Limb, borrow));
        rp[i] = d2[0];
        borrow = d1[1] | d2[1];
    }
    return borrow;
}

inline fn mul1Body(rp: anytype, s1: anytype, n: usize, v: Limb, init_carry: Limb) Limb {
    var carry: Limb = init_carry;
    var i: usize = 0;
    while (i + 4 <= n) : (i += 4) {
        const p0: DoubleLimb = @as(DoubleLimb, s1[i + 0]) * v;
        const p1: DoubleLimb = @as(DoubleLimb, s1[i + 1]) * v;
        const p2: DoubleLimb = @as(DoubleLimb, s1[i + 2]) * v;
        const p3: DoubleLimb = @as(DoubleLimb, s1[i + 3]) * v;
        const lo: u256 = @bitCast([4]Limb{ @truncate(p0), @truncate(p1), @truncate(p2), @truncate(p3) });
        const hi: u256 = @bitCast([4]Limb{ carry, @truncate(p0 >> 64), @truncate(p1 >> 64), @truncate(p2 >> 64) });
        const sum = @addWithOverflow(lo, hi);
        rp[i..][0..4].* = @bitCast(sum[0]);
        // p3 <= (B-1)^2 implies (p3 >> 64) <= B - 2, so carry <= B - 1 without overflow.
        carry = @as(Limb, @truncate(p3 >> 64)) + sum[1];
    }
    while (i < n) : (i += 1) {
        const prod: DoubleLimb = @as(DoubleLimb, s1[i]) * v + carry;
        rp[i] = @truncate(prod);
        carry = @truncate(prod >> 64);
    }
    return carry;
}

/// `noalias` fast path for `mul1` when `rp` and `s1` are disjoint.
pub fn mulLimbDisjoint(noalias rp: [*]Limb, noalias s1: [*]const Limb, n: usize, v: Limb) align(kernel_align) Limb {
    return mul1Body(rp, s1, n, v, 0);
}

// Keep the aliased fallback out-of-line so `noalias` scheduling on `mul1Disjoint` stays unimpeded.
noinline fn mul1Aliased(rp: [*]Limb, s1: [*]const Limb, n: usize, v: Limb) Limb {
    return mul1Body(rp, s1, n, v, 0);
}

/// Multiply `s1[0..n]` by `v` and store low `n` limbs in `rp[0..n]`, returning carry-out limb.
/// Safe for disjoint `rp`/`s1`, `rp == s1`, or `rp <= s1` (loads 4 limbs before storing).
pub fn mulLimb(rp: [*]Limb, s1: [*]const Limb, n: usize, v: Limb) align(kernel_align) Limb {
    if (isDisjoint(rp, s1, n)) {
        return mulLimbDisjoint(rp, s1, n, v);
    } else {
        @branchHint(.unlikely);
        return mul1Aliased(rp, s1, n, v);
    }
}

/// Fused multiply-and-add-scalar: `rp[0..n] + carry * B^n = s1[0..n] * v + init_carry`.
/// Safe for disjoint `rp`/`s1`, `rp == s1`, or `rp <= s1`.
pub fn mulLimbAddCarry(rp: [*]Limb, s1: [*]const Limb, n: usize, v: Limb, init_carry: Limb) Limb {
    return mul1Body(rp, s1, n, v, init_carry);
}

/// Multiply-accumulate `rp[0..n] += s1[0..n] * v`, returning carry-out limb.
/// Per the MPN specification, `rp` and `s1` must not overlap.
pub fn addMulLimb(noalias rp: [*]Limb, noalias s1: [*]const Limb, n: usize, v: Limb) align(kernel_align) Limb {
    var carry: Limb = 0;
    var i: usize = 0;
    while (i + 4 <= n) : (i += 4) {
        const p0: DoubleLimb = @as(DoubleLimb, s1[i + 0]) * v;
        const p1: DoubleLimb = @as(DoubleLimb, s1[i + 1]) * v;
        const p2: DoubleLimb = @as(DoubleLimb, s1[i + 2]) * v;
        const p3: DoubleLimb = @as(DoubleLimb, s1[i + 3]) * v;
        const lo: u256 = @bitCast([4]Limb{ @truncate(p0), @truncate(p1), @truncate(p2), @truncate(p3) });
        const hi: u256 = @bitCast([4]Limb{ carry, @truncate(p0 >> 64), @truncate(p1 >> 64), @truncate(p2 >> 64) });
        const r: u256 = @bitCast(rp[i..][0..4].*);
        const s1r = @addWithOverflow(lo, hi);
        const s2r = @addWithOverflow(s1r[0], r);
        rp[i..][0..4].* = @bitCast(s2r[0]);
        // Overflow proof: p3 >> 64 <= B-2, and p3 >> 64 == B-2 requires s1[i+3] = v = B-1.
        // Then lo + hi <= (B-1) + (B-1)^2*(1+B+B^2+B^3) - (B-2)*B^4 = B^4, so s1r[1] == 1
        // forces s1r[0] == 0 and hence s2r[1] == 0. Thus carry <= B-1 unconditionally.
        carry = @as(Limb, @truncate(p3 >> 64)) + s1r[1] + s2r[1];
    }
    while (i < n) : (i += 1) {
        const prod: DoubleLimb = @as(DoubleLimb, s1[i]) * v + rp[i] + carry;
        rp[i] = @truncate(prod);
        carry = @truncate(prod >> 64);
    }
    return carry;
}

/// Multiply-subtract `rp[0..n] -= s1[0..n] * v`, returning borrow-out limb.
/// Per the MPN specification, `rp` and `s1` must not overlap.
pub fn subMulLimb(noalias rp: [*]Limb, noalias s1: [*]const Limb, n: usize, v: Limb) align(kernel_align) Limb {
    var borrow: Limb = 0;
    var i: usize = 0;
    while (i + 4 <= n) : (i += 4) {
        const p0: DoubleLimb = @as(DoubleLimb, s1[i + 0]) * v;
        const p1: DoubleLimb = @as(DoubleLimb, s1[i + 1]) * v;
        const p2: DoubleLimb = @as(DoubleLimb, s1[i + 2]) * v;
        const p3: DoubleLimb = @as(DoubleLimb, s1[i + 3]) * v;
        const lo: u256 = @bitCast([4]Limb{ @truncate(p0), @truncate(p1), @truncate(p2), @truncate(p3) });
        const hi: u256 = @bitCast([4]Limb{ borrow, @truncate(p0 >> 64), @truncate(p1 >> 64), @truncate(p2 >> 64) });
        const r: u256 = @bitCast(rp[i..][0..4].*);
        const s1r = @addWithOverflow(lo, hi);
        const d = @subWithOverflow(r, s1r[0]);
        rp[i..][0..4].* = @bitCast(d[0]);
        // Same bound as addmul1: p3 >> 64 == B-2 and s1r[1] == 1 forces s1r[0] == 0, so d[1] == 0.
        borrow = @as(Limb, @truncate(p3 >> 64)) + s1r[1] + d[1];
    }
    while (i < n) : (i += 1) {
        const prod: DoubleLimb = @as(DoubleLimb, s1[i]) * v + borrow;
        const lo: Limb = @truncate(prod);
        const hi: Limb = @truncate(prod >> 64);
        const sub_res = @subWithOverflow(rp[i], lo);
        rp[i] = sub_res[0];
        // prod <= (B-1)^2 + (B-1) = (B-1)*B, so hi == B-1 forces lo == 0 and sub_res[1] == 0.
        borrow = hi + sub_res[1];
    }
    return borrow;
}

/// 2-limb multiply-accumulate: `rp[0..n] + carry * B^n = rp[0..n] + s1[0..n] * (v0 + v1 * B) + init_c0`.
/// Processes 4 limbs per iteration in two register-friendly passes over the loaded limbs.
/// Per the MPN specification, `rp` and `s1` must not overlap.
pub fn addMulTwoLimbs(noalias rp: [*]Limb, noalias s1: [*]const Limb, n: usize, v0: Limb, v1: Limb, init_c0: Limb) align(kernel_align) DoubleLimb {
    var c0: Limb = init_c0;
    var c1: Limb = 0;
    var i: usize = 0;
    while (i + 4 <= n) : (i += 4) {
        const a0 = s1[i + 0];
        const a1 = s1[i + 1];
        const a2 = s1[i + 2];
        const a3 = s1[i + 3];

        // Pass A (u256): sb[0] + c_out0 * B^4 = rp[i..i+4] + a[0..4]*v0 + c0; c_out0 <= B-1 by addmul1 bound.
        const p0: DoubleLimb = @as(DoubleLimb, a0) * v0;
        const p1: DoubleLimb = @as(DoubleLimb, a1) * v0;
        const p2: DoubleLimb = @as(DoubleLimb, a2) * v0;
        const p3: DoubleLimb = @as(DoubleLimb, a3) * v0;
        const lo0: u256 = @bitCast([4]Limb{ @truncate(p0), @truncate(p1), @truncate(p2), @truncate(p3) });
        const hi0: u256 = @bitCast([4]Limb{ c0, @truncate(p0 >> 64), @truncate(p1 >> 64), @truncate(p2 >> 64) });
        const r: u256 = @bitCast(rp[i..][0..4].*);
        const sa = @addWithOverflow(lo0, hi0);
        const sb = @addWithOverflow(sa[0], r);
        const c_out0: Limb = @as(Limb, @truncate(p3 >> 64)) + sa[1] + sb[1];

        // Pass B (u192): fold a[0..3]*v1 + c1 into sb[0] >> 64 after emitting rp[i].
        const q0: DoubleLimb = @as(DoubleLimb, a0) * v1;
        const q1: DoubleLimb = @as(DoubleLimb, a1) * v1;
        const q2: DoubleLimb = @as(DoubleLimb, a2) * v1;
        const q3: DoubleLimb = @as(DoubleLimb, a3) * v1;
        const sb_arr: [4]Limb = @bitCast(sb[0]);
        rp[i + 0] = sb_arr[0];
        const sb_hi: u192 = @bitCast([3]Limb{ sb_arr[1], sb_arr[2], sb_arr[3] });
        const lo1: u192 = @bitCast([3]Limb{ @truncate(q0), @truncate(q1), @truncate(q2) });
        const hi1: u192 = @bitCast([3]Limb{ c1, @truncate(q0 >> 64), @truncate(q1 >> 64) });
        const sc = @addWithOverflow(lo1, hi1);
        const sd = @addWithOverflow(sc[0], sb_hi);
        const sd_arr: [3]Limb = @bitCast(sd[0]);
        rp[i + 1] = sd_arr[0];
        rp[i + 2] = sd_arr[1];
        rp[i + 3] = sd_arr[2];

        // Tight saturation bound: q3 <= (B-1)^2, c_out0 <= B-1, and (q2>>64)+sc[1]+sd[1] <= B-1,
        // so next_c <= (B-1)^2 + 2*(B-1) = B^2 - 1 = maxInt(DoubleLimb) with zero overflow.
        const next_c: DoubleLimb = q3 + c_out0 + @as(Limb, @truncate(q2 >> 64)) + sc[1] + sd[1];
        c0 = @truncate(next_c);
        c1 = @truncate(next_c >> 64);
    }
    while (i < n) : (i += 1) {
        const a = s1[i];
        const p0: DoubleLimb = @as(DoubleLimb, a) * v0 + rp[i] + c0;
        rp[i] = @truncate(p0);
        const q0: DoubleLimb = @as(DoubleLimb, a) * v1 + (p0 >> 64) + c1;
        c0 = @truncate(q0);
        c1 = @truncate(q0 >> 64);
    }
    return (@as(DoubleLimb, c1) << 64) | c0;
}

/// 3-limb multiply-accumulate using `u192` carry chains (3 independent `mulx` per limb):
/// `rp[0..n] + c * B^n = rp[0..n] + s1[0..n] * (v0 + v1*B + v2*B^2)`.
fn addmul3(noalias rp: [*]Limb, noalias s1: [*]const Limb, n: usize, v0: Limb, v1: Limb, v2: Limb) align(kernel_align) [3]Limb {
    var c0: Limb = 0;
    var c1: Limb = 0;
    var c2: Limb = 0;
    for (0..n) |i| {
        const a = s1[i];
        const p0: DoubleLimb = @as(DoubleLimb, a) * v0;
        const p1: DoubleLimb = @as(DoubleLimb, a) * v1;
        const p2: DoubleLimb = @as(DoubleLimb, a) * v2;

        const lo: u192 = @bitCast([3]Limb{ @truncate(p0), @truncate(p1), @truncate(p2) });
        const hi: u192 = @bitCast([3]Limb{ rp[i], @truncate(p0 >> 64), @truncate(p1 >> 64) });
        const cv: u192 = @bitCast([3]Limb{ c0, c1, c2 });
        const s_a = @addWithOverflow(lo, hi);
        const s_b = @addWithOverflow(s_a[0], cv);
        const out: [3]Limb = @bitCast(s_b[0]);
        rp[i] = out[0];
        c0 = out[1];
        c1 = out[2];
        // Exact bound: a*(v0+v1*B+v2*B^2) + rp[i] + c <= B^4 - 1, so c2 <= B - 1 without overflow.
        c2 = @as(Limb, @truncate(p2 >> 64)) + s_a[1] + s_b[1];
    }
    return .{ c0, c1, c2 };
}

/// 4-limb multiply-accumulate using `u256` carry chains (4 independent `mulx` per limb)
/// with initial 3-limb carry `(init_c0, init_c1, init_c2)`:
/// `rp[0..n] + c * B^n = rp[0..n] + s1[0..n] * (vp[0] + vp[1]*B + vp[2]*B^2 + vp[3]*B^3) + init_c`.
/// Kept `noinline` with `vp` passed by pointer so all 4 `mulx` operands stream from `[vp + 8*k]`
/// via one base register and the inner loop has zero register spills on x86-64.
noinline fn addmul4(
    noalias rp: [*]Limb,
    noalias s1: [*]const Limb,
    n: usize,
    noalias vp: *const [4]Limb,
    init_c0: Limb,
    init_c1: Limb,
    init_c2: Limb,
) [4]Limb {
    var c0: Limb = init_c0;
    var c1: Limb = init_c1;
    var c2: Limb = init_c2;
    var c3: Limb = 0;
    for (0..n) |i| {
        const a = s1[i];
        const p0: DoubleLimb = @as(DoubleLimb, a) * vp[0];
        const p1: DoubleLimb = @as(DoubleLimb, a) * vp[1];
        const p2: DoubleLimb = @as(DoubleLimb, a) * vp[2];
        const p3: DoubleLimb = @as(DoubleLimb, a) * vp[3];

        const lo: u256 = @bitCast([4]Limb{ @truncate(p0), @truncate(p1), @truncate(p2), @truncate(p3) });
        const hi: u256 = @bitCast([4]Limb{ rp[i], @truncate(p0 >> 64), @truncate(p1 >> 64), @truncate(p2 >> 64) });
        const cv: u256 = @bitCast([4]Limb{ c0, c1, c2, c3 });
        const s_a = @addWithOverflow(lo, hi);
        const s_b = @addWithOverflow(s_a[0], cv);
        const out: [4]Limb = @bitCast(s_b[0]);
        rp[i] = out[0];
        c0 = out[1];
        c1 = out[2];
        c2 = out[3];
        // Exact bound: a*(B^4-1) + (B-1) + (B^4-1) = B^5 - 1, so c3 <= B - 1 without overflow.
        c3 = @as(Limb, @truncate(p3 >> 64)) + s_a[1] + s_b[1];
    }
    return .{ c0, c1, c2, c3 };
}

/// Register-resident 4x4 limb multiplication returning exact `u512`.
inline fn mul4Val(a0: Limb, a1: Limb, a2: Limb, a3: Limb, b0: Limb, b1: Limb, b2: Limb, b3: Limb) u512 {
    const r0: u320 = @as(u320, @as(DoubleLimb, a0) * b0) + (@as(u320, @as(DoubleLimb, a1) * b0) << 64) + (@as(u320, @as(DoubleLimb, a2) * b0) << 128) + (@as(u320, @as(DoubleLimb, a3) * b0) << 192);
    const r1: u320 = @as(u320, @as(DoubleLimb, a0) * b1) + (@as(u320, @as(DoubleLimb, a1) * b1) << 64) + (@as(u320, @as(DoubleLimb, a2) * b1) << 128) + (@as(u320, @as(DoubleLimb, a3) * b1) << 192);
    const r2: u320 = @as(u320, @as(DoubleLimb, a0) * b2) + (@as(u320, @as(DoubleLimb, a1) * b2) << 64) + (@as(u320, @as(DoubleLimb, a2) * b2) << 128) + (@as(u320, @as(DoubleLimb, a3) * b2) << 192);
    const r3: u320 = @as(u320, @as(DoubleLimb, a0) * b3) + (@as(u320, @as(DoubleLimb, a1) * b3) << 64) + (@as(u320, @as(DoubleLimb, a2) * b3) << 128) + (@as(u320, @as(DoubleLimb, a3) * b3) << 192);
    const lo_sum: u384 = @as(u384, r0) + (@as(u384, r1) << 64);
    const hi_sum: u384 = @as(u384, r2) + (@as(u384, r3) << 64);
    return @as(u512, lo_sum) + (@as(u512, hi_sum) << 128);
}

/// Register-resident 4-limb squaring returning exact `u512`.
inline fn sqr4Val(a0: Limb, a1: Limb, a2: Limb, a3: Limb) u512 {
    const p01: DoubleLimb = @as(DoubleLimb, a0) * a1;
    const p02: DoubleLimb = @as(DoubleLimb, a0) * a2;
    const p03: DoubleLimb = @as(DoubleLimb, a0) * a3;
    const p12: DoubleLimb = @as(DoubleLimb, a1) * a2;
    const p13: DoubleLimb = @as(DoubleLimb, a1) * a3;
    const p23: DoubleLimb = @as(DoubleLimb, a2) * a3;

    const w01: u256 = @as(u256, p01) + (@as(u256, p02) << 64) + (@as(u256, p03) << 128);
    const w12: u256 = @as(u256, p12) + (@as(u256, p13) << 64) + (@as(u256, p23) << 128);
    const off: u384 = @as(u384, w01) + (@as(u384, w12) << 128);

    const d0: DoubleLimb = @as(DoubleLimb, a0) * a0;
    const d1: DoubleLimb = @as(DoubleLimb, a1) * a1;
    const d2: DoubleLimb = @as(DoubleLimb, a2) * a2;
    const d3: DoubleLimb = @as(DoubleLimb, a3) * a3;
    const diag: u512 = @as(u512, d0) | (@as(u512, d1) << 128) | (@as(u512, d2) << 256) | (@as(u512, d3) << 384);
    return diag + (@as(u512, off) << 65);
}

/// Schoolbook basecase multiplication using 4-limb `addmul4` (plus 3/2/1-limb tail) rows:
/// `rp[0 .. s1n + s2n] = s1[0..s1n] * s2[0..s2n]`, returning the most significant limb.
/// Requires `s1n >= s2n >= 1` and disjoint `rp`/`s1`/`s2`. Row 0 (`mul1Disjoint`) initializes
/// `rp[0..s1n+1]`, and each subsequent row extends the initialized region without `@memset`.
pub fn mulBasecase(noalias rp: [*]Limb, noalias s1: [*]const Limb, s1n: usize, noalias s2: [*]const Limb, s2n: usize) align(kernel_align) Limb {
    std.debug.assert(s1n >= s2n and s2n >= 1);
    if (s1n == s2n and s1n <= 4) {
        if (s1n == 1) {
            const p: DoubleLimb = @as(DoubleLimb, s1[0]) * s2[0];
            rp[0] = @truncate(p);
            const hi: Limb = @truncate(p >> 64);
            rp[1] = hi;
            return hi;
        }
        if (s1n == 2) {
            const a0 = s1[0];
            const a1 = s1[1];
            const b0 = s2[0];
            const b1 = s2[1];
            const r0: u256 = @as(u256, @as(DoubleLimb, a0) * b0) + (@as(u256, @as(DoubleLimb, a1) * b0) << 64);
            const r1: u256 = @as(u256, @as(DoubleLimb, a0) * b1) + (@as(u256, @as(DoubleLimb, a1) * b1) << 64);
            const total: u256 = r0 + (r1 << 64);
            const out: [4]Limb = @bitCast(total);
            inline for (0..4) |k| rp[k] = out[k];
            return out[3];
        }
        if (s1n == 3) {
            const a0 = s1[0];
            const a1 = s1[1];
            const a2 = s1[2];
            const b0 = s2[0];
            const b1 = s2[1];
            const b2 = s2[2];
            const r0: u256 = @as(u256, @as(DoubleLimb, a0) * b0) + (@as(u256, @as(DoubleLimb, a1) * b0) << 64) + (@as(u256, @as(DoubleLimb, a2) * b0) << 128);
            const r1: u256 = @as(u256, @as(DoubleLimb, a0) * b1) + (@as(u256, @as(DoubleLimb, a1) * b1) << 64) + (@as(u256, @as(DoubleLimb, a2) * b1) << 128);
            const r2: u256 = @as(u256, @as(DoubleLimb, a0) * b2) + (@as(u256, @as(DoubleLimb, a1) * b2) << 64) + (@as(u256, @as(DoubleLimb, a2) * b2) << 128);
            const total: u384 = @as(u384, r0) + (@as(u384, r1) << 64) + (@as(u384, r2) << 128);
            const out: [6]Limb = @bitCast(total);
            inline for (0..6) |k| rp[k] = out[k];
            return out[5];
        }
        // s1n == 4 (256-bit ECC / basecase leaf): register-resident accumulation with single output store.
        const total = mul4Val(s1[0], s1[1], s1[2], s1[3], s2[0], s2[1], s2[2], s2[3]);
        const out: [8]Limb = @bitCast(total);
        inline for (0..8) |k| rp[k] = out[k];
        return out[7];
    }
    rp[s1n] = mulLimbDisjoint(rp, s1, s1n, s2[0]);
    var j: usize = 1;
    while (j + 4 <= s2n) : (j += 4) {
        const c = addmul4(rp + j, s1, s1n, s2[j..][0..4], 0, 0, 0);
        rp[j + s1n + 0] = c[0];
        rp[j + s1n + 1] = c[1];
        rp[j + s1n + 2] = c[2];
        rp[j + s1n + 3] = c[3];
    }
    if (j + 3 <= s2n) {
        const c = addmul3(rp + j, s1, s1n, s2[j], s2[j + 1], s2[j + 2]);
        rp[j + s1n + 0] = c[0];
        rp[j + s1n + 1] = c[1];
        rp[j + s1n + 2] = c[2];
        j += 3;
    } else if (j + 2 <= s2n) {
        const c = addMulTwoLimbs(rp + j, s1, s1n, s2[j], s2[j + 1], 0);
        rp[j + s1n] = @truncate(c);
        rp[j + s1n + 1] = @truncate(c >> 64);
        j += 2;
    }
    if (j < s2n) {
        rp[j + s1n] = addMulLimb(rp + j, s1, s1n, s2[j]);
    }
    return rp[s1n + s2n - 1];
}

/// Schoolbook basecase squaring via $(\sum s_i B^i)^2 = \sum s_i^2 B^{2i} + 2\sum_{i<j} s_i s_j B^{i+j}$.
/// Uses 4-limb `addmul4` + 2-limb `addmul2` off-diagonal rows + a single-pass fused shift+diagonal step;
/// requires `rp` and `s1` to be disjoint.
pub fn squareBasecase(noalias rp: [*]Limb, noalias s1: [*]const Limb, n: usize) align(kernel_align) void {
    if (n == 0) return;
    if (n == 1) {
        const p: DoubleLimb = @as(DoubleLimb, s1[0]) * s1[0];
        rp[0] = @truncate(p);
        rp[1] = @truncate(p >> 64);
        return;
    }
    if (n <= 4) {
        // Fully register-resident squaring for 2..4 limbs (128..256-bit ECC):
        // computes off-diagonal sum, doubles, adds diagonal squares, and writes rp once.
        if (n == 2) {
            const a0 = s1[0];
            const a1 = s1[1];
            const d0: DoubleLimb = @as(DoubleLimb, a0) * a0;
            const d1: DoubleLimb = @as(DoubleLimb, a1) * a1;
            const m01: DoubleLimb = @as(DoubleLimb, a0) * a1;
            const c0: u256 = @as(u256, d0) + (@as(u256, m01) << 65) + (@as(u256, d1) << 128);
            const out: [4]Limb = @bitCast(c0);
            rp[0] = out[0];
            rp[1] = out[1];
            rp[2] = out[2];
            rp[3] = out[3];
            return;
        }
        if (n == 3) {
            const a0 = s1[0];
            const a1 = s1[1];
            const a2 = s1[2];
            const p01: DoubleLimb = @as(DoubleLimb, a0) * a1;
            const p02: DoubleLimb = @as(DoubleLimb, a0) * a2;
            const p12: DoubleLimb = @as(DoubleLimb, a1) * a2;
            const off: u256 = @as(u256, p01) + (@as(u256, p02) << 64) + (@as(u256, p12) << 128);
            const d0: DoubleLimb = @as(DoubleLimb, a0) * a0;
            const d1: DoubleLimb = @as(DoubleLimb, a1) * a1;
            const d2: DoubleLimb = @as(DoubleLimb, a2) * a2;
            const s0: u384 = @as(u384, d0) + (@as(u384, d1) << 128) + (@as(u384, d2) << 256) + (@as(u384, off) << 65);
            const out: [6]Limb = @bitCast(s0);
            inline for (0..6) |k| rp[k] = out[k];
            return;
        }
        // n == 4 (256-bit ECC)
        const total = sqr4Val(s1[0], s1[1], s1[2], s1[3]);
        const out: [8]Limb = @bitCast(total);
        inline for (0..8) |k| rp[k] = out[k];
        return;
    }
    if (n == 8) {
        squareBasecase8(rp, s1);
        return;
    }

    // Off-diagonal sum S_off <= (B^2n - B^n*(B+1) + B)/(B+1) < B^(2n-1) fits in rp[1..2n-1].
    // Row 0 initializes rp[1..n+1]; 4-row and 2-row blocks extend initialized top cleanly without @memset.
    rp[n] = mulLimbDisjoint(rp + 1, s1 + 1, n - 1, s1[0]);
    var i: usize = 1;
    while (i + 4 < n) : (i += 4) {
        const si0 = s1[i + 0];
        const si1 = s1[i + 1];
        const si2 = s1[i + 2];
        const si3 = s1[i + 3];

        // Fold the 6 upper-triangular corner products within rows i..i+3:
        const w1: DoubleLimb = @as(DoubleLimb, si0) * si1 + rp[2 * i + 1];
        rp[2 * i + 1] = @truncate(w1);
        const w2: DoubleLimb = @as(DoubleLimb, si0) * si2 + rp[2 * i + 2] + (w1 >> 64);
        rp[2 * i + 2] = @truncate(w2);
        const w3a: DoubleLimb = @as(DoubleLimb, si0) * si3 + rp[2 * i + 3] + (w2 >> 64);
        const w3b: DoubleLimb = @as(DoubleLimb, si1) * si2 + @as(Limb, @truncate(w3a));
        rp[2 * i + 3] = @truncate(w3b);
        // k4 = hi(w3a) + hi(w3b) <= 2*(B-1), so w4 <= (B-1)^2 + 2*(B-1) = B^2 - 1 (zero overflow).
        const w4: DoubleLimb = @as(DoubleLimb, si1) * si3 + (w3a >> 64) + (w3b >> 64);
        const ic0: Limb = @truncate(w4);
        const w5: DoubleLimb = @as(DoubleLimb, si2) * si3 + (w4 >> 64);
        const ic1: Limb = @truncate(w5);
        const ic2: Limb = @truncate(w5 >> 64);

        const c = addmul4(rp + (2 * i + 4), s1 + (i + 4), n - (i + 4), s1[i..][0..4], ic0, ic1, ic2);
        rp[i + n + 0] = c[0];
        rp[i + n + 1] = c[1];
        rp[i + n + 2] = c[2];
        rp[i + n + 3] = c[3];
    }
    while (i + 2 < n) : (i += 2) {
        const p: DoubleLimb = @as(DoubleLimb, s1[i]) * s1[i + 1] + rp[2 * i + 1];
        rp[2 * i + 1] = @truncate(p);
        const c = addMulTwoLimbs(rp + (2 * i + 2), s1 + (i + 2), n - (i + 2), s1[i], s1[i + 1], @truncate(p >> 64));
        rp[i + n] = @truncate(c);
        rp[i + n + 1] = @truncate(c >> 64);
    }
    if (i + 1 < n) {
        const p: DoubleLimb = @as(DoubleLimb, s1[i]) * s1[i + 1] + rp[2 * i + 1];
        rp[2 * i + 1] = @truncate(p);
        rp[2 * i + 2] = @truncate(p >> 64);
    }

    // Fused 1-bit left shift of off-diagonal sum + diagonal squares s1[i]^2 in a single forward pass.
    // Inductively carry <= 2 (lo_sum <= 2*(B-1) + (B-1) + 2 < 3B; hi_sum <= 3B - 2).
    const sq0: DoubleLimb = @as(DoubleLimb, s1[0]) * s1[0];
    rp[0] = @truncate(sq0);
    const l1: DoubleLimb = (@as(DoubleLimb, rp[1]) << 1) + (sq0 >> 64);
    rp[1] = @truncate(l1);
    var carry: DoubleLimb = l1 >> 64;

    for (1..n) |k| {
        const sq: DoubleLimb = @as(DoubleLimb, s1[k]) * s1[k];
        const lo_sum: DoubleLimb = (@as(DoubleLimb, rp[2 * k]) << 1) + @as(Limb, @truncate(sq)) + carry;
        rp[2 * k] = @truncate(lo_sum);
        carry = lo_sum >> 64;

        const sq_hi: Limb = @truncate(sq >> 64);
        if (k + 1 < n) {
            const hi_sum: DoubleLimb = (@as(DoubleLimb, rp[2 * k + 1]) << 1) + sq_hi + carry;
            rp[2 * k + 1] = @truncate(hi_sum);
            carry = hi_sum >> 64;
        } else {
            // Exact square <= (B^n - 1)^2 < B^(2n), so sq_hi + carry <= B - 1.
            rp[2 * n - 1] = sq_hi + @as(Limb, @truncate(carry));
        }
    }
}

/// Basecase Montgomery reduction (REDC_4 with 4-limb `addmul4` + deferred carry accumulation;
/// Montgomery 1985; Brent & Zimmermann 2010 §2.4.2).
/// Computes `res = t * B^(-n) mod m` for odd `m`, `m_inv = -m[0]^(-1) mod 2^64`, and
/// `t < B^n * m`. Buffers `res`, `t`, and `m` must be disjoint; clobbers `t[0..2*n]`.
pub fn montgomeryReduce1(noalias res: [*]Limb, noalias t: [*]Limb, noalias m: [*]const Limb, n: usize, m_inv: Limb) align(kernel_align) void {
    // Eliminating 4 limbs at a time via addmul4 quarters memory traffic; the 4-limb carry
    // of weight B^(i+n) parks cleanly in the dead slots t[i..i+4] until the single final addN.
    var i: usize = 0;
    if (n >= 4) {
        const m03: u256 = @bitCast([4]Limb{ m[0], m[1], m[2], m[3] });
        var inv4: u256 = m_inv;
        inv4 = inv4 *% (2 +% m03 *% inv4);
        inv4 = inv4 *% (2 +% m03 *% inv4);
        while (i + 4 <= n) : (i += 4) {
            const t03: u256 = @bitCast([4]Limb{ t[i + 0], t[i + 1], t[i + 2], t[i + 3] });
            const q03: [4]Limb = @bitCast(t03 *% inv4);
            const c = addmul4(t + i, m, n, &q03, 0, 0, 0);
            t[i + 0] = c[0];
            t[i + 1] = c[1];
            t[i + 2] = c[2];
            t[i + 3] = c[3];
        }
    }
    if (i + 2 <= n) {
        const m01: DoubleLimb = (@as(DoubleLimb, m[1]) << 64) | m[0];
        const inv2: DoubleLimb = @as(DoubleLimb, m_inv) *% (2 +% m01 *% m_inv);
        const t01: DoubleLimb = (@as(DoubleLimb, t[i + 1]) << 64) | t[i];
        const q01: DoubleLimb = t01 *% inv2;
        const c = addMulTwoLimbs(t + i, m, n, @truncate(q01), @truncate(q01 >> 64), 0);
        t[i] = @truncate(c);
        t[i + 1] = @truncate(c >> 64);
        i += 2;
    }
    if (i < n) {
        const u_i = t[i] *% m_inv;
        t[i] = addMulLimb(t + i, m, n, u_i);
    }
    const carry = addEqual(res, t + n, t, n);
    var ge = (carry != 0);
    if (!ge) {
        var idx: usize = n;
        while (idx > 0) {
            idx -= 1;
            if (res[idx] != m[idx]) {
                ge = res[idx] > m[idx];
                break;
            }
            if (idx == 0) ge = true;
        }
    }
    // Since (t_init + U*m)/B^n < 2*m < 2*B^n, carry == 1 implies res < 2*m - B^n < m (so br == 1),
    // while carry == 0 with res >= m subtracts without borrow (br == 0); hence carry == br always.
    if (ge) {
        const br = subEqual(res, res, m, n);
        std.debug.assert(carry == br);
    }
}

/// Constant-time basecase Montgomery reduction (REDC_4 with 4-limb `addmul4` + deferred carry accumulation).
/// Zero secret-dependent branches; clobbers `t[0..2*n]`.
pub fn montgomeryReduce1ConstantTime(noalias res: [*]Limb, noalias t: [*]Limb, noalias m: [*]const Limb, n: usize, m_inv: Limb) void {
    var i: usize = 0;
    if (n >= 4) {
        const m03: u256 = @bitCast([4]Limb{ m[0], m[1], m[2], m[3] });
        var inv4: u256 = m_inv;
        inv4 = inv4 *% (2 +% m03 *% inv4);
        inv4 = inv4 *% (2 +% m03 *% inv4);
        while (i + 4 <= n) : (i += 4) {
            const t03: u256 = @bitCast([4]Limb{ t[i + 0], t[i + 1], t[i + 2], t[i + 3] });
            const q03: [4]Limb = @bitCast(t03 *% inv4);
            const c = addmul4(t + i, m, n, &q03, 0, 0, 0);
            t[i + 0] = c[0];
            t[i + 1] = c[1];
            t[i + 2] = c[2];
            t[i + 3] = c[3];
        }
    }
    if (i + 2 <= n) {
        const m01: DoubleLimb = (@as(DoubleLimb, m[1]) << 64) | m[0];
        const inv2: DoubleLimb = @as(DoubleLimb, m_inv) *% (2 +% m01 *% m_inv);
        const t01: DoubleLimb = (@as(DoubleLimb, t[i + 1]) << 64) | t[i];
        const q01: DoubleLimb = t01 *% inv2;
        const c = addMulTwoLimbs(t + i, m, n, @truncate(q01), @truncate(q01 >> 64), 0);
        t[i] = @truncate(c);
        t[i + 1] = @truncate(c >> 64);
        i += 2;
    }
    if (i < n) {
        const u_i = t[i] *% m_inv;
        t[i] = addMulLimb(t + i, m, n, u_i);
    }
    const carry = addEqual(res, t + n, t, n);
    const borrow = subEqual(t, res, m, n);
    const do_sub: Limb = carry | (1 ^ borrow);
    var mask_v: Limb = 0 -% do_sub;
    const mask: Limb = @as(*const volatile Limb, &mask_v).*;
    for (0..n) |k| {
        res[k] = res[k] ^ ((res[k] ^ t[k]) & mask);
    }
}

/// Out-of-line register-resident 2x4 block squaring (`n == 8`, 512-bit ECC) placed after
/// hot kernels so `squareBasecase` keeps a minimal prologue and earlier loop alignments stay intact.
noinline fn squareBasecase8(noalias rp: [*]Limb, noalias s1: [*]const Limb) void {
    const lo_arr: [8]Limb = @bitCast(sqr4Val(s1[0], s1[1], s1[2], s1[3]));
    const hi_arr: [8]Limb = @bitCast(sqr4Val(s1[4], s1[5], s1[6], s1[7]));
    const cross: u512 = mul4Val(s1[0], s1[1], s1[2], s1[3], s1[4], s1[5], s1[6], s1[7]);
    const cross_top: Limb = @intCast(cross >> 511);
    const cross_2: u512 = cross << 1;

    inline for (0..4) |k| rp[k] = lo_arr[k];
    const mid_base: u512 = @bitCast([8]Limb{
        lo_arr[4], lo_arr[5], lo_arr[6], lo_arr[7],
        hi_arr[0], hi_arr[1], hi_arr[2], hi_arr[3],
    });
    const mid_sum = @addWithOverflow(mid_base, cross_2);
    const mid_arr: [8]Limb = @bitCast(mid_sum[0]);
    inline for (0..8) |k| rp[4 + k] = mid_arr[k];

    const top_carry: Limb = cross_top + mid_sum[1];
    const hi_top: u256 = @bitCast([4]Limb{ hi_arr[4], hi_arr[5], hi_arr[6], hi_arr[7] });
    const hi_res: [4]Limb = @bitCast(hi_top + top_carry);
    inline for (0..4) |k| rp[12 + k] = hi_res[k];
}
