// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room sub-quadratic GCD (`gcdFast`), extended GCD (`gcdextFast`), and Jacobi symbol (`jacobiFast`).
//!
//! Algorithms and literature:
//! - Lehmer's multi-precision Euclidean step: D. H. Lehmer, "Euclid's algorithm for
//!   large numbers", American Mathematical Monthly 45(4), 1938, pp. 227–233.
//! - Unsigned double-word Lehmer matrix accumulation (`lehmerMatrix`, `lehmerMatrix128`):
//!   Tudor Jebelean, "Comparing several GCD algorithms", Proc. ARITH-11, 1993, and
//!   co-quotient certification; Niels Möller, "On Schönhage's algorithm and subquadratic
//!   integer GCD computation", Math. Comp. 77, 2008, pp. 589–607.
//! - Recursive two-call Half-GCD (`hgcdStep`): Arnold Schönhage, "Schnelle
//!   Berechnung von Kettenbruchentwicklungen", Acta Informatica 1, 1971, pp. 139–144;
//!   Möller (2008).
//! - Sub-quadratic Jacobi symbol (`jacobiFast`, `JacobiState`): Niels Möller,
//!   "A subquadratic algorithm for computing the Jacobi symbol", Math. Comp. 79(272),
//!   2010, pp. 2323–2339.
//! - Single-/double-word binary GCD (`gcd128`, `divModGcd1`): Josef Stein, J. Comput. Phys.
//!   1(3), 1967, pp. 397–405.
//!
//! Design highlights:
//! - Uses 127-bit double-word Lehmer (`lehmerMatrix128`) whenever `u.len >= 3` (~62 bits of
//!   progress per outer step) and falls back to 63-bit (`lehmerMatrix`) when `u.len == 2`.
//! - Applies the 2x2 transition matrix in a single fused pass (`applyLehmerUVFused` /
//!   `applyLehmerOppositeSigned`) with zero-copy ping-pong buffer swaps between steps.
const std = @import("std");
const builtin = @import("builtin");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const thresholds = @import("thresholds.zig");
const add_sub = @import("add_sub.zig");
const mul = @import("multiplication.zig");
const div = @import("division.zig");
const shift_bit = @import("shift_bit.zig");

const Limb = types.Limb;
const Size = types.Size;

fn normalizeLen(s: []const Limb) usize {
    var len = s.len;
    while (len > 0 and s[len - 1] == 0) {
        len -= 1;
    }
    return len;
}

fn cmpMag(a: []const Limb, b: []const Limb) std.math.Order {
    if (a.len < b.len) return .lt;
    if (a.len > b.len) return .gt;
    const c = shift_bit.compare(a, b);
    if (c < 0) return .lt;
    if (c > 0) return .gt;
    return .eq;
}

/// Unsigned 2x2 Lehmer transition matrix with alternating signs determined by `even`:
/// - `even == true`:  `[u', v']^T = [[+m00, -m01], [-m10, +m11]] * [u, v]^T`
/// - `even == false`: `[u', v']^T = [[-m00, +m01], [+m10, -m11]] * [u, v]^T`
/// Determinant invariant: `det(M) = m00*m11 - m01*m10 = (-1)^steps`,
/// and all four entries satisfy `0 <= m00, m01, m10, m11 < 2^63`.
pub const LehmerMatrix = struct {
    m00: u64,
    m01: u64,
    m10: u64,
    m11: u64,
    even: bool,
    steps: u32,
};

/// Comptime 1 KB branchless transition table for `JacobiState.step`.
/// Index `(state7 << 3) | q_m8` where `state7 = (den_is_v << 6) | (u_m8 << 3) | v_m8`.
/// Entry `(flip_neg << 7) | next_state7`, eliminating 5 unpredictable branches per Lehmer quotient.
const JACOBI_STEP_LUT: [1024]u8 = blk: {
    @setEvalBranchQuota(20000);
    var lut: [1024]u8 = undefined;
    for (0..128) |s7| {
        const den_is_v = (s7 >> 6) != 0;
        const u8_val: u3 = @truncate(s7 >> 3);
        const v8_val: u3 = @truncate(s7);
        for (0..8) |q_idx| {
            const q_m8: u3 = @truncate(q_idx);
            const vn8: u3 = u8_val -% (q_m8 *% v8_val);
            var flip = false;
            var next_den_is_v = false;
            if (den_is_v) {
                next_den_is_v = false;
            } else if ((v8_val & 1) != 0) {
                if ((u8_val & 3) == 3 and (v8_val & 3) == 3) flip = true;
                next_den_is_v = false;
            } else {
                if ((v8_val & 3) == 2) {
                    const two_u = (u8_val == 3 or u8_val == 5);
                    const two_vn = (vn8 == 3 or vn8 == 5);
                    if (two_u != two_vn) flip = !flip;
                    if (v8_val == 6 and (q_m8 & 1) != 0) flip = !flip;
                }
                next_den_is_v = true;
            }
            lut[(s7 << 3) | q_idx] =
                (@as(u8, @intFromBool(flip)) << 7) |
                (@as(u8, @intFromBool(next_den_is_v)) << 6) |
                (@as(u8, v8_val) << 3) |
                @as(u8, vn8);
        }
    }
    break :blk lut;
};

/// Möller (2010) 7-bit Jacobi state packed into one byte:
/// bit 7 = `neg`, bit 6 = `den_is_v`, bits 5..3 = `u_m8`, bits 2..0 = `v_m8`.
/// Updated branchlessly via `JACOBI_STEP_LUT` (1 L1 byte load + XOR per quotient).
pub const JacobiState = struct {
    bits: u8,

    pub inline fn init(u_lo: Limb, v_lo: Limb, den_is_v: bool) JacobiState {
        return .{
            .bits = (@as(u8, @intFromBool(den_is_v)) << 6) |
                (@as(u8, @as(u3, @truncate(u_lo))) << 3) |
                @as(u8, @as(u3, @truncate(v_lo))),
        };
    }

    pub inline fn isNeg(self: JacobiState) bool {
        return (self.bits >> 7) != 0;
    }

    pub inline fn denIsV(self: JacobiState) bool {
        return ((self.bits >> 6) & 1) != 0;
    }

    pub inline fn swap(self: *JacobiState) void {
        const b = self.bits;
        self.bits = (b & 0x80) | ((b ^ 0x40) & 0x40) | ((b & 0x07) << 3) | ((b >> 3) & 0x07);
    }

    /// Branchless state update for `(u, v) -> (v, u - q * v)` with `u > 0`, `v >= 0`, `u - q * v >= 0`.
    pub inline fn step(self: *JacobiState, q_m8: u3) void {
        const entry = JACOBI_STEP_LUT[(@as(usize, self.bits & 0x7F) << 3) | q_m8];
        self.bits = (self.bits & 0x80) ^ entry;
    }
};

/// Extract aligned 63-bit top approximations `(u_hi, v_hi)` from `u >= v >= 1` (`u.len >= 2`).
/// Dropping 1 bit gives `0 <= v_hi <= u_hi < 2^63` with `u_hi >= 2^62`, reserving 1 bit of
/// headroom so Möller–Jebelean co-quotient bounds remain valid without `u64` overflow in `m10 + m11`.
fn alignedTop63(u: []const Limb, v: []const Limb) struct { u_hi: u64, v_hi: u64 } {
    const n = u.len;
    std.debug.assert(n >= 2 and u[n - 1] != 0 and v.len >= 1);
    const lz: u6 = @intCast(@clz(u[n - 1]));
    const rsh: u6 = if (lz == 0) 0 else @intCast(64 - @as(u7, lz));

    const u_top: u64 = if (lz == 0)
        u[n - 1]
    else
        (u[n - 1] << lz) | (u[n - 2] >> rsh);

    const v_top: u64 = if (v.len == n)
        (if (lz == 0) v[n - 1] else (v[n - 1] << lz) | (v[n - 2] >> rsh))
    else if (v.len + 1 == n and lz > 0)
        v[n - 2] >> rsh
    else
        0;

    return .{ .u_hi = u_top >> 1, .v_hi = v_top >> 1 };
}

/// Unsigned 64-bit Jebelean/Möller Lehmer step on aligned 63-bit top limbs (`u_hi < 2^63`).
/// Checks Jebelean/Möller exact co-quotient certification (`r >= n11` and `v - r >= n10 + m10`
/// for `even`, swapped for `!even`, guarded by `v_cur > m10 + m11`) with `q = 1, 2, 3`
/// subtraction fast paths and zero signed 128-bit divisions. All outputs fit in `u63 < 2^63`.
pub fn lehmerMatrix(u_hi_in: u64, v_hi_in: u64) LehmerMatrix {
    return lehmerMatrixImpl(false, u_hi_in, v_hi_in, {});
}

fn lehmerMatrixImpl(
    comptime track_jac: bool,
    u_hi_in: u64,
    v_hi_in: u64,
    jac: if (track_jac) *JacobiState else void,
) LehmerMatrix {
    var u_cur: u64 = u_hi_in;
    var v_cur: u64 = v_hi_in;
    var m00: u64 = 1;
    var m01: u64 = 0;
    var m10: u64 = 0;
    var m11: u64 = 1;
    var even: bool = true;
    var steps: u32 = 0;

    if (u_cur < v_cur) {
        return .{ .m00 = 1, .m01 = 0, .m10 = 0, .m11 = 1, .even = true, .steps = 0 };
    }

    while (v_cur > 0) {
        if (v_cur <= m10 + m11) break;

        var q: u64 = undefined;
        var r: u64 = undefined;
        const d1 = u_cur - v_cur;
        if (d1 < v_cur) {
            q = 1;
            r = d1;
        } else {
            const d2 = d1 - v_cur;
            if (d2 < v_cur) {
                q = 2;
                r = d2;
            } else {
                const d3 = d2 - v_cur;
                if (d3 < v_cur) {
                    q = 3;
                    r = d3;
                } else {
                    q = u_cur / v_cur;
                    r = u_cur - q * v_cur;
                }
            }
        }

        const n10 = m00 + q * m10;
        const n11 = m01 + q * m11;
        const vr = v_cur - r;

        if (even) {
            if (r < n11 or vr < n10 or vr - n10 < m10) break;
        } else {
            if (r < n10 or vr < n11 or vr - n11 < m11) break;
        }

        if (track_jac) jac.step(@truncate(q));
        u_cur = v_cur;
        v_cur = r;
        m00 = m10;
        m01 = m11;
        m10 = n10;
        m11 = n11;
        even = !even;
        steps += 1;
    }

    return .{ .m00 = m00, .m01 = m01, .m10 = m10, .m11 = m11, .even = even, .steps = steps };
}

/// Extract aligned 127-bit top approximations `(u_hi, v_hi)` from `u >= v >= 1` (`u.len >= 3`).
/// Both outputs satisfy `0 <= v_hi <= u_hi < 2^127` with `u_hi >= 2^126`, providing 1 bit of
/// headroom for double-word co-quotient certification in `lehmerMatrix128`.
fn alignedTop127(u: []const Limb, v: []const Limb) struct { u_hi: u128, v_hi: u128 } {
    const n = u.len;
    std.debug.assert(n >= 3 and u[n - 1] != 0 and v.len >= 1);
    const lz: u6 = @intCast(@clz(u[n - 1]));
    const rsh: u6 = if (lz == 0) 0 else @intCast(64 - @as(u7, lz));

    const uh2 = u[n - 1];
    const uh1 = u[n - 2];
    const uh0 = u[n - 3];
    const u_top_hi: u64 = if (lz == 0) uh2 else (uh2 << lz) | (uh1 >> rsh);
    const u_top_lo: u64 = if (lz == 0) uh1 else (uh1 << lz) | (uh0 >> rsh);
    const u_top: u128 = (@as(u128, u_top_hi) << 64) | u_top_lo;

    const v2: u64 = if (v.len == n) v[n - 1] else 0;
    const v1: u64 = if (v.len >= n - 1) v[n - 2] else 0;
    const v0: u64 = if (v.len >= n - 2) v[n - 3] else 0;
    const v_top_hi: u64 = if (lz == 0) v2 else (v2 << lz) | (v1 >> rsh);
    const v_top_lo: u64 = if (lz == 0) v1 else (v1 << lz) | (v0 >> rsh);
    const v_top: u128 = (@as(u128, v_top_hi) << 64) | v_top_lo;

    return .{ .u_hi = u_top >> 1, .v_hi = v_top >> 1 };
}

/// Unsigned 128-bit double-word Jebelean/Möller Lehmer step on aligned 127-bit top limbs
/// (`u_hi < 2^127`). Accumulates ~62 bits of Euclidean reduction into `63`-bit matrix entries
/// (`n10, n11 < 2^63`). When `v_bits > 32` and `u_bits - v_bits < 30`, estimates `q` via
/// 64-by-32-bit shift truncation (`q_est in {q, q + 1}`), corrected by at most one subtraction.
pub fn lehmerMatrix128(u_hi_in: u128, v_hi_in: u128) LehmerMatrix {
    return lehmerMatrix128Impl(false, u_hi_in, v_hi_in, {});
}

fn lehmerMatrix128Impl(
    comptime track_jac: bool,
    u_hi_in: u128,
    v_hi_in: u128,
    jac: if (track_jac) *JacobiState else void,
) LehmerMatrix {
    var u_cur: u128 = u_hi_in;
    var v_cur: u128 = v_hi_in;
    var m00: u64 = 1;
    var m01: u64 = 0;
    var m10: u64 = 0;
    var m11: u64 = 1;
    var even: bool = true;
    var steps: u32 = 0;

    if (u_cur < v_cur) {
        return .{ .m00 = 1, .m01 = 0, .m10 = 0, .m11 = 1, .even = true, .steps = 0 };
    }

    const lim63: u128 = @as(u128, 1) << 63;

    while (v_cur > 0) {
        if (v_cur <= @as(u128, m10) + m11) break;

        var q: u64 = undefined;
        var r: u128 = undefined;
        const d1 = u_cur - v_cur;
        if (d1 < v_cur) {
            q = 1;
            r = d1;
        } else {
            const d2 = d1 - v_cur;
            if (d2 < v_cur) {
                q = 2;
                r = d2;
            } else {
                const d3 = d2 - v_cur;
                if (d3 < v_cur) {
                    q = 3;
                    r = d3;
                } else {
                    const d4 = d3 - v_cur;
                    if (d4 < v_cur) {
                        q = 4;
                        r = d4;
                    } else {
                        // Shifting both operands down to a 64-by-32-bit prefix guarantees q_est >= q_true
                        // and q_est <= q_true + 1 (since v_cur's top >= 32 bits force divisor error < 2^-31
                        // while q_true < 2^30), so at most one conditional subtraction yields exact q.
                        const v_lz: u8 = @clz(v_cur);
                        const v_bits: u8 = 128 - v_lz;
                        const u_lz: u8 = @clz(u_cur);
                        const u_bits: u8 = 128 - u_lz;
                        if (u_bits - v_bits >= 63) break; // q >= 2^62 would overflow matrix cap
                        if (v_bits > 32 and u_bits - v_bits < 30) {
                            const rsh: u7 = @intCast(v_bits - 32);
                            const v_32: u64 = @truncate(v_cur >> rsh);
                            const u_64: u64 = @truncate(u_cur >> rsh);
                            var q_est: u64 = u_64 / v_32;
                            const m = @mulWithOverflow(@as(u128, q_est), v_cur);
                            var prod: u128 = m[0];
                            if (m[1] != 0 or prod > u_cur) {
                                q_est -= 1;
                                prod -%= v_cur;
                            }
                            q = q_est;
                            r = u_cur - prod;
                        } else if (u_cur <= std.math.maxInt(u64)) {
                            const u64v: u64 = @truncate(u_cur);
                            const v64v: u64 = @truncate(v_cur);
                            q = u64v / v64v;
                            r = u64v - q * v64v;
                        } else {
                            const q128 = u_cur / v_cur;
                            if (q128 >= lim63) break;
                            q = @truncate(q128);
                            r = u_cur - q128 * v_cur;
                        }
                    }
                }
            }
        }

        const n10: u128 = @as(u128, m00) + @as(u128, q) * m10;
        const n11: u128 = @as(u128, m01) + @as(u128, q) * m11;
        if (n10 >= lim63 or n11 >= lim63) break;

        const vr = v_cur - r;
        if (even) {
            if (r < n11 or vr < n10 + m10) break;
        } else {
            if (r < n10 or vr < n11 + m11) break;
        }

        if (track_jac) jac.step(@truncate(q));
        u_cur = v_cur;
        v_cur = r;
        m00 = m10;
        m01 = m11;
        m10 = @truncate(n10);
        m11 = @truncate(n11);
        even = !even;
        steps += 1;
    }

    return .{ .m00 = m00, .m01 = m01, .m10 = m10, .m11 = m11, .even = even, .steps = steps };
}

/// Dispatch best Lehmer matrix computation: 127-bit double-word when u.len >= 3, else 63-bit.
inline fn computeLehmerStep(u: []const Limb, v: []const Limb) LehmerMatrix {
    return computeLehmerStepImpl(false, u, v, {});
}

inline fn computeLehmerStepImpl(
    comptime track_jac: bool,
    u: []const Limb,
    v: []const Limb,
    jac: if (track_jac) *JacobiState else void,
) LehmerMatrix {
    // On wasm32 (native i64, emulated u128), 63-bit single-word Lehmer avoids software
    // 128-bit arithmetic for small operands (u.len <= 8) where matrix computation dominates.
    const lehmer128_min: usize = if (comptime builtin.cpu.arch == .wasm32) 9 else 3;
    if (u.len >= lehmer128_min) {
        const top = alignedTop127(u, v);
        if (top.v_hi != 0) return lehmerMatrix128Impl(track_jac, top.u_hi, top.v_hi, jac);
        return .{ .m00 = 1, .m01 = 0, .m10 = 0, .m11 = 1, .even = true, .steps = 0 };
    }
    const top = alignedTop63(u, v);
    if (top.v_hi != 0) return lehmerMatrixImpl(track_jac, top.u_hi, top.v_hi, jac);
    return .{ .m00 = 1, .m01 = 0, .m10 = 0, .m11 = 1, .even = true, .steps = 0 };
}

const UvLens = struct { u_len: usize, v_len: usize };

/// Fused single-pass Lehmer matrix application reading `(u[i], v[i])` once and writing
/// `(u_out[i], v_out[i])` directly. Because `m00..m11 < 2^63`, signed carries satisfy
/// `-m01 <= cu <= m00` and therefore `|du|, |dv| <= (2^64 - 1)*(2^63 - 1) + 2^63 < 2^127`,
/// preventing `i128` overflow while avoiding temporary multi-limb product buffers.
fn applyLehmerUVFused(
    noalias u_out: [*]Limb,
    noalias v_out: [*]Limb,
    noalias u: [*]const Limb,
    un: usize,
    noalias v: [*]const Limb,
    vn: usize,
    mat: LehmerMatrix,
) UvLens {
    std.debug.assert(un >= vn);
    const m00 = mat.m00;
    const m01 = mat.m01;
    const m10 = mat.m10;
    const m11 = mat.m11;

    var cu: i128 = 0;
    var cv: i128 = 0;
    if (mat.even) {
        // u' = +m00*u - m01*v,  v' = -m10*u + m11*v
        for (0..vn) |i| {
            const ui = u[i];
            const vi = v[i];
            const du: i128 = @as(i128, @intCast(@as(u128, ui) * m00)) -
                @as(i128, @intCast(@as(u128, vi) * m01)) + cu;
            u_out[i] = @truncate(@as(u128, @bitCast(du)));
            cu = du >> 64;

            const dv: i128 = @as(i128, @intCast(@as(u128, vi) * m11)) -
                @as(i128, @intCast(@as(u128, ui) * m10)) + cv;
            v_out[i] = @truncate(@as(u128, @bitCast(dv)));
            cv = dv >> 64;
        }
        for (vn..un) |i| {
            const ui = u[i];
            const du: i128 = @as(i128, @intCast(@as(u128, ui) * m00)) + cu;
            u_out[i] = @truncate(@as(u128, @bitCast(du)));
            cu = du >> 64;

            const dv: i128 = cv - @as(i128, @intCast(@as(u128, ui) * m10));
            v_out[i] = @truncate(@as(u128, @bitCast(dv)));
            cv = dv >> 64;
        }
    } else {
        // u' = -m00*u + m01*v,  v' = +m10*u - m11*v
        for (0..vn) |i| {
            const ui = u[i];
            const vi = v[i];
            const du: i128 = @as(i128, @intCast(@as(u128, vi) * m01)) -
                @as(i128, @intCast(@as(u128, ui) * m00)) + cu;
            u_out[i] = @truncate(@as(u128, @bitCast(du)));
            cu = du >> 64;

            const dv: i128 = @as(i128, @intCast(@as(u128, ui) * m10)) -
                @as(i128, @intCast(@as(u128, vi) * m11)) + cv;
            v_out[i] = @truncate(@as(u128, @bitCast(dv)));
            cv = dv >> 64;
        }
        for (vn..un) |i| {
            const ui = u[i];
            const du: i128 = cu - @as(i128, @intCast(@as(u128, ui) * m00));
            u_out[i] = @truncate(@as(u128, @bitCast(du)));
            cu = du >> 64;

            const dv: i128 = @as(i128, @intCast(@as(u128, ui) * m10)) + cv;
            v_out[i] = @truncate(@as(u128, @bitCast(dv)));
            cv = dv >> 64;
        }
    }

    std.debug.assert(cu >= 0 and cv >= 0);
    var u_len = un;
    if (cu > 0) {
        u_out[un] = @intCast(cu);
        u_len = un + 1;
    }
    var v_len = un;
    if (cv > 0) {
        v_out[un] = @intCast(cv);
        v_len = un + 1;
    }
    return .{
        .u_len = normalizeLen(u_out[0..u_len]),
        .v_len = normalizeLen(v_out[0..v_len]),
    };
}

/// Fused single-pass update of two opposite-signed Bezout/matrix rows `(s0, s1)`:
/// computes `out0 = m00*|s0| + m01*|s1|` and `out1 = m10*|s0| + m11*|s1|` in one pass
/// (guaranteed zero overflow in `u128` because `m00..m11 < 2^63`).
fn applyLehmerOppositeSigned(
    noalias out0: []Limb,
    noalias out1: []Limb,
    s0: SignedBuf,
    s1: SignedBuf,
    mat: LehmerMatrix,
) struct { r0: SignedBuf, r1: SignedBuf } {
    std.debug.assert(s0.len > 0 and s1.len > 0 and s0.neg != s1.neg);
    const m00 = mat.m00;
    const m01 = mat.m01;
    const m10 = mat.m10;
    const m11 = mat.m11;

    const min_len = @min(s0.len, s1.len);
    const max_len = @max(s0.len, s1.len);
    var c0: Limb = 0;
    var c1: Limb = 0;

    for (0..min_len) |i| {
        const a = s0.limbs[i];
        const b = s1.limbs[i];
        const sum0: u128 = @as(u128, a) * m00 + @as(u128, b) * m01 + c0;
        out0[i] = @truncate(sum0);
        c0 = @truncate(sum0 >> 64);

        const sum1: u128 = @as(u128, a) * m10 + @as(u128, b) * m11 + c1;
        out1[i] = @truncate(sum1);
        c1 = @truncate(sum1 >> 64);
    }
    if (s0.len > min_len) {
        for (min_len..s0.len) |i| {
            const a = s0.limbs[i];
            const sum0: u128 = @as(u128, a) * m00 + c0;
            out0[i] = @truncate(sum0);
            c0 = @truncate(sum0 >> 64);

            const sum1: u128 = @as(u128, a) * m10 + c1;
            out1[i] = @truncate(sum1);
            c1 = @truncate(sum1 >> 64);
        }
    } else if (s1.len > min_len) {
        for (min_len..s1.len) |i| {
            const b = s1.limbs[i];
            const sum0: u128 = @as(u128, b) * m01 + c0;
            out0[i] = @truncate(sum0);
            c0 = @truncate(sum0 >> 64);

            const sum1: u128 = @as(u128, b) * m11 + c1;
            out1[i] = @truncate(sum1);
            c1 = @truncate(sum1 >> 64);
        }
    }

    var l0 = max_len;
    if (c0 != 0) {
        out0[l0] = c0;
        l0 += 1;
    }
    var l1 = max_len;
    if (c1 != 0) {
        out1[l1] = c1;
        l1 += 1;
    }
    l0 = normalizeLen(out0[0..l0]);
    l1 = normalizeLen(out1[0..l1]);

    const r0_neg = if (l0 == 0) false else (if (mat.even) s0.neg else s1.neg);
    const r1_neg = if (l1 == 0) false else (if (mat.even) s1.neg else s0.neg);
    return .{
        .r0 = .{ .limbs = out0, .len = l0, .neg = r0_neg },
        .r1 = .{ .limbs = out1, .len = l1, .neg = r1_neg },
    };
}

/// Apply validated LehmerMatrix (steps > 0) to positive (u, v) producing positive u_out >= v_out >= 0.
fn applyLehmerUV(
    u_out: []Limb,
    v_out: []Limb,
    u: []const Limb,
    v: []const Limb,
    mat: LehmerMatrix,
) UvLens {
    return applyLehmerUVFused(u_out.ptr, v_out.ptr, u.ptr, u.len, v.ptr, v.len, mat);
}

/// Signed variable-length magnitude buffer representing `(-1)^neg * limbs[0..len]`
/// for multi-limb Bézout cofactors and HGCD transition matrix entries.
const SignedBuf = struct {
    limbs: []Limb,
    len: usize,
    neg: bool,
};

/// Compute signed addition/subtraction `out = (-1)^a_neg * |a| + (-1)^b_neg * |b|`.
/// Precondition: `out.len > max(a_slice.len, b_slice.len)` when signs match.
fn addSignedMag(
    out: []Limb,
    a_slice: []const Limb,
    a_neg: bool,
    b_slice: []const Limb,
    b_neg: bool,
) SignedBuf {
    if (a_slice.len == 0) {
        if (b_slice.len > 0) @memcpy(out[0..b_slice.len], b_slice);
        return .{ .limbs = out, .len = b_slice.len, .neg = if (b_slice.len == 0) false else b_neg };
    }
    if (b_slice.len == 0) {
        @memcpy(out[0..a_slice.len], a_slice);
        return .{ .limbs = out, .len = a_slice.len, .neg = a_neg };
    }
    if (a_neg == b_neg) {
        const out_len = if (a_slice.len >= b_slice.len) blk: {
            const c = add_sub.add(out[0..a_slice.len], a_slice, b_slice);
            out[a_slice.len] = c;
            break :blk a_slice.len + @as(usize, @intFromBool(c != 0));
        } else blk: {
            const c = add_sub.add(out[0..b_slice.len], b_slice, a_slice);
            out[b_slice.len] = c;
            break :blk b_slice.len + @as(usize, @intFromBool(c != 0));
        };
        return .{ .limbs = out, .len = normalizeLen(out[0..out_len]), .neg = a_neg };
    }
    return switch (cmpMag(a_slice, b_slice)) {
        .eq => .{ .limbs = out, .len = 0, .neg = false },
        .gt => blk: {
            const br = add_sub.sub(out[0..a_slice.len], a_slice, b_slice);
            std.debug.assert(br == 0);
            const l = normalizeLen(out[0..a_slice.len]);
            break :blk .{ .limbs = out, .len = l, .neg = if (l == 0) false else a_neg };
        },
        .lt => blk: {
            const br = add_sub.sub(out[0..b_slice.len], b_slice, a_slice);
            std.debug.assert(br == 0);
            const l = normalizeLen(out[0..b_slice.len]);
            break :blk .{ .limbs = out, .len = l, .neg = if (l == 0) false else b_neg };
        },
    };
}

/// Multiply signed scalar `(-1)^c_neg * c_abs` by `src`, storing normalized result in `out`.
fn mulScalar1Signed(out: []Limb, src: SignedBuf, c_abs: u64, c_neg: bool, t_len: *usize, t_neg: *bool) void {
    if (c_abs == 0 or src.len == 0) {
        t_len.* = 0;
        t_neg.* = false;
        return;
    }
    t_neg.* = (src.neg != c_neg);
    if (c_abs == 1) {
        @memcpy(out[0..src.len], src.limbs[0..src.len]);
        t_len.* = src.len;
    } else {
        out[src.len] = mul.mulLimb(out[0..src.len], src.limbs[0..src.len], c_abs);
        t_len.* = normalizeLen(out[0 .. src.len + 1]);
    }
}

/// Multi-limb matrix [[m00, m01], [m10, m11]] with sign bits, |det(M)| = 1.
const Mat2x2 = struct {
    m: [2][2]SignedBuf,
};

/// Reset pre-allocated 2x2 matrix buffers `mat` to the 2x2 identity matrix `I`.
fn initIdentityMat(mat: *Mat2x2) void {
    for (0..2) |i| {
        for (0..2) |j| {
            mat.m[i][j].len = 0;
            mat.m[i][j].neg = false;
        }
    }
    mat.m[0][0].limbs[0] = 1;
    mat.m[0][0].len = 1;
    mat.m[1][1].limbs[0] = 1;
    mat.m[1][1].len = 1;
}

/// Deep-copy 2x2 matrix `src` into `dst`, returning `false` if any entry exceeds `cap` limbs.
fn copyMat(dst: *Mat2x2, src: *const Mat2x2, cap: usize) bool {
    for (0..2) |r| {
        for (0..2) |col| {
            const e = src.m[r][col];
            if (e.len > cap) return false;
            if (e.len > 0) @memcpy(dst.m[r][col].limbs[0..e.len], e.limbs[0..e.len]);
            dst.m[r][col].len = e.len;
            dst.m[r][col].neg = e.neg;
        }
    }
    return true;
}

/// Exact multi-limb product `dst[0 .. a.len+b.len] = a * b`, returning normalized limb count.
fn mulMulti(allocator: memory.Allocator, dst: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!usize {
    if (a.len == 0 or b.len == 0) return 0;
    if (a.len >= b.len) {
        _ = try mul.mul(allocator, dst[0 .. a.len + b.len], a, b);
    } else {
        _ = try mul.mul(allocator, dst[0 .. a.len + b.len], b, a);
    }
    return normalizeLen(dst[0 .. a.len + b.len]);
}

/// Linear combination `out = s0 * u + s1 * v` (signed coeffs, positive u, v).
fn linearCombUV(
    allocator: memory.Allocator,
    out: []Limb,
    s0: SignedBuf,
    u: []const Limb,
    s1: SignedBuf,
    v: []const Limb,
    p1: []Limb,
    p2: []Limb,
) memory.Allocator.Error!struct { len: usize, neg: bool } {
    const l1 = try mulMulti(allocator, p1, s0.limbs[0..s0.len], u);
    const l2 = try mulMulti(allocator, p2, s1.limbs[0..s1.len], v);
    const res = addSignedMag(out, p1[0..l1], s0.neg, p2[0..l2], s1.neg);
    return .{ .len = res.len, .neg = res.neg };
}

/// Linear combination of two SignedBufs: `out = m0 * s0 + m1 * s1`.
fn linearCombSigned(
    allocator: memory.Allocator,
    out: []Limb,
    m0: SignedBuf,
    s0: SignedBuf,
    m1: SignedBuf,
    s1: SignedBuf,
    p1: []Limb,
    p2: []Limb,
) memory.Allocator.Error!SignedBuf {
    const l1 = try mulMulti(allocator, p1, m0.limbs[0..m0.len], s0.limbs[0..s0.len]);
    const n1 = (l1 != 0) and (m0.neg != s0.neg);
    const l2 = try mulMulti(allocator, p2, m1.limbs[0..m1.len], s1.limbs[0..s1.len]);
    const n2 = (l2 != 0) and (m1.neg != s1.neg);
    return addSignedMag(out, p1[0..l1], n1, p2[0..l2], n2);
}

/// Matrix product `out = a * b`, returning false if any output entry exceeds `cap`.
fn mulMatMatChecked(allocator: memory.Allocator, out: *Mat2x2, a: *const Mat2x2, b: *const Mat2x2, cap: usize, p1: []Limb, p2: []Limb) memory.Allocator.Error!bool {
    for (0..2) |i| {
        for (0..2) |j| {
            const a0 = a.m[i][0];
            const b0 = b.m[0][j];
            const l1 = try mulMulti(allocator, p1, a0.limbs[0..a0.len], b0.limbs[0..b0.len]);
            const n1 = (l1 != 0) and (a0.neg != b0.neg);

            const a1 = a.m[i][1];
            const b1 = b.m[1][j];
            const l2 = try mulMulti(allocator, p2, a1.limbs[0..a1.len], b1.limbs[0..b1.len]);
            const n2 = (l2 != 0) and (a1.neg != b1.neg);

            if (l1 > cap or l2 > cap) return false;
            const sum = addSignedMag(out.m[i][j].limbs, p1[0..l1], n1, p2[0..l2], n2);
            if (sum.len > cap) return false;
            out.m[i][j].len = sum.len;
            out.m[i][j].neg = sum.neg;
        }
    }
    return true;
}

/// Left-multiply `mat` in-place by elementary Euclidean step `[[0, 1], [1, -q]]`:
/// new row 0 = old row 1; new row 1 = old row 0 - q * old row 1.
/// Returns false if any updated entry exceeds `cap` (leaving `mat` unmodified).
fn applyQuotientToMat(
    allocator: memory.Allocator,
    mat: *Mat2x2,
    q: []const Limb,
    cap: usize,
    tmp_r1_0: []Limb,
    tmp_r1_1: []Limb,
    prod: []Limb,
) memory.Allocator.Error!bool {
    var new_r1: [2]SignedBuf = undefined;
    const dsts = [2][]Limb{ tmp_r1_0, tmp_r1_1 };
    for (0..2) |col| {
        const c0 = mat.m[0][col];
        const c1 = mat.m[1][col];
        const plen = try mulMulti(allocator, prod, q, c1.limbs[0..c1.len]);
        if (plen > cap + 1) return false;
        const p_neg = (plen != 0) and !c1.neg; // -q * c1
        const res = addSignedMag(dsts[col], c0.limbs[0..c0.len], c0.neg, prod[0..plen], p_neg);
        if (res.len > cap) return false;
        new_r1[col] = res;
    }
    for (0..2) |col| {
        const c1 = mat.m[1][col];
        if (c1.len > 0) @memcpy(mat.m[0][col].limbs[0..c1.len], c1.limbs[0..c1.len]);
        mat.m[0][col].len = c1.len;
        mat.m[0][col].neg = c1.neg;

        const r1 = new_r1[col];
        if (r1.len > 0) @memcpy(mat.m[1][col].limbs[0..r1.len], r1.limbs[0..r1.len]);
        mat.m[1][col].len = r1.len;
        mat.m[1][col].neg = r1.neg;
    }
    return true;
}

/// Given `hi_val = M_row . (u[p..], v[p..])` (non-negative, already computed by `hgcdStep`),
/// compute the exact full linear combination `out = hi_val * B^p + M_row . (u[0..p], v[0..p])`.
/// Uses half-size multiplications on `u[0..p], v[0..p]` instead of full-size `(u, v)`.
fn adjustWithLowHalf(
    allocator: memory.Allocator,
    out: []Limb,
    p: usize,
    hi_val: []const Limb,
    m0: SignedBuf,
    u_lo_raw: []const Limb,
    m1: SignedBuf,
    v_lo_raw: []const Limb,
    p1: []Limb,
    p2: []Limb,
    lo_tmp: []Limb,
) memory.Allocator.Error!struct { len: usize, neg: bool } {
    const u_lo = u_lo_raw[0..normalizeLen(u_lo_raw)];
    const v_lo = v_lo_raw[0..normalizeLen(v_lo_raw)];
    const lo = try linearCombUV(allocator, lo_tmp, m0, u_lo, m1, v_lo, p1, p2);

    if (hi_val.len == 0) {
        if (lo.len > 0) @memcpy(out[0..lo.len], lo_tmp[0..lo.len]);
        return .{ .len = lo.len, .neg = lo.neg };
    }

    // Build hi_val * B^p in p1 (now dead scratch after linearCombUV)
    @memset(p1[0..p], 0);
    @memcpy(p1[p .. p + hi_val.len], hi_val);
    const hi_tot = p + hi_val.len;
    const res = addSignedMag(out, p1[0..hi_tot], false, lo_tmp[0..lo.len], lo.neg);
    return .{ .len = res.len, .neg = res.neg };
}

/// Build Möller (2008) / Schönhage (1971) 2x2 reduction matrix `M` (`|det(M)| = 1`) for
/// `u_in >= v_in` of length `m >= 4`, shrinking numbers roughly in half (`target_len = ceil(m/2)`
/// or matrix entries bounded by `m/2` limbs).
///
/// Above `thresholds.gcd_half_min`:
/// 1. Recursive Call 1 on top `m - p` limbs (`p = floor(m/2)`), reusing the reduced top half via `adjustWithLowHalf`.
/// 2. Middle exact Euclidean quotient step crossing the `3m/4` boundary.
/// 3. Recursive Call 2 on top `u1_len - s` limbs where `s = 2*p - u1_len` (when `2*p > u1_len`).
/// Below `gcd_half_min`, accumulates exact quotient steps directly into `Mat2x2`.
/// Writes exact non-negative reduced `(u_out, v_out) = M * (u_in, v_in)` and returns their lengths on progress (`null` if `M == I`).
fn hgcdStep(
    allocator: memory.Allocator,
    u_in: []const Limb,
    v_in: []const Limb,
    u_out: []Limb,
    v_out: []Limb,
    mat_out: *Mat2x2,
    mat_cap: usize,
) memory.Allocator.Error!?UvLens {
    return hgcdStepImpl(false, allocator, u_in, v_in, u_out, v_out, mat_out, mat_cap, {});
}

fn hgcdStepImpl(
    comptime track_jac: bool,
    allocator: memory.Allocator,
    u_in: []const Limb,
    v_in: []const Limb,
    u_out: []Limb,
    v_out: []Limb,
    mat_out: *Mat2x2,
    mat_cap: usize,
    jac_ptr: if (track_jac) *JacobiState else void,
) memory.Allocator.Error!?UvLens {
    const m = u_in.len;
    const p = m / 2;
    const target_len = (m + 1) / 2;
    const max_mat_limbs = m / 2;
    std.debug.assert(u_out.len >= m and v_out.len >= m);

    initIdentityMat(mat_out);
    if (v_in.len <= target_len) return null;

    if (m >= thresholds.gcd_half_min and v_in.len > p) {
        const top_cap = (m - p) + 4;
        const prod_cap = m + mat_cap + 6;
        var sc: memory.ScratchBuffer(512) = .init(allocator);
        defer sc.deinit();
        const raw = try sc.slice(4 * top_cap + 10 * prod_cap + 4 * mat_cap);
        var off: usize = 0;

        var m1: Mat2x2 = undefined;
        for (0..2) |r| {
            for (0..2) |c_idx| {
                m1.m[r][c_idx] = .{ .limbs = raw[off .. off + mat_cap], .len = 0, .neg = false };
                off += mat_cap;
            }
        }
        var m2: Mat2x2 = undefined;
        for (0..2) |r| {
            for (0..2) |c_idx| {
                m2.m[r][c_idx] = .{ .limbs = raw[off .. off + top_cap], .len = 0, .neg = false };
                off += top_cap;
            }
        }
        const m1_tmp0 = raw[off .. off + prod_cap];
        off += prod_cap;
        const m1_tmp1 = raw[off .. off + prod_cap];
        off += prod_cap;
        const u_cand = raw[off .. off + prod_cap];
        off += prod_cap;
        const v_cand = raw[off .. off + prod_cap];
        off += prod_cap;
        const p1 = raw[off .. off + prod_cap];
        off += prod_cap;
        const p2 = raw[off .. off + prod_cap];
        off += prod_cap;
        const q_buf = raw[off .. off + prod_cap];
        off += prod_cap;
        const lo_tmp = raw[off .. off + prod_cap];
        off += prod_cap;
        const u_hi_buf = raw[off .. off + prod_cap];
        off += prod_cap;
        const v_hi_buf = raw[off .. off + prod_cap];

        // Call 1: half-GCD on top (m - p) limbs -> returns both m1 and exact m1 * (u_hi, v_hi)!
        var jac1: if (track_jac) JacobiState else void = if (track_jac) jac_ptr.* else {};
        if (try hgcdStepImpl(track_jac, allocator, u_in[p..m], v_in[p..v_in.len], u_hi_buf, v_hi_buf, &m1, top_cap, if (track_jac) &jac1 else {})) |hi1| {
            const ru = try adjustWithLowHalf(allocator, u_cand, p, u_hi_buf[0..hi1.u_len], m1.m[0][0], u_in[0..p], m1.m[0][1], v_in[0..p], p1, p2, lo_tmp);
            const rv = try adjustWithLowHalf(allocator, v_cand, p, v_hi_buf[0..hi1.v_len], m1.m[1][0], u_in[0..p], m1.m[1][1], v_in[0..p], p1, p2, lo_tmp);

            if (!ru.neg and !rv.neg and ru.len > 0) {
                var u1_slice = u_cand[0..ru.len];
                var v1_slice = v_cand[0..rv.len];

                // Ensure u1 >= v1 by swapping rows if needed (preserving exact matrix identity)
                if (cmpMag(u1_slice, v1_slice) == .lt) {
                    const tmp_s = u1_slice;
                    u1_slice = v1_slice;
                    v1_slice = tmp_s;
                    for (0..2) |col| {
                        const t = m1.m[0][col];
                        m1.m[0][col] = m1.m[1][col];
                        m1.m[1][col] = t;
                    }
                    if (track_jac) jac1.swap();
                }

                if (u1_slice.len < m or (u1_slice.len == m and cmpMag(u1_slice, u_in) == .lt)) {
                    if (v1_slice.len <= target_len) {
                        if (copyMat(mat_out, &m1, mat_cap)) {
                            @memcpy(u_out[0..u1_slice.len], u1_slice);
                            if (v1_slice.len > 0) @memcpy(v_out[0..v1_slice.len], v1_slice);
                            if (track_jac) jac_ptr.* = jac1;
                            return .{ .u_len = u1_slice.len, .v_len = v1_slice.len };
                        }
                        return null;
                    }

                    // Middle exact Euclidean step on (u1, v1) to cross the 3m/4 boundary
                    const q_raw = u1_slice.len - v1_slice.len + 1;
                    try div.divRem(allocator, q_buf.ptr, p1.ptr, 0, u1_slice, v1_slice);
                    const qn = normalizeLen(q_buf[0..q_raw]);
                    const rn = normalizeLen(p1[0..v1_slice.len]);

                    if (qn > 0 and try applyQuotientToMat(allocator, &m1, q_buf[0..qn], mat_cap, m1_tmp0, m1_tmp1, p2)) {
                        if (track_jac) jac1.step(@truncate(q_buf[0]));
                        // u1_new = v1_slice, v1_new = p1[0..rn] -> copy cleanly into u_cand/v_cand
                        const u1_new_len = v1_slice.len;
                        @memcpy(m1_tmp0[0..u1_new_len], v1_slice);
                        @memcpy(u_cand[0..u1_new_len], m1_tmp0[0..u1_new_len]);
                        if (rn > 0) @memcpy(v_cand[0..rn], p1[0..rn]);
                        u1_slice = u_cand[0..u1_new_len];
                        v1_slice = v_cand[0..rn];

                        if (v1_slice.len <= target_len) {
                            if (copyMat(mat_out, &m1, mat_cap)) {
                                @memcpy(u_out[0..u1_slice.len], u1_slice);
                                if (v1_slice.len > 0) @memcpy(v_out[0..v1_slice.len], v1_slice);
                                if (track_jac) jac_ptr.* = jac1;
                                return .{ .u_len = u1_slice.len, .v_len = v1_slice.len };
                            }
                            return null;
                        }

                        // Call 2: recursive half-GCD on top of (u1_slice, v1_slice) split at s = 2*p - u1.len
                        const m1_len = u1_slice.len;
                        if (2 * p > m1_len) {
                            const s = 2 * p - m1_len;
                            if (v1_slice.len > s and (m1_len - s) >= 4) {
                                var jac2: if (track_jac) JacobiState else void = if (track_jac) jac1 else {};
                                if (try hgcdStepImpl(track_jac, allocator, u1_slice[s..m1_len], v1_slice[s..v1_slice.len], u_hi_buf, v_hi_buf, &m2, top_cap, if (track_jac) &jac2 else {})) |hi2| {
                                    const ru2 = try adjustWithLowHalf(allocator, m1_tmp0, s, u_hi_buf[0..hi2.u_len], m2.m[0][0], u1_slice[0..s], m2.m[0][1], v1_slice[0..s], p1, p2, lo_tmp);
                                    const rv2 = try adjustWithLowHalf(allocator, m1_tmp1, s, v_hi_buf[0..hi2.v_len], m2.m[1][0], u1_slice[0..s], m2.m[1][1], v1_slice[0..s], p1, p2, lo_tmp);
                                    if (!ru2.neg and !rv2.neg and ru2.len > 0) {
                                        var u2_s = m1_tmp0[0..ru2.len];
                                        var v2_s = m1_tmp1[0..rv2.len];
                                        if (cmpMag(u2_s, v2_s) == .lt) {
                                            const tmp_s = u2_s;
                                            u2_s = v2_s;
                                            v2_s = tmp_s;
                                            for (0..2) |col| {
                                                const t = m2.m[0][col];
                                                m2.m[0][col] = m2.m[1][col];
                                                m2.m[1][col] = t;
                                            }
                                            if (track_jac) jac2.swap();
                                        }
                                        if (u2_s.len < m1_len) {
                                            if (try mulMatMatChecked(allocator, mat_out, &m2, &m1, mat_cap, p1, p2)) {
                                                @memcpy(u_out[0..u2_s.len], u2_s);
                                                if (v2_s.len > 0) @memcpy(v_out[0..v2_s.len], v2_s);
                                                if (track_jac) jac_ptr.* = jac2;
                                                return .{ .u_len = u2_s.len, .v_len = v2_s.len };
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (copyMat(mat_out, &m1, mat_cap)) {
                        @memcpy(u_out[0..u1_slice.len], u1_slice);
                        if (v1_slice.len > 0) @memcpy(v_out[0..v1_slice.len], v1_slice);
                        if (track_jac) jac_ptr.* = jac1;
                        return .{ .u_len = u1_slice.len, .v_len = v1_slice.len };
                    }
                    return null;
                }
            }
        }
    }

    // Basecase Lehmer reduction loop accumulating exact matrix M until goal or coefficient cap reached
    var sc: memory.ScratchBuffer(512) = .init(allocator);
    defer sc.deinit();
    const u_cap = m + 2;
    const raw = try sc.slice(4 * u_cap + 8 * mat_cap + 3 * (m + 3));
    var off: usize = 0;
    const u0_b = raw[off .. off + u_cap];
    off += u_cap;
    const v0_b = raw[off .. off + u_cap];
    off += u_cap;
    const u1_b = raw[off .. off + u_cap];
    off += u_cap;
    const v1_b = raw[off .. off + u_cap];
    off += u_cap;

    var cur_m: Mat2x2 = undefined;
    var next_m: Mat2x2 = undefined;
    for (0..2) |r| {
        for (0..2) |c_idx| {
            cur_m.m[r][c_idx] = .{ .limbs = raw[off .. off + mat_cap], .len = 0, .neg = false };
            off += mat_cap;
            next_m.m[r][c_idx] = .{ .limbs = raw[off .. off + mat_cap], .len = 0, .neg = false };
            off += mat_cap;
        }
    }
    const t1 = raw[off .. off + m + 3];
    off += m + 3;
    const t2 = raw[off .. off + m + 3];
    off += m + 3;
    const q_tmp = raw[off .. off + m + 3];

    @memcpy(u0_b[0..u_in.len], u_in);
    @memcpy(v0_b[0..v_in.len], v_in);
    var cur_u_buf: []Limb = u0_b;
    var cur_v_buf: []Limb = v0_b;
    var alt_u_buf: []Limb = u1_b;
    var alt_v_buf: []Limb = v1_b;
    var cur_u: []Limb = cur_u_buf[0..u_in.len];
    var cur_v: []Limb = cur_v_buf[0..v_in.len];

    initIdentityMat(&cur_m);
    var any_step = false;
    var jac_base: if (track_jac) JacobiState else void = if (track_jac) jac_ptr.* else {};

    while (cur_v.len > target_len and cur_u.len >= 2) {
        if (cur_u.len - cur_v.len <= 1) {
            var jac_step: if (track_jac) JacobiState else void = if (track_jac) jac_base else {};
            const lmat = computeLehmerStepImpl(track_jac, cur_u, cur_v, if (track_jac) &jac_step else {});
            if (lmat.steps > 0) {
                var ok = true;
                for (0..2) |col| {
                    const c0 = cur_m.m[0][col];
                    const c1 = cur_m.m[1][col];
                    if (c0.len > 0 and c1.len > 0 and c0.neg != c1.neg) {
                        if (@max(c0.len, c1.len) + 1 <= max_mat_limbs) {
                            const updated = applyLehmerOppositeSigned(next_m.m[0][col].limbs, next_m.m[1][col].limbs, c0, c1, lmat);
                            if (updated.r0.len > max_mat_limbs or updated.r1.len > max_mat_limbs) {
                                ok = false;
                                break;
                            }
                            next_m.m[0][col].len = updated.r0.len;
                            next_m.m[0][col].neg = updated.r0.neg;
                            next_m.m[1][col].len = updated.r1.len;
                            next_m.m[1][col].neg = updated.r1.neg;
                            continue;
                        }
                    }
                    var ta_len: usize = 0;
                    var ta_neg = false;
                    var tb_len: usize = 0;
                    var tb_neg = false;

                    // Row 0: even -> (+m00, -m01), odd -> (-m00, +m01)
                    mulScalar1Signed(t1, c0, lmat.m00, !lmat.even, &ta_len, &ta_neg);
                    mulScalar1Signed(t2, c1, lmat.m01, lmat.even, &tb_len, &tb_neg);
                    const r0 = addSignedMag(next_m.m[0][col].limbs, t1[0..ta_len], ta_neg, t2[0..tb_len], tb_neg);
                    if (r0.len > max_mat_limbs) {
                        ok = false;
                        break;
                    }
                    next_m.m[0][col].len = r0.len;
                    next_m.m[0][col].neg = r0.neg;

                    // Row 1: even -> (-m10, +m11), odd -> (+m10, -m11)
                    mulScalar1Signed(t1, c0, lmat.m10, lmat.even, &ta_len, &ta_neg);
                    mulScalar1Signed(t2, c1, lmat.m11, !lmat.even, &tb_len, &tb_neg);
                    const r1 = addSignedMag(next_m.m[1][col].limbs, t1[0..ta_len], ta_neg, t2[0..tb_len], tb_neg);
                    if (r1.len > max_mat_limbs) {
                        ok = false;
                        break;
                    }
                    next_m.m[1][col].len = r1.len;
                    next_m.m[1][col].neg = r1.neg;
                }
                if (!ok) break;

                const next_uv = applyLehmerUV(alt_u_buf, alt_v_buf, cur_u, cur_v, lmat);
                // Keep v_hi strictly larger than row-1 matrix entries (and u_hi > row-0) so
                // adjustWithLowHalf is guaranteed to produce ru > 0 and rv > 0 without rejection.
                const r1_mlen = @max(next_m.m[1][0].len, next_m.m[1][1].len);
                if (next_uv.v_len <= r1_mlen) break;

                if (track_jac) jac_base = jac_step;

                const tmp_m = cur_m;
                cur_m = next_m;
                next_m = tmp_m;

                const old_u_buf = cur_u_buf;
                const old_v_buf = cur_v_buf;
                cur_u_buf = alt_u_buf;
                cur_v_buf = alt_v_buf;
                alt_u_buf = old_u_buf;
                alt_v_buf = old_v_buf;
                cur_u = cur_u_buf[0..next_uv.u_len];
                cur_v = cur_v_buf[0..next_uv.v_len];
                any_step = true;
                continue;
            }
        }

        // Exact division step when Lehmer stalls on a large quotient
        const q_raw = cur_u.len - cur_v.len + 1;
        try div.divRem(allocator, q_tmp.ptr, alt_v_buf.ptr, 0, cur_u, cur_v);
        const qn = normalizeLen(q_tmp[0..q_raw]);
        const rn = normalizeLen(alt_v_buf[0..cur_v.len]);
        if (qn == 0 or rn <= @max(cur_m.m[1][0].len, cur_m.m[1][1].len) + qn) break;
        if (!try applyQuotientToMat(allocator, &cur_m, q_tmp[0..qn], max_mat_limbs, t1, t2, alt_u_buf)) break;
        if (track_jac) jac_base.step(@truncate(q_tmp[0]));

        const old_u_buf = cur_u_buf;
        cur_u_buf = cur_v_buf;
        cur_v_buf = alt_v_buf;
        alt_v_buf = old_u_buf;
        cur_u = cur_u_buf[0..cur_v.len];
        cur_v = cur_v_buf[0..rn];
        any_step = true;
    }

    if (!any_step) return null;
    if (!copyMat(mat_out, &cur_m, mat_cap)) return null;
    @memcpy(u_out[0..cur_u.len], cur_u);
    if (cur_v.len > 0) @memcpy(v_out[0..cur_v.len], cur_v);
    if (track_jac) jac_ptr.* = jac_base;
    return .{ .u_len = cur_u.len, .v_len = cur_v.len };
}

/// Four-tier fast multi-limb GCD (`gcdFast`): computes `gcd(xp, yp)` into `gp` (returns limb count).
/// Note: because `|det(M)| = 1` for every unimodular matrix step (even/odd determinant sign),
/// `gcd(u, v) = gcd(|ru|, |rv|)` holds unconditionally even if intermediate rows are negated.
/// Dispatch tiers: Half-GCD (`u.len >= gcd_half_min` & balanced), 63/127-bit Lehmer
/// (`u.len >= 4`), exact Knuth/Euclidean division when unbalanced or small (`<= 3` limbs),
/// and single-limb reduction (`divModGcd1`) once `v.len == 1`. Does not clobber `xp`/`yp`.
pub fn gcdFast(allocator: memory.Allocator, gp: [*]Limb, xp: []Limb, yp: []Limb) memory.Allocator.Error!usize {
    std.debug.assert(xp.len >= yp.len and yp.len >= 1);
    std.debug.assert(xp[xp.len - 1] != 0 and yp[yp.len - 1] != 0);

    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    const max_n = xp.len + 2;
    const buf = try scratch.slice(max_n * 6);
    var off: usize = 0;
    const work_a = buf[off .. off + max_n];
    off += max_n;
    const work_b = buf[off .. off + max_n];
    off += max_n;
    const q_buf = buf[off .. off + max_n];
    off += max_n;
    const r_buf = buf[off .. off + max_n];
    off += max_n;
    const u_alt_init = buf[off .. off + max_n];
    off += max_n;
    const v_alt_init = buf[off .. off + max_n];

    @memcpy(work_a[0..xp.len], xp);
    @memcpy(work_b[0..yp.len], yp);
    var u_buf: []Limb = work_a;
    var v_buf: []Limb = work_b;
    var u_alt: []Limb = u_alt_init;
    var v_alt: []Limb = v_alt_init;
    var u: []Limb = u_buf[0..xp.len];
    var v: []Limb = v_buf[0..yp.len];

    // Lazily allocate reusable HGCD scratch once outside the main loop
    var sc_m: memory.ScratchBuffer(512) = .init(allocator);
    defer sc_m.deinit();
    var hgcd_mem: ?[]Limb = null;

    while (v.len > 1) {
        if (cmpMag(u, v) == .lt) {
            const tmp = u;
            u = v;
            v = tmp;
            const tb = u_buf;
            u_buf = v_buf;
            v_buf = tb;
            continue;
        }

        // Half-GCD outer step when both operands are large and balanced
        if (u.len >= thresholds.gcd_half_min and v.len > u.len / 2) {
            const p = u.len / 2;
            if (v.len > p) {
                const mat_cap = (u.len - p) + 4;
                const cand_cap = u.len + mat_cap + 2;
                const mb = if (hgcd_mem) |m| m else blk: {
                    const init_p = xp.len / 2;
                    const init_mcap = (xp.len - init_p) + 4;
                    const init_ccap = xp.len + init_mcap + 2;
                    const s = try sc_m.slice(6 * init_mcap + 5 * init_ccap);
                    hgcd_mem = s;
                    break :blk s;
                };
                var moff: usize = 0;
                var mat: Mat2x2 = undefined;
                for (0..2) |r| {
                    for (0..2) |col| {
                        mat.m[r][col] = .{ .limbs = mb[moff .. moff + mat_cap], .len = 0, .neg = false };
                        moff += mat_cap;
                    }
                }
                const hi_u = mb[moff .. moff + mat_cap];
                moff += mat_cap;
                const hi_v = mb[moff .. moff + mat_cap];
                moff += mat_cap;
                const ru_tmp = mb[moff .. moff + cand_cap];
                moff += cand_cap;
                const rv_tmp = mb[moff .. moff + cand_cap];
                moff += cand_cap;
                const mp1 = mb[moff .. moff + cand_cap];
                moff += cand_cap;
                const mp2 = mb[moff .. moff + cand_cap];
                moff += cand_cap;
                const lo_tmp = mb[moff .. moff + cand_cap];

                if (try hgcdStep(allocator, u[p..u.len], v[p..v.len], hi_u, hi_v, &mat, mat_cap)) |hi_lens| {
                    const ru = try adjustWithLowHalf(allocator, ru_tmp, p, hi_u[0..hi_lens.u_len], mat.m[0][0], u[0..p], mat.m[0][1], v[0..p], mp1, mp2, lo_tmp);
                    const rv = try adjustWithLowHalf(allocator, rv_tmp, p, hi_v[0..hi_lens.v_len], mat.m[1][0], u[0..p], mat.m[1][1], v[0..p], mp1, mp2, lo_tmp);
                    const max_new = @max(ru.len, rv.len);
                    if (max_new < u.len or (max_new == u.len and cmpMag(if (ru.len >= rv.len) ru_tmp[0..ru.len] else rv_tmp[0..rv.len], u) == .lt)) {
                        if (ru.len == 0) {
                            @memcpy(gp[0..rv.len], rv_tmp[0..rv.len]);
                            return rv.len;
                        }
                        @memcpy(u_buf[0..ru.len], ru_tmp[0..ru.len]);
                        if (rv.len == 0) {
                            @memcpy(gp[0..ru.len], u_buf[0..ru.len]);
                            return ru.len;
                        }
                        @memcpy(v_buf[0..rv.len], rv_tmp[0..rv.len]);
                        u = u_buf[0..ru.len];
                        v = v_buf[0..rv.len];
                        continue;
                    }
                }
            }
        }

        // Fast 2-limb binary GCD when both operands fit in 128 bits
        if (u.len == 2) {
            const ua: u128 = (@as(u128, u[1]) << 64) | u[0];
            const va: u128 = if (v.len == 2) ((@as(u128, v[1]) << 64) | v[0]) else v[0];
            const g128 = gcd128(ua, va);
            gp[0] = @truncate(g128);
            const hi: Limb = @truncate(g128 >> 64);
            if (hi != 0) {
                gp[1] = hi;
                return 2;
            }
            return 1;
        }

        // 128-bit double-word Lehmer multi-step acceleration (zero-copy buffer swap!)
        if (u.len >= thresholds.gcd_lehmer_min and u.len - v.len <= 1) {
            const mat = computeLehmerStep(u, v);
            if (mat.steps > 0) {
                const next_uv = applyLehmerUV(u_alt, v_alt, u, v, mat);
                if (next_uv.v_len == 0) {
                    @memcpy(gp[0..next_uv.u_len], u_alt[0..next_uv.u_len]);
                    return next_uv.u_len;
                }
                const old_u_buf = u_buf;
                const old_v_buf = v_buf;
                u_buf = u_alt;
                v_buf = v_alt;
                u_alt = old_u_buf;
                v_alt = old_v_buf;
                u = u_buf[0..next_uv.u_len];
                v = v_buf[0..next_uv.v_len];
                continue;
            }
        }

        try div.divRem(allocator, q_buf.ptr, r_buf.ptr, 0, u, v);
        const rn = normalizeLen(r_buf[0..v.len]);
        if (rn == 0) {
            @memcpy(gp[0..v.len], v);
            return v.len;
        }
        @memcpy(u_buf[0..rn], r_buf[0..rn]);
        u = v;
        v = u_buf[0..rn];
        const tb = u_buf;
        u_buf = v_buf;
        v_buf = tb;
    }

    if (v[0] == 0) {
        @memcpy(gp[0..u.len], u);
        return u.len;
    }
    gp[0] = divModGcd1(u, v[0]);
    return 1;
}

/// Exact 128-bit branchless Stein (1967) binary GCD, narrowing the inner loop to `u64` once `max(a, b) < 2^64`.
fn gcd128(a_in: u128, b_in: u128) u128 {
    if (a_in == 0) return b_in;
    if (b_in == 0) return a_in;
    const shift: u7 = @intCast(@min(@ctz(a_in), @ctz(b_in)));
    var a: u128 = a_in >> @intCast(@ctz(a_in));
    var b: u128 = b_in >> @intCast(@ctz(b_in));
    while ((a | b) > std.math.maxInt(u64)) {
        const gt = a > b;
        const min_ab = if (gt) b else a;
        const diff = if (gt) (a -% b) else (b -% a);
        a = min_ab;
        if (diff == 0) return a << shift;
        b = diff >> @intCast(@ctz(diff));
    }

    var a64: u64 = @intCast(a);
    var b64: u64 = @intCast(b);
    while (b64 != 0) {
        const gt = a64 > b64;
        const min_ab = if (gt) b64 else a64;
        const diff = if (gt) (a64 -% b64) else (b64 -% a64);
        a64 = min_ab;
        if (diff == 0) break;
        b64 = diff >> @intCast(@ctz(diff));
    }
    return @as(u128, a64) << shift;
}

/// Exact 128-bit branchless Stein binary Jacobi symbol `(a_in / b_in)` with odd `b_in > 0`
/// and initial sign `neg_in`. Narrows to `u64` once `max(a, b) < 2^64`. Zero divisions and
/// zero unpredictable inner branches.
pub fn jacobi128Odd(a_in: u128, b_in: u128, neg_in: bool) c_int {
    std.debug.assert(b_in > 0 and (b_in & 1) == 1);
    var a = a_in;
    var b = b_in;
    var neg_bit: u64 = @intFromBool(neg_in);

    while (a != 0 and (a | b) > std.math.maxInt(u64)) {
        const tz: u7 = @intCast(@ctz(a));
        a >>= tz;
        // (2 / b) == -1 iff b mod 8 in {3, 5}, i.e., bit 1 of (b ^ (b >> 1)) is 1.
        const b_lo: u64 = @truncate(b);
        neg_bit ^= ((b_lo ^ (b_lo >> 1)) >> 1) & @as(u64, tz) & 1;

        const lt = a < b;
        const a_lo: u64 = @truncate(a);
        neg_bit ^= @as(u64, @intFromBool(lt)) & ((a_lo & b_lo) >> 1) & 1;
        const next_b = if (lt) a else b;
        const diff = if (lt) (b -% a) else (a -% b);
        b = next_b;
        a = diff;
    }

    if (a == 0) {
        return if (b == 1) (if (neg_bit != 0) @as(c_int, -1) else 1) else 0;
    }

    var a64: u64 = @intCast(a);
    var b64: u64 = @intCast(b);
    while (a64 != 0) {
        const tz: u6 = @intCast(@ctz(a64));
        a64 >>= tz;
        neg_bit ^= ((b64 ^ (b64 >> 1)) >> 1) & @as(u64, tz) & 1;

        const lt = a64 < b64;
        neg_bit ^= @as(u64, @intFromBool(lt)) & ((a64 & b64) >> 1) & 1;
        const next_b = if (lt) a64 else b64;
        const diff = if (lt) (b64 -% a64) else (a64 -% b64);
        b64 = next_b;
        a64 = diff;
    }
    return if (b64 == 1) (if (neg_bit != 0) @as(c_int, -1) else 1) else 0;
}

/// Sub-quadratic Jacobi symbol `(a_in / b_in) in {-1, 0, +1}` for positive `a_in` and odd positive `b_in`
/// using Möller (2010) 7-bit state tracking through 128-bit Lehmer and recursive Half-GCD (`hgcdStep`).
/// Does not clobber `a_in` or `b_in`.
pub fn jacobiFast(allocator: memory.Allocator, a_in: []const Limb, b_in: []const Limb) memory.Allocator.Error!c_int {
    std.debug.assert(a_in.len >= 1 and a_in[a_in.len - 1] != 0);
    std.debug.assert(b_in.len >= 1 and b_in[b_in.len - 1] != 0 and (b_in[0] & 1) == 1);

    if (b_in.len == 1) {
        if (b_in[0] == 1) return 1;
        const r = if (a_in.len == 1) a_in[0] else div.modLimb(a_in, b_in[0]);
        return jacobi128Odd(r, b_in[0], false);
    }
    if (a_in.len <= 2 and b_in.len <= 2) {
        const ua: u128 = if (a_in.len == 2) ((@as(u128, a_in[1]) << 64) | a_in[0]) else a_in[0];
        const ub: u128 = (@as(u128, b_in[1]) << 64) | b_in[0];
        return jacobi128Odd(ua, ub, false);
    }

    const max_n = @max(a_in.len, b_in.len) + 2;
    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    const buf = try scratch.slice(max_n * 6);
    var off: usize = 0;
    const work_a = buf[off .. off + max_n];
    off += max_n;
    const work_b = buf[off .. off + max_n];
    off += max_n;
    const q_buf = buf[off .. off + max_n];
    off += max_n;
    const r_buf = buf[off .. off + max_n];
    off += max_n;
    const u_alt_init = buf[off .. off + max_n];
    off += max_n;
    const v_alt_init = buf[off .. off + max_n];

    var u_buf: []Limb = work_a;
    var v_buf: []Limb = work_b;
    var u_alt: []Limb = u_alt_init;
    var v_alt: []Limb = v_alt_init;
    var u: []Limb = undefined;
    var v: []Limb = undefined;
    var jac: JacobiState = undefined;

    if (cmpMag(a_in, b_in) == .lt) {
        @memcpy(u_buf[0..b_in.len], b_in);
        @memcpy(v_buf[0..a_in.len], a_in);
        u = u_buf[0..b_in.len];
        v = v_buf[0..a_in.len];
        jac = JacobiState.init(b_in[0], a_in[0], false);
    } else {
        @memcpy(u_buf[0..a_in.len], a_in);
        @memcpy(v_buf[0..b_in.len], b_in);
        u = u_buf[0..a_in.len];
        v = v_buf[0..b_in.len];
        jac = JacobiState.init(a_in[0], b_in[0], true);
    }

    while (v.len > 1) {
        if (cmpMag(u, v) == .lt) {
            const tmp = u;
            u = v;
            v = tmp;
            const tb = u_buf;
            u_buf = v_buf;
            v_buf = tb;
            jac.swap();
            continue;
        }

        // Fast 2-limb Stein-Jacobi finish
        if (u.len == 2) {
            const ua: u128 = (@as(u128, u[1]) << 64) | u[0];
            const va: u128 = (@as(u128, v[1]) << 64) | v[0];
            return if (jac.denIsV()) jacobi128Odd(ua, va, jac.isNeg()) else jacobi128Odd(va, ua, jac.isNeg());
        }

        // Half-GCD outer step when both operands are large and balanced
        if (u.len >= thresholds.gcd_half_min and v.len > u.len / 2) {
            const p = u.len / 2;
            if (v.len > p) {
                const mat_cap = (u.len - p) + 4;
                const cand_cap = u.len + mat_cap + 2;
                var sc_m: memory.ScratchBuffer(512) = .init(allocator);
                defer sc_m.deinit();
                const mb = try sc_m.slice(6 * mat_cap + 5 * cand_cap);
                var moff: usize = 0;
                var mat: Mat2x2 = undefined;
                for (0..2) |r| {
                    for (0..2) |col| {
                        mat.m[r][col] = .{ .limbs = mb[moff .. moff + mat_cap], .len = 0, .neg = false };
                        moff += mat_cap;
                    }
                }
                const hi_u = mb[moff .. moff + mat_cap];
                moff += mat_cap;
                const hi_v = mb[moff .. moff + mat_cap];
                moff += mat_cap;
                const ru_tmp = mb[moff .. moff + cand_cap];
                moff += cand_cap;
                const rv_tmp = mb[moff .. moff + cand_cap];
                moff += cand_cap;
                const mp1 = mb[moff .. moff + cand_cap];
                moff += cand_cap;
                const mp2 = mb[moff .. moff + cand_cap];
                moff += cand_cap;
                const lo_tmp = mb[moff .. moff + cand_cap];

                var jac_try = jac;
                if (try hgcdStepImpl(true, allocator, u[p..u.len], v[p..v.len], hi_u, hi_v, &mat, mat_cap, &jac_try)) |hi_lens| {
                    const ru = try adjustWithLowHalf(allocator, ru_tmp, p, hi_u[0..hi_lens.u_len], mat.m[0][0], u[0..p], mat.m[0][1], v[0..p], mp1, mp2, lo_tmp);
                    const rv = try adjustWithLowHalf(allocator, rv_tmp, p, hi_v[0..hi_lens.v_len], mat.m[1][0], u[0..p], mat.m[1][1], v[0..p], mp1, mp2, lo_tmp);
                    if (!ru.neg and !rv.neg and ru.len > 0) {
                        const max_new = @max(ru.len, rv.len);
                        if (max_new < u.len or (max_new == u.len and cmpMag(if (ru.len >= rv.len) ru_tmp[0..ru.len] else rv_tmp[0..rv.len], u) == .lt)) {
                            jac = jac_try;
                            if (rv.len == 0) {
                                return if (ru.len == 1 and ru_tmp[0] == 1) (if (jac.isNeg()) @as(c_int, -1) else 1) else 0;
                            }
                            @memcpy(u_buf[0..ru.len], ru_tmp[0..ru.len]);
                            @memcpy(v_buf[0..rv.len], rv_tmp[0..rv.len]);
                            u = u_buf[0..ru.len];
                            v = v_buf[0..rv.len];
                            continue;
                        }
                    }
                }
            }
        }

        // 128-bit double-word Lehmer multi-step acceleration
        if (u.len >= thresholds.gcd_lehmer_min and u.len - v.len <= 1) {
            var jac_try = jac;
            const mat = computeLehmerStepImpl(true, u, v, &jac_try);
            if (mat.steps > 0) {
                const next_uv = applyLehmerUV(u_alt, v_alt, u, v, mat);
                jac = jac_try;
                if (next_uv.v_len == 0) {
                    return if (next_uv.u_len == 1 and u_alt[0] == 1) (if (jac.isNeg()) @as(c_int, -1) else 1) else 0;
                }
                const old_u_buf = u_buf;
                const old_v_buf = v_buf;
                u_buf = u_alt;
                v_buf = v_alt;
                u_alt = old_u_buf;
                v_alt = old_v_buf;
                u = u_buf[0..next_uv.u_len];
                v = v_buf[0..next_uv.v_len];
                continue;
            }
        }

        // Exact division step
        try div.divRem(allocator, q_buf.ptr, r_buf.ptr, 0, u, v);
        const rn = normalizeLen(r_buf[0..v.len]);
        jac.step(@truncate(q_buf[0]));
        if (rn == 0) {
            return if (v.len == 1 and v[0] == 1) (if (jac.isNeg()) @as(c_int, -1) else 1) else 0;
        }
        @memcpy(u_buf[0..rn], r_buf[0..rn]);
        u = v;
        v = u_buf[0..rn];
        const tb = u_buf;
        u_buf = v_buf;
        v_buf = tb;
    }

    // v.len == 1 finish via single-pass mod1 + 64-bit Stein-Jacobi
    const v0 = v[0];
    if (jac.denIsV()) {
        const r = div.modLimb(u, v0);
        return jacobi128Odd(r, v0, jac.isNeg());
    }
    var neg = jac.isNeg();
    const tz: u6 = @intCast(@ctz(v0));
    const v_odd = v0 >> tz;
    if ((tz & 1) != 0) {
        const u8v: u3 = @truncate(u[0]);
        if (u8v == 3 or u8v == 5) neg = !neg;
    }
    if ((u[0] & 3) == 3 and (v_odd & 3) == 3) neg = !neg;
    const r = div.modLimb(u, v_odd);
    return jacobi128Odd(r, v_odd, neg);
}

/// Multi-by-single limb GCD (`mod1` + Stein binary GCD), kept local to avoid circular imports with `gcd.zig`.
fn divModGcd1(xp: []const Limb, ylimb: Limb) Limb {
    var a = div.modLimb(xp, ylimb);
    var b = ylimb;
    if (a == 0) return b;
    const shift: u6 = @intCast(@min(@ctz(a), @ctz(b)));
    a >>= @intCast(@ctz(a));
    while (true) {
        b >>= @intCast(@ctz(b));
        if (a > b) {
            const tmp = a;
            a = b;
            b = tmp;
        }
        b -= a;
        if (b == 0) break;
    }
    return a << shift;
}

/// Exact Half-GCD + Lehmer extended GCD (`gcdextFast`) matching canonical `mpn_gcdext` semantics.
/// Writes `g` to `gp`, `|s|` (cofactor of `up`) to `sp`, signed length of `s` to `sn_out`, and returns `g.len`.
pub fn extendedGcdFast(
    allocator: memory.Allocator,
    gp: [*]Limb,
    sp: [*]Limb,
    sn_out: *Size,
    up: []Limb,
    vp: []Limb,
) memory.Allocator.Error!usize {
    return extendedGcdFastImpl(false, allocator, gp, sp, sn_out, up, vp);
}

/// Exact Half-GCD + Lehmer extended GCD returning the cofactor `t` of the SECOND operand `vp`
/// (`t * vp == g (mod up)`, `|t| <= up`, `up.len >= vp.len >= 1`). Does not clobber `up` or `vp`.
/// Used by `mpz_invert` to compute `a^(-1) mod m` directly without back-solving `(g - m * s) / a`.
pub fn extendedGcdSecondCofactor(
    allocator: memory.Allocator,
    gp: [*]Limb,
    tp: [*]Limb,
    tn_out: *Size,
    up: []const Limb,
    vp: []const Limb,
) memory.Allocator.Error!usize {
    return extendedGcdFastImpl(true, allocator, gp, tp, tn_out, up, vp);
}

fn extendedGcdFastImpl(
    comptime want_second: bool,
    allocator: memory.Allocator,
    gp: [*]Limb,
    sp: [*]Limb,
    sn_out: *Size,
    up: []const Limb,
    vp: []const Limb,
) memory.Allocator.Error!usize {
    const un = up.len;
    const vn = vp.len;
    std.debug.assert(un >= vn and vn >= 1);
    std.debug.assert(up[un - 1] != 0 and vp[vn - 1] != 0);

    const s_cap = (if (want_second) un else vn) + 2;
    const q_cap = un + 1;
    const p_cap = q_cap + s_cap;
    const uv_cap = un + 2;
    const t_cap = @max(uv_cap, s_cap + 1);
    const total = uv_cap * 4 + q_cap + s_cap * 4 + p_cap + t_cap * 2;

    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    const buf = try scratch.slice(total);

    var off: usize = 0;
    const r0_buf = buf[off .. off + uv_cap];
    off += uv_cap;
    const r1_buf = buf[off .. off + uv_cap];
    off += uv_cap;
    const r2_buf = buf[off .. off + uv_cap];
    off += uv_cap;
    const r3_buf = buf[off .. off + uv_cap];
    off += uv_cap;
    const q_buf = buf[off .. off + q_cap];
    off += q_cap;
    const s0_buf = buf[off .. off + s_cap];
    off += s_cap;
    const s1_buf = buf[off .. off + s_cap];
    off += s_cap;
    const s2_buf = buf[off .. off + s_cap];
    off += s_cap;
    const s3_buf = buf[off .. off + s_cap];
    off += s_cap;
    const prod_buf = buf[off .. off + p_cap];
    off += p_cap;
    const t1_buf = buf[off .. off + t_cap];
    off += t_cap;
    const t2_buf = buf[off .. off + t_cap];

    @memcpy(r0_buf[0..un], up);
    @memcpy(r1_buf[0..vn], vp);

    var r0_storage: []Limb = r0_buf;
    var r1_storage: []Limb = r1_buf;
    var r2_storage: []Limb = r2_buf;
    var r3_storage: []Limb = r3_buf;
    var r0: []Limb = r0_storage[0..un];
    var r1: []Limb = r1_storage[0..vn];

    var s0: SignedBuf = undefined;
    var s1: SignedBuf = undefined;
    if (want_second) {
        s1_buf[0] = 1;
        s0 = SignedBuf{ .limbs = s0_buf, .len = 0, .neg = false };
        s1 = SignedBuf{ .limbs = s1_buf, .len = 1, .neg = false };
    } else {
        s0_buf[0] = 1;
        s0 = SignedBuf{ .limbs = s0_buf, .len = 1, .neg = false };
        s1 = SignedBuf{ .limbs = s1_buf, .len = 0, .neg = false };
    }
    var s2_storage: []Limb = s2_buf;
    var s3_storage: []Limb = s3_buf;

    // Lazily allocate reusable HGCD / batch-matrix scratch once outside the loop
    var sc_m: memory.ScratchBuffer(512) = .init(allocator);
    defer sc_m.deinit();
    var hgcd_mem: ?[]Limb = null;

    while (r1.len > 0) {
        // Fast exact 128-bit batched Euclid finish when both remainders fit in 2 limbs
        if (r0.len <= 2 and cmpMag(r0, r1) != .lt) {
            var u_cur: u128 = if (r0.len == 2) ((@as(u128, r0[1]) << 64) | r0[0]) else r0[0];
            var v_cur: u128 = if (r1.len == 2) ((@as(u128, r1[1]) << 64) | r1[0]) else r1[0];
            const lim63: u128 = @as(u128, 1) << 63;

            while (v_cur > 0) {
                var m00: u64 = 1;
                var m01: u64 = 0;
                var m10: u64 = 0;
                var m11: u64 = 1;
                var even: bool = true;
                var steps: u32 = 0;

                while (v_cur > 0) {
                    var q: u64 = undefined;
                    var r_val: u128 = undefined;
                    const d1 = u_cur - v_cur;
                    if (d1 < v_cur) {
                        q = 1;
                        r_val = d1;
                    } else {
                        const d2 = d1 - v_cur;
                        if (d2 < v_cur) {
                            q = 2;
                            r_val = d2;
                        } else if (u_cur <= std.math.maxInt(u64)) {
                            const u64v: u64 = @truncate(u_cur);
                            const v64v: u64 = @truncate(v_cur);
                            q = u64v / v64v;
                            r_val = u64v - q * v64v;
                        } else {
                            const v_bits: u8 = 128 - @as(u8, @clz(v_cur));
                            const u_bits: u8 = 128 - @as(u8, @clz(u_cur));
                            if (u_bits - v_bits >= 63) break;
                            if (v_bits > 32 and u_bits - v_bits < 30) {
                                const rsh: u7 = @intCast(v_bits - 32);
                                const v_32: u64 = @truncate(v_cur >> rsh);
                                const u_64: u64 = @truncate(u_cur >> rsh);
                                var q_est: u64 = u_64 / v_32;
                                // Unlike lehmerMatrix128Impl (u < 2^127), u_cur may reach 2^128 - 1 here,
                                // so q_est == q_true + 1 can overflow u128; handle via @mulWithOverflow.
                                const m = @mulWithOverflow(@as(u128, q_est), v_cur);
                                var prod: u128 = m[0];
                                if (m[1] != 0 or prod > u_cur) {
                                    q_est -= 1;
                                    prod -%= v_cur;
                                }
                                q = q_est;
                                r_val = u_cur - prod;
                            } else {
                                const q128 = u_cur / v_cur;
                                if (q128 >= lim63) break;
                                q = @truncate(q128);
                                r_val = u_cur - q128 * v_cur;
                            }
                        }
                    }
                    const n10: u128 = @as(u128, m00) + @as(u128, q) * m10;
                    const n11: u128 = @as(u128, m01) + @as(u128, q) * m11;
                    if (n10 >= lim63 or n11 >= lim63) break;

                    u_cur = v_cur;
                    v_cur = r_val;
                    m00 = m10;
                    m01 = m11;
                    m10 = @truncate(n10);
                    m11 = @truncate(n11);
                    even = !even;
                    steps += 1;
                }

                if (steps > 0) {
                    const mat = LehmerMatrix{ .m00 = m00, .m01 = m01, .m10 = m10, .m11 = m11, .even = even, .steps = steps };
                    var next_s0: SignedBuf = undefined;
                    var next_s1: SignedBuf = undefined;
                    if (s0.len > 0 and s1.len > 0 and s0.neg != s1.neg) {
                        const updated = applyLehmerOppositeSigned(s2_storage, s3_storage, s0, s1, mat);
                        next_s0 = updated.r0;
                        next_s1 = updated.r1;
                    } else {
                        var t0a_len: usize = 0;
                        var t0a_neg = false;
                        var t0b_len: usize = 0;
                        var t0b_neg = false;
                        mulScalar1Signed(t1_buf, s0, mat.m00, !mat.even, &t0a_len, &t0a_neg);
                        mulScalar1Signed(t2_buf, s1, mat.m01, mat.even, &t0b_len, &t0b_neg);
                        next_s0 = addSignedMag(s2_storage, t1_buf[0..t0a_len], t0a_neg, t2_buf[0..t0b_len], t0b_neg);

                        var t1a_len: usize = 0;
                        var t1a_neg = false;
                        var t1b_len: usize = 0;
                        var t1b_neg = false;
                        mulScalar1Signed(t1_buf, s0, mat.m10, mat.even, &t1a_len, &t1a_neg);
                        mulScalar1Signed(t2_buf, s1, mat.m11, !mat.even, &t1b_len, &t1b_neg);
                        next_s1 = addSignedMag(s3_storage, t1_buf[0..t1a_len], t1a_neg, t2_buf[0..t1b_len], t1b_neg);
                    }
                    const old_s0 = s0.limbs;
                    const old_s1 = s1.limbs;
                    s0 = next_s0;
                    s1 = next_s1;
                    s2_storage = old_s0;
                    s3_storage = old_s1;
                } else {
                    // Single large quotient q >= 2^63
                    const q128 = u_cur / v_cur;
                    const r_val = u_cur - q128 * v_cur;
                    u_cur = v_cur;
                    v_cur = r_val;
                    q_buf[0] = @truncate(q128);
                    const q_hi: Limb = @truncate(q128 >> 64);
                    const qn: usize = if (q_hi != 0) blk: {
                        q_buf[1] = q_hi;
                        break :blk 2;
                    } else 1;
                    var p_len: usize = 0;
                    if (s1.len > 0) {
                        p_len = try mulMulti(allocator, prod_buf, q_buf[0..qn], s1.limbs[0..s1.len]);
                    }
                    const next_s = addSignedMag(s2_storage, s0.limbs[0..s0.len], s0.neg, prod_buf[0..p_len], !s1.neg);
                    s2_storage = s0.limbs;
                    s0 = s1;
                    s1 = next_s;
                }
            }

            gp[0] = @truncate(u_cur);
            const g_hi: Limb = @truncate(u_cur >> 64);
            const g_len: usize = if (g_hi != 0) blk: {
                gp[1] = g_hi;
                break :blk 2;
            } else 1;
            if (s0.len > 0) {
                @memcpy(sp[0..s0.len], s0.limbs[0..s0.len]);
            }
            const slen: Size = @intCast(s0.len);
            sn_out.* = if (s0.neg) -slen else slen;
            return g_len;
        }

        // Half-GCD outer step when both remainders are large and balanced
        if (r0.len >= thresholds.gcd_half_min and
            r1.len > r0.len / 2 and
            cmpMag(r0, r1) != .lt)
        {
            const p = r0.len / 2;
            const mat_cap = (r0.len - p) + 4;
            const cand_cap = @max(r0.len, s_cap) + mat_cap + 4;
            const mb = if (hgcd_mem) |m| m else blk: {
                const init_p = un / 2;
                const init_mcap = (un - init_p) + 4;
                const init_ccap = @max(un, s_cap) + init_mcap + 4;
                const s = try sc_m.slice(6 * init_mcap + 5 * init_ccap);
                hgcd_mem = s;
                break :blk s;
            };
            var moff: usize = 0;
            var mat: Mat2x2 = undefined;
            for (0..2) |r| {
                for (0..2) |col| {
                    mat.m[r][col] = .{ .limbs = mb[moff .. moff + mat_cap], .len = 0, .neg = false };
                    moff += mat_cap;
                }
            }
            const hi_u = mb[moff .. moff + mat_cap];
            moff += mat_cap;
            const hi_v = mb[moff .. moff + mat_cap];
            moff += mat_cap;
            const ru_tmp = mb[moff .. moff + cand_cap];
            moff += cand_cap;
            const rv_tmp = mb[moff .. moff + cand_cap];
            moff += cand_cap;
            const mp1 = mb[moff .. moff + cand_cap];
            moff += cand_cap;
            const mp2 = mb[moff .. moff + cand_cap];
            moff += cand_cap;
            const lo_tmp = mb[moff .. moff + cand_cap];

            if (try hgcdStep(allocator, r0[p..r0.len], r1[p..r1.len], hi_u, hi_v, &mat, mat_cap)) |hi_lens| {
                const ru = try adjustWithLowHalf(allocator, ru_tmp, p, hi_u[0..hi_lens.u_len], mat.m[0][0], r0[0..p], mat.m[0][1], r1[0..p], mp1, mp2, lo_tmp);
                const rv = try adjustWithLowHalf(allocator, rv_tmp, p, hi_v[0..hi_lens.v_len], mat.m[1][0], r0[0..p], mat.m[1][1], r1[0..p], mp1, mp2, lo_tmp);
                // Accept any exact non-negative reducing step (swapping rows when ru < rv so
                // r0 >= r1 and opposite cofactor signs are preserved without discarding HGCD work).
                if (!ru.neg and !rv.neg and ru.len > 0) {
                    const u_ge_v = cmpMag(ru_tmp[0..ru.len], rv_tmp[0..rv.len]) != .lt;
                    const max_new = @max(ru.len, rv.len);
                    const max_slice = if (u_ge_v) ru_tmp[0..ru.len] else rv_tmp[0..rv.len];
                    if (max_new < r0.len or (max_new == r0.len and cmpMag(max_slice, r0) == .lt)) {
                        const next_s0 = try linearCombSigned(allocator, s2_storage, mat.m[0][0], s0, mat.m[0][1], s1, mp1, mp2);
                        const next_s1 = try linearCombSigned(allocator, s3_storage, mat.m[1][0], s0, mat.m[1][1], s1, mp1, mp2);
                        const old_s0 = s0.limbs;
                        const old_s1 = s1.limbs;
                        if (u_ge_v) {
                            @memcpy(r0_storage[0..ru.len], ru_tmp[0..ru.len]);
                            if (rv.len > 0) @memcpy(r1_storage[0..rv.len], rv_tmp[0..rv.len]);
                            r0 = r0_storage[0..ru.len];
                            r1 = r1_storage[0..rv.len];
                            s0 = next_s0;
                            s1 = next_s1;
                        } else {
                            @memcpy(r0_storage[0..rv.len], rv_tmp[0..rv.len]);
                            @memcpy(r1_storage[0..ru.len], ru_tmp[0..ru.len]);
                            r0 = r0_storage[0..rv.len];
                            r1 = r1_storage[0..ru.len];
                            s0 = next_s1;
                            s1 = next_s0;
                        }
                        s2_storage = old_s0;
                        s3_storage = old_s1;
                        continue;
                    }
                }
            }
        }

        // Sub-cofactor tail split: when remainders have dropped below gcd_half_min while
        // the accumulated Bezout cofactors (s0, s1) are much larger than r0, finish (r0, r1)
        // in isolation (cheap O(r0.len^2) with small cofactors), recover exact
        // b = (g - a * r0) / r1 via bdivQ, and combine s_final = a * s0 + b * s1 in two
        // sub-quadratic multiplications instead of O(r0.len * s0.len) Lehmer updates.
        if (r0.len < thresholds.gcd_half_min and
            r0.len >= 24 and
            s0.len >= r0.len and
            cmpMag(r0, r1) != .lt)
        {
            const sub_n = r0.len;
            const sub_s_cap = r1.len + 2;
            const prod_ar_cap = sub_s_cap + sub_n + 2;
            const b_cap = sub_n + 4;
            const comb_cap = @max(sub_s_cap, b_cap) + @max(s0.len, s1.len) + 4;

            var tail_sc: memory.ScratchBuffer(512) = .init(allocator);
            defer tail_sc.deinit();
            const tmem = try tail_sc.slice(sub_n + r1.len + sub_n + sub_s_cap + 2 * prod_ar_cap + b_cap + 3 * comb_cap);
            var toff: usize = 0;
            const sub_u = tmem[toff .. toff + sub_n];
            toff += sub_n;
            const sub_v = tmem[toff .. toff + r1.len];
            toff += r1.len;
            const sub_g = tmem[toff .. toff + sub_n];
            toff += sub_n;
            const sub_a = tmem[toff .. toff + sub_s_cap];
            toff += sub_s_cap;
            const ar_prod = tmem[toff .. toff + prod_ar_cap];
            toff += prod_ar_cap;
            const num_buf = tmem[toff .. toff + prod_ar_cap];
            toff += prod_ar_cap;
            const b_buf = tmem[toff .. toff + b_cap];
            toff += b_cap;
            const comb_out = tmem[toff .. toff + comb_cap];
            toff += comb_cap;
            const comb_p1 = tmem[toff .. toff + comb_cap];
            toff += comb_cap;
            const comb_p2 = tmem[toff .. toff + comb_cap];

            @memcpy(sub_u, r0);
            @memcpy(sub_v, r1);
            var sub_an: Size = 0;
            const g_len = try extendedGcdFast(allocator, sub_g.ptr, sub_a.ptr, &sub_an, sub_u, sub_v);
            const a_neg = sub_an < 0;
            const a_len: usize = @intCast(if (a_neg) -sub_an else sub_an);
            const a_signed = SignedBuf{ .limbs = sub_a, .len = a_len, .neg = a_neg };

            var ar_len: usize = 0;
            if (a_len > 0) {
                ar_len = try mulMulti(allocator, ar_prod, sub_a[0..a_len], r0);
            }
            const num = addSignedMag(num_buf, sub_g[0..g_len], false, ar_prod[0..ar_len], !a_neg);
            var b_len: usize = 0;
            var b_neg = false;
            if (num.len > 0) {
                b_len = try div.exactDivQuotient(allocator, b_buf, num.limbs[0..num.len], r1);
                b_neg = num.neg;
            }
            const b_signed = SignedBuf{ .limbs = b_buf, .len = b_len, .neg = b_neg };

            const s_final = try linearCombSigned(allocator, comb_out, a_signed, s0, b_signed, s1, comb_p1, comb_p2);
            std.debug.assert(s_final.len <= (if (want_second) un else vn) + 1);

            @memcpy(gp[0..g_len], sub_g[0..g_len]);
            if (s_final.len > 0) {
                @memcpy(sp[0..s_final.len], s_final.limbs[0..s_final.len]);
            }
            const slen: Size = @intCast(s_final.len);
            sn_out.* = if (s_final.neg) -slen else slen;
            return g_len;
        }

        // 128-bit double-word Lehmer step (zero-copy swap for r0/r1 and fused opposite-sign s0/s1)
        if (r0.len >= thresholds.gcd_lehmer_min and
            r1.len >= 2 and
            r0.len >= r1.len and
            r0.len - r1.len <= 1 and
            cmpMag(r0, r1) != .lt)
        {
            const mat = computeLehmerStep(r0, r1);
            if (mat.steps > 0) {
                const next_uv = applyLehmerUV(r2_storage, r3_storage, r0, r1, mat);

                var next_s0: SignedBuf = undefined;
                var next_s1: SignedBuf = undefined;
                if (s0.len > 0 and s1.len > 0 and s0.neg != s1.neg) {
                    const updated = applyLehmerOppositeSigned(s2_storage, s3_storage, s0, s1, mat);
                    next_s0 = updated.r0;
                    next_s1 = updated.r1;
                } else {
                    var t0a_len: usize = 0;
                    var t0a_neg = false;
                    var t0b_len: usize = 0;
                    var t0b_neg = false;
                    mulScalar1Signed(t1_buf, s0, mat.m00, !mat.even, &t0a_len, &t0a_neg);
                    mulScalar1Signed(t2_buf, s1, mat.m01, mat.even, &t0b_len, &t0b_neg);
                    next_s0 = addSignedMag(s2_storage, t1_buf[0..t0a_len], t0a_neg, t2_buf[0..t0b_len], t0b_neg);

                    var t1a_len: usize = 0;
                    var t1a_neg = false;
                    var t1b_len: usize = 0;
                    var t1b_neg = false;
                    mulScalar1Signed(t1_buf, s0, mat.m10, mat.even, &t1a_len, &t1a_neg);
                    mulScalar1Signed(t2_buf, s1, mat.m11, !mat.even, &t1b_len, &t1b_neg);
                    next_s1 = addSignedMag(s3_storage, t1_buf[0..t1a_len], t1a_neg, t2_buf[0..t1b_len], t1b_neg);
                }

                const old_r0_s = r0_storage;
                const old_r1_s = r1_storage;
                r0_storage = r2_storage;
                r1_storage = r3_storage;
                r2_storage = old_r0_s;
                r3_storage = old_r1_s;
                r0 = r0_storage[0..next_uv.u_len];
                r1 = r1_storage[0..next_uv.v_len];

                const old_s0 = s0.limbs;
                const old_s1 = s1.limbs;
                s0 = next_s0;
                s1 = next_s1;
                s2_storage = old_s0;
                s3_storage = old_s1;
                continue;
            }
        }

        // Standard quotient step (used when q is large or operands < threshold)
        var qn: usize = 0;
        var rn: usize = 0;
        if (cmpMag(r0, r1) == .lt) {
            qn = 0;
            @memcpy(r2_storage[0..r0.len], r0);
            rn = r0.len;
        } else {
            const q_raw_len = r0.len - r1.len + 1;
            try div.divRem(allocator, q_buf.ptr, r2_storage.ptr, 0, r0, r1);
            qn = normalizeLen(q_buf[0..q_raw_len]);
            rn = normalizeLen(r2_storage[0..r1.len]);
        }

        var p_len: usize = 0;
        if (qn > 0 and s1.len > 0) {
            p_len = try mulMulti(allocator, prod_buf, q_buf[0..qn], s1.limbs[0..s1.len]);
        }

        const next_s = addSignedMag(s2_storage, s0.limbs[0..s0.len], s0.neg, prod_buf[0..p_len], !s1.neg);
        s2_storage = s0.limbs;
        s0 = s1;
        s1 = next_s;

        // Rotate r0 <- r1, r1 <- r2[0..rn] by pointer swap (no copy!)
        const old_r0_s = r0_storage;
        r0_storage = r1_storage;
        r1_storage = r2_storage;
        r2_storage = old_r0_s;
        r0 = r0_storage[0..r1.len];
        r1 = r1_storage[0..rn];
    }

    @memcpy(gp[0..r0.len], r0);
    if (s0.len > 0) {
        @memcpy(sp[0..s0.len], s0.limbs[0..s0.len]);
    }
    const slen: Size = @intCast(s0.len);
    sn_out.* = if (s0.neg) -slen else slen;
    return r0.len;
}

test "Lehmer and HGCD match Euclidean division GCD and gcdext Bezout" {
    // Fibonacci pairs (worst-case Euclidean quotients = all 1s, > gcd_half_min)
    var f0: [200]Limb = undefined;
    var f1: [200]Limb = undefined;
    @memset(&f0, 0);
    @memset(&f1, 0);
    f0[0] = 1;
    f1[0] = 1;
    var len0: usize = 1;
    var len1: usize = 1;
    var tmp: [200]Limb = undefined;
    for (0..12000) |_| {
        const c = add_sub.add(tmp[0..len1], f1[0..len1], f0[0..len0]);
        var new_len = len1;
        if (c != 0) {
            tmp[new_len] = c;
            new_len += 1;
        }
        if (new_len > 150) break;
        @memcpy(f0[0..len1], f1[0..len1]);
        len0 = len1;
        @memcpy(f1[0..new_len], tmp[0..new_len]);
        len1 = new_len;
    }

    var u_gcd: [200]Limb = undefined;
    var v_gcd: [200]Limb = undefined;
    @memcpy(u_gcd[0..len1], f1[0..len1]);
    @memcpy(v_gcd[0..len0], f0[0..len0]);
    var g_out: [200]Limb = undefined;
    const gn = try gcdFast(std.testing.allocator, &g_out, u_gcd[0..len1], v_gcd[0..len0]);
    try std.testing.expectEqual(@as(usize, 1), gn);
    try std.testing.expectEqual(@as(Limb, 1), g_out[0]);

    // Verify gcdext on both medium (25 limbs, Lehmer) and large (160 limbs, 2-call HGCD) inputs
    var prng = std.Random.DefaultPrng.init(0x987654321abcdef0);
    const rnd = prng.random();
    inline for (.{ 25, 160 }) |n| {
        var u_orig: [n]Limb = undefined;
        var v_orig: [n]Limb = undefined;
        var common: [8]Limb = undefined;
        for (&common) |*c| c.* = rnd.int(Limb);
        common[7] |= 1;
        var a_fac: [n - 8]Limb = undefined;
        var b_fac: [n - 8]Limb = undefined;
        for (&a_fac) |*x| x.* = rnd.int(Limb);
        for (&b_fac) |*x| x.* = rnd.int(Limb);
        a_fac[a_fac.len - 1] |= 1;
        b_fac[b_fac.len - 1] |= 1;
        _ = try mul.mul(std.testing.allocator, &u_orig, &a_fac, &common);
        _ = try mul.mul(std.testing.allocator, &v_orig, &b_fac, &common);
        u_orig[n - 1] |= (@as(Limb, 1) << 62);
        v_orig[n - 1] = 1;

        var u_work = u_orig;
        var v_work = v_orig;
        var ge: [n]Limb = undefined;
        var se: [n + 4]Limb = undefined;
        var sn: Size = 0;
        const gne = try extendedGcdFast(std.testing.allocator, &ge, &se, &sn, &u_work, &v_work);

        var u_work2 = u_orig;
        var v_work2 = v_orig;
        var gf: [n]Limb = undefined;
        const gnf = try gcdFast(std.testing.allocator, &gf, &u_work2, &v_work2);
        try std.testing.expectEqual(gne, gnf);
        try std.testing.expectEqualSlices(Limb, ge[0..gne], gf[0..gnf]);

        // Verify Bezout: u_orig * se == ge (mod v_orig)
        const slen: usize = @intCast(if (sn < 0) -sn else sn);
        var us: [2 * n + 4]Limb = undefined;
        @memset(&us, 0);
        if (slen > 0) {
            if (n >= slen) {
                _ = try mul.mul(std.testing.allocator, us[0 .. n + slen], &u_orig, se[0..slen]);
            } else {
                _ = try mul.mul(std.testing.allocator, us[0 .. n + slen], se[0..slen], &u_orig);
            }
        }
        var qtmp: [2 * n + 4]Limb = undefined;
        var rem: [n]Limb = undefined;
        try div.divRem(std.testing.allocator, &qtmp, &rem, 0, us[0 .. n + slen], &v_orig);
        if (sn >= 0) {
            try std.testing.expectEqualSlices(Limb, ge[0..gne], rem[0..gne]);
            for (gne..n) |i| try std.testing.expectEqual(@as(Limb, 0), rem[i]);
        } else {
            var diff: [n]Limb = undefined;
            _ = add_sub.subEqual(&diff, &v_orig, &rem);
            try std.testing.expectEqualSlices(Limb, ge[0..gne], diff[0..gne]);
            for (gne..n) |i| try std.testing.expectEqual(@as(Limb, 0), diff[i]);
        }
    }
}

/// Textbook naive Euclidean Jacobi oracle for verifying `jacobiFast` across Lehmer & HGCD tiers.
fn naiveJacobiOracle(allocator: memory.Allocator, a_in: []const Limb, b_in: []const Limb) !c_int {
    const cap = @max(a_in.len, b_in.len) + 2;
    const a_buf = try allocator.alloc(Limb, cap);
    defer allocator.free(a_buf);
    const b_buf = try allocator.alloc(Limb, cap);
    defer allocator.free(b_buf);
    const q_buf = try allocator.alloc(Limb, cap);
    defer allocator.free(q_buf);
    const r_buf = try allocator.alloc(Limb, cap);
    defer allocator.free(r_buf);

    @memcpy(a_buf[0..a_in.len], a_in);
    @memcpy(b_buf[0..b_in.len], b_in);
    var an = a_in.len;
    var bn = b_in.len;
    var k: c_int = 1;

    while (an > 0) {
        // Strip trailing zeros from a
        var tz: usize = 0;
        while (tz < an and a_buf[tz] == 0) tz += 1;
        const bit_tz: u6 = @intCast(@ctz(a_buf[tz]));
        const total_tz = tz * 64 + bit_tz;
        if (total_tz > 0) {
            // Shift a right by total_tz bits
            if (tz > 0) {
                for (0 .. an - tz) |i| a_buf[i] = a_buf[i + tz];
                an -= tz;
            }
            if (bit_tz > 0) {
                const lsh: u6 = @intCast(64 - @as(u7, bit_tz));
                for (0 .. an - 1) |i| {
                    a_buf[i] = (a_buf[i] >> bit_tz) | (a_buf[i + 1] << lsh);
                }
                a_buf[an - 1] >>= bit_tz;
                an = normalizeLen(a_buf[0..an]);
            }
            if ((total_tz & 1) == 1) {
                const b8: u3 = @truncate(b_buf[0]);
                if (b8 == 3 or b8 == 5) k = -k;
            }
        }
        if ((a_buf[0] & 3) == 3 and (b_buf[0] & 3) == 3) k = -k;
        // Swap a and b, then a = a mod b
        const tmp_n = an;
        an = bn;
        bn = tmp_n;
        for (0..@max(an, bn)) |i| {
            const t = a_buf[i];
            a_buf[i] = b_buf[i];
            b_buf[i] = t;
        }
        if (an >= bn) {
            try div.divRem(allocator, q_buf.ptr, r_buf.ptr, 0, a_buf[0..an], b_buf[0..bn]);
            an = normalizeLen(r_buf[0..bn]);
            if (an > 0) @memcpy(a_buf[0..an], r_buf[0..an]);
        }
    }
    return if (bn == 1 and b_buf[0] == 1) k else 0;
}

test "jacobiFast matches naive Euclidean Jacobi across small, Lehmer, and HGCD sizes" {
    var prng = std.Random.DefaultPrng.init(0xdeadbeef12345678);
    const rnd = prng.random();

    // Small, medium (Lehmer), and large (multi-level HGCD) random pairs (even/odd a, all mod-8 residues)
    inline for (.{ 1, 2, 3, 12, 40, 210 }) |n| {
        for (0..8) |trial| {
            var a: [n]Limb = undefined;
            var b: [n]Limb = undefined;
            for (&a) |*w| w.* = rnd.int(Limb);
            for (&b) |*w| w.* = rnd.int(Limb);
            a[n - 1] |= 1;
            b[n - 1] |= 1;
            b[0] |= 1;
            // Force even numerators on half the trials, including 2*odd, 4*odd, 8*odd
            if (trial % 4 == 1) a[0] = (a[0] & ~@as(Limb, 7)) | 2;
            if (trial % 4 == 2) a[0] = (a[0] & ~@as(Limb, 7)) | 4;
            if (trial % 4 == 3) a[0] = (a[0] & ~@as(Limb, 7)) | 0;

            const fast = try jacobiFast(std.testing.allocator, &a, &b);
            const ref = try naiveJacobiOracle(std.testing.allocator, &a, &b);
            try std.testing.expectEqual(ref, fast);
        }
    }

    // Shared-factor (non-coprime -> 0) at HGCD size
    {
        var fac: [6]Limb = undefined;
        var p: [200]Limb = undefined;
        var q: [200]Limb = undefined;
        for (&fac) |*w| w.* = rnd.int(Limb);
        fac[0] |= 1;
        fac[5] |= 1;
        for (&p) |*w| w.* = rnd.int(Limb);
        for (&q) |*w| w.* = rnd.int(Limb);
        p[199] |= 1;
        q[199] |= 1;
        q[0] |= 1;
        var a: [206]Limb = undefined;
        var b: [206]Limb = undefined;
        _ = try mul.mul(std.testing.allocator, &a, &p, &fac);
        _ = try mul.mul(std.testing.allocator, &b, &q, &fac);
        const an = normalizeLen(&a);
        const bn = normalizeLen(&b);
        try std.testing.expectEqual(@as(c_int, 0), try jacobiFast(std.testing.allocator, a[0..an], b[0..bn]));
    }

    // Fibonacci worst-case pair above gcd_half_min
    {
        var f0: [220]Limb = undefined;
        var f1: [220]Limb = undefined;
        var tmp: [220]Limb = undefined;
        @memset(&f0, 0);
        @memset(&f1, 0);
        f0[0] = 1;
        f1[0] = 1;
        var l0: usize = 1;
        var l1: usize = 1;
        for (0..20000) |_| {
            const c = add_sub.add(tmp[0..l1], f1[0..l1], f0[0..l0]);
            var nl = l1;
            if (c != 0) {
                tmp[nl] = c;
                nl += 1;
            }
            if (nl > 190 and (f1[0] & 1) == 1) break;
            @memcpy(f0[0..l1], f1[0..l1]);
            l0 = l1;
            @memcpy(f1[0..nl], tmp[0..nl]);
            l1 = nl;
        }
        try std.testing.expect((f1[0] & 1) == 1 and l1 > 180);
        const fast = try jacobiFast(std.testing.allocator, f0[0..l0], f1[0..l1]);
        const ref = try naiveJacobiOracle(std.testing.allocator, f0[0..l0], f1[0..l1]);
        try std.testing.expectEqual(ref, fast);
    }
}

test "jacobi128Odd and jacobiFast with gcd > 2^64 congruent to 1 mod 2^64" {
    const alloc = std.testing.allocator;
    const g1: u128 = (@as(u128, 1) << 127) | 1;
    try std.testing.expectEqual(@as(c_int, 0), jacobi128Odd(g1, g1, false));
    try std.testing.expectEqual(@as(c_int, 0), jacobi128Odd(0, g1, false));
    try std.testing.expectEqual(@as(c_int, 1), jacobi128Odd(0, 1, false));
    try std.testing.expectEqual(@as(c_int, -1), jacobi128Odd(0, 1, true));
    try std.testing.expectEqual(
        @as(c_int, 0),
        try jacobiFast(alloc, &.{ 1, @as(Limb, 1) << 63 }, &.{ 1, @as(Limb, 1) << 63 }),
    );

    const g2: u128 = (@as(u128, 1) << 64) | 1;
    try std.testing.expectEqual(@as(c_int, 0), jacobi128Odd(g2, g2, false));
    try std.testing.expectEqual(@as(c_int, 0), jacobi128Odd(3 * g2, 5 * g2, false));
    try std.testing.expectEqual(@as(c_int, 0), jacobi128Odd(3 * g2, 5 * g2, true));
    try std.testing.expectEqual(@as(c_int, 0), try jacobiFast(alloc, &.{ 3, 3 }, &.{ 5, 5 }));
}

test "regression: jacobiFast matches naiveJacobiOracle on fuzzer counterexample" {
    const alloc = std.testing.allocator;
    var a: [160]Limb = undefined;
    var b: [160]Limb = undefined;
    var c: [32]Limb = undefined;
    @memset(&a, 0);
    a[40] = 0x191eb43cd668aec1;
    a[41] = 0x637463840f3ed940;
    a[42] = 0xe3f4bb0e8ae88a68;
    a[43] = 0xae605acd1c79c689;
    a[159] = 1;
    @memset(&b, 0);
    b[0] = 1;
    b[159] = 1;
    @memset(&c, std.math.maxInt(Limb));

    var ac: [192]Limb = undefined;
    _ = try mul.mul(alloc, &ac, &a, &c);
    const ac_len = normalizeLen(&ac);
    const fast = try jacobiFast(alloc, ac[0..ac_len], &b);
    const ref = try naiveJacobiOracle(alloc, ac[0..ac_len], &b);
    try std.testing.expectEqual(ref, fast);

    // Direct jacobi128Odd checks when common divisor exceeds 64 bits with low 64 bits == 1
    try std.testing.expectEqual(@as(c_int, 0), jacobi128Odd(0, (@as(u128, 1) << 64) | 1, false));
    try std.testing.expectEqual(@as(c_int, 0), jacobi128Odd((@as(u128, 3) << 64) | 3, (@as(u128, 1) << 64) | 1, false));
}

test "JACOBI_STEP_LUT matches exact integer Jacobi symbol across all 1024 transitions" {
    // Exhaustively test every valid (u_m8, v_m8, den_is_v, q_m8) transition on concrete odd-denominator
    // integers so any sign/state bug in JACOBI_STEP_LUT is caught against direct jacobi128Odd.
    for (0..128) |s7| {
        const den_is_v = (s7 >> 6) != 0;
        const u8_val: u64 = (s7 >> 3) & 7;
        const v8_val: u64 = s7 & 7;
        // Require the active denominator to be odd (invariant of JacobiState).
        if (den_is_v and (v8_val & 1) == 0) continue;
        if (!den_is_v and (u8_val & 1) == 0) continue;
        // Choose concrete u > q*v + 16 with u == u8_val (mod 8), v == v8_val (mod 8)
        const v_val: u64 = 16 + v8_val;
        for (0..8) |q_idx| {
            const q_val: u64 = 8 + q_idx;
            const r_m8: u64 = (u8_val + 64 - ((q_idx * v8_val) & 7)) & 7;
            const r_val: u64 = 16 + r_m8;
            const u_val: u64 = q_val * v_val + r_val;
            try std.testing.expectEqual(u8_val, u_val & 7);
            try std.testing.expectEqual(v8_val, v_val & 7);
            try std.testing.expectEqual(r_m8, r_val & 7);

            const before = if (den_is_v) jacobi128Odd(u_val, v_val, false) else jacobi128Odd(v_val, u_val, false);
            var st = JacobiState.init(u_val, v_val, den_is_v);
            st.step(@truncate(q_val));
            try std.testing.expectEqual(@as(u8, @truncate(v_val & 7)), (st.bits >> 3) & 7);
            try std.testing.expectEqual(@as(u8, @truncate(r_val & 7)), st.bits & 7);

            // Compute exact Jacobi after step (v_val, r_val) using st.denIsV() and st.isNeg()
            const after: c_int = if (st.denIsV())
                jacobi128Odd(v_val, r_val, st.isNeg())
            else blk: {
                // Only valid when new denominator v_val is odd
                if ((v_val & 1) == 0) continue;
                break :blk jacobi128Odd(r_val, v_val, st.isNeg());
            };
            // When den_is_v becomes true on even v_val, r_val must be odd (since u_val was odd & v_val even)
            try std.testing.expectEqual(before, after);
        }
    }
    // Also verify swap preserves (a/b) representation and flips denIsV
    var sw = JacobiState.init(11, 13, true);
    sw.swap();
    try std.testing.expect(!sw.denIsV());
    try std.testing.expectEqual(@as(u8, 5), (sw.bits >> 3) & 7);
    try std.testing.expectEqual(@as(u8, 3), sw.bits & 7);
}

test "extendedGcdSecondCofactor satisfies t*v == g (mod u) across Lehmer and HGCD tiers" {
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7711aa22bb33cc44);
    const rnd = prng.random();
    const hgcd_n: usize = thresholds.gcd_half_min + 20;
    const sizes = [_][2]usize{
        .{ 4, 4 },
        .{ 4, 2 },
        .{ 25, 24 },
        .{ hgcd_n, hgcd_n },
        .{ hgcd_n + 5, hgcd_n - 3 },
    };
    for (sizes) |sz| {
        const un = sz[0];
        const vn = sz[1];
        const u = try alloc.alloc(Limb, un);
        defer alloc.free(u);
        const v = try alloc.alloc(Limb, vn);
        defer alloc.free(v);
        const u_orig = try alloc.alloc(Limb, un);
        defer alloc.free(u_orig);
        const v_orig = try alloc.alloc(Limb, vn);
        defer alloc.free(v_orig);
        const g = try alloc.alloc(Limb, un);
        defer alloc.free(g);
        const t = try alloc.alloc(Limb, un + 2);
        defer alloc.free(t);

        for (u) |*x| x.* = rnd.int(Limb);
        for (v) |*x| x.* = rnd.int(Limb);
        u[un - 1] |= 1;
        v[vn - 1] |= 1;
        if (un == vn and cmpMag(u, v) == .lt) {
            for (0..un) |i| std.mem.swap(Limb, &u[i], &v[i]);
        }
        @memcpy(u_orig, u);
        @memcpy(v_orig, v);

        var tn: Size = 0;
        const g_len = try extendedGcdSecondCofactor(alloc, g.ptr, t.ptr, &tn, u, v);
        try std.testing.expect(g_len >= 1);
        const t_neg = tn < 0;
        const t_len: usize = @intCast(if (t_neg) -tn else tn);
        try std.testing.expect(t_len <= un + 1);

        // Verify t * v_orig == g (mod u_orig): compute |t| * v_orig mod u_orig
        const prod = try alloc.alloc(Limb, t_len + vn + 1);
        defer alloc.free(prod);
        const p_len = if (t_len > 0) try mulMulti(alloc, prod, t[0..t_len], v_orig) else 0;
        const rem = try alloc.alloc(Limb, un);
        defer alloc.free(rem);
        const q_tmp = try alloc.alloc(Limb, @max(p_len, un) + 1);
        defer alloc.free(q_tmp);
        var r_len: usize = 0;
        if (p_len >= un) {
            try div.divRem(alloc, q_tmp.ptr, rem.ptr, 0, prod[0..p_len], u_orig);
            r_len = normalizeLen(rem[0..un]);
        } else if (p_len > 0) {
            @memcpy(rem[0..p_len], prod[0..p_len]);
            r_len = p_len;
        }
        if (t_neg and r_len > 0) {
            // (-|t| * v) mod u = u - rem
            _ = add_sub.sub(rem[0..un], u_orig, rem[0..r_len]);
            r_len = normalizeLen(rem[0..un]);
        }
        // Check r == g (mod u_orig)
        const g_mod_len = if (g_len == un and cmpMag(g[0..g_len], u_orig) == .eq) 0 else g_len;
        try std.testing.expectEqualSlices(Limb, g[0..g_mod_len], rem[0..r_len]);
    }
}

test "extendedGcdFast u128 quotient overestimate near 2^128 - 1 does not overflow" {
    const alloc = std.testing.allocator;
    // Exact counterexample where q_est = q_true + 1 makes q_est * v_cur >= 2^128.
    const cases = [_]struct { u: [2]Limb, v: [2]Limb }{
        .{
            .u = .{ 0xFFFF_FFFF_FFFF_FF61, 0xFFFF_FFFF_FFFF_FFFF },
            .v = .{ 0xFFFF_FFFF_FFFF_FFFF, 0x3333_3333_3FFF_FFFF },
        },
        .{
            .u = .{ 0xFFFF_FFFF_FFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFF },
            .v = .{ 0xFFFF_FFFF_FFFF_FFFF, 0x3333_3333_3FFF_FFFF },
        },
        .{
            .u = .{ 0xFFFF_FFFF_FFFF_FFFE, 0xFFFF_FFFF_FFFF_FFFF },
            .v = .{ 0xFFFF_FFFF_FFFF_FFFD, 0x5555_5555_5FFF_FFFF },
        },
        .{
            .u = .{ 0xFFFF_FFFF_FFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFF },
            .v = .{ 0xFFFF_FFFF_FFFF_FFFB, 0x7FFF_FFFF_FFFF_FFFF },
        },
    };
    for (cases) |tc| {
        const u_val: u128 = (@as(u128, tc.u[1]) << 64) | tc.u[0];
        const v_val: u128 = (@as(u128, tc.v[1]) << 64) | tc.v[0];
        // Reference Euclidean gcd in u128
        var a = u_val;
        var b = v_val;
        while (b != 0) {
            const r = a % b;
            a = b;
            b = r;
        }
        const expected_g = a;

        var g: [2]Limb = undefined;
        var s: [3]Limb = undefined;
        var sn: Size = 0;
        var u_buf = tc.u;
        var v_buf = tc.v;
        const g_len = try extendedGcdFast(alloc, &g, &s, &sn, &u_buf, &v_buf);
        const got_g: u128 = switch (g_len) {
            1 => g[0],
            2 => (@as(u128, g[1]) << 64) | g[0],
            else => unreachable,
        };
        try std.testing.expectEqual(expected_g, got_g);

        // Verify Bezout: s * u == g (mod v)
        const s_abs_len: usize = @intCast(if (sn < 0) -sn else sn);
        const s_abs: u128 = switch (s_abs_len) {
            0 => 0,
            1 => s[0],
            2 => (@as(u128, s[1]) << 64) | s[0],
            else => unreachable,
        };
        var prod_mod: u128 = @intCast((@as(u256, s_abs) * @as(u256, u_val)) % @as(u256, v_val));
        if (sn < 0 and prod_mod != 0) prod_mod = v_val - prod_mod;
        try std.testing.expectEqual(expected_g % v_val, prod_mod);

        // Also check extendedGcdSecondCofactor (used by mpz_invert)
        var t: [3]Limb = undefined;
        var tn: Size = 0;
        const g_len2 = try extendedGcdSecondCofactor(alloc, &g, &t, &tn, &tc.u, &tc.v);
        const got_g2: u128 = switch (g_len2) {
            1 => g[0],
            2 => (@as(u128, g[1]) << 64) | g[0],
            else => unreachable,
        };
        try std.testing.expectEqual(expected_g, got_g2);
        const t_abs_len: usize = @intCast(if (tn < 0) -tn else tn);
        const t_abs: u128 = switch (t_abs_len) {
            0 => 0,
            1 => t[0],
            2 => (@as(u128, t[1]) << 64) | t[0],
            else => unreachable,
        };
        var t_mod: u128 = @intCast((@as(u256, t_abs) * @as(u256, v_val)) % @as(u256, u_val));
        if (tn < 0 and t_mod != 0) t_mod = u_val - t_mod;
        try std.testing.expectEqual(expected_g % u_val, t_mod);
    }
}
