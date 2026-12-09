// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sub-quadratic MPN multiplication and squaring engine.
//!
//! Dispatches across schoolbook basecase -> subtraction-based Karatsuba/Toom-22 ->
//! in-place Bodrato Toom-33 -> in-place even/odd Toom-44 -> Schönhage–Strassen Fermat-ring
//! FFT (`ssa.zig`), plus unbalanced Toom-32/42 and balanced chunking for asymmetric operands
//! (an alternate 2-prime NTT implementation also remains available in `ntt.zig`).
//! Outputs must be disjoint from inputs.
//!
//! References:
//! - A. Karatsuba & Y. Ofman (1962), *Dokl. Akad. Nauk SSSR* 145:293–294.
//! - A. L. Toom (1963), *Soviet Math. Dokl.* 3:714–716; S. A. Cook (1966), PhD thesis.
//! - M. Bodrato (2007), "Towards Optimal Toom-Cook Multiplication for Univariate and
//!   Multivariate Polynomials in Characteristic 2 and 0", *WAIFI 2007*, LNCS 4547, 116–133.
//! - M. Bodrato & A. Zanoni (2007), "Integer and Polynomial Multiplication: Towards Optimal
//!   Toom-Cook Matrices", *ISSAC 2007*, 17–24.
//! - A. Schönhage & V. Strassen (1971), "Schnelle Multiplikation großer Zahlen", *Computing* 7:281–292.
//! - T. Jebelean (1993), "An Algorithm for Exact Division", *J. Symb. Comput.* 15(2):169–180.
//! - R. P. Brent & P. Zimmermann (2010), *Modern Computer Arithmetic*, §1.3, §2.3 & §2.5.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const thresholds = @import("thresholds.zig");
const add_sub = @import("add_sub.zig");
const shift_bit = @import("shift_bit.zig");
const mul = @import("multiplication.zig");
const kernels = @import("kernels.zig");
const div = @import("division.zig");
const ntt = @import("number_theoretic_transform.zig");
const ssa = @import("schonhage_strassen.zig");

const Limb = types.Limb;

// Strips trailing zero limbs to obtain the normalized limb length.
fn normalizeLen(s: []const Limb) usize {
    var len = s.len;
    while (len > 0 and s[len - 1] == 0) {
        len -= 1;
    }
    return len;
}

/// Computes `dst = |x - zero_extend(y)|` and returns true iff `x < zero_extend(y)`.
/// Requires `dst.len == x.len >= y.len`, with `dst` disjoint from `y` and disjoint or equal to `x`.
fn absDiffZext(dst: []Limb, x: []const Limb, y: []const Limb) bool {
    std.debug.assert(dst.len == x.len and x.len >= y.len);
    if (x.len > y.len) {
        for (y.len..x.len) |i| {
            if (x[i] != 0) {
                const b = add_sub.sub(dst, x, y);
                std.debug.assert(b == 0);
                return false;
            }
        }
        @memset(dst[y.len..x.len], 0);
    }
    const cmp_lo = shift_bit.compare(x[0..y.len], y);
    if (cmp_lo >= 0) {
        const b = add_sub.subEqual(dst[0..y.len], x[0..y.len], y);
        std.debug.assert(b == 0);
        return false;
    } else {
        const b = add_sub.subEqual(dst[0..y.len], y, x[0..y.len]);
        std.debug.assert(b == 0);
        return true;
    }
}

/// Add `src` into `dst[0..dst.len]`, asserting no carry escapes `dst`.
fn addInto(dst: []Limb, src: []const Limb) void {
    const slen = normalizeLen(src);
    if (slen == 0) return;
    std.debug.assert(dst.len >= slen);
    const c = add_sub.add(dst, dst, src[0..slen]);
    std.debug.assert(c == 0);
}

/// Karatsuba / Toom-22 multiplication (`n >= 4`): splits `lo = ceil(n/2)`, `hi = n - lo <= lo`
/// and uses the subtractive identity `z1 = z0 + z2 - (a0 - a1)*(b0 - b1) = z0 + z2 +/- |da|*|db|`
/// so differences stay strictly `< B^lo` with no carry limb.
pub fn mulToom22(allocator: memory.Allocator, rp: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    const n = a.len;
    std.debug.assert(n >= 4 and b.len == n and rp.len == 2 * n);

    const lo = (n + 1) / 2;
    const hi = n - lo;
    const a0 = a[0..lo];
    const a1 = a[lo..n];
    const b0 = b[0..lo];
    const b1 = b[lo..n];

    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    // da[lo], db[lo], vm1[2*lo], z1[2*lo + 1]
    const total = lo + lo + 2 * lo + (2 * lo + 1);
    const buf = try scratch.slice(total);

    const da = buf[0..lo];
    const db = buf[lo .. 2 * lo];
    const vm1 = buf[2 * lo .. 4 * lo];
    const z1 = buf[4 * lo .. 6 * lo + 1];

    try mulEqualDispatch(allocator, rp[0 .. 2 * lo], a0, b0);
    try mulEqualDispatch(allocator, rp[2 * lo .. 2 * n], a1, b1);

    const sign_a = absDiffZext(da, a0, a1);
    const sign_b = absDiffZext(db, b0, b1);
    try mulEqualDispatch(allocator, vm1, da, db);

    // z0 + z2 < 2*B^(2*lo) fits in z1[0..2*lo+1]; when signs match, z1 = a0*b1 + a1*b0 >= 0
    // (borrow == 0); when signs differ, z1 < 2*B^(lo+hi) <= 2*B^(2*lo) < B^(2*lo+1) (carry == 0).
    const z0 = rp[0 .. 2 * lo];
    const z2 = rp[2 * lo .. 2 * n];
    z1[2 * lo] = add_sub.add(z1[0 .. 2 * lo], z0, z2);
    if (sign_a == sign_b) {
        const borrow = add_sub.sub(z1, z1, vm1);
        std.debug.assert(borrow == 0);
    } else {
        const carry = add_sub.add(z1, z1, vm1);
        std.debug.assert(carry == 0);
    }

    // Also handle any remaining unzeroed bits cleanly via exact addInto
    _ = hi;
    addInto(rp[lo .. 2 * n], z1);
}

/// Karatsuba / Toom-2 squaring (`n >= 4`): `z1 = z0 + z2 - (a0 - a1)^2 = 2*a0*a1 >= 0`.
pub fn squareToom2(allocator: memory.Allocator, rp: []Limb, a: []const Limb) memory.Allocator.Error!void {
    const n = a.len;
    std.debug.assert(n >= 4 and rp.len == 2 * n);

    const lo = (n + 1) / 2;
    const a0 = a[0..lo];
    const a1 = a[lo..n];

    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    const total = lo + 2 * lo + (2 * lo + 1);
    const buf = try scratch.slice(total);

    const da = buf[0..lo];
    const vm1 = buf[lo .. 3 * lo];
    const z1 = buf[3 * lo .. 5 * lo + 1];

    try squareDispatch(allocator, rp[0 .. 2 * lo], a0);
    try squareDispatch(allocator, rp[2 * lo .. 2 * n], a1);

    _ = absDiffZext(da, a0, a1);
    try squareDispatch(allocator, vm1, da);

    const z0 = rp[0 .. 2 * lo];
    const z2 = rp[2 * lo .. 2 * n];
    z1[2 * lo] = add_sub.add(z1[0 .. 2 * lo], z0, z2);
    const borrow = add_sub.sub(z1, z1, vm1);
    std.debug.assert(borrow == 0);

    addInto(rp[lo .. 2 * n], z1);
}

// Sign-magnitude scratch integer backed by a caller-owned slice `buf`.
// Invariant: canonical positive zero (`len == 0` implies `neg == false`).
const SignedNum = struct {
    buf: []Limb,
    len: usize,
    neg: bool,

    fn zero(storage: []Limb) SignedNum {
        return .{ .buf = storage, .len = 0, .neg = false };
    }

    fn setSlice(storage: []Limb, src: []const Limb, neg: bool) SignedNum {
        const l = normalizeLen(src);
        if (l == 0) return zero(storage);
        if (storage.ptr != src.ptr) @memcpy(storage[0..l], src[0..l]);
        return .{ .buf = storage, .len = l, .neg = neg };
    }

    fn sliceConst(self: *const SignedNum) []const Limb {
        return self.buf[0..self.len];
    }

    fn addSigned(out_buf: []Limb, a: *const SignedNum, b: *const SignedNum, b_flip: bool) SignedNum {
        const bn = if (b.len == 0) false else (b.neg != b_flip);
        if (a.len == 0) return setSlice(out_buf, b.sliceConst(), bn);
        if (b.len == 0) return setSlice(out_buf, a.sliceConst(), a.neg);

        const as = a.sliceConst();
        const bs = b.sliceConst();
        if (a.neg == bn) {
            const out_len = if (as.len >= bs.len) blk: {
                const c = add_sub.add(out_buf[0..as.len], as, bs);
                if (c != 0) out_buf[as.len] = c;
                break :blk as.len + @as(usize, @intFromBool(c != 0));
            } else blk: {
                const c = add_sub.add(out_buf[0..bs.len], bs, as);
                if (c != 0) out_buf[bs.len] = c;
                break :blk bs.len + @as(usize, @intFromBool(c != 0));
            };
            return .{ .buf = out_buf, .len = normalizeLen(out_buf[0..out_len]), .neg = a.neg };
        }

        const c = blk: {
            if (as.len < bs.len) break :blk @as(c_int, -1);
            if (as.len > bs.len) break :blk @as(c_int, 1);
            break :blk shift_bit.compare(as, bs);
        };
        if (c == 0) return zero(out_buf);
        if (c > 0) {
            const br = add_sub.sub(out_buf[0..as.len], as, bs);
            std.debug.assert(br == 0);
            const l = normalizeLen(out_buf[0..as.len]);
            return .{ .buf = out_buf, .len = l, .neg = if (l == 0) false else a.neg };
        } else {
            const br = add_sub.sub(out_buf[0..bs.len], bs, as);
            std.debug.assert(br == 0);
            const l = normalizeLen(out_buf[0..bs.len]);
            return .{ .buf = out_buf, .len = l, .neg = if (l == 0) false else bn };
        }
    }

    /// In-place `self = self + b` (when `!sub_b`) or `self = self - b` (when `sub_b`).
    /// Requires `self.buf` to be disjoint from `b.buf` and large enough to hold the result.
    fn addAssign(self: *SignedNum, b: *const SignedNum, sub_b: bool) void {
        const bn = if (sub_b) !b.neg else b.neg;
        if (b.len == 0) {
            if (self.len == 0) self.neg = false;
            return;
        }
        if (self.len == 0) {
            @memcpy(self.buf[0..b.len], b.buf[0..b.len]);
            self.len = b.len;
            self.neg = bn;
            return;
        }
        const as = self.buf[0..self.len];
        const bs = b.buf[0..b.len];
        if (self.neg == bn) {
            if (as.len >= bs.len) {
                const c = add_sub.add(self.buf[0..as.len], as, bs);
                if (c != 0) {
                    self.buf[as.len] = c;
                    self.len = as.len + 1;
                } else {
                    self.len = normalizeLen(self.buf[0..as.len]);
                }
            } else {
                const c = add_sub.add(self.buf[0..bs.len], bs, as);
                if (c != 0) {
                    self.buf[bs.len] = c;
                    self.len = bs.len + 1;
                } else {
                    self.len = normalizeLen(self.buf[0..bs.len]);
                }
            }
            return;
        }
        const c: c_int = blk: {
            if (as.len < bs.len) break :blk -1;
            if (as.len > bs.len) break :blk 1;
            break :blk shift_bit.compare(as, bs);
        };
        if (c == 0) {
            self.len = 0;
            self.neg = false;
            return;
        }
        if (c > 0) {
            const br = add_sub.sub(self.buf[0..as.len], as, bs);
            std.debug.assert(br == 0);
            self.len = normalizeLen(self.buf[0..as.len]);
            if (self.len == 0) self.neg = false;
        } else {
            const br = add_sub.sub(self.buf[0..bs.len], bs, as);
            std.debug.assert(br == 0);
            self.len = normalizeLen(self.buf[0..bs.len]);
            self.neg = if (self.len == 0) false else bn;
        }
    }

    fn shl(self: *SignedNum, bits: u6) void {
        if (self.len == 0 or bits == 0) return;
        const c = shift_bit.shiftLeft(self.buf[0..self.len], self.buf[0..self.len], bits);
        if (c != 0) {
            self.buf[self.len] = c;
            self.len += 1;
        }
    }

    fn shl1(self: *SignedNum) void {
        self.shl(1);
    }

    fn shrExact(self: *SignedNum, bits: u6) void {
        if (self.len == 0 or bits == 0) return;
        const out_bits = shift_bit.shiftRight(self.buf[0..self.len], self.buf[0..self.len], bits);
        std.debug.assert(out_bits == 0);
        self.len = normalizeLen(self.buf[0..self.len]);
        if (self.len == 0) self.neg = false;
    }

    fn shr1Exact(self: *SignedNum) void {
        self.shrExact(1);
    }

    fn divExact3(self: *SignedNum) void {
        if (self.len == 0) return;
        const borrow = div.divExactBy3(self.buf[0..self.len], self.buf[0..self.len]);
        std.debug.assert(borrow == 0);
        self.len = normalizeLen(self.buf[0..self.len]);
        if (self.len == 0) self.neg = false;
    }

    // Jebelean (1993) 2-adic exact division by 15 using inverse 15^(-1) mod 2^64.
    // Since 15 * 0xeeeeeeeeeeeeeeef == 14 * 2^64 + 1, k = floor(15 * q / B) <= 14
    // and borrow = sub[1] + k <= 15 < B without overflow; 15 | self implies final borrow == 0.
    fn divExactOdd(self: *SignedNum, comptime d: Limb) void {
        comptime std.debug.assert((d & 1) == 1);
        const inv: Limb = comptime blk: {
            var x: Limb = d;
            for (0..6) |_| x *%= 2 -% (d *% x);
            std.debug.assert(d *% x == 1);
            break :blk x;
        };
        if (self.len == 0) return;
        var borrow: Limb = 0;
        for (0..self.len) |i| {
            const sub = @subWithOverflow(self.buf[i], borrow);
            const q = sub[0] *% inv;
            self.buf[i] = q;
            const k: Limb = @truncate((@as(types.DoubleLimb, q) * d) >> 64);
            borrow = @as(Limb, sub[1]) + k;
        }
        std.debug.assert(borrow == 0);
        self.len = normalizeLen(self.buf[0..self.len]);
        if (self.len == 0) self.neg = false;
    }

    fn divExact15(self: *SignedNum) void {
        self.divExactOdd(15);
    }

    /// In-place `self = self + mult * b` (if `!sub_b`) or `self = self - mult * b` (if `sub_b`).
    /// Uses a single BMI2-dispatched `addMulLimb`/`subMulLimb` pass whenever sign cannot flip,
    /// falling back to `tmp_buf` (`tmp_buf.len >= b.len + 1`) otherwise.
    fn addMulSmallAssign(self: *SignedNum, b: *const SignedNum, mult: Limb, sub_b: bool, tmp_buf: []Limb) void {
        if (b.len == 0 or mult == 0) {
            if (self.len == 0) self.neg = false;
            return;
        }
        const bn = if (sub_b) !b.neg else b.neg;
        if (self.len == 0) {
            const c = mul.mulLimb(self.buf[0..b.len], b.buf[0..b.len], mult);
            if (c != 0) {
                self.buf[b.len] = c;
                self.len = b.len + 1;
            } else {
                self.len = normalizeLen(self.buf[0..b.len]);
            }
            self.neg = if (self.len == 0) false else bn;
            return;
        }
        if (self.neg == bn and self.len >= b.len) {
            const c = mul.addMulLimb(self.buf[0..b.len], b.buf[0..b.len], mult);
            if (c != 0) {
                if (self.len > b.len) {
                    const c2 = add_sub.addLimb(self.buf[b.len..self.len], self.buf[b.len..self.len], c);
                    if (c2 != 0) {
                        self.buf[self.len] = c2;
                        self.len += 1;
                    }
                } else {
                    self.buf[self.len] = c;
                    self.len += 1;
                }
            }
            return;
        }
        if (self.neg != bn and (self.len > b.len + 1 or
            (self.len == b.len + 1 and self.buf[b.len] >= mult) or
            (self.len == b.len and @as(u128, self.buf[b.len - 1]) >= @as(u128, mult) * (@as(u128, b.buf[b.len - 1]) + 1))))
        {
            const br = mul.subMulLimb(self.buf[0..b.len], b.buf[0..b.len], mult);
            if (br != 0) {
                std.debug.assert(self.len > b.len);
                const br2 = add_sub.subLimb(self.buf[b.len..self.len], self.buf[b.len..self.len], br);
                std.debug.assert(br2 == 0);
            }
            self.len = normalizeLen(self.buf[0..self.len]);
            if (self.len == 0) self.neg = false;
            return;
        }
        const c = mul.mulLimb(tmp_buf[0..b.len], b.buf[0..b.len], mult);
        const tlen = if (c != 0) blk: {
            tmp_buf[b.len] = c;
            break :blk b.len + 1;
        } else normalizeLen(tmp_buf[0..b.len]);
        const tmp_s = SignedNum{ .buf = tmp_buf, .len = tlen, .neg = if (tlen == 0) false else bn };
        self.addAssign(&tmp_s, false);
    }
};

/// Evaluates Toom-3 points in `plen = k + 1` limbs (`|P(.)| < 5*B^k < B^(k+1)`) for
/// `x = [x0(k), x1(k), x2(s)]` (`k = ceil(n/3)`, `1 <= s <= k`): P(1), P(-1), P(-2).
fn toom3Eval(
    x: []const Limb,
    k: usize,
    p1_buf: []Limb,
    pm1_buf: []Limb,
    pm2_buf: []Limb,
    tmp_buf: []Limb,
) struct { p1: SignedNum, pm1: SignedNum, pm2: SignedNum } {
    const x0 = x[0..k];
    const x1 = x[k .. 2 * k];
    const x2 = x[2 * k ..];

    const c = add_sub.add(tmp_buf[0..k], x0, x2);
    tmp_buf[k] = c;
    const p02_len = k + @as(usize, @intFromBool(c != 0));
    const s_p02 = SignedNum{ .buf = tmp_buf, .len = normalizeLen(tmp_buf[0..p02_len]), .neg = false };
    const s_x0 = SignedNum{ .buf = @constCast(x0), .len = normalizeLen(x0), .neg = false };
    const s_x1 = SignedNum{ .buf = @constCast(x1), .len = normalizeLen(x1), .neg = false };
    const s_x2 = SignedNum{ .buf = @constCast(x2), .len = normalizeLen(x2), .neg = false };

    const p1 = SignedNum.addSigned(p1_buf, &s_p02, &s_x1, false);
    const pm1 = SignedNum.addSigned(pm1_buf, &s_p02, &s_x1, true);

    // Bodrato (2007) identity: (P(-1) + x2) * 2 - x0 = 2*(x0 - x1 + 2*x2) - x0 = x0 - 2*x1 + 4*x2 = P(-2).
    var pm2 = SignedNum.addSigned(pm2_buf, &pm1, &s_x2, false);
    pm2.shl1();
    pm2.addAssign(&s_x0, true);
    return .{ .p1 = p1, .pm1 = pm1, .pm2 = pm2 };
}

/// In-place Bodrato (2007) Toom-3 / Toom-42 interpolation over `{0, 1, -1, -2, inf}` into `rp[0..rp_len]`.
/// Let $W(t) = \sum_{i=0}^4 c_i t^i$ with $c_0 = W(0)$ in `rp[0..2*k]` and $c_4 = W(\infty)$ in `rp[4*k..rp_len]`:
///   $r_3 = (W(-2) - W(1))/3 = -c_1 + c_2 - 3c_3 + 5c_4$,
///   $r_1 = (W(1) - W(-1))/2 = c_1 + c_3$,
///   $r_2 = W(-1) - W(0) = -c_1 + c_2 - c_3 + c_4$,
///   $c_3 = (r_2 - r_3)/2 + 2c_4$, $c_2 = r_2 + r_1 - c_4$, $c_1 = r_1 - c_3$.
fn toom3InterpolateAndRecombine(
    rp: []Limb,
    rp_len: usize,
    k: usize,
    w0_s: *const SignedNum,
    w1_in: SignedNum,
    wm1_in: SignedNum,
    wm2_in: SignedNum,
    w4_s: *const SignedNum,
    tmp0_buf: []Limb,
) void {
    var w1 = w1_in;
    var wm1 = wm1_in;
    var wm2 = wm2_in;

    // r3 = (W(-2) - W(1)) / 3 in wm2
    wm2.addAssign(&w1, true);
    wm2.divExact3();

    // r1 = (W(1) - W(-1)) / 2 in tmp0
    var r1 = SignedNum.addSigned(tmp0_buf, &w1, &wm1, true);
    r1.shr1Exact();

    // r2 = W(-1) - W(0) in wm1
    wm1.addAssign(w0_s, true);

    // c3 = (r2 - r3) / 2 + 2 * W(inf) in w1 (reusing dead wm2 for 2*w4)
    w1 = SignedNum.addSigned(w1.buf, &wm1, &wm2, true);
    w1.shr1Exact();
    var two_w4 = SignedNum.setSlice(wm2.buf, w4_s.sliceConst(), w4_s.neg);
    two_w4.shl1();
    w1.addAssign(&two_w4, false);

    // c2 = r2 + r1 - W(inf) in wm1
    wm1.addAssign(&r1, false);
    wm1.addAssign(w4_s, true);

    // c1 = r1 - c3 in r1 (tmp0_buf)
    r1.addAssign(&w1, true);

    std.debug.assert(!r1.neg and !wm1.neg and !w1.neg);

    // rp[0..2*k] already has w0 and rp[4*k..rp_len] already has w4
    @memset(rp[2 * k .. 4 * k], 0);
    if (r1.len > 0) addInto(rp[k..rp_len], r1.sliceConst());
    if (wm1.len > 0) addInto(rp[2 * k .. rp_len], wm1.sliceConst());
    if (w1.len > 0) addInto(rp[3 * k .. rp_len], w1.sliceConst());
}

// Multiplies normalized SignedNums via mulDispatch into dst[0..a.len+b.len].
fn padMulN(allocator: memory.Allocator, dst: []Limb, a: *const SignedNum, b: *const SignedNum) memory.Allocator.Error!usize {
    if (a.len == 0 or b.len == 0) return 0;
    const prod_len = a.len + b.len;
    if (a.len >= b.len) {
        _ = try mulDispatch(allocator, dst[0..prod_len], a.sliceConst(), b.sliceConst());
    } else {
        _ = try mulDispatch(allocator, dst[0..prod_len], b.sliceConst(), a.sliceConst());
    }
    return normalizeLen(dst[0..prod_len]);
}

/// Bodrato (2007) Toom-33 multiplication (`n >= 9`, `b.len == n`, `rp.len == 2*n`).
/// Uses `plen = k + 1` and `wlen = 2*k + 3` (>= 1 limb above `2*plen = 2*k + 2`),
/// overlapping dead evaluation buffers `mem[0..shared_len]` with interpolation scratch `tmp0_buf`.
pub fn mulToom33(allocator: memory.Allocator, rp: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    const n = a.len;
    std.debug.assert(n >= 9 and b.len == n and rp.len == 2 * n);

    const k = (n + 2) / 3;
    const plen = k + 1;
    const wlen = 2 * k + 3;

    var scratch: memory.ScratchBuffer(1024) = .init(allocator);
    defer scratch.deinit();
    // 3 inner product buffers (wlen each) + eval/interp overlap buffer (max(7*plen, wlen))
    const shared_len = @max(7 * plen, wlen);
    const mem = try scratch.slice(shared_len + 3 * wlen);

    var eo: usize = 0;
    const a_p1 = mem[eo .. eo + plen];
    eo += plen;
    const a_pm1 = mem[eo .. eo + plen];
    eo += plen;
    const a_pm2 = mem[eo .. eo + plen];
    eo += plen;
    const b_p1 = mem[eo .. eo + plen];
    eo += plen;
    const b_pm1 = mem[eo .. eo + plen];
    eo += plen;
    const b_pm2 = mem[eo .. eo + plen];
    eo += plen;
    const t_eval = mem[eo .. eo + plen];

    const w1_b = mem[shared_len .. shared_len + wlen];
    const wm1_b = mem[shared_len + wlen .. shared_len + 2 * wlen];
    const wm2_b = mem[shared_len + 2 * wlen .. shared_len + 3 * wlen];

    const ea = toom3Eval(a, k, a_p1, a_pm1, a_pm2, t_eval);
    const eb = toom3Eval(b, k, b_p1, b_pm1, b_pm2, t_eval);

    // Compute w0 and w4 directly into rp[0..2*k] and rp[4*k..2*n]
    try mulEqualDispatch(allocator, rp[0 .. 2 * k], a[0..k], b[0..k]);
    const w0_s = SignedNum{ .buf = rp[0 .. 2 * k], .len = normalizeLen(rp[0 .. 2 * k]), .neg = false };

    try mulEqualDispatch(allocator, rp[4 * k .. 2 * n], a[2 * k .. n], b[2 * k .. n]);
    const w4_s = SignedNum{ .buf = rp[4 * k .. 2 * n], .len = normalizeLen(rp[4 * k .. 2 * n]), .neg = false };

    const w1_len = try padMulN(allocator, w1_b, &ea.p1, &eb.p1);
    const w1_s = SignedNum{ .buf = w1_b, .len = w1_len, .neg = (w1_len != 0) and (ea.p1.neg != eb.p1.neg) };
    const wm1_len = try padMulN(allocator, wm1_b, &ea.pm1, &eb.pm1);
    const wm1_s = SignedNum{ .buf = wm1_b, .len = wm1_len, .neg = (wm1_len != 0) and (ea.pm1.neg != eb.pm1.neg) };
    const wm2_len = try padMulN(allocator, wm2_b, &ea.pm2, &eb.pm2);
    const wm2_s = SignedNum{ .buf = wm2_b, .len = wm2_len, .neg = (wm2_len != 0) and (ea.pm2.neg != eb.pm2.neg) };

    // Eval buffers in mem[0..shared_len] are now dead; reuse mem[0..wlen] as interpolation temp.
    toom3InterpolateAndRecombine(rp, 2 * n, k, &w0_s, w1_s, wm1_s, wm2_s, &w4_s, mem[0..wlen]);
}

/// Bodrato (2007) Toom-3 squaring (`n >= 9`, `rp.len == 2*n`).
pub fn squareToom3(allocator: memory.Allocator, rp: []Limb, a: []const Limb) memory.Allocator.Error!void {
    const n = a.len;
    std.debug.assert(n >= 9 and rp.len == 2 * n);

    const k = (n + 2) / 3;
    const plen = k + 1;
    const wlen = 2 * k + 3;

    var scratch: memory.ScratchBuffer(1024) = .init(allocator);
    defer scratch.deinit();
    const shared_len = @max(4 * plen, wlen);
    const mem = try scratch.slice(shared_len + 3 * wlen);

    const a_p1 = mem[0..plen];
    const a_pm1 = mem[plen .. 2 * plen];
    const a_pm2 = mem[2 * plen .. 3 * plen];
    const t_eval = mem[3 * plen .. 4 * plen];

    const w1_b = mem[shared_len .. shared_len + wlen];
    const wm1_b = mem[shared_len + wlen .. shared_len + 2 * wlen];
    const wm2_b = mem[shared_len + 2 * wlen .. shared_len + 3 * wlen];

    const ea = toom3Eval(a, k, a_p1, a_pm1, a_pm2, t_eval);

    try squareDispatch(allocator, rp[0 .. 2 * k], a[0..k]);
    const w0_s = SignedNum{ .buf = rp[0 .. 2 * k], .len = normalizeLen(rp[0 .. 2 * k]), .neg = false };

    try squareDispatch(allocator, rp[4 * k .. 2 * n], a[2 * k .. n]);
    const w4_s = SignedNum{ .buf = rp[4 * k .. 2 * n], .len = normalizeLen(rp[4 * k .. 2 * n]), .neg = false };

    var w1_len: usize = 0;
    if (ea.p1.len > 0) {
        try squareDispatch(allocator, w1_b[0 .. 2 * ea.p1.len], ea.p1.sliceConst());
        w1_len = normalizeLen(w1_b[0 .. 2 * ea.p1.len]);
    }
    const w1_s = SignedNum{ .buf = w1_b, .len = w1_len, .neg = false };

    var wm1_len: usize = 0;
    if (ea.pm1.len > 0) {
        try squareDispatch(allocator, wm1_b[0 .. 2 * ea.pm1.len], ea.pm1.sliceConst());
        wm1_len = normalizeLen(wm1_b[0 .. 2 * ea.pm1.len]);
    }
    const wm1_s = SignedNum{ .buf = wm1_b, .len = wm1_len, .neg = false };

    var wm2_len: usize = 0;
    if (ea.pm2.len > 0) {
        try squareDispatch(allocator, wm2_b[0 .. 2 * ea.pm2.len], ea.pm2.sliceConst());
        wm2_len = normalizeLen(wm2_b[0 .. 2 * ea.pm2.len]);
    }
    const wm2_s = SignedNum{ .buf = wm2_b, .len = wm2_len, .neg = false };

    toom3InterpolateAndRecombine(rp, 2 * n, k, &w0_s, w1_s, wm1_s, wm2_s, &w4_s, mem[0..wlen]);
}

/// Unbalanced Toom-32 multiplication (3 parts of `a` by 2 parts of `b`, 4 sub-multiplications).
/// Evaluation points `{0, 1, -1, inf}` require only exact shift-by-1 interpolation (zero div-by-3).
pub fn mulToom32(allocator: memory.Allocator, rp: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    const k = @max((a.len + 2) / 3, (b.len + 1) / 2);
    std.debug.assert(a.len > 2 * k and b.len > k and rp.len == a.len + b.len);

    const a0 = a[0..k];
    const a1 = a[k .. 2 * k];
    const a2 = a[2 * k ..];
    const b0 = b[0..k];
    const b1 = b[k..];

    const plen = k + 1;
    const wlen = 2 * k + 3;

    var scratch: memory.ScratchBuffer(1024) = .init(allocator);
    defer scratch.deinit();
    const shared_len = @max(5 * plen, wlen);
    const mem = try scratch.slice(shared_len + 2 * wlen);

    const a_p1_b = mem[0..plen];
    const a_pm1_b = mem[plen .. 2 * plen];
    const b_p1_b = mem[2 * plen .. 3 * plen];
    const b_pm1_b = mem[3 * plen .. 4 * plen];
    const t_eval = mem[4 * plen .. 5 * plen];

    const w1_b = mem[shared_len .. shared_len + wlen];
    const wm1_b = mem[shared_len + wlen .. shared_len + 2 * wlen];

    const s_a0 = SignedNum{ .buf = @constCast(a0), .len = normalizeLen(a0), .neg = false };
    const s_a1 = SignedNum{ .buf = @constCast(a1), .len = normalizeLen(a1), .neg = false };
    const s_a2 = SignedNum{ .buf = @constCast(a2), .len = normalizeLen(a2), .neg = false };
    const s_b0 = SignedNum{ .buf = @constCast(b0), .len = normalizeLen(b0), .neg = false };
    const s_b1 = SignedNum{ .buf = @constCast(b1), .len = normalizeLen(b1), .neg = false };

    const s_a02 = SignedNum.addSigned(t_eval, &s_a0, &s_a2, false);
    const a_p1 = SignedNum.addSigned(a_p1_b, &s_a02, &s_a1, false);
    const a_pm1 = SignedNum.addSigned(a_pm1_b, &s_a02, &s_a1, true);
    const b_p1 = SignedNum.addSigned(b_p1_b, &s_b0, &s_b1, false);
    const b_pm1 = SignedNum.addSigned(b_pm1_b, &s_b0, &s_b1, true);

    // 4 sub-multiplications: w0 in rp[0..2*k], w3 in rp[3*k..rp.len], w1, wm1
    try mulEqualDispatch(allocator, rp[0 .. 2 * k], a0, b0);
    const w0_s = SignedNum{ .buf = rp[0 .. 2 * k], .len = normalizeLen(rp[0 .. 2 * k]), .neg = false };

    if (a2.len >= b1.len) {
        _ = try mulDispatch(allocator, rp[3 * k .. rp.len], a2, b1);
    } else {
        _ = try mulDispatch(allocator, rp[3 * k .. rp.len], b1, a2);
    }
    const w3_s = SignedNum{ .buf = rp[3 * k .. rp.len], .len = normalizeLen(rp[3 * k .. rp.len]), .neg = false };

    const w1_len = try padMulN(allocator, w1_b, &a_p1, &b_p1);
    var w1_s = SignedNum{ .buf = w1_b, .len = w1_len, .neg = false };
    const wm1_len = try padMulN(allocator, wm1_b, &a_pm1, &b_pm1);
    const wm1_s = SignedNum{ .buf = wm1_b, .len = wm1_len, .neg = (wm1_len != 0) and (a_pm1.neg != b_pm1.neg) };

    // c2 = (w1 + wm1)/2 - w0 in mem[0..wlen] (eval buffers now dead)
    var c2 = SignedNum.addSigned(mem[0..wlen], &w1_s, &wm1_s, false);
    c2.shr1Exact();
    c2.addAssign(&w0_s, true);

    // c1 = (w1 - wm1)/2 - w3 in w1_s
    w1_s.addAssign(&wm1_s, true);
    w1_s.shr1Exact();
    w1_s.addAssign(&w3_s, true);

    std.debug.assert(!w1_s.neg and !c2.neg);

    @memset(rp[2 * k .. 3 * k], 0);
    if (w1_s.len > 0) addInto(rp[k..rp.len], w1_s.sliceConst());
    if (c2.len > 0) addInto(rp[2 * k .. rp.len], c2.sliceConst());
}

/// Unbalanced Toom-42 multiplication (4 parts of `a` by 2 parts of `b`, 5 sub-multiplications).
/// Shares exact degree-4 5-point `{0, 1, -1, -2, inf}` interpolation with Toom-33.
pub fn mulToom42(allocator: memory.Allocator, rp: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    const k = @max((a.len + 3) / 4, (b.len + 1) / 2);
    std.debug.assert(a.len > 3 * k and b.len > k and rp.len == a.len + b.len);

    const a0 = a[0..k];
    const a1 = a[k .. 2 * k];
    const a2 = a[2 * k .. 3 * k];
    const a3 = a[3 * k ..];
    const b0 = b[0..k];
    const b1 = b[k..];

    const plen = k + 1;
    const wlen = 2 * k + 3;

    var scratch: memory.ScratchBuffer(1024) = .init(allocator);
    defer scratch.deinit();
    const shared_len = @max(8 * plen, wlen);
    const mem = try scratch.slice(shared_len + 3 * wlen);

    var eo: usize = 0;
    const a_p1_b = mem[eo .. eo + plen];
    eo += plen;
    const a_pm1_b = mem[eo .. eo + plen];
    eo += plen;
    const a_pm2_b = mem[eo .. eo + plen];
    eo += plen;
    const b_p1_b = mem[eo .. eo + plen];
    eo += plen;
    const b_pm1_b = mem[eo .. eo + plen];
    eo += plen;
    const b_pm2_b = mem[eo .. eo + plen];
    eo += plen;
    const t0 = mem[eo .. eo + plen];
    eo += plen;
    const t1 = mem[eo .. eo + plen];

    const w1_b = mem[shared_len .. shared_len + wlen];
    const wm1_b = mem[shared_len + wlen .. shared_len + 2 * wlen];
    const wm2_b = mem[shared_len + 2 * wlen .. shared_len + 3 * wlen];

    const s_a0 = SignedNum{ .buf = @constCast(a0), .len = normalizeLen(a0), .neg = false };
    const s_a1 = SignedNum{ .buf = @constCast(a1), .len = normalizeLen(a1), .neg = false };
    const s_a2 = SignedNum{ .buf = @constCast(a2), .len = normalizeLen(a2), .neg = false };
    const s_a3 = SignedNum{ .buf = @constCast(a3), .len = normalizeLen(a3), .neg = false };
    const s_b0 = SignedNum{ .buf = @constCast(b0), .len = normalizeLen(b0), .neg = false };
    const s_b1 = SignedNum{ .buf = @constCast(b1), .len = normalizeLen(b1), .neg = false };

    // A(1), A(-1)
    const even_a = SignedNum.addSigned(t0, &s_a0, &s_a2, false);
    const odd_a = SignedNum.addSigned(t1, &s_a1, &s_a3, false);
    const a_p1 = SignedNum.addSigned(a_p1_b, &even_a, &odd_a, false);
    const a_pm1 = SignedNum.addSigned(a_pm1_b, &even_a, &odd_a, true);

    // A(-2) = (a0 + 4*a2) - 2*(a1 + 4*a3)
    var ae2 = SignedNum.setSlice(t0, s_a2.sliceConst(), false);
    ae2.shl(2);
    ae2.addAssign(&s_a0, false);
    var ao2 = SignedNum.setSlice(t1, s_a3.sliceConst(), false);
    ao2.shl(2);
    ao2.addAssign(&s_a1, false);
    ao2.shl1();
    const a_pm2 = SignedNum.addSigned(a_pm2_b, &ae2, &ao2, true);

    // B(1), B(-1), B(-2) = b0 - 2*b1
    const b_p1 = SignedNum.addSigned(b_p1_b, &s_b0, &s_b1, false);
    const b_pm1 = SignedNum.addSigned(b_pm1_b, &s_b0, &s_b1, true);
    var two_b1 = SignedNum.setSlice(t0, s_b1.sliceConst(), false);
    two_b1.shl1();
    const b_pm2 = SignedNum.addSigned(b_pm2_b, &s_b0, &two_b1, true);

    // 5 sub-multiplications
    try mulEqualDispatch(allocator, rp[0 .. 2 * k], a0, b0);
    const w0_s = SignedNum{ .buf = rp[0 .. 2 * k], .len = normalizeLen(rp[0 .. 2 * k]), .neg = false };

    if (a3.len >= b1.len) {
        _ = try mulDispatch(allocator, rp[4 * k .. rp.len], a3, b1);
    } else {
        _ = try mulDispatch(allocator, rp[4 * k .. rp.len], b1, a3);
    }
    const w4_s = SignedNum{ .buf = rp[4 * k .. rp.len], .len = normalizeLen(rp[4 * k .. rp.len]), .neg = false };

    const w1_len = try padMulN(allocator, w1_b, &a_p1, &b_p1);
    const w1_s = SignedNum{ .buf = w1_b, .len = w1_len, .neg = false };
    const wm1_len = try padMulN(allocator, wm1_b, &a_pm1, &b_pm1);
    const wm1_s = SignedNum{ .buf = wm1_b, .len = wm1_len, .neg = (wm1_len != 0) and (a_pm1.neg != b_pm1.neg) };
    const wm2_len = try padMulN(allocator, wm2_b, &a_pm2, &b_pm2);
    const wm2_s = SignedNum{ .buf = wm2_b, .len = wm2_len, .neg = (wm2_len != 0) and (a_pm2.neg != b_pm2.neg) };

    toom3InterpolateAndRecombine(rp, rp.len, k, &w0_s, w1_s, wm1_s, wm2_s, &w4_s, mem[0..wlen]);
}

/// Evaluates Toom-4 points in `plen = k + 2` limbs (`|P(.)| < 15*B^k < B^(k+1)`) for
/// `x = [x0(k), x1(k), x2(k), x3(s)]` (`k = ceil(n/4)`, `1 <= s <= k`):
/// P(1), P(-1), P(2), P(-2), and homogeneous `Ph = 8*P(1/2) = 8*x0 + 4*x1 + 2*x2 + x3`.
/// Temporarily borrows `ph_buf` for `q02 = x0 + 4*x2` before computing `Ph` via Horner's rule.
fn toom4Eval(
    x: []const Limb,
    k: usize,
    p1_buf: []Limb,
    pm1_buf: []Limb,
    p2_buf: []Limb,
    pm2_buf: []Limb,
    ph_buf: []Limb,
    t0_buf: []Limb,
    t1_buf: []Limb,
) struct { p1: SignedNum, pm1: SignedNum, p2: SignedNum, pm2: SignedNum, ph: SignedNum } {
    const x0 = SignedNum{ .buf = @constCast(x[0..k]), .len = normalizeLen(x[0..k]), .neg = false };
    const x1 = SignedNum{ .buf = @constCast(x[k .. 2 * k]), .len = normalizeLen(x[k .. 2 * k]), .neg = false };
    const x2 = SignedNum{ .buf = @constCast(x[2 * k .. 3 * k]), .len = normalizeLen(x[2 * k .. 3 * k]), .neg = false };
    const x3 = SignedNum{ .buf = @constCast(x[3 * k ..]), .len = normalizeLen(x[3 * k ..]), .neg = false };

    // P(1) and P(-1): p02 = x0 + x2, p13 = x1 + x3
    const p02 = SignedNum.addSigned(t0_buf, &x0, &x2, false);
    const p13 = SignedNum.addSigned(t1_buf, &x1, &x3, false);
    const p1 = SignedNum.addSigned(p1_buf, &p02, &p13, false);
    const pm1 = SignedNum.addSigned(pm1_buf, &p02, &p13, true);

    // P(2) and P(-2): q02 = x0 + 4*x2 (briefly in ph_buf), q13 = 2*(x1 + 4*x3)
    var four_x2 = SignedNum.setSlice(t0_buf, x2.sliceConst(), false);
    four_x2.shl(2);
    const q02 = SignedNum.addSigned(ph_buf, &x0, &four_x2, false);

    var four_x3 = SignedNum.setSlice(t0_buf, x3.sliceConst(), false);
    four_x3.shl(2);
    var q13 = SignedNum.addSigned(t1_buf, &x1, &four_x3, false);
    q13.shl1();

    const p2 = SignedNum.addSigned(p2_buf, &q02, &q13, false);
    const pm2 = SignedNum.addSigned(pm2_buf, &q02, &q13, true);

    // 8*P(1/2) = (((2*x0 + x1)*2 + x2)*2 + x3) via Horner's method (overwriting ph_buf)
    var h0 = SignedNum.setSlice(t0_buf, x0.sliceConst(), false);
    h0.shl1();
    var h1 = SignedNum.addSigned(t1_buf, &h0, &x1, false);
    h1.shl1();
    var h2 = SignedNum.addSigned(t0_buf, &h1, &x2, false);
    h2.shl1();
    const ph = SignedNum.addSigned(ph_buf, &h2, &x3, false);

    return .{ .p1 = p1, .pm1 = pm1, .p2 = p2, .pm2 = pm2, .ph = ph };
}

/// In-place even/odd Toom-4 interpolation over `{0, +-1, +-2, 1/2, inf}` (cf. Bodrato & Zanoni 2007).
/// Assumes `rp[0..2*k]` holds `v0 = w0` and `rp[6*k..2*n]` holds `vinf = w6`.
/// Let $W(t) = \sum_{i=0}^6 w_i t^i$ and $V_h = 64 W(\tfrac{1}{2})$:
///   1. Even/odd split: $e_1 = w_0+w_2+w_4+w_6$, $o_1 = w_1+w_3+w_5$,
///      $e_2 = w_0+4w_2+16w_4+64w_6$, $o_2 = w_1+4w_3+16w_5$.
///   2. Even coeffs: $s_1 = e_1 - w_0 - w_6 = w_2 + w_4$,
///      $s_2 = (e_2 - w_0 - 64w_6)/4 = w_2 + 4w_4$ => $w_4 = (s_2 - s_1)/3$, $w_2 = s_1 - w_4$.
///   3. Odd coeffs: $T_h = (V_h - w_6 - 64w_0 - 16w_2 - 4w_4)/2 = 16w_1 + 4w_3 + w_5$;
///      $D_a = (o_2 - o_1)/3 = w_3 + 5w_5$, $D_b = (T_h - o_1)/3 = 5w_1 + w_3$;
///      $w_1 = ((D_a - o_1) + 4(D_b - o_1))/15$, $w_5 = 4w_1 - (D_b - o_1)$, $w_3 = o_1 - w_1 - w_5$.
/// Mutates `v1..vh` in place using only 2 extra `wlen` buffers (`t0_buf`, `t1_buf`).
fn toom4InterpolateAndRecombine(
    rp: []Limb,
    n: usize,
    k: usize,
    v0: *const SignedNum,
    v1_in: SignedNum,
    vm1_in: SignedNum,
    v2_in: SignedNum,
    vm2_in: SignedNum,
    vh_in: SignedNum,
    vinf: *const SignedNum,
    t0_buf: []Limb,
    t1_buf: []Limb,
) void {
    var v1 = v1_in;
    var vm1 = vm1_in;
    var v2 = v2_in;
    var vm2 = vm2_in;
    var vh = vh_in;

    // Step 1: Even / Odd split at +-1 and +-2
    var t0 = SignedNum.addSigned(t0_buf, &v1, &vm1, false);
    t0.shr1Exact(); // e1 = w0 + w2 + w4 + w6
    v1.addAssign(&vm1, true);
    v1.shr1Exact(); // o1 = w1 + w3 + w5 (vm1 now free)

    var t1 = SignedNum.addSigned(t1_buf, &v2, &vm2, false);
    t1.shr1Exact(); // e2 = w0 + 4*w2 + 16*w4 + 64*w6
    v2.addAssign(&vm2, true);
    v2.shrExact(2); // o2 = w1 + 4*w3 + 16*w5 (vm2 now free)

    // Step 2: Even coefficients w4 (in t1), w2 (in t0)
    t0.addAssign(v0, true);
    t0.addAssign(vinf, true); // s1 = w2 + w4

    t1.addAssign(v0, true);
    t1.addMulSmallAssign(vinf, 64, true, vm1.buf);
    t1.shrExact(2); // s2 = w2 + 4*w4

    t1.addAssign(&t0, true);
    t1.divExact3(); // w4 in t1
    t0.addAssign(&t1, true); // w2 in t0

    // Step 3: Subtract even terms from V(1/2) -> th = 16*w1 + 4*w3 + w5 in vh
    vh.addAssign(vinf, true);
    vh.addMulSmallAssign(v0, 64, true, vm1.buf);
    vh.addMulSmallAssign(&t0, 16, true, vm1.buf);
    vh.addMulSmallAssign(&t1, 4, true, vm1.buf);
    vh.shr1Exact();

    // Da = (O2 - O1)/3 in v2; Db = (Th - O1)/3 in vh
    v2.addAssign(&v1, true);
    v2.divExact3();
    vh.addAssign(&v1, true);
    vh.divExact3();

    // Da - O1 in v2; Db - O1 in vh
    v2.addAssign(&v1, true);
    vh.addAssign(&v1, true);

    // w1 = ((Da - O1) + 4*(Db - O1)) / 15 in v2
    v2.addMulSmallAssign(&vh, 4, false, vm1.buf);
    v2.divExact15();

    // w5 = 4*w1 - (Db - O1) in vm2
    vm2 = SignedNum.setSlice(vm2.buf, v2.sliceConst(), v2.neg);
    vm2.shl(2);
    vm2.addAssign(&vh, true);

    // w3 = O1 - w1 - w5 in v1
    v1.addAssign(&v2, true);
    v1.addAssign(&vm2, true);

    std.debug.assert(!v2.neg and !t0.neg and !v1.neg and !t1.neg and !vm2.neg);

    // rp[0..2*k] already holds v0, rp[6*k..2*n] already holds vinf
    @memset(rp[2 * k .. 6 * k], 0);
    if (v2.len > 0) addInto(rp[k .. 2 * n], v2.sliceConst()); // w1
    if (t0.len > 0) addInto(rp[2 * k .. 2 * n], t0.sliceConst()); // w2
    if (v1.len > 0) addInto(rp[3 * k .. 2 * n], v1.sliceConst()); // w3
    if (t1.len > 0) addInto(rp[4 * k .. 2 * n], t1.sliceConst()); // w4
    if (vm2.len > 0) addInto(rp[5 * k .. 2 * n], vm2.sliceConst()); // w5
}

/// Even/odd Toom-44 multiplication (`n >= 16`, `b.len == n`, `rp.len == 2*n`).
/// `plen = k + 2` and `wlen = 2*plen + 2 = 2*k + 6` accommodate `shl(6)` (64*w0, 64*w6);
/// dead eval buffers in `mem[0..shared_len]` are reused as `t0_buf`/`t1_buf` during interpolation.
pub fn mulToom44(allocator: memory.Allocator, rp: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    const n = a.len;
    std.debug.assert(n >= 16 and b.len == n and rp.len == 2 * n);

    const k = (n + 3) / 4;
    const plen = k + 2;
    const wlen = 2 * plen + 2;

    var scratch: memory.ScratchBuffer(2048) = .init(allocator);
    defer scratch.deinit();
    // 5 inner product buffers (wlen each) + shared eval/interp buffer (max(12*plen, 2*wlen))
    const shared_len = @max(12 * plen, 2 * wlen);
    const mem = try scratch.slice(shared_len + 5 * wlen);

    var eo: usize = 0;
    const a_p1 = mem[eo .. eo + plen];
    eo += plen;
    const a_pm1 = mem[eo .. eo + plen];
    eo += plen;
    const a_p2 = mem[eo .. eo + plen];
    eo += plen;
    const a_pm2 = mem[eo .. eo + plen];
    eo += plen;
    const a_ph = mem[eo .. eo + plen];
    eo += plen;
    const b_p1 = mem[eo .. eo + plen];
    eo += plen;
    const b_pm1 = mem[eo .. eo + plen];
    eo += plen;
    const b_p2 = mem[eo .. eo + plen];
    eo += plen;
    const b_pm2 = mem[eo .. eo + plen];
    eo += plen;
    const b_ph = mem[eo .. eo + plen];
    eo += plen;
    const t0_eval = mem[eo .. eo + plen];
    eo += plen;
    const t1_eval = mem[eo .. eo + plen];

    var po: usize = shared_len;
    const v1_b = mem[po .. po + wlen];
    po += wlen;
    const vm1_b = mem[po .. po + wlen];
    po += wlen;
    const v2_b = mem[po .. po + wlen];
    po += wlen;
    const vm2_b = mem[po .. po + wlen];
    po += wlen;
    const vh_b = mem[po .. po + wlen];

    const ea = toom4Eval(a, k, a_p1, a_pm1, a_p2, a_pm2, a_ph, t0_eval, t1_eval);
    const eb = toom4Eval(b, k, b_p1, b_pm1, b_p2, b_pm2, b_ph, t0_eval, t1_eval);

    // Compute v0 and vinf directly into rp[0..2*k] and rp[6*k..2*n]
    try mulEqualDispatch(allocator, rp[0 .. 2 * k], a[0..k], b[0..k]);
    const v0_s = SignedNum{ .buf = rp[0 .. 2 * k], .len = normalizeLen(rp[0 .. 2 * k]), .neg = false };

    try mulEqualDispatch(allocator, rp[6 * k .. 2 * n], a[3 * k .. n], b[3 * k .. n]);
    const vinf_s = SignedNum{ .buf = rp[6 * k .. 2 * n], .len = normalizeLen(rp[6 * k .. 2 * n]), .neg = false };

    const v1_len = try padMulN(allocator, v1_b, &ea.p1, &eb.p1);
    const v1_s = SignedNum{ .buf = v1_b, .len = v1_len, .neg = (v1_len != 0) and (ea.p1.neg != eb.p1.neg) };
    const vm1_len = try padMulN(allocator, vm1_b, &ea.pm1, &eb.pm1);
    const vm1_s = SignedNum{ .buf = vm1_b, .len = vm1_len, .neg = (vm1_len != 0) and (ea.pm1.neg != eb.pm1.neg) };
    const v2_len = try padMulN(allocator, v2_b, &ea.p2, &eb.p2);
    const v2_s = SignedNum{ .buf = v2_b, .len = v2_len, .neg = (v2_len != 0) and (ea.p2.neg != eb.p2.neg) };
    const vm2_len = try padMulN(allocator, vm2_b, &ea.pm2, &eb.pm2);
    const vm2_s = SignedNum{ .buf = vm2_b, .len = vm2_len, .neg = (vm2_len != 0) and (ea.pm2.neg != eb.pm2.neg) };
    const vh_len = try padMulN(allocator, vh_b, &ea.ph, &eb.ph);
    const vh_s = SignedNum{ .buf = vh_b, .len = vh_len, .neg = (vh_len != 0) and (ea.ph.neg != eb.ph.neg) };

    toom4InterpolateAndRecombine(rp, n, k, &v0_s, v1_s, vm1_s, v2_s, vm2_s, vh_s, &vinf_s, mem[0..wlen], mem[wlen .. 2 * wlen]);
}

/// Even/odd Toom-4 squaring (`n >= 16`, `rp.len == 2*n`).
pub fn squareToom4(allocator: memory.Allocator, rp: []Limb, a: []const Limb) memory.Allocator.Error!void {
    const n = a.len;
    std.debug.assert(n >= 16 and rp.len == 2 * n);

    const k = (n + 3) / 4;
    const plen = k + 2;
    const wlen = 2 * plen + 2;

    var scratch: memory.ScratchBuffer(2048) = .init(allocator);
    defer scratch.deinit();
    const shared_len = @max(7 * plen, 2 * wlen);
    const mem = try scratch.slice(shared_len + 5 * wlen);

    var eo: usize = 0;
    const a_p1 = mem[eo .. eo + plen];
    eo += plen;
    const a_pm1 = mem[eo .. eo + plen];
    eo += plen;
    const a_p2 = mem[eo .. eo + plen];
    eo += plen;
    const a_pm2 = mem[eo .. eo + plen];
    eo += plen;
    const a_ph = mem[eo .. eo + plen];
    eo += plen;
    const t0_eval = mem[eo .. eo + plen];
    eo += plen;
    const t1_eval = mem[eo .. eo + plen];

    var po: usize = shared_len;
    const v1_b = mem[po .. po + wlen];
    po += wlen;
    const vm1_b = mem[po .. po + wlen];
    po += wlen;
    const v2_b = mem[po .. po + wlen];
    po += wlen;
    const vm2_b = mem[po .. po + wlen];
    po += wlen;
    const vh_b = mem[po .. po + wlen];

    const ea = toom4Eval(a, k, a_p1, a_pm1, a_p2, a_pm2, a_ph, t0_eval, t1_eval);

    try squareDispatch(allocator, rp[0 .. 2 * k], a[0..k]);
    const v0_s = SignedNum{ .buf = rp[0 .. 2 * k], .len = normalizeLen(rp[0 .. 2 * k]), .neg = false };

    try squareDispatch(allocator, rp[6 * k .. 2 * n], a[3 * k .. n]);
    const vinf_s = SignedNum{ .buf = rp[6 * k .. 2 * n], .len = normalizeLen(rp[6 * k .. 2 * n]), .neg = false };

    var v1_len: usize = 0;
    if (ea.p1.len > 0) {
        try squareDispatch(allocator, v1_b[0 .. 2 * ea.p1.len], ea.p1.sliceConst());
        v1_len = normalizeLen(v1_b[0 .. 2 * ea.p1.len]);
    }
    const v1_s = SignedNum{ .buf = v1_b, .len = v1_len, .neg = false };

    var vm1_len: usize = 0;
    if (ea.pm1.len > 0) {
        try squareDispatch(allocator, vm1_b[0 .. 2 * ea.pm1.len], ea.pm1.sliceConst());
        vm1_len = normalizeLen(vm1_b[0 .. 2 * ea.pm1.len]);
    }
    const vm1_s = SignedNum{ .buf = vm1_b, .len = vm1_len, .neg = false };

    var v2_len: usize = 0;
    if (ea.p2.len > 0) {
        try squareDispatch(allocator, v2_b[0 .. 2 * ea.p2.len], ea.p2.sliceConst());
        v2_len = normalizeLen(v2_b[0 .. 2 * ea.p2.len]);
    }
    const v2_s = SignedNum{ .buf = v2_b, .len = v2_len, .neg = false };

    var vm2_len: usize = 0;
    if (ea.pm2.len > 0) {
        try squareDispatch(allocator, vm2_b[0 .. 2 * ea.pm2.len], ea.pm2.sliceConst());
        vm2_len = normalizeLen(vm2_b[0 .. 2 * ea.pm2.len]);
    }
    const vm2_s = SignedNum{ .buf = vm2_b, .len = vm2_len, .neg = false };

    var vh_len: usize = 0;
    if (ea.ph.len > 0) {
        try squareDispatch(allocator, vh_b[0 .. 2 * ea.ph.len], ea.ph.sliceConst());
        vh_len = normalizeLen(vh_b[0 .. 2 * ea.ph.len]);
    }
    const vh_s = SignedNum{ .buf = vh_b, .len = vh_len, .neg = false };

    toom4InterpolateAndRecombine(rp, n, k, &v0_s, v1_s, vm1_s, v2_s, vm2_s, vh_s, &vinf_s, mem[0..wlen], mem[wlen .. 2 * wlen]);
}

/// Evaluate 9 non-trivial Toom-6h points for `x = [x0(k), ..., x4(k), x5(s)]`:
/// `P(±1)`, `P(±2)`, `32*P(±1/2)`, `P(±4)`, and `1024*P(1/4)` (all pure power-of-2 shifts).
fn toom6Eval(
    x: []const Limb,
    k: usize,
    out: *[9][]Limb,
    t0_buf: []Limb,
    t1_buf: []Limb,
    t2_buf: []Limb,
) [9]SignedNum {
    const x0 = SignedNum{ .buf = @constCast(x[0..k]), .len = normalizeLen(x[0..k]), .neg = false };
    const x1 = SignedNum{ .buf = @constCast(x[k .. 2 * k]), .len = normalizeLen(x[k .. 2 * k]), .neg = false };
    const x2 = SignedNum{ .buf = @constCast(x[2 * k .. 3 * k]), .len = normalizeLen(x[2 * k .. 3 * k]), .neg = false };
    const x3 = SignedNum{ .buf = @constCast(x[3 * k .. 4 * k]), .len = normalizeLen(x[3 * k .. 4 * k]), .neg = false };
    const x4 = SignedNum{ .buf = @constCast(x[4 * k .. 5 * k]), .len = normalizeLen(x[4 * k .. 5 * k]), .neg = false };
    const x5 = SignedNum{ .buf = @constCast(x[5 * k ..]), .len = normalizeLen(x[5 * k ..]), .neg = false };

    var res: [9]SignedNum = undefined;

    // 0, 1: P(+1), P(-1)
    var ev = SignedNum.addSigned(t0_buf, &x0, &x2, false);
    ev.addAssign(&x4, false);
    var od = SignedNum.addSigned(t1_buf, &x1, &x3, false);
    od.addAssign(&x5, false);
    res[0] = SignedNum.addSigned(out[0], &ev, &od, false);
    res[1] = SignedNum.addSigned(out[1], &ev, &od, true);

    // 2, 3: P(+2), P(-2): ev = x0 + 4*x2 + 16*x4, od = 2*(x1 + 4*x3 + 16*x5)
    ev = SignedNum.setSlice(t0_buf, x4.sliceConst(), false);
    ev.shl(2);
    ev.addAssign(&x2, false);
    ev.shl(2);
    ev.addAssign(&x0, false);
    od = SignedNum.setSlice(t1_buf, x5.sliceConst(), false);
    od.shl(2);
    od.addAssign(&x3, false);
    od.shl(2);
    od.addAssign(&x1, false);
    od.shl1();
    res[2] = SignedNum.addSigned(out[2], &ev, &od, false);
    res[3] = SignedNum.addSigned(out[3], &ev, &od, true);

    // 4, 5: 32*P(+1/2), 32*P(-1/2): ev = 32*x0 + 8*x2 + 2*x4, od = 16*x1 + 4*x3 + x5
    ev = SignedNum.setSlice(t0_buf, x0.sliceConst(), false);
    ev.shl(2);
    ev.addAssign(&x2, false);
    ev.shl(2);
    ev.addAssign(&x4, false);
    ev.shl1();
    od = SignedNum.setSlice(t1_buf, x1.sliceConst(), false);
    od.shl(2);
    od.addAssign(&x3, false);
    od.shl(2);
    od.addAssign(&x5, false);
    res[4] = SignedNum.addSigned(out[4], &ev, &od, false);
    res[5] = SignedNum.addSigned(out[5], &ev, &od, true);

    // 6, 7: P(+4), P(-4): ev = x0 + 16*x2 + 256*x4, od = 4*(x1 + 16*x3 + 256*x5)
    ev = SignedNum.setSlice(t0_buf, x4.sliceConst(), false);
    ev.shl(4);
    ev.addAssign(&x2, false);
    ev.shl(4);
    ev.addAssign(&x0, false);
    od = SignedNum.setSlice(t1_buf, x5.sliceConst(), false);
    od.shl(4);
    od.addAssign(&x3, false);
    od.shl(4);
    od.addAssign(&x1, false);
    od.shl(2);
    res[6] = SignedNum.addSigned(out[6], &ev, &od, false);
    res[7] = SignedNum.addSigned(out[7], &ev, &od, true);

    // 8: 1024*P(+1/4) = ((((4*x0 + x1)*4 + x2)*4 + x3)*4 + x4)*4 + x5
    var qv = SignedNum.setSlice(t2_buf, x0.sliceConst(), false);
    qv.shl(2);
    qv.addAssign(&x1, false);
    qv.shl(2);
    qv.addAssign(&x2, false);
    qv.shl(2);
    qv.addAssign(&x3, false);
    qv.shl(2);
    qv.addAssign(&x4, false);
    qv.shl(2);
    qv.addAssign(&x5, false);
    res[8] = SignedNum.setSlice(out[8], qv.sliceConst(), false);
    return res;
}

/// Exact 11-point palindromic Toom-6h interpolation & recombination into `rp[0..2*n]`.
/// `v[0..9]` holds `[W(1), W(-1), W(2), W(-2), 2^10 W(1/2), 2^10 W(-1/2), W(4), W(-4), 4^10 W(1/4)]`.
/// Assumes `rp[0..2*k]` already holds `w0` and `rp[10*k..2*n]` holds `w10`.
fn toom6InterpolateAndRecombine(
    rp: []Limb,
    n: usize,
    k: usize,
    w0_s: *const SignedNum,
    w10_s: *const SignedNum,
    v: *[9]SignedNum,
    scratch: *[7][]Limb,
) void {
    // 1. Decouple symmetric pairs into even E* (in v[0,2,4,6]) and odd O* (in v[1,3,5,7]).
    // Pair 1: E1 = (V1 + Vm1)/2 - w0 - w10, O1 = (V1 - Vm1)/2
    var t_s = SignedNum.addSigned(scratch[0], &v[0], &v[1], false);
    t_s.shr1Exact();
    t_s.addAssign(w0_s, true);
    t_s.addAssign(w10_s, true);
    var o1 = SignedNum.addSigned(v[1].buf, &v[0], &v[1], true);
    o1.shr1Exact();
    const e1 = SignedNum.setSlice(v[0].buf, t_s.sliceConst(), t_s.neg);

    // Pair 2: e2 = ((V2 + Vm2)/2 - w0 - 1024*w10) / 4, o2 = (V2 - Vm2) / 4
    var e2 = SignedNum.addSigned(scratch[0], &v[2], &v[3], false);
    e2.shr1Exact();
    e2.addAssign(w0_s, true);
    e2.addMulSmallAssign(w10_s, 1024, true, scratch[1]);
    e2.shrExact(2);
    var o2 = SignedNum.addSigned(v[3].buf, &v[2], &v[3], true);
    o2.shrExact(2);
    e2 = SignedNum.setSlice(v[2].buf, e2.sliceConst(), e2.neg);

    // Pair 3: eh = ((Vh + Vmh)/2 - 1024*w0 - w10) / 4, oh = (Vh - Vmh) / 4
    var eh = SignedNum.addSigned(scratch[0], &v[4], &v[5], false);
    eh.shr1Exact();
    eh.addAssign(w10_s, true);
    eh.addMulSmallAssign(w0_s, 1024, true, scratch[1]);
    eh.shrExact(2);
    var oh = SignedNum.addSigned(v[5].buf, &v[4], &v[5], true);
    oh.shrExact(2);
    eh = SignedNum.setSlice(v[4].buf, eh.sliceConst(), eh.neg);

    // Pair 4: e4 = ((V4 + Vm4)/2 - w0 - 2^20*w10) / 16, o4 = (V4 - Vm4) / 8
    var e4 = SignedNum.addSigned(scratch[0], &v[6], &v[7], false);
    e4.shr1Exact();
    e4.addAssign(w0_s, true);
    e4.addMulSmallAssign(w10_s, 1 << 20, true, scratch[1]);
    e4.shrExact(4);
    var o4 = SignedNum.addSigned(v[7].buf, &v[6], &v[7], true);
    o4.shrExact(3);
    e4 = SignedNum.setSlice(v[6].buf, e4.sliceConst(), e4.neg);

    // 2. Solve 4x4 even system (e1, e2, eh, e4) -> (w2, w4, w6, w8)
    // a1 = (e2 - e1) / 3 = w4 + 5*w6 + 21*w8
    var a1 = SignedNum.addSigned(scratch[0], &e2, &e1, true);
    a1.divExact3();

    // a2 = (e4 - e1) / 15 = w4 + 17*w6 + 273*w8
    var a2 = SignedNum.addSigned(scratch[1], &e4, &e1, true);
    a2.divExact15();

    // a3 = (64*e1 - eh) / 3 = 16*w4 + 20*w6 + 21*w8
    var a3 = SignedNum.setSlice(scratch[2], e1.sliceConst(), e1.neg);
    a3.shl(6);
    a3.addAssign(&eh, true);
    a3.divExact3();

    // b1 = (a2 - a1) / 12 = w6 + 21*w8
    var b1 = SignedNum.addSigned(scratch[3], &a2, &a1, true);
    b1.shrExact(2);
    b1.divExact3();

    // b2 = (16*a1 - a3) / 15 = 4*w6 + 21*w8
    var b2 = SignedNum.setSlice(scratch[4], a1.sliceConst(), a1.neg);
    b2.shl(4);
    b2.addAssign(&a3, true);
    b2.divExact15();

    // w6 = (b2 - b1) / 3 (store in v[2].buf)
    var w6 = SignedNum.addSigned(v[2].buf, &b2, &b1, true);
    w6.divExact3();

    // w8 = (b1 - w6) / 21 (store in v[4].buf)
    var w8 = SignedNum.addSigned(v[4].buf, &b1, &w6, true);
    w8.divExactOdd(21);

    // w4 = a1 - b1 - 4*w6 (store in v[6].buf)
    var w4 = SignedNum.addSigned(v[6].buf, &a1, &b1, true);
    w4.addMulSmallAssign(&w6, 4, true, scratch[1]);

    // w2 = e1 - w4 - w6 - w8 (store in v[0].buf)
    var w2 = e1;
    w2.addAssign(&w4, true);
    w2.addAssign(&w6, true);
    w2.addAssign(&w8, true);

    std.debug.assert(!w2.neg and !w4.neg and !w6.neg and !w8.neg);

    // 3. Extract 5th odd equation oq from v[8] = 4^10 * W(1/4):
    // even_q = ((((w0*16 + w2)*16 + w4)*16 + w6)*16 + w8)*16 + w10
    var eq = SignedNum.setSlice(scratch[0], w0_s.sliceConst(), false);
    eq.shl(4);
    eq.addAssign(&w2, false);
    eq.shl(4);
    eq.addAssign(&w4, false);
    eq.shl(4);
    eq.addAssign(&w6, false);
    eq.shl(4);
    eq.addAssign(&w8, false);
    eq.shl(4);
    eq.addAssign(w10_s, false);

    var oq = v[8];
    oq.addAssign(&eq, true);
    oq.shrExact(2);

    // 4. Palindromic solve of 5x5 odd system (o1, o2, oh, o4, oq) -> (w1, w3, w5, w7, w9)
    // Symmetric sums: s1 = w1 + w9, s3 = w3 + w7, w5
    // sym1 = (o2 + oh - 32*o1) / 9 = 25*s1 + 4*s3
    var sym1 = SignedNum.addSigned(scratch[0], &o2, &oh, false);
    sym1.addMulSmallAssign(&o1, 32, true, scratch[1]);
    sym1.divExactOdd(9);

    // sym2 = (o4 + oq - 512*o1) / 225 = 289*s1 + 16*s3
    var sym2 = SignedNum.addSigned(scratch[2], &o4, &oq, false);
    sym2.addMulSmallAssign(&o1, 512, true, scratch[1]);
    sym2.divExactOdd(225);

    // s1 = (sym2 - 4*sym1) / 189
    var s1 = SignedNum.setSlice(scratch[3], sym2.sliceConst(), sym2.neg);
    s1.addMulSmallAssign(&sym1, 4, true, scratch[1]);
    s1.divExactOdd(189);

    // s3 = (sym1 - 25*s1) / 4
    var s3 = SignedNum.setSlice(scratch[4], sym1.sliceConst(), sym1.neg);
    s3.addMulSmallAssign(&s1, 25, true, scratch[1]);
    s3.shrExact(2);

    // w5 = o1 - s1 - s3 (in o1 / v[1].buf)
    var w5 = o1;
    w5.addAssign(&s1, true);
    w5.addAssign(&s3, true);

    // Antisymmetric diffs: d1 = w9 - w1, d3 = w7 - w3
    // q2 = (o2 - oh) / 15 = 17*d1 + 4*d3
    var q2 = SignedNum.addSigned(scratch[0], &o2, &oh, true);
    q2.divExact15();

    // q4 = (o4 - oq) / 255 = 257*d1 + 16*d3
    var q4 = SignedNum.addSigned(scratch[2], &o4, &oq, true);
    q4.divExactOdd(255);

    // d1 = (q4 - 4*q2) / 189
    var d1 = SignedNum.setSlice(scratch[5], q4.sliceConst(), q4.neg);
    d1.addMulSmallAssign(&q2, 4, true, scratch[1]);
    d1.divExactOdd(189);

    // d3 = (q2 - 17*d1) / 4
    var d3 = SignedNum.setSlice(scratch[6], q2.sliceConst(), q2.neg);
    d3.addMulSmallAssign(&d1, 17, true, scratch[1]);
    d3.shrExact(2);

    // Recover w9, w1, w7, w3 into v[3], v[5], v[7], v[8]
    var w9 = SignedNum.addSigned(v[3].buf, &s1, &d1, false);
    w9.shr1Exact();
    var w1 = SignedNum.addSigned(v[5].buf, &s1, &w9, true);

    var w7 = SignedNum.addSigned(v[7].buf, &s3, &d3, false);
    w7.shr1Exact();
    var w3 = SignedNum.addSigned(v[8].buf, &s3, &w7, true);

    std.debug.assert(!w1.neg and !w3.neg and !w5.neg and !w7.neg and !w9.neg);

    // 5. Recombine into rp[0..2*n] (rp[0..2*k] = w0, rp[10*k..2*n] = w10 already in place)
    @memset(rp[2 * k .. 10 * k], 0);
    if (w1.len > 0) addInto(rp[k .. 2 * n], w1.sliceConst());
    if (w2.len > 0) addInto(rp[2 * k .. 2 * n], w2.sliceConst());
    if (w3.len > 0) addInto(rp[3 * k .. 2 * n], w3.sliceConst());
    if (w4.len > 0) addInto(rp[4 * k .. 2 * n], w4.sliceConst());
    if (w5.len > 0) addInto(rp[5 * k .. 2 * n], w5.sliceConst());
    if (w6.len > 0) addInto(rp[6 * k .. 2 * n], w6.sliceConst());
    if (w7.len > 0) addInto(rp[7 * k .. 2 * n], w7.sliceConst());
    if (w8.len > 0) addInto(rp[8 * k .. 2 * n], w8.sliceConst());
    if (w9.len > 0) addInto(rp[9 * k .. 2 * n], w9.sliceConst());
}

/// 11-point symmetric Toom-6h multiplication (`a.len == b.len == n >= 36`).
pub fn mulToom66(allocator: memory.Allocator, rp: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    const n = a.len;
    std.debug.assert(n >= 36 and b.len == n and rp.len == 2 * n);

    const k = (n + 5) / 6;
    const plen = k + 2;
    const wlen = 2 * plen + 2;

    var scratch: memory.ScratchBuffer(4096) = .init(allocator);
    defer scratch.deinit();
    // Eval needs 21*plen; interpolation needs 7*wlen; overlap them!
    const shared_len = @max(21 * plen, 7 * wlen);
    const mem = try scratch.slice(shared_len + 9 * wlen);

    var eo: usize = 0;
    var a_eval_bufs: [9][]Limb = undefined;
    for (0..9) |i| {
        a_eval_bufs[i] = mem[eo .. eo + plen];
        eo += plen;
    }
    var b_eval_bufs: [9][]Limb = undefined;
    for (0..9) |i| {
        b_eval_bufs[i] = mem[eo .. eo + plen];
        eo += plen;
    }
    const t0_e = mem[eo .. eo + plen];
    eo += plen;
    const t1_e = mem[eo .. eo + plen];
    eo += plen;
    const t2_e = mem[eo .. eo + plen];

    const ea = toom6Eval(a, k, &a_eval_bufs, t0_e, t1_e, t2_e);
    const eb = toom6Eval(b, k, &b_eval_bufs, t0_e, t1_e, t2_e);

    // 11 sub-multiplications: w0 in rp[0..2*k], w10 in rp[10*k..2*n], v[0..9] in mem[shared_len..]
    try mulEqualDispatch(allocator, rp[0 .. 2 * k], a[0..k], b[0..k]);
    const w0_s = SignedNum{ .buf = rp[0 .. 2 * k], .len = normalizeLen(rp[0 .. 2 * k]), .neg = false };

    try mulEqualDispatch(allocator, rp[10 * k .. 2 * n], a[5 * k .. n], b[5 * k .. n]);
    const w10_s = SignedNum{ .buf = rp[10 * k .. 2 * n], .len = normalizeLen(rp[10 * k .. 2 * n]), .neg = false };

    var v: [9]SignedNum = undefined;
    for (0..9) |i| {
        const vb = mem[shared_len + i * wlen .. shared_len + (i + 1) * wlen];
        const vlen = try padMulN(allocator, vb, &ea[i], &eb[i]);
        v[i] = .{ .buf = vb, .len = vlen, .neg = (vlen != 0) and (ea[i].neg != eb[i].neg) };
    }

    var isc: [7][]Limb = undefined;
    for (0..7) |i| {
        isc[i] = mem[i * wlen .. (i + 1) * wlen];
    }
    toom6InterpolateAndRecombine(rp, n, k, &w0_s, &w10_s, &v, &isc);
}

/// 11-point symmetric Toom-6h squaring (`a.len == n >= 36`).
pub fn squareToom6(allocator: memory.Allocator, rp: []Limb, a: []const Limb) memory.Allocator.Error!void {
    const n = a.len;
    std.debug.assert(n >= 36 and rp.len == 2 * n);

    const k = (n + 5) / 6;
    const plen = k + 2;
    const wlen = 2 * plen + 2;

    var scratch: memory.ScratchBuffer(4096) = .init(allocator);
    defer scratch.deinit();
    const shared_len = @max(12 * plen, 7 * wlen);
    const mem = try scratch.slice(shared_len + 9 * wlen);

    var eo: usize = 0;
    var a_eval_bufs: [9][]Limb = undefined;
    for (0..9) |i| {
        a_eval_bufs[i] = mem[eo .. eo + plen];
        eo += plen;
    }
    const t0_e = mem[eo .. eo + plen];
    eo += plen;
    const t1_e = mem[eo .. eo + plen];
    eo += plen;
    const t2_e = mem[eo .. eo + plen];

    const ea = toom6Eval(a, k, &a_eval_bufs, t0_e, t1_e, t2_e);

    try squareDispatch(allocator, rp[0 .. 2 * k], a[0..k]);
    const w0_s = SignedNum{ .buf = rp[0 .. 2 * k], .len = normalizeLen(rp[0 .. 2 * k]), .neg = false };

    try squareDispatch(allocator, rp[10 * k .. 2 * n], a[5 * k .. n]);
    const w10_s = SignedNum{ .buf = rp[10 * k .. 2 * n], .len = normalizeLen(rp[10 * k .. 2 * n]), .neg = false };

    var v: [9]SignedNum = undefined;
    for (0..9) |i| {
        const vb = mem[shared_len + i * wlen .. shared_len + (i + 1) * wlen];
        var vlen: usize = 0;
        if (ea[i].len > 0) {
            try squareDispatch(allocator, vb[0 .. 2 * ea[i].len], ea[i].sliceConst());
            vlen = normalizeLen(vb[0 .. 2 * ea[i].len]);
        }
        v[i] = .{ .buf = vb, .len = vlen, .neg = false };
    }

    var isc: [7][]Limb = undefined;
    for (0..7) |i| {
        isc[i] = mem[i * wlen .. (i + 1) * wlen];
    }
    toom6InterpolateAndRecombine(rp, n, k, &w0_s, &w10_s, &v, &isc);
}

/// Equal-length multiplication threshold ladder (`schoolbook -> Toom-22 -> Toom-33 -> Toom-44 -> Toom-6h -> Schönhage–Strassen FFT`).
/// Auto-promotes `a.ptr == b.ptr` to `squareDispatch`.
pub fn mulEqualDispatch(allocator: memory.Allocator, rp: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    const n = a.len;
    std.debug.assert(b.len == n and rp.len == 2 * n);
    if (n == 0) return;
    if (a.ptr == b.ptr) {
        try squareDispatch(allocator, rp, a);
        return;
    }
    if (n < thresholds.mul_karatsuba_min) {
        _ = mul.mulBasecase(rp, a, b);
    } else if (n < thresholds.mul_toom3_min) {
        try mulToom22(allocator, rp, a, b);
    } else if (n < thresholds.mul_toom4_min) {
        try mulToom33(allocator, rp, a, b);
    } else if (n < thresholds.mul_toom6_min) {
        try mulToom44(allocator, rp, a, b);
    } else if (n < thresholds.mul_schonhage_strassen_min) {
        try mulToom66(allocator, rp, a, b);
    } else {
        try ssa.mulSchonhageStrassen(allocator, rp, a, b);
    }
}

/// Squaring threshold ladder (`squareBasecase -> Toom-2 -> Toom-3 -> Toom-4 -> Toom-6h -> Schönhage–Strassen FFT`).
pub fn squareDispatch(allocator: memory.Allocator, rp: []Limb, a: []const Limb) memory.Allocator.Error!void {
    const n = a.len;
    std.debug.assert(rp.len == 2 * n);
    if (n == 0) return;
    if (n < thresholds.square_karatsuba_min) {
        mul.squareBasecase(rp, a);
    } else if (n < thresholds.square_toom3_min) {
        try squareToom2(allocator, rp, a);
    } else if (n < thresholds.square_toom4_min) {
        try squareToom3(allocator, rp, a);
    } else if (n < thresholds.square_toom6_min) {
        try squareToom4(allocator, rp, a);
    } else if (n < thresholds.square_schonhage_strassen_min) {
        try squareToom6(allocator, rp, a);
    } else {
        try ssa.squareSchonhageStrassen(allocator, rp, a);
    }
}

/// General asymmetric multiplication dispatcher (`s1.len >= s2.len >= 1`, `rp.len == s1.len + s2.len`).
/// Uses basecase below `mul_karatsuba_min`, `mulNDispatch + addmul1` for `diff <= 2`,
/// direct Schönhage–Strassen FFT when `s2.len >= mul_ssa_min` and `s1.len <= 2*s2.len`,
/// unbalanced Toom-32/42 for intermediate aspect ratios, and `s2.len`-limb balanced chunking otherwise.
pub fn mulDispatch(allocator: memory.Allocator, rp: []Limb, s1: []const Limb, s2: []const Limb) memory.Allocator.Error!Limb {
    std.debug.assert(s1.len >= s2.len and s2.len >= 1);
    std.debug.assert(rp.len == s1.len + s2.len);

    if (s2.len < thresholds.mul_karatsuba_min) {
        return mul.mulBasecase(rp, s1, s2);
    }
    if (s1.len == s2.len) {
        try mulEqualDispatch(allocator, rp, s1, s2);
        return rp[rp.len - 1];
    }
    const diff = s1.len - s2.len;
    if (diff <= 2) {
        const k = s2.len;
        try mulEqualDispatch(allocator, rp[0 .. 2 * k], s1[0..k], s2);
        rp[2 * k] = mul.addMulLimb(rp[k .. 2 * k], s2, s1[k]);
        if (diff == 2) {
            rp[2 * k + 1] = mul.addMulLimb(rp[k + 1 .. 2 * k + 1], s2, s1[k + 1]);
        }
        return rp[rp.len - 1];
    }
    if ((s2.len >= thresholds.mul_schonhage_strassen_min and s1.len <= 2 * s2.len) or
        (s1.len + s2.len >= 2 * thresholds.mul_schonhage_strassen_min and s2.len >= thresholds.mul_toom6_min and s1.len <= 6 * s2.len))
    {
        try ssa.mulSchonhageStrassen(allocator, rp, s1, s2);
        return rp[rp.len - 1];
    }

    // Unbalanced Toom-32 (~1.25x..1.75x) and Toom-42 (~1.75x..2.5x)
    if (4 * s1.len >= 5 * s2.len and 4 * s1.len <= 7 * s2.len) {
        const k32 = @max((s1.len + 2) / 3, (s2.len + 1) / 2);
        if (k32 >= 16 and s1.len > 2 * k32 and s2.len > k32) {
            try mulToom32(allocator, rp, s1, s2);
            return rp[rp.len - 1];
        }
    } else if (4 * s1.len > 7 * s2.len and 2 * s1.len <= 5 * s2.len) {
        const k42 = @max((s1.len + 3) / 4, (s2.len + 1) / 2);
        if (k42 >= 16 and s1.len > 3 * k42 and s2.len > k42) {
            try mulToom42(allocator, rp, s1, s2);
            return rp[rp.len - 1];
        }
    }

    // Balanced chunking along s1 in blocks of size k = s2.len
    const k = s2.len;
    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    const tmp = try scratch.slice(2 * k);

    try mulEqualDispatch(allocator, rp[0 .. 2 * k], s1[0..k], s2);
    @memset(rp[2 * k ..], 0);

    var off: usize = k;
    while (off + k <= s1.len) : (off += k) {
        try mulEqualDispatch(allocator, tmp[0 .. 2 * k], s1[off .. off + k], s2);
        const c = add_sub.add(rp[off .. off + s1.len - off + k], rp[off .. off + s1.len - off + k], tmp[0 .. 2 * k]);
        std.debug.assert(c == 0);
    }

    const rem = s1.len - off;
    if (rem > 0) {
        const tail_prod = tmp[0 .. k + rem];
        _ = try mulDispatch(allocator, tail_prod, s2, s1[off..s1.len]);
        const c = add_sub.add(rp[off..rp.len], rp[off..rp.len], tail_prod);
        std.debug.assert(c == 0);
    }
    return rp[rp.len - 1];
}

/// Low half-product: `rp[0..n] = (a[0..n] * b[0..n]) mod B^n` using Mulders recursion.
/// Requires `rp` disjoint from `a` and `b`.
pub fn mulLow(allocator: memory.Allocator, rp: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    const n = rp.len;
    std.debug.assert(a.len == n and b.len == n);
    if (n == 0) return;
    if (n == 1) {
        rp[0] = a[0] *% b[0];
        return;
    }
    if (n < thresholds.mul_karatsuba_min) {
        _ = kernels.mulLimbDisjoint(rp, a, b[0]);
        var i: usize = 1;
        while (i + 2 <= n) : (i += 2) {
            _ = kernels.addMulTwoLimbs(rp[i..n], a[0 .. n - i], b[i], b[i + 1], 0);
        }
        if (i < n) {
            rp[i] +%= a[0] *% b[i];
        }
        return;
    }
    if (n >= 1024) {
        // In Toom-6h / SSA regimes (exponent <= 1.33), Mulders 0.7^a + 2*0.3^a > 1,
        // so a single full product is faster than recursive short multiplication.
        var sc: memory.ScratchBuffer(512) = .init(allocator);
        defer sc.deinit();
        const prod = try sc.slice(2 * n);
        try mulEqualDispatch(allocator, prod, a, b);
        @memcpy(rp, prod[0..n]);
        return;
    }
    const k: usize = (n * 7) / 10;
    const h: usize = n - k;
    var sc: memory.ScratchBuffer(512) = .init(allocator);
    defer sc.deinit();
    const mem = try sc.slice(2 * k + h);
    const prod = mem[0 .. 2 * k];
    const tmp = mem[2 * k .. 2 * k + h];

    try mulEqualDispatch(allocator, prod, a[0..k], b[0..k]);
    @memcpy(rp, prod[0..n]);

    try mulLow(allocator, tmp, a[0..h], b[k..n]);
    _ = add_sub.addEqual(rp[k..n], rp[k..n], tmp);

    try mulLow(allocator, tmp, a[k..n], b[0..h]);
    _ = add_sub.addEqual(rp[k..n], rp[k..n], tmp);
}

/// Approximate high half-product: computes `rp[0..n] <= floor((a[0..n] * b[0..n]) / B^n)`
/// using Mulders (2000) short-product recursion. Never overestimates the true upper product;
/// the underestimate error `floor(a*b / B^n) - rp` is bounded by `O(n^0.63)` (at most `<= 4*n`).
/// Requires `rp` disjoint from `a` and `b`.
pub fn mulHigh(allocator: memory.Allocator, rp: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    const n = rp.len;
    std.debug.assert(a.len == n and b.len == n);
    if (n == 0) return;
    if (n == 1) {
        const p: u128 = @as(u128, a[0]) * b[0];
        rp[0] = @truncate(p >> 64);
        return;
    }
    if (n < thresholds.mul_karatsuba_min) {
        // Compute exact full product for small n (zero error, fits on stack)
        var full: [2 * thresholds.mul_karatsuba_min]Limb = undefined;
        _ = mul.mulBasecase(full[0 .. 2 * n], a, b);
        @memcpy(rp, full[n .. 2 * n]);
        return;
    }
    if (n >= 1024) {
        // In Toom-6h / SSA regimes, full product beats Mulders recursion and gives zero error.
        var sc: memory.ScratchBuffer(512) = .init(allocator);
        defer sc.deinit();
        const prod = try sc.slice(2 * n);
        try mulEqualDispatch(allocator, prod, a, b);
        @memcpy(rp, prod[n .. 2 * n]);
        return;
    }
    const k: usize = (n * 7) / 10;
    const h: usize = n - k;
    var sc: memory.ScratchBuffer(512) = .init(allocator);
    defer sc.deinit();
    const mem = try sc.slice(2 * k + h);
    const prod = mem[0 .. 2 * k];
    const tmp = mem[2 * k .. 2 * k + h];

    // Top k*k product: (a[h..n] * b[h..n]) >> (64*(k - h))
    try mulEqualDispatch(allocator, prod, a[h..n], b[h..n]);
    @memcpy(rp, prod[k - h .. 2 * k]);

    // Cross high products: (a[k..n]*b[0..h] + a[0..h]*b[k..n]) >> (64*h)
    try mulHigh(allocator, tmp, a[k..n], b[0..h]);
    const c1 = add_sub.add(rp, rp, tmp);
    std.debug.assert(c1 == 0);

    try mulHigh(allocator, tmp, a[0..h], b[k..n]);
    const c2 = add_sub.add(rp, rp, tmp);
    std.debug.assert(c2 == 0);
}

/// Compute `inv[0..n] = m^(-1) mod B^n` for odd `m[0..n]` via quadratic Hensel/Newton lifting.
/// Uses `mulN(k) + 2 * mulLow(d)` per doubling step (`k -> k + d`).
pub fn invertModBasePower(allocator: memory.Allocator, inv: []Limb, m: []const Limb) memory.Allocator.Error!void {
    const n = m.len;
    std.debug.assert(inv.len == n and n >= 1 and (m[0] & 1) == 1);

    var inv1: Limb = m[0];
    for (0..6) |_| inv1 *%= 2 -% (m[0] *% inv1);
    inv[0] = inv1;
    if (n == 1) return;

    var sc: memory.ScratchBuffer(512) = .init(allocator);
    defer sc.deinit();
    const mem = try sc.slice(2 * n + 2 * n);
    const prod = mem[0 .. 2 * n];
    const err_buf = mem[2 * n .. 3 * n];
    const corr = mem[3 * n .. 4 * n];

    // Walk doubling schedule backwards from n -> ceil(n/2) -> ... -> 1 so odd sizes
    // (e.g. n = 513 or 1025) never waste a full-size doubling step on a 1-limb tail.
    var sched: [64]usize = undefined;
    var s_cnt: usize = 0;
    var w: usize = n;
    while (w > 1) {
        sched[s_cnt] = w;
        s_cnt += 1;
        w = (w + 1) / 2;
    }

    var k: usize = 1;
    var si: usize = s_cnt;
    while (si > 0) {
        si -= 1;
        const next_k = sched[si];
        const d = next_k - k; // 1 <= d <= k
        // (m[0..k] + m[k..next_k]*B^k) * inv[0..k] mod B^next_k = 1 + e * B^k
        try mulEqualDispatch(allocator, prod[0 .. 2 * k], m[0..k], inv[0..k]);
        try mulLow(allocator, err_buf[0..d], m[k..next_k], inv[0..d]);
        _ = add_sub.addEqual(err_buf[0..d], err_buf[0..d], prod[k .. k + d]);

        try mulLow(allocator, corr[0..d], inv[0..d], err_buf[0..d]);
        var borrow: u1 = 0;
        for (0..d) |i| {
            const sub1 = @subWithOverflow(@as(Limb, 0), corr[i]);
            const sub2 = @subWithOverflow(sub1[0], borrow);
            inv[k + i] = sub2[0];
            borrow = sub1[1] | sub2[1];
        }
        k = next_k;
    }
}

/// Compute `neg_inv[0..n] = -m^(-1) mod B^n` for odd `m[0..n]`.
pub fn negateInvertModBasePower(allocator: memory.Allocator, neg_inv: []Limb, m: []const Limb) memory.Allocator.Error!void {
    try invertModBasePower(allocator, neg_inv, m);
    var borrow: u1 = 0;
    for (0..m.len) |i| {
        const sub1 = @subWithOverflow(@as(Limb, 0), neg_inv[i]);
        const sub2 = @subWithOverflow(sub1[0], borrow);
        neg_inv[i] = sub2[0];
        borrow = sub1[1] | sub2[1];
    }
}

test "Karatsuba, Toom-3, and unbalanced fast mul match schoolbook" {
    const max = std.math.maxInt(Limb);
    var seed_rng = std.Random.DefaultPrng.init(0x5eed123456789abc);
    const rnd = seed_rng.random();

    inline for (.{ 4, 5, 9, 10, 11, 17, 31, 64, 100 }) |n| {
        var a: [n]Limb = undefined;
        var b: [n]Limb = undefined;
        for (0..n) |i| {
            a[i] = rnd.int(Limb);
            b[i] = rnd.int(Limb);
        }

        var ref_mul: [2 * n]Limb = undefined;
        var ref_sqr: [2 * n]Limb = undefined;
        _ = mul.mulBasecase(&ref_mul, &a, &b);
        mul.squareBasecase(&ref_sqr, &a);

        var t22: [2 * n]Limb = undefined;
        var s2: [2 * n]Limb = undefined;
        try mulToom22(std.testing.allocator, &t22, &a, &b);
        try squareToom2(std.testing.allocator, &s2, &a);
        try std.testing.expectEqualSlices(Limb, &ref_mul, &t22);
        try std.testing.expectEqualSlices(Limb, &ref_sqr, &s2);

        if (n >= 9) {
            var t33: [2 * n]Limb = undefined;
            var s3: [2 * n]Limb = undefined;
            try mulToom33(std.testing.allocator, &t33, &a, &b);
            try squareToom3(std.testing.allocator, &s3, &a);
            try std.testing.expectEqualSlices(Limb, &ref_mul, &t33);
            try std.testing.expectEqualSlices(Limb, &ref_sqr, &s3);
        }
        if (n >= 16) {
            var t44: [2 * n]Limb = undefined;
            var s4: [2 * n]Limb = undefined;
            try mulToom44(std.testing.allocator, &t44, &a, &b);
            try squareToom4(std.testing.allocator, &s4, &a);
            try std.testing.expectEqualSlices(Limb, &ref_mul, &t44);
            try std.testing.expectEqualSlices(Limb, &ref_sqr, &s4);
        }
        if (n >= 36) {
            var t66: [2 * n]Limb = undefined;
            var s6: [2 * n]Limb = undefined;
            try mulToom66(std.testing.allocator, &t66, &a, &b);
            try squareToom6(std.testing.allocator, &s6, &a);
            try std.testing.expectEqualSlices(Limb, &ref_mul, &t66);
            try std.testing.expectEqualSlices(Limb, &ref_sqr, &s6);
        }
    }

    // Extra Toom-6h boundary sizes (exact multiple of 6, +1, +5, etc.)
    inline for (.{ 36, 37, 41, 47 }) |n| {
        var a: [n]Limb = undefined;
        var b: [n]Limb = undefined;
        for (0..n) |i| {
            a[i] = rnd.int(Limb);
            b[i] = rnd.int(Limb);
        }
        var ref_mul: [2 * n]Limb = undefined;
        var ref_sqr: [2 * n]Limb = undefined;
        _ = mul.mulBasecase(&ref_mul, &a, &b);
        mul.squareBasecase(&ref_sqr, &a);
        var t66: [2 * n]Limb = undefined;
        var s6: [2 * n]Limb = undefined;
        try mulToom66(std.testing.allocator, &t66, &a, &b);
        try squareToom6(std.testing.allocator, &s6, &a);
        try std.testing.expectEqualSlices(Limb, &ref_mul, &t66);
        try std.testing.expectEqualSlices(Limb, &ref_sqr, &s6);
    }

    // Extreme all-0xFFFF... in Toom-22, Toom-33, Toom-44, and Toom-6h
    var amax: [37]Limb = undefined;
    var bmax: [37]Limb = undefined;
    @memset(&amax, max);
    @memset(&bmax, max);
    var r_ref: [74]Limb = undefined;
    var r_t22: [74]Limb = undefined;
    var r_t33: [74]Limb = undefined;
    var r_t44: [74]Limb = undefined;
    var r_s4: [74]Limb = undefined;
    var r_t66: [74]Limb = undefined;
    var r_s6: [74]Limb = undefined;
    _ = mul.mulBasecase(&r_ref, &amax, &bmax);
    try mulToom22(std.testing.allocator, &r_t22, &amax, &bmax);
    try mulToom33(std.testing.allocator, &r_t33, &amax, &bmax);
    try mulToom44(std.testing.allocator, &r_t44, &amax, &bmax);
    try squareToom4(std.testing.allocator, &r_s4, &amax);
    try mulToom66(std.testing.allocator, &r_t66, &amax, &bmax);
    try squareToom6(std.testing.allocator, &r_s6, &amax);
    try std.testing.expectEqualSlices(Limb, &r_ref, &r_t22);
    try std.testing.expectEqualSlices(Limb, &r_ref, &r_t33);
    try std.testing.expectEqualSlices(Limb, &r_ref, &r_t44);
    try std.testing.expectEqualSlices(Limb, &r_ref, &r_s4);
    try std.testing.expectEqualSlices(Limb, &r_ref, &r_t66);
    try std.testing.expectEqualSlices(Limb, &r_ref, &r_s6);

    // Unbalanced large mulDispatch + direct Toom-32 and Toom-42 verification
    var x1: [95]Limb = undefined;
    var x2: [33]Limb = undefined;
    for (&x1) |*v| v.* = rnd.int(Limb);
    for (&x2) |*v| v.* = rnd.int(Limb);
    var u_ref: [128]Limb = undefined;
    var u_fast: [128]Limb = undefined;
    const c_ref = mul.mulBasecase(&u_ref, &x1, &x2);
    const c_fast = try mulDispatch(std.testing.allocator, &u_fast, &x1, &x2);
    try std.testing.expectEqual(c_ref, c_fast);
    try std.testing.expectEqualSlices(Limb, &u_ref, &u_fast);

    // Direct Toom-32 tests (3:2 ratios, boundary ratios, all-max)
    inline for (.{ .{ 48, 32 }, .{ 55, 40 }, .{ 69, 40 }, .{ 100, 65 }, .{ 150, 100 } }) |pair| {
        const n1 = pair[0];
        const n2 = pair[1];
        var ta: [n1]Limb = undefined;
        var tb: [n2]Limb = undefined;
        for (&ta) |*v| v.* = rnd.int(Limb);
        for (&tb) |*v| v.* = rnd.int(Limb);
        var tr_ref: [n1 + n2]Limb = undefined;
        var tr_t32: [n1 + n2]Limb = undefined;
        _ = mul.mulBasecase(&tr_ref, &ta, &tb);
        try mulToom32(std.testing.allocator, &tr_t32, &ta, &tb);
        try std.testing.expectEqualSlices(Limb, &tr_ref, &tr_t32);

        @memset(&ta, max);
        @memset(&tb, max);
        _ = mul.mulBasecase(&tr_ref, &ta, &tb);
        try mulToom32(std.testing.allocator, &tr_t32, &ta, &tb);
        try std.testing.expectEqualSlices(Limb, &tr_ref, &tr_t32);
    }

    // Direct Toom-42 tests (2:1 ratios, boundary ratios, all-max)
    inline for (.{ .{ 64, 32 }, .{ 75, 40 }, .{ 96, 40 }, .{ 130, 65 }, .{ 200, 100 } }) |pair| {
        const n1 = pair[0];
        const n2 = pair[1];
        var ta: [n1]Limb = undefined;
        var tb: [n2]Limb = undefined;
        for (&ta) |*v| v.* = rnd.int(Limb);
        for (&tb) |*v| v.* = rnd.int(Limb);
        var tr_ref: [n1 + n2]Limb = undefined;
        var tr_t42: [n1 + n2]Limb = undefined;
        _ = mul.mulBasecase(&tr_ref, &ta, &tb);
        try mulToom42(std.testing.allocator, &tr_t42, &ta, &tb);
        try std.testing.expectEqualSlices(Limb, &tr_ref, &tr_t42);

        @memset(&ta, max);
        @memset(&tb, max);
        _ = mul.mulBasecase(&tr_ref, &ta, &tb);
        try mulToom42(std.testing.allocator, &tr_t42, &ta, &tb);
        try std.testing.expectEqualSlices(Limb, &tr_ref, &tr_t42);
    }
}

test "toom33 and toom44 zero-operand negative evaluation point produces positive zero" {
    const max = std.math.maxInt(Limb);

    // Toom-33: n = 15 (k = 5), x0 = 0, x1 = max, x2 = 0 -> P(-1) < 0, P(-2) < 0
    var a3: [15]Limb = undefined;
    @memset(&a3, 0);
    @memset(a3[5..10], max);
    var b3: [15]Limb = undefined;
    @memset(&b3, 0);
    var zero30: [30]Limb = undefined;
    @memset(&zero30, 0);
    var r3: [30]Limb = undefined;
    try mulToom33(std.testing.allocator, &r3, &a3, &b3);
    try std.testing.expectEqualSlices(Limb, &zero30, &r3);

    // Toom-44: n = 20 (k = 5), x0 = 0, x1 = max, x2 = 0, x3 = 0 -> P(-1) < 0, P(-2) < 0
    var a4: [20]Limb = undefined;
    @memset(&a4, 0);
    @memset(a4[5..10], max);
    var b4: [20]Limb = undefined;
    @memset(&b4, 0);
    var zero40: [40]Limb = undefined;
    @memset(&zero40, 0);
    var r4: [40]Limb = undefined;
    try mulToom44(std.testing.allocator, &r4, &a4, &b4);
    try std.testing.expectEqualSlices(Limb, &zero40, &r4);

    // Toom-6h: n = 36 (k = 6), x0 = 0, x1 = max, rest 0 -> P(-1) < 0, P(-2) < 0, P(-4) < 0
    var a6: [36]Limb = undefined;
    @memset(&a6, 0);
    @memset(a6[6..12], max);
    var b6: [36]Limb = undefined;
    @memset(&b6, 0);
    var zero72: [72]Limb = undefined;
    @memset(&zero72, 0);
    var r6: [72]Limb = undefined;
    try mulToom66(std.testing.allocator, &r6, &a6, &b6);
    try std.testing.expectEqualSlices(Limb, &zero72, &r6);

    _ = ntt;
}

test "SignedNum.addMulSmallAssign covers zero, carry, in-place subMul, and sign-flip paths" {
    const max = std.math.maxInt(Limb);
    var a_buf: [8]Limb = undefined;
    var b_buf: [8]Limb = undefined;
    var bs_buf: [8]Limb = undefined;
    var tmp_buf: [8]Limb = undefined;

    // 1. b.len == 0 / mult == 0 on zero and non-zero self
    var a = SignedNum.setSlice(&a_buf, &.{}, false);
    const z = SignedNum.setSlice(&bs_buf, &.{}, false);
    a.addMulSmallAssign(&z, 4, false, &tmp_buf);
    try std.testing.expectEqual(@as(usize, 0), a.len);

    // 2. self.len == 0 with and without carry-out
    const b1 = SignedNum.setSlice(&b_buf, &.{max}, false);
    a.addMulSmallAssign(&b1, 4, true, &tmp_buf);
    try std.testing.expect(a.neg);
    try std.testing.expectEqualSlices(Limb, &.{ max - 3, 3 }, a.sliceConst());

    a = SignedNum.setSlice(&a_buf, &.{}, false);
    const b_small = SignedNum.setSlice(&bs_buf, &.{5}, false);
    a.addMulSmallAssign(&b_small, 3, false, &tmp_buf);
    try std.testing.expect(!a.neg);
    try std.testing.expectEqualSlices(Limb, &.{15}, a.sliceConst());

    // 3. Same-sign addMulLimb with carry into self.len == b.len and self.len > b.len (with carry-out)
    a = SignedNum.setSlice(&a_buf, &.{max}, false);
    a.addMulSmallAssign(&b1, 2, false, &tmp_buf);
    try std.testing.expectEqualSlices(Limb, &.{ max - 2, 2 }, a.sliceConst());

    a = SignedNum.setSlice(&a_buf, &.{ max, max }, false);
    a.addMulSmallAssign(&b1, 2, false, &tmp_buf);
    try std.testing.expectEqualSlices(Limb, &.{ max - 2, 1, 1 }, a.sliceConst());

    // 4. Opposite-sign in-place subMulLimb: self.len > b.len+1, self.len == b.len+1, self.len == b.len
    a = SignedNum.setSlice(&a_buf, &.{ 1, 0, 1 }, false);
    a.addMulSmallAssign(&b1, 2, true, &tmp_buf);
    try std.testing.expect(!a.neg);
    try std.testing.expectEqualSlices(Limb, &.{ 3, max - 1 }, a.sliceConst());

    a = SignedNum.setSlice(&a_buf, &.{ 0, 5 }, false);
    a.addMulSmallAssign(&b1, 4, true, &tmp_buf);
    try std.testing.expect(!a.neg);
    try std.testing.expectEqualSlices(Limb, &.{ 4, 1 }, a.sliceConst());

    a = SignedNum.setSlice(&a_buf, &.{100}, false);
    a.addMulSmallAssign(&b_small, 4, true, &tmp_buf);
    try std.testing.expect(!a.neg);
    try std.testing.expectEqualSlices(Limb, &.{80}, a.sliceConst());

    // 5. Fallback path (sign flip) through tmp_buf (with and without carry)
    a = SignedNum.setSlice(&a_buf, &.{10}, false);
    a.addMulSmallAssign(&b_small, 4, true, &tmp_buf);
    try std.testing.expect(a.neg);
    try std.testing.expectEqualSlices(Limb, &.{10}, a.sliceConst());

    a = SignedNum.setSlice(&a_buf, &.{10}, false);
    a.addMulSmallAssign(&b1, 4, true, &tmp_buf);
    try std.testing.expect(a.neg);
    try std.testing.expectEqualSlices(Limb, &.{ max - 13, 3 }, a.sliceConst());
}

test "unbalanced SSA mulDispatch and register-resident small mulBasecase match reference" {
    const alloc = std.testing.allocator;
    const max = std.math.maxInt(Limb);
    var prng = std.Random.DefaultPrng.init(0x2718281828459045);
    const rnd = prng.random();

    // 1. Register-resident mulBasecase n = 1, 2, 3, 4 on all-max and random inputs
    inline for (.{ 1, 2, 3, 4 }) |n| {
        var a: [n]Limb = @splat(max);
        var b: [n]Limb = @splat(max);
        var p_fast: [2 * n]Limb = undefined;
        var p_ref: [2 * n]Limb = @splat(0);
        const hi = mul.mulBasecase(&p_fast, &a, &b);
        try std.testing.expectEqual(p_fast[2 * n - 1], hi);
        for (0..n) |j| {
            p_ref[j + n] = mul.addMulLimb(p_ref[j .. j + n], &a, b[j]);
        }
        try std.testing.expectEqualSlices(Limb, &p_ref, &p_fast);

        for (&a) |*v| v.* = rnd.int(Limb);
        for (&b) |*v| v.* = rnd.int(Limb);
        @memset(&p_ref, 0);
        _ = mul.mulBasecase(&p_fast, &a, &b);
        for (0..n) |j| {
            p_ref[j + n] = mul.addMulLimb(p_ref[j .. j + n], &a, b[j]);
        }
        try std.testing.expectEqualSlices(Limb, &p_ref, &p_fast);
    }

    // 2. Threshold-coupled unbalanced SSA dispatch: s1 + s2 >= 2 * mul_schonhage_strassen_min, s2 >= mul_toom6_min
    const n2: usize = @max(thresholds.mul_toom6_min, thresholds.mul_schonhage_strassen_min / 2);
    const n1: usize = 2 * thresholds.mul_schonhage_strassen_min;
    const s1 = try alloc.alloc(Limb, n1);
    defer alloc.free(s1);
    const s2 = try alloc.alloc(Limb, n2);
    defer alloc.free(s2);
    const rp = try alloc.alloc(Limb, n1 + n2);
    defer alloc.free(rp);
    const rp_chunk = try alloc.alloc(Limb, n1 + n2);
    defer alloc.free(rp_chunk);

    for (s1) |*v| v.* = rnd.int(Limb);
    for (s2) |*v| v.* = rnd.int(Limb);
    _ = try mulDispatch(alloc, rp, s1, s2);

    // Cross-check against explicit chunked mulEqualDispatch
    @memset(rp_chunk, 0);
    const tmp = try alloc.alloc(Limb, 2 * n2);
    defer alloc.free(tmp);
    var off: usize = 0;
    while (off + n2 <= n1) : (off += n2) {
        try mulEqualDispatch(alloc, tmp, s1[off .. off + n2], s2);
        const c = add_sub.add(rp_chunk[off .. n1 + n2], rp_chunk[off .. n1 + n2], tmp);
        try std.testing.expectEqual(@as(Limb, 0), c);
    }
    if (off < n1) {
        const tail = n1 - off;
        _ = try mulDispatch(alloc, tmp[0 .. n2 + tail], s2, s1[off..n1]);
        const c = add_sub.add(rp_chunk[off .. n1 + n2], rp_chunk[off .. n1 + n2], tmp[0 .. n2 + tail]);
        try std.testing.expectEqual(@as(Limb, 0), c);
    }
    try std.testing.expectEqualSlices(Limb, rp_chunk, rp);
}

test "squareBasecase 8-limb 2x4 block fast path matches mulBasecase" {
    const max = std.math.maxInt(Limb);
    var a: [8]Limb = undefined;
    var sq_fast: [16]Limb = undefined;
    var sq_ref: [16]Limb = undefined;

    const patterns = [_][8]Limb{
        .{ max, max, max, max, max, max, max, max },
        .{ 1, 0, 0, 0, 0, 0, 0, 1 },
        .{ 0, 0, 0, 0, 0, 0, 0, max },
        .{ max, max, max, max, 0, 0, 0, 0 },
        .{ 0x5555555555555555, 0xaaaaaaaaaaaaaaaa, 0x5555555555555555, 0xaaaaaaaaaaaaaaaa, 0x5555555555555555, 0xaaaaaaaaaaaaaaaa, 0x5555555555555555, 0xaaaaaaaaaaaaaaaa },
    };
    for (patterns) |pat| {
        a = pat;
        mul.squareBasecase(&sq_fast, &a);
        _ = mul.mulBasecase(&sq_ref, &a, &a);
        try std.testing.expectEqualSlices(Limb, &sq_ref, &sq_fast);
    }

    var prng = std.Random.DefaultPrng.init(0x88442211ffeeddcc);
    const rnd = prng.random();
    for (0..50) |_| {
        for (&a) |*v| v.* = rnd.int(Limb);
        mul.squareBasecase(&sq_fast, &a);
        _ = mul.mulBasecase(&sq_ref, &a, &a);
        try std.testing.expectEqualSlices(Limb, &sq_ref, &sq_fast);
    }
}
