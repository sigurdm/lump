// SPDX-License-Identifier: MIT OR Apache-2.0
//! Arbitrary-precision floating-point arithmetic, roots, rounding, comparisons, and PRNG (`mpf_*`).
//!
//! Algorithms and literature:
//! - Guarded-precision limb-aligned addition/subtraction, multiplication, division, and
//!   square root: Richard P. Brent and Paul Zimmermann, *Modern Computer Arithmetic*,
//!   Cambridge University Press, 2010, Chapter 3.
//! - Binary square-and-multiply exponentiation (`powU64`): Knuth, *TAOCP*, Vol. 2, §4.6.3.
//! - Alternating bit-run test generator (`random2`): Marsaglia (2003) / Vigna (2016) `xorshift64*`
//!   + `mpn_sec.random2` (**NOT cryptographically secure**).

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const limbs_add_sub = @import("../limbs/add_sub.zig");
const limbs_mul = @import("../limbs/multiplication.zig");
const limbs_div = @import("../limbs/division.zig");
const limbs_sqrt = @import("../limbs/square_root.zig");
const limbs_shift = @import("../limbs/shift_bit.zig");
const integer_core = @import("../integer/core.zig");
const core = @import("core.zig");
const init_set = @import("init_set.zig");

const Allocator = std.mem.Allocator;
const Limb = types.Limb;
const Exp = types.Exponent;
const Size = types.Size;
const BitCnt = types.BitCount;
const MpzStruct = types.MpzStruct;
const MpfStruct = types.MpfStruct;

/// Magnitude comparison of mantissas `al * B^(ae - al.len)` vs `bl * B^(be - bl.len)`,
/// zero-extending shorter lower-precision mantissas conceptually on the right.
fn cmpLimbMag(al: []const Limb, ae: Exp, bl: []const Limb, be: Exp) c_int {
    if (al.len == 0 and bl.len == 0) return 0;
    if (al.len == 0) return -1;
    if (bl.len == 0) return 1;
    if (ae < be) return -1;
    if (ae > be) return 1;

    const max_n = @max(al.len, bl.len);
    var i: usize = 0;
    while (i < max_n) : (i += 1) {
        const av: Limb = if (i < al.len) al[al.len - 1 - i] else 0;
        const bv: Limb = if (i < bl.len) bl[bl.len - 1 - i] else 0;
        if (av > bv) return 1;
        if (av < bv) return -1;
    }
    return 0;
}

/// Core signed floating-point addition `rop = (-1)^neg1 * |op1| + (-1)^neg2 * |op2|`.
/// Orders operands by magnitude (`a >= b`) and computes exact overlapping window: when exponent
/// difference `ediff <= 1` (catastrophic cancellation risk), aligns full overlapping precision;
/// when `ediff >= 2`, caps span at `max(allocCount(rop) + 2, a.len)` before `setNormalizedLimbs`.
fn addSigned(allocator: Allocator, rop: *MpfStruct, op1: *const MpfStruct, neg1: bool, op2: *const MpfStruct, neg2: bool) Allocator.Error!void {
    if (op1._mp_size == 0) {
        if (op2._mp_size == 0) {
            rop._mp_size = 0;
            rop._mp_exp = 0;
        } else {
            core.setNormalizedLimbs(rop, core.limbsConst(op2), op2._mp_exp, neg2);
        }
        return;
    }
    if (op2._mp_size == 0) {
        core.setNormalizedLimbs(rop, core.limbsConst(op1), op1._mp_exp, neg1);
        return;
    }

    var a_limbs = core.limbsConst(op1);
    var a_exp = op1._mp_exp;
    var a_neg = neg1;
    var b_limbs = core.limbsConst(op2);
    var b_exp = op2._mp_exp;
    var b_neg = neg2;

    if (cmpLimbMag(a_limbs, a_exp, b_limbs, b_exp) < 0) {
        const tl = a_limbs;
        const te = a_exp;
        const tn = a_neg;
        a_limbs = b_limbs;
        a_exp = b_exp;
        a_neg = b_neg;
        b_limbs = tl;
        b_exp = te;
        b_neg = tn;
    }

    if (a_neg != b_neg and cmpLimbMag(a_limbs, a_exp, b_limbs, b_exp) == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }

    const p_need = core.allocationCount(rop) + 2;
    const ediff: i128 = @as(i128, a_exp) - @as(i128, b_exp);

    if (ediff > @as(i128, @intCast(p_need + a_limbs.len))) {
        core.setNormalizedLimbs(rop, a_limbs, a_exp, a_neg);
        return;
    }

    // Align at full overlap when ediff <= 1 (handles exact near-cancellation), else cap at p_need
    const max_span: usize = if (ediff <= 1)
        @max(a_limbs.len, b_limbs.len + @as(usize, @intCast(ediff)))
    else
        @max(p_need, a_limbs.len);

    const a_low_exp = @as(i128, a_exp) - @as(i128, @intCast(a_limbs.len));
    const b_low_exp = @as(i128, b_exp) - @as(i128, @intCast(b_limbs.len));
    const min_low = @min(a_low_exp, b_low_exp);
    const floor_exp = @max(min_low, @as(i128, a_exp) - @as(i128, @intCast(max_span)));
    const span: usize = @intCast(@as(i128, a_exp) - floor_exp);

    var scratch = memory.ScratchBuffer(128).init(allocator);
    defer scratch.deinit();
    const buf = try scratch.slice((span + 1) * 2);
    const ua = buf[0 .. span + 1];
    const vb = buf[span + 1 .. (span + 1) * 2];
    @memset(ua, 0);
    @memset(vb, 0);

    {
        const copy_a = @min(a_limbs.len, span);
        @memcpy(ua[span - copy_a .. span], a_limbs[a_limbs.len - copy_a .. a_limbs.len]);
    }
    {
        const shift_down: usize = @intCast(ediff);
        if (shift_down < span) {
            const avail = span - shift_down;
            const copy_b = @min(b_limbs.len, avail);
            @memcpy(vb[avail - copy_b .. avail], b_limbs[b_limbs.len - copy_b .. b_limbs.len]);
        }
    }

    if (a_neg == b_neg) {
        ua[span] = limbs_add_sub.addEqual(ua[0..span], ua[0..span], vb[0..span]);
        core.setNormalizedLimbs(rop, ua[0 .. span + 1], a_exp + 1, a_neg);
    } else {
        const borrow = limbs_add_sub.subEqual(ua[0..span], ua[0..span], vb[0..span]);
        std.debug.assert(borrow == 0);
        core.setNormalizedLimbs(rop, ua[0..span], a_exp, a_neg);
    }
}

/// Floating-point addition `rop = op1 + op2` (`mpf_add`).
pub fn add(allocator: Allocator, rop: *MpfStruct, op1: *const MpfStruct, op2: *const MpfStruct) Allocator.Error!void {
    try addSigned(allocator, rop, op1, core.isNegative(op1), op2, core.isNegative(op2));
}

/// Floating-point addition with unsigned 64-bit scalar `op2` (`mpf_add_ui`) via stack view.
pub fn addU64(allocator: Allocator, rop: *MpfStruct, op1: *const MpfStruct, op2: u64) Allocator.Error!void {
    const limb = [_]Limb{op2};
    const f2 = MpfStruct{
        ._mp_prec = 2,
        ._mp_size = if (op2 == 0) 0 else 1,
        ._mp_exp = 1,
        ._mp_d = @constCast(&limb),
    };
    try addSigned(allocator, rop, op1, core.isNegative(op1), &f2, false);
}

/// Floating-point subtraction `rop = op1 - op2` (`mpf_sub`).
pub fn sub(allocator: Allocator, rop: *MpfStruct, op1: *const MpfStruct, op2: *const MpfStruct) Allocator.Error!void {
    try addSigned(allocator, rop, op1, core.isNegative(op1), op2, !core.isNegative(op2));
}

/// Floating-point subtraction `rop = op1 - op2` for unsigned 64-bit `op2` (`mpf_sub_ui`).
pub fn subU64(allocator: Allocator, rop: *MpfStruct, op1: *const MpfStruct, op2: u64) Allocator.Error!void {
    const limb = [_]Limb{op2};
    const f2 = MpfStruct{
        ._mp_prec = 2,
        ._mp_size = if (op2 == 0) 0 else 1,
        ._mp_exp = 1,
        ._mp_d = @constCast(&limb),
    };
    try addSigned(allocator, rop, op1, core.isNegative(op1), &f2, true);
}

/// Scalar minus float `rop = op1 - op2` for unsigned 64-bit `op1` (`mpf_ui_sub`).
pub fn u64Sub(allocator: Allocator, rop: *MpfStruct, op1: u64, op2: *const MpfStruct) Allocator.Error!void {
    const limb = [_]Limb{op1};
    const f1 = MpfStruct{
        ._mp_prec = 2,
        ._mp_size = if (op1 == 0) 0 else 1,
        ._mp_exp = 1,
        ._mp_d = @constCast(&limb),
    };
    try addSigned(allocator, rop, &f1, false, op2, !core.isNegative(op2));
}

/// Floating-point multiplication `rop = op1 * op2` (`mpf_mul`), truncating inputs to at most
/// `allocCount(rop) + 1` top limbs and dispatching `a == b` to `mpn_mul.sqr`.
pub fn mul(allocator: Allocator, rop: *MpfStruct, op1: *const MpfStruct, op2: *const MpfStruct) Allocator.Error!void {
    if (op1._mp_size == 0 or op2._mp_size == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }

    const p_need = core.allocationCount(rop) + 1;
    const a_full = core.limbsConst(op1);
    const b_full = core.limbsConst(op2);
    const a = if (a_full.len > p_need) a_full[a_full.len - p_need ..] else a_full;
    const b = if (b_full.len > p_need) b_full[b_full.len - p_need ..] else b_full;

    const prod_len = a.len + b.len;
    var scratch = memory.ScratchBuffer(128).init(allocator);
    defer scratch.deinit();
    const prod = try scratch.slice(prod_len);

    if (a.ptr == b.ptr and a.len == b.len) {
        try limbs_mul.square(allocator, prod, a);
    } else if (a.len >= b.len) {
        _ = try limbs_mul.mul(allocator, prod, a, b);
    } else {
        _ = try limbs_mul.mul(allocator, prod, b, a);
    }

    core.setNormalizedLimbs(rop, prod, op1._mp_exp + op2._mp_exp, core.isNegative(op1) != core.isNegative(op2));
}

/// Multiply float `op1` by unsigned 64-bit scalar `op2` (`mpf_mul_ui`).
pub fn mulU64(allocator: Allocator, rop: *MpfStruct, op1: *const MpfStruct, op2: u64) Allocator.Error!void {
    if (op1._mp_size == 0 or op2 == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }
    const a = core.limbsConst(op1);
    var scratch = memory.ScratchBuffer(128).init(allocator);
    defer scratch.deinit();
    const prod = try scratch.slice(a.len + 1);
    prod[a.len] = limbs_mul.mulLimb(prod[0..a.len], a, op2);
    core.setNormalizedLimbs(rop, prod, op1._mp_exp + 1, core.isNegative(op1));
}

inline fn subMulSmallApprox(u_slice: []Limb, d_slice: []const Limb, qhat: Limb) Limb {
    var borrow: Limb = 0;
    for (0..d_slice.len) |i| {
        const prod: u128 = @as(u128, d_slice[i]) * qhat + borrow;
        const plo: Limb = @truncate(prod);
        const phi: Limb = @truncate(prod >> 64);
        const diff = @subWithOverflow(u_slice[i], plo);
        u_slice[i] = diff[0];
        borrow = phi + diff[1];
    }
    return borrow;
}

/// Core triangular quotient-only approximate division (`bn >= 3`, `p >= 3`, `qp.len == p + 1`).
/// Caller supplies `mem` of length `(p + 3) + bn` so small precisions avoid 4 KB stack frames.
inline fn divQuotientApproxBody(
    qp: []Limb,
    a: []const Limb,
    b: []const Limb,
    p: usize,
    mem: []Limb,
) void {
    const bn = b.len;
    const G: usize = 2;
    const u_len = p + G;
    const u = mem[0 .. u_len + 1];
    const d_norm = mem[u_len + 1 .. u_len + 1 + bn];

    const shift: u6 = @intCast(@clz(b[bn - 1]));
    if (shift == 0) {
        @memcpy(d_norm, b);
    } else if (bn <= 8) {
        const rshift: u6 = @intCast(64 - @as(u7, shift));
        var i: usize = bn - 1;
        while (i > 0) : (i -= 1) {
            d_norm[i] = (b[i] << shift) | (b[i - 1] >> rshift);
        }
        d_norm[0] = b[0] << shift;
    } else {
        _ = limbs_shift.shiftLeft(d_norm, b, shift);
    }

    if (a.len >= u_len) {
        const a_top = a[a.len - u_len .. a.len];
        if (shift == 0) {
            @memcpy(u[0..u_len], a_top);
            u[u_len] = 0;
        } else {
            u[u_len] = limbs_shift.shiftLeft(u[0..u_len], a_top, shift);
        }
    } else {
        const z = u_len - a.len;
        @memset(u[0..z], 0);
        if (shift == 0) {
            @memcpy(u[z..u_len], a);
            u[u_len] = 0;
        } else if (a.len <= 8) {
            const rshift: u6 = @intCast(64 - @as(u7, shift));
            u[u_len] = a[a.len - 1] >> rshift;
            var i: usize = a.len - 1;
            while (i > 0) : (i -= 1) {
                u[z + i] = (a[i] << shift) | (a[i - 1] >> rshift);
            }
            u[z] = a[0] << shift;
        } else {
            u[u_len] = limbs_shift.shiftLeft(u[z..u_len], a, shift);
        }
    }

    const d1 = d_norm[bn - 1];
    const d0 = d_norm[bn - 2];
    const inv2 = limbs_div.invertTwoLimbs(d1, d0);

    // If qp[p] != 0 on the first step, setNormalizedLimbs takes qp[1..p+1] and discards qp[0].
    var j_stop: usize = 0;
    var j: usize = p + 1;
    while (j > j_stop) {
        j -= 1;
        const hi = j + G; // 2 .. p + 2
        const sub_n = @min(bn, hi);
        const d_sub = d_norm[bn - sub_n .. bn];
        const u_off = hi - sub_n;

        // Guard against rare truncated-divisor carry (u[u_off+1..hi+1] >= d_sub when hi < bn).
        if (j < p and (u[hi] > d1 or (u[hi] == d1 and u[hi - 1] >= d0))) {
            @branchHint(.unlikely);
            if (limbs_shift.compare(u[u_off + 1 .. hi + 1], d_sub) >= 0) {
                _ = limbs_add_sub.subEqual(u[u_off + 1 .. hi + 1], u[u_off + 1 .. hi + 1], d_sub);
                const c_qp = limbs_add_sub.addLimb(qp[j + 1 .. p + 1], qp[j + 1 .. p + 1], 1);
                std.debug.assert(c_qp == 0);
            }
        }

        const uj2 = u[hi];
        const uj1 = u[hi - 1];
        const uj0 = u[hi - 2];

        if (uj2 == 0 and uj1 < d1) {
            qp[j] = 0;
            continue;
        }

        var qhat: Limb = undefined;
        if (uj2 == d1 and uj1 >= d0) {
            @branchHint(.unlikely);
            qhat = std.math.maxInt(Limb);
            const borrow = limbs_mul.subMulLimb(u[u_off..hi], d_sub, qhat);
            if (u[hi] < borrow) {
                qhat -= 1;
                _ = limbs_add_sub.addEqual(u[u_off..hi], u[u_off..hi], d_sub);
                u[hi] = 0;
            } else {
                u[hi] -= borrow;
            }
        } else {
            const qr = limbs_div.div3By2(uj2, uj1, uj0, d1, d0, inv2);
            qhat = qr.q;
            if (sub_n > 2) {
                const sub_k = sub_n - 2;
                const br = if (sub_k <= 4)
                    subMulSmallApprox(u[u_off .. hi - 2], d_sub[0..sub_k], qhat)
                else
                    limbs_mul.subMulLimb(u[u_off .. hi - 2], d_sub[0..sub_k], qhat);
                const s0 = @subWithOverflow(qr.r0, br);
                const s1 = @subWithOverflow(qr.r1, @as(Limb, s0[1]));
                if (j > j_stop) {
                    u[hi - 2] = s0[0];
                    u[hi - 1] = s1[0];
                    u[hi] = 0;
                    if (s1[1] != 0) {
                        @branchHint(.unlikely);
                        qhat -= 1;
                        _ = limbs_add_sub.addEqual(u[u_off..hi], u[u_off..hi], d_sub);
                    }
                } else if (s1[1] != 0) {
                    @branchHint(.unlikely);
                    qhat -= 1;
                }
            } else if (j > j_stop) {
                u[u_off] = qr.r0;
                u[u_off + 1] = qr.r1;
                u[hi] = 0;
            }
        }
        qp[j] = qhat;
        if (j == p and qhat != 0) {
            j_stop = 1;
            qp[0] = 0;
        }
    }
}

/// Out-of-line medium/large `mpf_div` path so small-precision `div` (`p_need <= 12`, e.g. `mpf_div_256`)
/// stays in a tiny ~320-byte stack frame without 4 KB `ScratchBuffer` / stack-probe overhead.
noinline fn divMediumOrLarge(
    allocator: Allocator,
    rop: *MpfStruct,
    op1: *const MpfStruct,
    op2: *const MpfStruct,
    a: []const Limb,
    b: []const Limb,
    p_need: usize,
) Allocator.Error!void {
    if (b.len >= 3 and p_need >= 3 and p_need <= 256) {
        var q_stack: [258]Limb = undefined;
        const q_buf = q_stack[0 .. p_need + 1];
        var scratch = memory.ScratchBuffer(512).init(allocator);
        defer scratch.deinit();
        const mem = try scratch.slice((p_need + 3) + b.len);
        divQuotientApproxBody(q_buf, a, b, p_need, mem);
        core.setNormalizedLimbs(
            rop,
            q_buf,
            op1._mp_exp - op2._mp_exp + 1,
            core.isNegative(op1) != core.isNegative(op2),
        );
        return;
    }

    const pad: usize = if (a.len < b.len + p_need) (b.len + p_need - a.len) else 0;
    const nn = a.len + pad;
    const qn = nn - b.len + 1;

    var scratch = memory.ScratchBuffer(256).init(allocator);
    defer scratch.deinit();
    const buf = try scratch.slice(nn + qn + b.len);
    const u_buf = buf[0..nn];
    const q_buf = buf[nn .. nn + qn];
    const r_buf = buf[nn + qn .. nn + qn + b.len];

    if (pad > 0) @memset(u_buf[0..pad], 0);
    @memcpy(u_buf[pad..nn], a);

    try limbs_div.divRem(allocator, q_buf.ptr, r_buf.ptr, 0, u_buf, b);
    core.setNormalizedLimbs(
        rop,
        q_buf,
        op1._mp_exp - op2._mp_exp + 1,
        core.isNegative(op1) != core.isNegative(op2),
    );
}

/// Floating-point division `rop = op1 / op2` (`mpf_div`).
/// Uses triangular quotient-only division for small/medium precisions (`p_need <= 256`, `b.len >= 3`),
/// and full `tdivQr` otherwise. Asserts `op2 != 0`.
pub fn div(allocator: Allocator, rop: *MpfStruct, op1: *const MpfStruct, op2: *const MpfStruct) Allocator.Error!void {
    std.debug.assert(op2._mp_size != 0);
    if (op1._mp_size == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }

    const p_need: usize = @intCast(rop._mp_prec);
    const a_full = core.limbsConst(op1);
    const b_full = core.limbsConst(op2);
    const a = if (a_full.len > p_need + 1) a_full[a_full.len - (p_need + 1) ..] else a_full;
    const b = if (b_full.len > p_need + 1) b_full[b_full.len - (p_need + 1) ..] else b_full;

    if (b.len >= 3 and p_need >= 3 and p_need <= 12 and (p_need + 3) + b.len <= 32) {
        var q_small: [13]Limb = undefined;
        var mem_small: [32]Limb = undefined;
        const q_buf = q_small[0 .. p_need + 1];
        divQuotientApproxBody(q_buf, a, b, p_need, mem_small[0 .. (p_need + 3) + b.len]);
        core.setNormalizedLimbs(
            rop,
            q_buf,
            op1._mp_exp - op2._mp_exp + 1,
            core.isNegative(op1) != core.isNegative(op2),
        );
        return;
    }

    return divMediumOrLarge(allocator, rop, op1, op2, a, b, p_need);
}

/// Scalar divided by float `rop = op1 / op2` (`mpf_ui_div`).
pub fn u64Div(allocator: Allocator, rop: *MpfStruct, op1: u64, op2: *const MpfStruct) Allocator.Error!void {
    const limb = [_]Limb{op1};
    const f1 = MpfStruct{
        ._mp_prec = 2,
        ._mp_size = if (op1 == 0) 0 else 1,
        ._mp_exp = 1,
        ._mp_d = @constCast(&limb),
    };
    try div(allocator, rop, &f1, op2);
}

/// Float divided by unsigned 64-bit scalar `rop = op1 / op2` (`mpf_div_ui`).
/// Traps cleanly if `op2 == 0` even in `ReleaseFast` instead of synthesizing a corrupt non-zero limb.
pub fn divU64(allocator: Allocator, rop: *MpfStruct, op1: *const MpfStruct, op2: u64) Allocator.Error!void {
    if (op2 == 0) @panic("mpf_div_ui: division by zero");
    const limb = [_]Limb{op2};
    const f2 = MpfStruct{
        ._mp_prec = 2,
        ._mp_size = 1,
        ._mp_exp = 1,
        ._mp_d = @constCast(&limb),
    };
    try div(allocator, rop, op1, &f2);
}

/// Floating-point square root `rop = sqrt(op)` for `op >= 0` (`mpf_sqrt`).
/// Zero-pads at low end to an even limb-exponent offset `op._mp_exp - target` so `target`
/// covers at least `2 * (allocCount(rop) + 1)` limbs and `mpn_sqrt.sqrtrem` halves the exponent cleanly.
pub fn sqrt(allocator: Allocator, rop: *MpfStruct, op: *const MpfStruct) Allocator.Error!void {
    std.debug.assert(op._mp_size >= 0);
    if (op._mp_size == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }

    // `_mp_prec = ceil(bits/64) + 1` already carries a full guard limb beyond requested bit precision.
    const p_need: usize = @intCast(rop._mp_prec);
    const a_full = core.limbsConst(op);
    const max_in = 2 * p_need;
    const a = if (a_full.len > max_in) a_full[a_full.len - max_in ..] else a_full;
    const exp_i64: i64 = op._mp_exp;
    var target = @max(a.len, 2 * p_need);
    if (((exp_i64 - @as(i64, @intCast(target))) & 1) != 0) {
        target -= 1;
        if (target < a.len) target += 2;
    }
    const pad = target - a.len;
    const root_n = (target + 1) / 2;

    // Normalize into 2*root_n limbs with top limb >= 2^62 and use remainder-free Newton sqrt.
    const odd_t: bool = (target & 1) == 1;
    const lz: usize = @clz(a[a.len - 1]);
    const bit_sh: u6 = @intCast((lz / 2) * 2);
    const sh: u6 = @intCast((if (odd_t) @as(usize, 32) else @as(usize, 0)) + (lz / 2));

    var scratch = memory.ScratchBuffer(512).init(allocator);
    defer scratch.deinit();
    const buf = try scratch.slice(2 * root_n + root_n);
    const u_norm = buf[0 .. 2 * root_n];
    const root_buf = buf[2 * root_n .. 3 * root_n];

    const u_pad = pad + @as(usize, @intFromBool(odd_t));
    if (u_pad > 0) @memset(u_norm[0..u_pad], 0);
    if (bit_sh == 0) {
        @memcpy(u_norm[u_pad .. 2 * root_n], a);
    } else {
        const c_top = limbs_shift.shiftLeft(u_norm[u_pad .. 2 * root_n], a, bit_sh);
        std.debug.assert(c_top == 0);
    }

    try limbs_sqrt.sqrtApproxNormalized(allocator, root_buf, u_norm);
    if (sh > 0) {
        _ = limbs_shift.shiftRight(root_buf, root_buf, sh);
    }
    const half_diff: i64 = @divExact(@as(i64, @intCast(target)) - exp_i64, 2);
    const exp_out: Exp = @intCast(@as(i64, @intCast(root_n)) - half_diff);
    core.setNormalizedLimbs(rop, root_buf, exp_out, false);
}

/// Square root of unsigned 64-bit integer `rop = sqrt(op)` (`mpf_sqrt_ui`).
pub fn sqrtU64(allocator: Allocator, rop: *MpfStruct, op: u64) Allocator.Error!void {
    const limb = [_]Limb{op};
    const f1 = MpfStruct{
        ._mp_prec = 2,
        ._mp_size = if (op == 0) 0 else 1,
        ._mp_exp = 1,
        ._mp_d = @constCast(&limb),
    };
    try sqrt(allocator, rop, &f1);
}

/// Float exponentiation `rop = op1^op2` (`mpf_pow_ui`) via binary square-and-multiply at
/// `getPrec(rop) + 64` internal guard bits.
pub fn powU64(allocator: Allocator, rop: *MpfStruct, op1: *const MpfStruct, op2: u64) Allocator.Error!void {
    if (op2 == 0) {
        init_set.setU64(rop, 1);
        return;
    }
    if (op1._mp_size == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }
    if (op2 == 1) {
        init_set.set(rop, op1);
        return;
    }

    const work_bits: usize = init_set.getPrecision(rop) + 64;
    var acc: MpfStruct = undefined;
    var base: MpfStruct = undefined;
    try init_set.initPrecision(allocator, &acc, work_bits);
    defer init_set.clear(allocator, &acc);
    try init_set.initPrecision(allocator, &base, work_bits);
    defer init_set.clear(allocator, &base);

    init_set.setU64(&acc, 1);
    init_set.set(&base, op1);

    var e = op2;
    while (e > 0) {
        if ((e & 1) == 1) try mul(allocator, &acc, &acc, &base);
        e >>= 1;
        if (e > 0) try mul(allocator, &base, &base, &base);
    }

    init_set.set(rop, &acc);
}

/// Negate `rop = -op` (`mpf_neg`; $O(1)$ sign flip on self-assignment).
pub fn neg(rop: *MpfStruct, op: *const MpfStruct) callconv(.c) void {
    if (rop == op) {
        rop._mp_size = -rop._mp_size;
        return;
    }
    core.setNormalizedLimbs(rop, core.limbsConst(op), op._mp_exp, !core.isNegative(op));
}

/// Absolute value `rop = |op|` (`mpf_abs`).
pub fn abs(rop: *MpfStruct, op: *const MpfStruct) callconv(.c) void {
    if (rop == op) {
        if (rop._mp_size < 0) rop._mp_size = -rop._mp_size;
        return;
    }
    core.setNormalizedLimbs(rop, core.limbsConst(op), op._mp_exp, false);
}

/// Multiply by power of two `rop = op1 * 2^bits` (`mpf_mul_2exp`).
pub fn mul2Exp(allocator: Allocator, rop: *MpfStruct, op1: *const MpfStruct, bits: usize) Allocator.Error!void {
    if (op1._mp_size == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }
    const max_exp_u: usize = @intCast(std.math.maxInt(Exp));
    const limb_shift: Exp = @intCast(@min(bits / 64, max_exp_u));
    const bit_shift: u6 = @intCast(bits % 64);
    const a = core.limbsConst(op1);
    const neg_res = core.isNegative(op1);

    if (bit_shift == 0) {
        core.setNormalizedLimbs(rop, a, op1._mp_exp +| limb_shift, neg_res);
        return;
    }

    var scratch = memory.ScratchBuffer(128).init(allocator);
    defer scratch.deinit();
    const buf = try scratch.slice(a.len + 1);
    buf[a.len] = limbs_shift.shiftLeft(buf[0..a.len], a, bit_shift);
    core.setNormalizedLimbs(rop, buf, (op1._mp_exp +| limb_shift) +| 1, neg_res);
}

/// Divide by power of two `rop = op1 / 2^bits` (`mpf_div_2exp`).
pub fn div2Exp(allocator: Allocator, rop: *MpfStruct, op1: *const MpfStruct, bits: usize) Allocator.Error!void {
    if (op1._mp_size == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }
    const max_exp_u: usize = @intCast(std.math.maxInt(Exp));
    const limb_shift: Exp = @intCast(@min(bits / 64, max_exp_u));
    const bit_shift: u6 = @intCast(bits % 64);
    const a = core.limbsConst(op1);
    const neg_res = core.isNegative(op1);

    if (bit_shift == 0) {
        core.setNormalizedLimbs(rop, a, op1._mp_exp -| limb_shift, neg_res);
        return;
    }

    var scratch = memory.ScratchBuffer(128).init(allocator);
    defer scratch.deinit();
    const buf = try scratch.slice(a.len + 1);
    buf[0] = limbs_shift.shiftRight(buf[1 .. a.len + 1], a, bit_shift);
    core.setNormalizedLimbs(rop, buf, op1._mp_exp -| limb_shift, neg_res);
}

/// Exact signed comparison of `op1` and `op2` (`mpf_cmp`).
pub fn compare(op1: *const MpfStruct, op2: *const MpfStruct) callconv(.c) c_int {
    const s1 = sign(op1);
    const s2 = sign(op2);
    if (s1 < s2) return -1;
    if (s1 > s2) return 1;
    if (s1 == 0) return 0;

    const c = cmpLimbMag(core.limbsConst(op1), op1._mp_exp, core.limbsConst(op2), op2._mp_exp);
    return if (s1 < 0) -c else c;
}

/// Exact comparison between float `op1` and multi-precision integer `op2` (`mpf_cmp_z`).
pub fn compareInteger(op1: *const MpfStruct, op2: *const MpzStruct) callconv(.c) c_int {
    const f2 = MpfStruct{
        ._mp_prec = @max(@as(c_int, 2), @as(c_int, @intCast(integer_core.magnitudeLength(op2)))),
        ._mp_size = op2._mp_size,
        ._mp_exp = @intCast(integer_core.magnitudeLength(op2)),
        ._mp_d = op2._mp_d,
    };
    return compare(op1, &f2);
}

/// Exact comparison between float `op1` and IEEE 754 `f64` `op2` (`mpf_cmp_d`; `0` on `NaN`).
pub fn compareFloat64(op1: *const MpfStruct, op2: f64) callconv(.c) c_int {
    if (std.math.isNan(op2)) return 0;
    const bits: u64 = @bitCast(op2);
    const d_neg = (bits >> 63) != 0;
    const exp_raw: i32 = @intCast((bits >> 52) & 0x7ff);
    const mant: u64 = bits & ((@as(u64, 1) << 52) - 1);
    if (exp_raw == 0x7ff) return if (d_neg) 1 else -1;
    if (exp_raw == 0 and mant == 0) return sign(op1);

    var f2: MpfStruct = undefined;
    var f2_limbs: [3]Limb = undefined;
    f2._mp_prec = 2;
    f2._mp_size = 0;
    f2._mp_exp = 0;
    f2._mp_d = &f2_limbs;
    init_set.setFloat64(&f2, op2);
    return compare(op1, &f2);
}

/// Compare float `op1` against unsigned 64-bit `op2` (`mpf_cmp_ui`).
pub fn compareU64(op1: *const MpfStruct, op2: u64) c_int {
    const limb = [_]Limb{op2};
    const f2 = MpfStruct{
        ._mp_prec = 2,
        ._mp_size = if (op2 == 0) 0 else 1,
        ._mp_exp = 1,
        ._mp_d = @constCast(&limb),
    };
    return compare(op1, &f2);
}

/// Compare float `op1` against signed 64-bit `op2` (`mpf_cmp_si`).
pub fn compareI64(op1: *const MpfStruct, op2: i64) c_int {
    const limb = [_]Limb{@abs(op2)};
    const f2 = MpfStruct{
        ._mp_prec = 2,
        ._mp_size = if (op2 == 0) 0 else (if (op2 < 0) @as(c_int, -1) else 1),
        ._mp_exp = 1,
        ._mp_d = @constCast(&limb),
    };
    return compare(op1, &f2);
}

inline fn alignedTopLimb(limbs: []const Limb, lz: u6, idx_from_top: usize) Limb {
    if (idx_from_top >= limbs.len) return 0;
    const cur = limbs[limbs.len - 1 - idx_from_top];
    if (lz == 0) return cur;
    const next: Limb = if (idx_from_top + 1 < limbs.len) limbs[limbs.len - 2 - idx_from_top] else 0;
    return (cur << lz) | (next >> @intCast(64 - @as(u7, lz)));
}

/// Top-bit equality (`mpf_eq`): returns `true` iff `op1` and `op2` have identical sign,
/// identical MSB position (`bitLength`), and identical leading `nbits` significant bits.
pub fn approxEqual(allocator: Allocator, op1: *const MpfStruct, op2: *const MpfStruct, nbits: usize) Allocator.Error!bool {
    _ = allocator;
    const s1 = sign(op1);
    const s2 = sign(op2);
    if (s1 != s2) return false;
    if (s1 == 0) return true;

    const bl1 = core.bitLength(op1);
    const bl2 = core.bitLength(op2);
    if (bl1 != bl2) return false;
    if (nbits == 0) return true;

    const a = core.limbsConst(op1);
    const b = core.limbsConst(op2);
    const lz_a: u6 = @intCast(@clz(a[a.len - 1]));
    const lz_b: u6 = @intCast(@clz(b[b.len - 1]));
    const max_words = @max(a.len, b.len);

    var rem = nbits;
    var k: usize = 0;
    while (rem > 0 and k < max_words) : (k += 1) {
        const wa = alignedTopLimb(a, lz_a, k);
        const wb = alignedTopLimb(b, lz_b, k);
        if (rem >= 64) {
            if (wa != wb) return false;
            rem -= 64;
        } else {
            const sh: u6 = @intCast(64 - rem);
            return (wa >> sh) == (wb >> sh);
        }
    }
    return true;
}

/// Relative difference `rop = |op1 - op2| / |op1|` (`mpf_reldiff`), or `1` if `op1 == 0 != op2`.
pub fn relativeDifference(allocator: Allocator, rop: *MpfStruct, op1: *const MpfStruct, op2: *const MpfStruct) Allocator.Error!void {
    if (op1._mp_size == 0) {
        if (op2._mp_size == 0) {
            rop._mp_size = 0;
            rop._mp_exp = 0;
        } else {
            init_set.setU64(rop, 1);
        }
        return;
    }
    var diff: MpfStruct = undefined;
    try init_set.initPrecision(allocator, &diff, init_set.getPrecision(rop) + 64);
    defer init_set.clear(allocator, &diff);
    try sub(allocator, &diff, op1, op2);
    abs(&diff, &diff);
    try div(allocator, rop, &diff, op1);
    if (rop._mp_size < 0) rop._mp_size = -rop._mp_size;
}

/// Return `-1`, `0`, or `+1` (`mpf_sgn`).
pub fn sign(op: *const MpfStruct) callconv(.c) c_int {
    if (op._mp_size < 0) return -1;
    if (op._mp_size > 0) return 1;
    return 0;
}

/// Return `true` iff `op` represents an exact mathematical integer (`_mp_exp >= |_mp_size|`).
pub fn isInteger(op: *const MpfStruct) bool {
    if (op._mp_size == 0) return true;
    return op._mp_exp >= @as(Exp, @intCast(core.magnitudeLength(op)));
}

/// Truncate `op` toward zero (`mpf_trunc`), clearing all fractional limbs (`_mp_exp < |_mp_size|`).
pub fn truncate(rop: *MpfStruct, op: *const MpfStruct) callconv(.c) void {
    if (op._mp_size == 0 or op._mp_exp <= 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }
    const n = core.magnitudeLength(op);
    const int_limbs: usize = @intCast(op._mp_exp);
    const a = core.limbsConst(op);
    if (int_limbs >= n) {
        core.setNormalizedLimbs(rop, a, op._mp_exp, core.isNegative(op));
        return;
    }
    core.setNormalizedLimbs(rop, a[n - int_limbs .. n], op._mp_exp, core.isNegative(op));
}

/// Floor toward `-inf` (`mpf_floor`): snapshots `is_neg`/`has_frac` before in-place `trunc`.
pub fn floor(allocator: Allocator, rop: *MpfStruct, op: *const MpfStruct) Allocator.Error!void {
    const is_neg = core.isNegative(op);
    const has_frac = !isInteger(op);
    truncate(rop, op);
    if (is_neg and has_frac) {
        try subU64(allocator, rop, rop, 1);
    }
}

/// Ceiling toward `+inf` (`mpf_ceil`): snapshots `is_neg`/`has_frac` before in-place `trunc`.
pub fn ceiling(allocator: Allocator, rop: *MpfStruct, op: *const MpfStruct) Allocator.Error!void {
    const is_neg = core.isNegative(op);
    const has_frac = !isInteger(op);
    truncate(rop, op);
    if (!is_neg and has_frac) {
        try addU64(allocator, rop, rop, 1);
    }
}

/// Return `true` iff `trunc(op)` fits in `u64` (`0 <= trunc(op) <= maxInt(u64)`).
pub fn fitsU64(op: *const MpfStruct) bool {
    if (op._mp_size == 0 or op._mp_exp <= 0) return true;
    if (op._mp_size < 0) return false;
    return op._mp_exp <= 1;
}

/// Return `true` iff `trunc(op)` fits in `i64`.
pub fn fitsI64(op: *const MpfStruct) bool {
    if (op._mp_size == 0 or op._mp_exp <= 0) return true;
    if (op._mp_exp > 1) return false;
    const v = init_set.getLowLimb(op);
    if (op._mp_size > 0) return v <= std.math.maxInt(i64);
    return v <= @as(u64, std.math.maxInt(i64)) + 1;
}

/// Return `1` iff `0 <= trunc(op) <= max_val`.
fn fitsUnsignedBits(op: *const MpfStruct, max_val: u64) c_int {
    if (op._mp_size == 0 or op._mp_exp <= 0) return 1;
    if (op._mp_size < 0) return 0;
    if (op._mp_exp > 1) return 0;
    return @intFromBool(init_set.getLowLimb(op) <= max_val);
}

/// Return `1` iff `-max_neg_mag <= trunc(op) <= max_pos`.
fn fitsSignedRange(op: *const MpfStruct, max_pos: u64, max_neg_mag: u64) c_int {
    if (op._mp_size == 0 or op._mp_exp <= 0) return 1;
    if (op._mp_exp > 1) return 0;
    const v = init_set.getLowLimb(op);
    if (op._mp_size > 0) return @intFromBool(v <= max_pos);
    return @intFromBool(v <= max_neg_mag);
}

/// Return `1` iff `trunc(op)` fits in C `unsigned long` (`mpf_fits_ulong_p`).
pub fn fitsUnsignedLong(op: *const MpfStruct) callconv(.c) c_int {
    return fitsUnsignedBits(op, std.math.maxInt(c_ulong));
}
/// Return `1` iff `trunc(op)` fits in C `signed long` (`mpf_fits_slong_p`).
pub fn fitsSignedLong(op: *const MpfStruct) callconv(.c) c_int {
    return fitsSignedRange(op, std.math.maxInt(c_long), @as(u64, std.math.maxInt(c_long)) + 1);
}
/// Return `1` iff `trunc(op)` fits in C `unsigned int` (`mpf_fits_uint_p`).
pub fn fitsUnsignedInt(op: *const MpfStruct) callconv(.c) c_int {
    return fitsUnsignedBits(op, std.math.maxInt(c_uint));
}
/// Return `1` iff `trunc(op)` fits in C `int` (`mpf_fits_sint_p`).
pub fn fitsSignedInt(op: *const MpfStruct) callconv(.c) c_int {
    return fitsSignedRange(op, std.math.maxInt(c_int), @as(u64, std.math.maxInt(c_int)) + 1);
}
/// Return `1` iff `trunc(op)` fits in C `unsigned short` (`mpf_fits_ushort_p`).
pub fn fitsUnsignedShort(op: *const MpfStruct) callconv(.c) c_int {
    return fitsUnsignedBits(op, std.math.maxInt(c_ushort));
}
/// Return `1` iff `trunc(op)` fits in C `short` (`mpf_fits_sshort_p`).
pub fn fitsSignedShort(op: *const MpfStruct) callconv(.c) c_int {
    return fitsSignedRange(op, std.math.maxInt(c_short), @as(u64, std.math.maxInt(c_short)) + 1);
}

/// Non-cryptographic `xorshift64*` exponent PRNG (Marsaglia 2003; Vigna 2016) for `random2`.
var f_rng_state: if (@bitSizeOf(usize) >= 64) std.atomic.Value(u64) else u64 =
    if (@bitSizeOf(usize) >= 64) .init(0x517cc1b727220a95) else 0x517cc1b727220a95;
fn nextRand64() u64 {
    if (@bitSizeOf(usize) < 64) {
        var x = f_rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        f_rng_state = x;
        return x *% 0x2545f4914f6cdd1d;
    }
    var cur = f_rng_state.load(.monotonic);
    while (true) {
        var x = cur;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        if (f_rng_state.cmpxchgWeak(cur, x, .monotonic, .monotonic)) |updated| {
            cur = updated;
        } else {
            return x *% 0x2545f4914f6cdd1d;
        }
    }
}

/// Generate adversarial alternating-bit-run float with random exponent in `[-exp_lim, exp_lim]`
/// (`mpf_random2`, capped to `min(|max_size|, rop._mp_prec)` limbs). **Not cryptographically secure.**
pub fn random2(allocator: Allocator, rop: *MpfStruct, max_size: Size, exp_lim: Exp) Allocator.Error!void {
    const is_neg = max_size < 0;
    const abs_max: usize = @intCast(@abs(max_size));
    const max_len: usize = @intCast(@max(@as(c_int, 1), rop._mp_prec));
    const n = @min(abs_max, max_len);
    if (n == 0) {
        rop._mp_size = 0;
        rop._mp_exp = 0;
        return;
    }

    var scratch = memory.ScratchBuffer(128).init(allocator);
    defer scratch.deinit();
    const buf = try scratch.slice(n);
    const limbs_ct = @import("../limbs/constant_time.zig");
    limbs_ct.random2(buf);

    var e: Exp = 0;
    if (exp_lim > 0) {
        const span: u128 = @intCast(exp_lim);
        const r: i128 = @intCast(@as(u128, nextRand64()) % (2 * span + 1));
        e = @intCast(r - @as(i128, exp_lim));
    }
    core.setNormalizedLimbs(rop, buf, e, is_neg);
}

// Public C ABI wrappers

fn c_add(rop: *MpfStruct, op1: *const MpfStruct, op2: *const MpfStruct) callconv(.c) void {
    add(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_addUi(rop: *MpfStruct, op1: *const MpfStruct, op2: c_ulong) callconv(.c) void {
    addU64(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_sub(rop: *MpfStruct, op1: *const MpfStruct, op2: *const MpfStruct) callconv(.c) void {
    sub(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_uiSub(rop: *MpfStruct, op1: c_ulong, op2: *const MpfStruct) callconv(.c) void {
    u64Sub(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_subUi(rop: *MpfStruct, op1: *const MpfStruct, op2: c_ulong) callconv(.c) void {
    subU64(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_mul(rop: *MpfStruct, op1: *const MpfStruct, op2: *const MpfStruct) callconv(.c) void {
    mul(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_mulUi(rop: *MpfStruct, op1: *const MpfStruct, op2: c_ulong) callconv(.c) void {
    mulU64(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_div(rop: *MpfStruct, op1: *const MpfStruct, op2: *const MpfStruct) callconv(.c) void {
    div(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_uiDiv(rop: *MpfStruct, op1: c_ulong, op2: *const MpfStruct) callconv(.c) void {
    u64Div(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_divUi(rop: *MpfStruct, op1: *const MpfStruct, op2: c_ulong) callconv(.c) void {
    divU64(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_sqrt(rop: *MpfStruct, op: *const MpfStruct) callconv(.c) void {
    sqrt(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_sqrtUi(rop: *MpfStruct, op: c_ulong) callconv(.c) void {
    sqrtU64(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_powUi(rop: *MpfStruct, op1: *const MpfStruct, op2: c_ulong) callconv(.c) void {
    powU64(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_mul2exp(rop: *MpfStruct, op1: *const MpfStruct, op2: BitCnt) callconv(.c) void {
    mul2Exp(memory.mpAllocator(), rop, op1, @intCast(op2)) catch |err| memory.abortOnOom(err);
}
fn c_div2exp(rop: *MpfStruct, op1: *const MpfStruct, op2: BitCnt) callconv(.c) void {
    div2Exp(memory.mpAllocator(), rop, op1, @intCast(op2)) catch |err| memory.abortOnOom(err);
}
fn c_cmpUi(op1: *const MpfStruct, op2: c_ulong) callconv(.c) c_int {
    return compareU64(op1, op2);
}
fn c_cmpSi(op1: *const MpfStruct, op2: c_long) callconv(.c) c_int {
    return compareI64(op1, op2);
}
fn c_eq(op1: *const MpfStruct, op2: *const MpfStruct, nbits: BitCnt) callconv(.c) c_int {
    return @intFromBool(approxEqual(memory.mpAllocator(), op1, op2, @intCast(nbits)) catch |err| memory.abortOnOom(err));
}
fn c_reldiff(rop: *MpfStruct, op1: *const MpfStruct, op2: *const MpfStruct) callconv(.c) void {
    relativeDifference(memory.mpAllocator(), rop, op1, op2) catch |err| memory.abortOnOom(err);
}
fn c_ceil(rop: *MpfStruct, op: *const MpfStruct) callconv(.c) void {
    ceiling(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_floor(rop: *MpfStruct, op: *const MpfStruct) callconv(.c) void {
    floor(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}
fn c_integerP(op: *const MpfStruct) callconv(.c) c_int {
    return @intFromBool(isInteger(op));
}
fn c_random2(rop: *MpfStruct, max_size: Size, exp_lim: Exp) callconv(.c) void {
    random2(memory.mpAllocator(), rop, max_size, exp_lim) catch |err| memory.abortOnOom(err);
}

/// Export C ABI `mpf_{add,sub,mul,div,sqrt,pow_ui,neg,abs,*_2exp,cmp*,eq,reldiff,sgn,integer_p,trunc,floor,ceil,fits*,random2}` symbols.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpf_add", "__gmpf_add", c_add);
    types.exportDual("mpf_add_ui", "__gmpf_add_ui", c_addUi);
    types.exportDual("mpf_sub", "__gmpf_sub", c_sub);
    types.exportDual("mpf_ui_sub", "__gmpf_ui_sub", c_uiSub);
    types.exportDual("mpf_sub_ui", "__gmpf_sub_ui", c_subUi);
    types.exportDual("mpf_mul", "__gmpf_mul", c_mul);
    types.exportDual("mpf_mul_ui", "__gmpf_mul_ui", c_mulUi);
    types.exportDual("mpf_div", "__gmpf_div", c_div);
    types.exportDual("mpf_ui_div", "__gmpf_ui_div", c_uiDiv);
    types.exportDual("mpf_div_ui", "__gmpf_div_ui", c_divUi);
    types.exportDual("mpf_sqrt", "__gmpf_sqrt", c_sqrt);
    types.exportDual("mpf_sqrt_ui", "__gmpf_sqrt_ui", c_sqrtUi);
    types.exportDual("mpf_pow_ui", "__gmpf_pow_ui", c_powUi);
    types.exportDual("mpf_neg", "__gmpf_neg", neg);
    types.exportDual("mpf_abs", "__gmpf_abs", abs);
    types.exportDual("mpf_mul_2exp", "__gmpf_mul_2exp", c_mul2exp);
    types.exportDual("mpf_div_2exp", "__gmpf_div_2exp", c_div2exp);

    types.exportDual("mpf_cmp", "__gmpf_cmp", compare);
    types.exportDual("mpf_cmp_z", "__gmpf_cmp_z", compareInteger);
    types.exportDual("mpf_cmp_d", "__gmpf_cmp_d", compareFloat64);
    types.exportDual("mpf_cmp_ui", "__gmpf_cmp_ui", c_cmpUi);
    types.exportDual("mpf_cmp_si", "__gmpf_cmp_si", c_cmpSi);
    types.exportDual("mpf_eq", "__gmpf_eq", c_eq);
    types.exportDual("mpf_reldiff", "__gmpf_reldiff", c_reldiff);
    types.exportDual("mpf_sgn", "__gmpf_sgn", sign);

    types.exportDual("mpf_ceil", "__gmpf_ceil", c_ceil);
    types.exportDual("mpf_floor", "__gmpf_floor", c_floor);
    types.exportDual("mpf_trunc", "__gmpf_trunc", truncate);
    types.exportDual("mpf_integer_p", "__gmpf_integer_p", c_integerP);
    types.exportDual("mpf_fits_ulong_p", "__gmpf_fits_ulong_p", fitsUnsignedLong);
    types.exportDual("mpf_fits_slong_p", "__gmpf_fits_slong_p", fitsSignedLong);
    types.exportDual("mpf_fits_uint_p", "__gmpf_fits_uint_p", fitsUnsignedInt);
    types.exportDual("mpf_fits_sint_p", "__gmpf_fits_sint_p", fitsSignedInt);
    types.exportDual("mpf_fits_ushort_p", "__gmpf_fits_ushort_p", fitsUnsignedShort);
    types.exportDual("mpf_fits_sshort_p", "__gmpf_fits_sshort_p", fitsSignedShort);
    types.exportDual("mpf_random2", "__gmpf_random2", c_random2);
}

test "mpf arithmetic sqrt floor ceil set_str get_str" {
    const allocator = std.testing.allocator;
    var a: MpfStruct = undefined;
    var b: MpfStruct = undefined;
    var c: MpfStruct = undefined;
    try init_set.initPrecision(allocator, &a, 256);
    defer init_set.clear(allocator, &a);
    try init_set.initPrecision(allocator, &b, 256);
    defer init_set.clear(allocator, &b);
    try init_set.initPrecision(allocator, &c, 256);
    defer init_set.clear(allocator, &c);

    init_set.setU64(&a, 2);
    try sqrt(allocator, &b, &a);
    try mul(allocator, &c, &b, &b);
    try sub(allocator, &c, &c, &a);
    abs(&c, &c);
    try std.testing.expect(compareFloat64(&c, 1e-70) < 0);

    try std.testing.expectEqual(init_set.ParseResult.ok, try init_set.parseSlice(allocator, &a, "-123.45e2", 10));
    try std.testing.expectEqual(@as(i64, -12345), init_set.getI64(&a));

    init_set.setFloat64(&a, -3.25);
    try floor(allocator, &b, &a);
    try ceiling(allocator, &c, &a);
    try std.testing.expectEqual(@as(i64, -4), init_set.getI64(&b));
    try std.testing.expectEqual(@as(i64, -3), init_set.getI64(&c));
}

test "mpf _mp_prec stored limb invariant" {
    const allocator = std.testing.allocator;
    var x1: MpfStruct = undefined;
    var x2: MpfStruct = undefined;
    var tmp: MpfStruct = undefined;
    try init_set.initPrecision(allocator, &x1, 64);
    defer init_set.clear(allocator, &x1);
    try init_set.initPrecision(allocator, &x2, 64);
    defer init_set.clear(allocator, &x2);
    try init_set.initPrecision(allocator, &tmp, 64);
    defer init_set.clear(allocator, &tmp);

    try std.testing.expectEqual(@as(c_int, 2), x1._mp_prec);

    init_set.setU64(&x1, 1);
    try mul2Exp(allocator, &x1, &x1, 128);
    init_set.setU64(&tmp, 1);
    try mul2Exp(allocator, &tmp, &tmp, 64);
    try sub(allocator, &x2, &x1, &tmp);
    try add(allocator, &x1, &x1, &x2);
    try std.testing.expect(core.magnitudeLength(&x1) <= @as(usize, @intCast(x1._mp_prec)));

    init_set.setU64(&tmp, 1);
    try mul2Exp(allocator, &tmp, &tmp, 64);
    try div2Exp(allocator, &tmp, &tmp, 1);
    try add(allocator, &x1, &x1, &tmp);
    try std.testing.expect(core.magnitudeLength(&x1) <= @as(usize, @intCast(x1._mp_prec)));

    init_set.setU64(&x2, 1);
    try mul2Exp(allocator, &x2, &x2, 64);
    try addU64(allocator, &x2, &x2, 1);
    try mul(allocator, &x1, &x2, &x2);
    try std.testing.expect(core.magnitudeLength(&x1) <= @as(usize, @intCast(x1._mp_prec)));

    init_set.setU64(&tmp, 1);
    init_set.setU64(&x2, 3);
    try div(allocator, &x1, &tmp, &x2);
    try std.testing.expect(core.magnitudeLength(&x1) <= @as(usize, @intCast(x1._mp_prec)));

    try random2(allocator, &x1, 10, 5);
    try std.testing.expect(core.magnitudeLength(&x1) <= @as(usize, @intCast(x1._mp_prec)));

    var x3: MpfStruct = undefined;
    try init_set.initPrecision(allocator, &x3, 192);
    defer init_set.clear(allocator, &x3);
    init_set.setU64(&tmp, 1);
    init_set.setU64(&x2, 7);
    try div(allocator, &x3, &tmp, &x2);
    const orig_prec = init_set.getPrecision(&x3);
    init_set.setPrecisionRaw(&x3, 64);
    try std.testing.expect(core.magnitudeLength(&x3) <= @as(usize, @intCast(x3._mp_prec)));
    init_set.setPrecisionRaw(&x3, orig_prec);

    // eq with nbits > maxInt(i64) (including maxInt(usize)) must not overflow/panic
    init_set.setFloat64(&tmp, 1.0);
    init_set.setFloat64(&x2, 1.5);
    try std.testing.expect(!(try approxEqual(allocator, &tmp, &x2, std.math.maxInt(usize))));
    try std.testing.expect(try approxEqual(allocator, &tmp, &tmp, std.math.maxInt(usize)));
    // mul2exp/div2exp with huge shift must saturate safely without Exp overflow
    const huge_shift: usize = @as(usize, 1) << (@bitSizeOf(usize) - 2);
    try mul2Exp(allocator, &x1, &tmp, huge_shift);
    try div2Exp(allocator, &x1, &tmp, huge_shift);
}

test "mpf divQuotientApprox and sqrtApproxNormalized accuracy across precisions and extremes" {
    const allocator = std.testing.allocator;
    const precs = [_]usize{ 64, 192, 256, 512, 4096 };
    var rd: MpfStruct = undefined;
    var tol: MpfStruct = undefined;
    try init_set.initPrecision(allocator, &rd, 128);
    defer init_set.clear(allocator, &rd);
    try init_set.initPrecision(allocator, &tol, 128);
    defer init_set.clear(allocator, &tol);

    for (precs) |bits| {
        var a: MpfStruct = undefined;
        var b: MpfStruct = undefined;
        var q: MpfStruct = undefined;
        var check: MpfStruct = undefined;
        try init_set.initPrecision(allocator, &a, bits);
        defer init_set.clear(allocator, &a);
        try init_set.initPrecision(allocator, &b, bits);
        defer init_set.clear(allocator, &b);
        try init_set.initPrecision(allocator, &q, bits);
        defer init_set.clear(allocator, &q);
        try init_set.initPrecision(allocator, &check, bits);
        defer init_set.clear(allocator, &check);

        init_set.setU64(&tol, 1);
        try div2Exp(allocator, &tol, &tol, bits - 2);

        // 1. a < b (zero top quotient limb) and a > b via random2 + div + mul roundtrip
        try random2(allocator, &a, @intCast(bits / 64 + 1), 3);
        try random2(allocator, &b, @intCast(bits / 64 + 1), 5);
        try div(allocator, &q, &a, &b);
        try mul(allocator, &check, &q, &b);
        try relativeDifference(allocator, &rd, &check, &a);
        try std.testing.expect(compare(&rd, &tol) < 0);

        // 2. Adversarial divisor near top-limb equality (exercises truncated-divisor carry/addback)
        const bn: usize = @min(@as(usize, @intCast(b._mp_prec)), 6);
        if (bn >= 3) {
            const max = std.math.maxInt(Limb);
            @memset(b._mp_d.?[0..bn], max);
            b._mp_d.?[bn - 1] = 1;
            b._mp_d.?[bn - 2] = 0;
            b._mp_size = @intCast(bn);
            b._mp_exp = 1;
            @memset(a._mp_d.?[0..bn], max);
            a._mp_size = @intCast(bn);
            a._mp_exp = 1;
            try div(allocator, &q, &a, &b);
            try mul(allocator, &check, &q, &b);
            try relativeDifference(allocator, &rd, &check, &a);
            try std.testing.expect(compare(&rd, &tol) < 0);
        }

        // 3. sqrt + square roundtrip
        try random2(allocator, &a, @intCast(bits / 64 + 1), 4);
        if (a._mp_size < 0) a._mp_size = -a._mp_size;
        try sqrt(allocator, &q, &a);
        try mul(allocator, &check, &q, &q);
        try relativeDifference(allocator, &rd, &check, &a);
        try std.testing.expect(compare(&rd, &tol) < 0);
    }
}

test "mpf approxEqual exact top-bit semantics and extreme-exponent overflow safety" {
    const allocator = std.testing.allocator;
    var a: MpfStruct = undefined;
    var b: MpfStruct = undefined;
    try init_set.initPrecision(allocator, &a, 256);
    defer init_set.clear(allocator, &a);
    try init_set.initPrecision(allocator, &b, 256);
    defer init_set.clear(allocator, &b);

    // 1.5 = 1.10000000_2 vs 1.5 - 2^-8 = 1.01111111_2: differ at bit 2!
    init_set.setFloat64(&a, 1.5);
    init_set.setFloat64(&b, 1.5 - std.math.ldexp(@as(f64, 1.0), -8));
    try std.testing.expect(try approxEqual(allocator, &a, &b, 0));
    try std.testing.expect(try approxEqual(allocator, &a, &b, 1));
    try std.testing.expect(!(try approxEqual(allocator, &a, &b, 2)));
    try std.testing.expect(!(try approxEqual(allocator, &a, &b, 8)));

    // 1.5 vs 1.5 + 2^-8 = 1.100000001_2: agree on top 8 bits, differ at bit 9.
    init_set.setFloat64(&b, 1.5 + std.math.ldexp(@as(f64, 1.0), -8));
    try std.testing.expect(try approxEqual(allocator, &a, &b, 8));
    try std.testing.expect(!(try approxEqual(allocator, &a, &b, 9)));

    // Different bit lengths (1.0 vs 2.0) must return false even for nbits == 0.
    init_set.setFloat64(&a, 1.0);
    init_set.setFloat64(&b, 2.0);
    try std.testing.expect(!(try approxEqual(allocator, &a, &b, 0)));

    // Extreme-exponent addSigned and approxEqual must not overflow i64 exponent arithmetic.
    const limb1 = [_]Limb{1};
    const hi_f = MpfStruct{ ._mp_prec = 2, ._mp_size = 1, ._mp_exp = std.math.maxInt(types.Exponent), ._mp_d = @constCast(&limb1) };
    const lo_f = MpfStruct{ ._mp_prec = 2, ._mp_size = 1, ._mp_exp = std.math.minInt(types.Exponent), ._mp_d = @constCast(&limb1) };
    try std.testing.expect(!(try approxEqual(allocator, &hi_f, &lo_f, 1)));
    try std.testing.expect(try approxEqual(allocator, &hi_f, &hi_f, 64));
    try add(allocator, &a, &hi_f, &lo_f);
    try std.testing.expectEqual(std.math.maxInt(types.Exponent), a._mp_exp);

    // random2 with huge exp_lim (> maxInt(i64)/2) must not overflow.
    try random2(allocator, &b, 2, std.math.maxInt(types.Exponent));
}
