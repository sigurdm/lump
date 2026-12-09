// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integer exponentiation, modular exponentiation (variable-time & constant-time),
//! integer roots, and perfect-square / perfect-power predicates (`mpz_*`).
//!
//! Algorithms and literature:
//! - Sliding-window Montgomery exponentiation (`powmOddMont`): Peter L. Montgomery,
//!   "Modular Multiplication Without Trial Division", Math. Comp. 44(170), 1985;
//!   Donald E. Knuth, *TAOCP*, Vol. 2, §4.6.3; Menezes, van Oorschot, Vanstone,
//!   *Handbook of Applied Cryptography*, CRC Press, 1996, Algorithm 14.85.
//! - Sub-quadratic Montgomery `REDC_N` (`montRedcN` + Mulders short product `mulLow` +
//!   quadratic Hensel inverse lift `computeNegInvModBn`): Thom Mulders, "On Short Multiplications
//!   and Divisions", Applicable Algebra in Eng., Comm. & Computing 11, 2000, pp. 69–88;
//!   Brent & Zimmermann, *Modern Computer Arithmetic*, 2010, §1.7.2 & §2.4.2.
//! - Constant-time modular exponentiation (`powmSec`): delegates to `mpn/sec.zig` using full
//!   allocated exponent limb bit-width (`exp._mp_alloc * 64` when `> 0`) and uniform base
//!   reduction so neither leading zero limbs of `exp` nor base sign/zero-value leak.
//! - Integer $n$-th root (`rootImpl`): precision-doubling Newton iteration seeded from top
//!   53 bits via IEEE `f64` (Brent & Zimmermann 2010, §1.5), with exact full-precision verification/adjustment.
//! - Perfect power (`perfectPowerP`): factor stripping with trial primes `< 1000`, exponent GCD
//!   reduction, and root testing up to `floor(bitLen(u) / 9) + 1`.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const limbs_sqrt = @import("../limbs/square_root.zig");
const limbs_ct = @import("../limbs/constant_time.zig");
const mpn_add = @import("../limbs/add_sub.zig");
const limbs_mul = @import("../limbs/multiplication.zig");
const limbs_div = @import("../limbs/division.zig");
const limbs_shift = @import("../limbs/shift_bit.zig");
const mpn_thresholds = @import("../limbs/thresholds.zig");
const mpn_kernels = @import("../limbs/kernels.zig");
const core = @import("core.zig");
const init_set = @import("init_set.zig");
const arith = @import("arithmetic.zig");
const div = @import("division.zig");
const nt = @import("number_theory.zig");
const bit = @import("bitwise.zig");

const Allocator = std.mem.Allocator;
const Limb = types.Limb;
const MpzStruct = types.MpzStruct;

/// Integer exponentiation `rop = base^exp` via binary square-and-multiply (`mpz_pow_ui`).
pub fn powU64(allocator: Allocator, rop: *MpzStruct, base: *const MpzStruct, exp: u64) Allocator.Error!void {
    if (exp == 0) {
        try init_set.setU64(allocator, rop, 1);
        return;
    }
    if (base._mp_size == 0) {
        rop._mp_size = 0;
        return;
    }
    if (exp == 1) {
        try init_set.set(allocator, rop, base);
        return;
    }

    const res_neg = core.isNegative(base) and ((exp & 1) == 1);
    var acc: MpzStruct = undefined;
    var b: MpzStruct = undefined;
    init_set.init(&acc);
    defer init_set.clear(allocator, &acc);
    init_set.init(&b);
    defer init_set.clear(allocator, &b);

    try init_set.setU64(allocator, &acc, 1);
    try arith.abs(allocator, &b, base);

    var e = exp;
    while (e > 0) {
        if ((e & 1) == 1) {
            try arith.mul(allocator, &acc, &acc, &b);
        }
        e >>= 1;
        if (e > 0) {
            try arith.mul(allocator, &b, &b, &b);
        }
    }

    if (res_neg and acc._mp_size > 0) acc._mp_size = -acc._mp_size;
    try init_set.set(allocator, rop, &acc);
}

/// Unsigned-scalar base exponentiation `rop = base^exp` (`mpz_ui_pow_ui`).
pub fn u64PowU64(allocator: Allocator, rop: *MpzStruct, base: u64, exp: u64) Allocator.Error!void {
    const base_limbs = [_]Limb{base};
    const b = MpzStruct{
        ._mp_alloc = 0,
        ._mp_size = if (base == 0) 0 else 1,
        ._mp_d = @constCast(&base_limbs),
    };
    try powU64(allocator, rop, &b, exp);
}

fn c_powUi(rop: *MpzStruct, base: *const MpzStruct, exp: c_ulong) callconv(.c) void {
    powU64(memory.mpAllocator(), rop, base, exp) catch |err| memory.abortOnOom(err);
}

fn c_uiPowUi(rop: *MpzStruct, base: c_ulong, exp: c_ulong) callconv(.c) void {
    u64PowU64(memory.mpAllocator(), rop, base, exp) catch |err| memory.abortOnOom(err);
}

/// Basecase Montgomery reduction (REDC_1 with deferred carry accumulation).
/// Computes `res = t * B^(-n) mod m` for `t < B^n * m`, clobbering `t[0..2*n]`.
fn montRedc(res: []Limb, t: []Limb, m: []const Limb, m_inv: Limb) void {
    mpn_kernels.montgomeryReduce1(res, t, m, m_inv);
}

/// Low half-product `rp[0..n] = (a[0..n] * b[0..n]) mod B^n` (Mulders 2000 recursion).
inline fn mulLow(allocator: Allocator, rp: []Limb, a: []const Limb, b: []const Limb) Allocator.Error!void {
    return limbs_mul.mulLow(allocator, rp, a, b);
}

/// Compute `neg_inv[0..n] = -m^(-1) mod B^n` for odd `m[0..n]` via quadratic Hensel lifting.
inline fn computeNegInvModBn(allocator: Allocator, neg_inv: []Limb, m: []const Limb) Allocator.Error!void {
    return limbs_mul.negateInvertModBasePower(allocator, neg_inv, m);
}

/// Sub-quadratic Montgomery reduction (`REDC_N`): computes `res = t * B^(-n) mod m`.
/// Requires `neg_inv == -m^(-1) mod B^n` and `tmp.len >= 3 * n + 3`.
///
/// Uses Mulders `mulLow` for `q = t_lo * (-m^(-1)) mod B^n` and Mulders `mulHigh` with
/// 1 low guard limb (`q_pad = q*B`, `m_pad = m*B`) to recover the exact high half
/// `floor((q * m) / B^n)` deterministically: because `(q * m) mod B^n = B^n - t_lo`
/// fixes the exact `(n - 1)`-th limb `exact_lo_top` and `mulHigh` underestimates by
/// `< 4*(n+1) << B`, the carry out of the guard limb is strictly `@intFromBool(h[0] > exact_lo_top)`.
pub fn montgomeryReduceN(allocator: Allocator, res: []Limb, t: []const Limb, m: []const Limb, neg_inv: []const Limb, tmp: []Limb) Allocator.Error!void {
    const n = m.len;
    std.debug.assert(n >= 1 and res.len == n and t.len >= 2 * n and neg_inv.len == n and tmp.len >= 3 * n + 3);

    // Check whether t[0..n] is zero and simultaneously determine borrow into limb n - 1 of (B^n - t[0..n]).
    var lo_lt_top_nz = false;
    for (t[0 .. n - 1]) |v| {
        if (v != 0) {
            lo_lt_top_nz = true;
            break;
        }
    }
    if (!lo_lt_top_nz and t[n - 1] == 0) {
        // t[0..n] == 0 => q == 0 => result is t[n..2*n] (mod m)
        @memcpy(res, t[n .. 2 * n]);
        if (limbs_shift.compare(res, m) >= 0) {
            _ = mpn_add.subEqual(res, res, m);
        }
        return;
    }

    const q_pad = tmp[0 .. n + 1];
    const m_pad = tmp[n + 1 .. 2 * n + 2];
    const h_ext = tmp[2 * n + 2 .. 3 * n + 3];

    q_pad[0] = 0;
    try mulLow(allocator, q_pad[1 .. n + 1], t[0..n], neg_inv);
    m_pad[0] = 0;
    @memcpy(m_pad[1 .. n + 1], m);
    try limbs_mul.mulHigh(allocator, h_ext, q_pad, m_pad);

    // Exact limb (n - 1) of (q * m) mod B^n = B^n - t[0..n].
    const exact_lo_top: Limb = if (lo_lt_top_nz) ~t[n - 1] else (0 -% t[n - 1]);
    std.debug.assert((exact_lo_top -% h_ext[0]) <= 4 * (n + 1));
    const guard_carry: Limb = @intFromBool(h_ext[0] > exact_lo_top);

    // Combine low_carry (= 1 since t[0..n] != 0) + guard_carry into one add1.
    var hi_carry = mpn_add.addEqual(res, t[n .. 2 * n], h_ext[1 .. n + 1]);
    hi_carry += mpn_add.addLimb(res, res, 1 + guard_carry);
    if (hi_carry != 0 or limbs_shift.compare(res, m) >= 0) {
        const br = mpn_add.subEqual(res, res, m);
        std.debug.assert(hi_carry == br);
    }
}

const MontCtx = struct {
    allocator: Allocator,
    m: []const Limb,
    m_inv: Limb,
    neg_inv_n: ?[]const Limb,
    prod: []Limb,
    redc_tmp: []Limb,

    inline fn redc(self: *const MontCtx, res: []Limb) Allocator.Error!void {
        if (self.neg_inv_n) |nin| {
            try montgomeryReduceN(self.allocator, res, self.prod, self.m, nin, self.redc_tmp);
        } else {
            montRedc(res, self.prod, self.m, self.m_inv);
        }
    }

    inline fn mul(self: *const MontCtx, res: []Limb, a: []const Limb, b: []const Limb) Allocator.Error!void {
        const n = self.m.len;
        try limbs_mul.mulEqual(self.allocator, self.prod[0 .. 2 * n], a, b);
        try self.redc(res);
    }

    inline fn sqr(self: *const MontCtx, res: []Limb, a: []const Limb) Allocator.Error!void {
        const n = self.m.len;
        try limbs_mul.square(self.allocator, self.prod[0 .. 2 * n], a);
        try self.redc(res);
    }
};

inline fn getExpBit(e: []const Limb, pos: usize) usize {
    return @intCast((e[pos >> 6] >> @as(u6, @truncate(pos))) & 1);
}

/// Select optimal odd-base sliding-window width `k in {1, 3, 4, 5, 6, 7}` (`2^(k-1)` odd precomp slots)
/// balancing table setup cost against per-bit multiplications.
fn chooseWindowWidth(total_bits: usize) u5 {
    if (total_bits < 24) return 1;
    if (total_bits < 96) return 3;
    if (total_bits < 256) return 4;
    if (total_bits < 1024) return 5;
    if (total_bits < 4096) return 6;
    return 7;
}

/// Sliding-window Montgomery exponentiation modulo odd `m`, dispatching `montRedc` vs `montRedcN`
/// at `thresholds.mont_redc_n_min`. Assumes `0 < b_cur < m`, `exp > 0`, and `m` odd.
fn powmOddMont(
    allocator: Allocator,
    rop: *MpzStruct,
    b_cur: *const MpzStruct,
    exp: *const MpzStruct,
    m: *const MpzStruct,
) Allocator.Error!void {
    const ml = core.limbsConst(m);
    const n = ml.len;
    std.debug.assert(n >= 1 and (ml[0] & 1) == 1);

    var inv: Limb = ml[0];
    for (0..6) |_| inv *%= 2 -% (ml[0] *% inv);
    const m_inv: Limb = 0 -% inv;

    const e_limbs = core.limbsConst(exp);
    const total_bits = core.bitLength(exp);
    const win_k: u5 = chooseWindowWidth(total_bits);
    const tbl_slots: usize = @as(usize, 1) << (win_k - 1);
    const use_redc_n = n >= mpn_thresholds.montgomery_reduce_n_min;

    var scratch = memory.ScratchBuffer(512).init(allocator);
    defer scratch.deinit();
    const dvd_len = 2 * n + 1;
    const q_len = n + 2;
    const redc_extra: usize = if (use_redc_n) 4 * n + 3 else 0;
    const total = n + q_len + dvd_len + (2 * n) + n + n + tbl_slots * n + redc_extra;
    const mem = try scratch.slice(total);

    var off: usize = 0;
    const r2 = mem[off .. off + n];
    off += n;
    const q_init = mem[off .. off + q_len];
    off += q_len;
    const dvd = mem[off .. off + dvd_len];
    off += dvd_len;
    const prod = mem[off .. off + 2 * n];
    off += 2 * n;
    const acc = mem[off .. off + n];
    off += n;
    const b2 = mem[off .. off + n];
    off += n;
    const table_raw = mem[off .. off + tbl_slots * n];
    off += tbl_slots * n;

    var neg_inv_n: ?[]const Limb = null;
    var redc_tmp: []Limb = &.{};
    if (use_redc_n) {
        const nin = mem[off .. off + n];
        off += n;
        redc_tmp = mem[off .. off + 3 * n + 3];
        try computeNegInvModBn(allocator, nin, ml);
        neg_inv_n = nin;
    }

    const ctx = MontCtx{
        .allocator = allocator,
        .m = ml,
        .m_inv = m_inv,
        .neg_inv_n = neg_inv_n,
        .prod = prod,
        .redc_tmp = redc_tmp,
    };

    // Compute R^2 mod m = B^(2*n) mod m via single division
    @memset(dvd[0 .. 2 * n], 0);
    dvd[2 * n] = 1;
    try limbs_div.divRem(allocator, q_init.ptr, r2.ptr, 0, dvd[0 .. 2 * n + 1], ml);

    // b_pad in Montgomery form -> table[0]
    @memset(acc, 0);
    const bl = core.limbsConst(b_cur);
    @memcpy(acc[0..bl.len], bl);
    try ctx.mul(table_raw[0..n], acc, r2);

    if (tbl_slots > 1) {
        try ctx.sqr(b2, table_raw[0..n]);
        for (1..tbl_slots) |i| {
            try ctx.mul(
                table_raw[i * n .. (i + 1) * n],
                table_raw[(i - 1) * n .. i * n],
                b2,
            );
        }
    }

    var is_first = true;
    var pos: usize = total_bits;
    while (pos > 0) {
        pos -= 1;
        if (getExpBit(e_limbs, pos) == 0) {
            try ctx.sqr(acc, acc);
            continue;
        }
        var best_val: usize = 1;
        var best_len: usize = 1;
        if (win_k > 1) {
            var win_val: usize = 1;
            var look: usize = pos;
            var steps: usize = 1;
            while (steps < win_k and look > 0) {
                look -= 1;
                steps += 1;
                win_val = (win_val << 1) | getExpBit(e_limbs, look);
                if ((win_val & 1) == 1) {
                    best_val = win_val;
                    best_len = steps;
                }
            }
        }
        const slot = (best_val - 1) >> 1;
        if (is_first) {
            @memcpy(acc, table_raw[slot * n .. (slot + 1) * n]);
            is_first = false;
        } else {
            for (0..best_len) |_| {
                try ctx.sqr(acc, acc);
            }
            try ctx.mul(acc, acc, table_raw[slot * n .. (slot + 1) * n]);
        }
        pos -= (best_len - 1);
    }

    // Convert acc from Montgomery form back to standard representation
    @memcpy(prod[0..n], acc);
    @memset(prod[n .. 2 * n], 0);
    try ctx.redc(b2);
    try core.setMagnitude(allocator, rop, b2, false);
}

/// Mask `buf[0..w]` in-place modulo `2^k` (where `w == (k + 63) / 64`).
inline fn maskMod2k(buf: []Limb, k: usize) void {
    const rem_bits: u6 = @intCast(k & 63);
    if (rem_bits != 0) {
        buf[buf.len - 1] &= (@as(Limb, 1) << rem_bits) - 1;
    }
}

/// Compute `out[0..w] = b_cur^|exp| mod 2^k` (`k >= 1`, `w == (k + 63) / 64`).
fn powm2k(
    allocator: Allocator,
    out: []Limb,
    b_cur: *const MpzStruct,
    exp: *const MpzStruct,
    k: usize,
) Allocator.Error!void {
    const w = out.len;
    std.debug.assert(k >= 1 and w == (k + 63) / 64);
    @memset(out, 0);

    const bl = core.limbsConst(b_cur);
    if (bl.len == 0) return;

    const e_limbs = core.limbsConst(exp);
    const e_total_bits = core.bitLength(exp);
    if (e_total_bits == 0) {
        out[0] = 1;
        return;
    }

    const b_odd = (bl[0] & 1) == 1;
    if (k == 1) {
        out[0] = if (b_odd) 1 else 0;
        return;
    }

    if (!b_odd) {
        // Count trailing zeros in b_cur; if |exp| * tz >= k, result is 0 mod 2^k.
        var tz: usize = 0;
        for (bl) |limb| {
            if (limb == 0) {
                tz += 64;
            } else {
                tz += @ctz(limb);
                break;
            }
        }
        if (e_limbs.len > 1) return;
        const e_u64 = e_limbs[0];
        if (e_u64 >= (k + tz - 1) / tz) return;
    }

    // By Carmichael's theorem, for odd b and k >= 3, b^(2^(k-2)) == 1 (mod 2^k);
    // for k == 2, b^2 == 1 (mod 4). So reduce exponent bit-length accordingly.
    const eff_bits: usize = if (b_odd)
        @min(e_total_bits, if (k <= 2) @as(usize, 1) else k - 2)
    else
        e_total_bits;

    // Fast 1-limb path when k <= 64
    if (w == 1) {
        const mask: Limb = if (k == 64) std.math.maxInt(Limb) else ((@as(Limb, 1) << @intCast(k)) - 1);
        const base1: Limb = bl[0] & mask;
        var acc: Limb = 1;
        var pos: usize = eff_bits;
        while (pos > 0) {
            pos -= 1;
            acc = (acc *% acc) & mask;
            if (getExpBit(e_limbs, pos) != 0) {
                acc = (acc *% base1) & mask;
            }
        }
        out[0] = acc;
        return;
    }

    var sc: memory.ScratchBuffer(256) = .init(allocator);
    defer sc.deinit();
    const mem = try sc.slice(3 * w);
    const b_mod = mem[0..w];
    const acc = mem[w .. 2 * w];
    const tmp = mem[2 * w .. 3 * w];

    @memset(b_mod, 0);
    const copy_n = @min(bl.len, w);
    @memcpy(b_mod[0..copy_n], bl[0..copy_n]);
    maskMod2k(b_mod, k);

    @memset(acc, 0);
    acc[0] = 1;

    var pos: usize = eff_bits;
    while (pos > 0) {
        pos -= 1;
        try mulLow(allocator, tmp, acc, acc);
        maskMod2k(tmp, k);
        @memcpy(acc, tmp);
        if (getExpBit(e_limbs, pos) != 0) {
            try mulLow(allocator, tmp, acc, b_mod);
            maskMod2k(tmp, k);
            @memcpy(acc, tmp);
        }
    }
    @memcpy(out, acc);
}

/// Fast CRT modular exponentiation for even modulus `m = 2^k * m_odd`:
/// computes `r1 = b^e mod m_odd` via Montgomery `powmOddMont`, `r2 = b^e mod 2^k` via `powm2k`,
/// and recombines via one Hensel inverse step `x = r1 + ((r1 - r2) * (-m_odd^-1) mod 2^k) * m_odd`.
fn powmEvenCrt(
    allocator: Allocator,
    rop: *MpzStruct,
    b_cur: *const MpzStruct,
    exp: *const MpzStruct,
    m: *const MpzStruct,
) Allocator.Error!void {
    const ml = core.limbsConst(m);
    var k: usize = 0;
    for (ml) |limb| {
        if (limb == 0) {
            k += 64;
        } else {
            k += @ctz(limb);
            break;
        }
    }
    std.debug.assert(k >= 1);

    const w: usize = (k + 63) / 64;
    var sc: memory.ScratchBuffer(256) = .init(allocator);
    defer sc.deinit();

    var m_odd: MpzStruct = undefined;
    init_set.init(&m_odd);
    defer init_set.clear(allocator, &m_odd);
    try div.divTruncating2Exp(allocator, &m_odd, m, k);

    // Pure power-of-2 modulus: m == 2^k
    if (arith.compareU64(&m_odd, 1) == 0) {
        const r2_buf = try sc.slice(w);
        try powm2k(allocator, r2_buf, b_cur, exp, k);
        try core.setMagnitude(allocator, rop, r2_buf, false);
        return;
    }

    // Step 1: r1 = b^e mod m_odd via fast Montgomery powm
    var b_odd: MpzStruct = undefined;
    var r1: MpzStruct = undefined;
    init_set.init(&b_odd);
    init_set.init(&r1);
    defer init_set.clear(allocator, &b_odd);
    defer init_set.clear(allocator, &r1);

    try div.mod(allocator, &b_odd, b_cur, &m_odd);
    if (b_odd._mp_size != 0) {
        try powmOddMont(allocator, &r1, &b_odd, exp, &m_odd);
    }

    // Step 2: r2 = b^e mod 2^k
    const m_odd_limbs = core.limbsConst(&m_odd);
    const need = 5 * w + m_odd_limbs.len + w;
    const mem = try sc.slice(need);
    const r2_buf = mem[0..w];
    const m_odd_pad = mem[w .. 2 * w];
    const neg_inv = mem[2 * w .. 3 * w];
    const diff_buf = mem[3 * w .. 4 * w];
    const y_buf = mem[4 * w .. 5 * w];
    const prod_buf = mem[5 * w .. 5 * w + m_odd_limbs.len + w];

    try powm2k(allocator, r2_buf, b_cur, exp, k);

    // Step 3: y = ((r1 - r2) * (-m_odd^-1)) mod 2^k
    @memset(m_odd_pad, 0);
    const mo_copy = @min(m_odd_limbs.len, w);
    @memcpy(m_odd_pad[0..mo_copy], m_odd_limbs[0..mo_copy]);
    try computeNegInvModBn(allocator, neg_inv, m_odd_pad);

    const r1_limbs = core.limbsConst(&r1);
    @memset(diff_buf, 0);
    const r1_copy = @min(r1_limbs.len, w);
    if (r1_copy > 0) @memcpy(diff_buf[0..r1_copy], r1_limbs[0..r1_copy]);
    _ = mpn_add.subEqual(diff_buf, diff_buf, r2_buf);
    maskMod2k(diff_buf, k);

    try mulLow(allocator, y_buf, diff_buf, neg_inv);
    maskMod2k(y_buf, k);

    var y_len = w;
    while (y_len > 0 and y_buf[y_len - 1] == 0) : (y_len -= 1) {}
    if (y_len == 0) {
        try init_set.set(allocator, rop, &r1);
        return;
    }

    // x = r1 + y * m_odd (guaranteed < m)
    const prod_len = m_odd_limbs.len + y_len;
    if (m_odd_limbs.len >= y_len) {
        _ = try limbs_mul.mul(allocator, prod_buf[0..prod_len], m_odd_limbs, y_buf[0..y_len]);
    } else {
        _ = try limbs_mul.mul(allocator, prod_buf[0..prod_len], y_buf[0..y_len], m_odd_limbs);
    }
    var pn = prod_len;
    while (pn > 0 and prod_buf[pn - 1] == 0) : (pn -= 1) {}

    var y_prod: MpzStruct = undefined;
    init_set.init(&y_prod);
    defer init_set.clear(allocator, &y_prod);
    try core.setMagnitude(allocator, &y_prod, prod_buf[0..pn], false);
    try arith.add(allocator, rop, &r1, &y_prod);
}

/// Modular exponentiation `rop = base^exp mod |mod_in|` (`mpz_powm`).
/// Supports negative `exp` when `gcd(|base|, |mod_in|) == 1` (returns `false` and `c_powm` sets `rop = 0`
/// if non-invertible). Dispatches odd moduli to sliding-window Montgomery (`powmOddMont`) and
/// even moduli to CRT decomposition (`powmEvenCrt`).
pub fn powMod(
    allocator: Allocator,
    rop: *MpzStruct,
    base: *const MpzStruct,
    exp: *const MpzStruct,
    mod_in: *const MpzStruct,
) Allocator.Error!bool {
    std.debug.assert(mod_in._mp_size != 0);
    var m: MpzStruct = undefined;
    init_set.init(&m);
    defer init_set.clear(allocator, &m);
    try arith.abs(allocator, &m, mod_in);

    if (arith.compareU64(&m, 1) == 0) {
        rop._mp_size = 0;
        return true;
    }

    var b_cur: MpzStruct = undefined;
    init_set.init(&b_cur);
    defer init_set.clear(allocator, &b_cur);

    if (exp._mp_size < 0) {
        if (!try nt.invert(allocator, &b_cur, base, &m)) {
            return false;
        }
    } else if (exp._mp_size == 0) {
        try init_set.setU64(allocator, rop, 1);
        return true;
    } else {
        try div.mod(allocator, &b_cur, base, &m);
    }

    if (b_cur._mp_size == 0) {
        rop._mp_size = 0;
        return true;
    }

    const ml = core.limbsConst(&m);
    if (ml.len >= 1 and (ml[0] & 1) == 1) {
        try powmOddMont(allocator, rop, &b_cur, exp, &m);
        return true;
    }

    try powmEvenCrt(allocator, rop, &b_cur, exp, &m);
    return true;
}

/// Modular exponentiation with unsigned 64-bit exponent `rop = base^exp mod |mod_in|` (`mpz_powm_ui`).
pub fn powModU64(
    allocator: Allocator,
    rop: *MpzStruct,
    base: *const MpzStruct,
    exp: u64,
    mod_in: *const MpzStruct,
) Allocator.Error!void {
    const e_limbs = [_]Limb{exp};
    const e_mpz = MpzStruct{
        ._mp_alloc = 0,
        ._mp_size = if (exp == 0) 0 else 1,
        ._mp_d = @constCast(&e_limbs),
    };
    _ = try powMod(allocator, rop, base, &e_mpz, mod_in);
}

inline fn isNegCt(x: *const MpzStruct) Limb {
    const U = @Int(.unsigned, @bitSizeOf(c_int));
    const s: U = @bitCast(x._mp_size);
    return limbs_ct.constantTimeBarrier(@as(Limb, s >> (@bitSizeOf(c_int) - 1)));
}

inline fn absSizeCt(x: *const MpzStruct) Limb {
    const U = @Int(.unsigned, @bitSizeOf(c_int));
    const s: U = @bitCast(x._mp_size);
    const sign: U = s >> (@bitSizeOf(c_int) - 1);
    const mask: U = 0 -% sign;
    return limbs_ct.constantTimeBarrier(@as(Limb, (s ^ mask) -% mask));
}

/// Constant-time modular exponentiation (`mpz_powm_sec`): computes `rop = base^exp mod mod_in`
/// for `exp > 0` and positive odd `mod_in` (`(ml[0] & 1) == 1`).
/// Uses full allocated exponent capacity (`exp._mp_alloc * 64` when `> 0`) and uniform
/// size/sign-independent base reduction so leading zero limbs of `exp` and sign/zero of `base`
/// never leak, scrubs all intermediate scratch buffers with `std.crypto.secureZero`, and
/// normalizes output limb count branchlessly.
pub fn powModConstantTime(
    allocator: Allocator,
    rop: *MpzStruct,
    base: *const MpzStruct,
    exp: *const MpzStruct,
    mod_in: *const MpzStruct,
) Allocator.Error!void {
    std.debug.assert(exp._mp_size > 0 and mod_in._mp_size > 0);
    const ml = core.limbsConst(mod_in);
    std.debug.assert((ml[0] & 1) == 1);

    const n = ml.len;
    // Use allocated capacity (`_mp_alloc`) when > 0 so leading zero limbs of `exp`
    // never leak via `_mp_size`. Only `_mp_alloc == 0` views (`mpz_roinit_n`) fall back
    // to `absSize(exp)`.
    const exp_alloc: usize = if (exp._mp_alloc > 0) @intCast(exp._mp_alloc) else 0;
    const e_limbs: usize = if (exp_alloc > 0) exp_alloc else core.magnitudeLength(exp);
    const enb = e_limbs * 64;

    const base_alloc: usize = if (base._mp_alloc > 0) @intCast(base._mp_alloc) else 0;
    const base_ro_len: usize = if (base._mp_d != null) core.magnitudeLength(base) else 0;
    const b_limbs: usize = if (base_alloc > 0) base_alloc else @max(@as(usize, 1), base_ro_len);
    const div_len = @max(b_limbs, n);

    const div_itch_len = limbs_ct.remScratchLimbs(div_len, n);
    const pow_itch_len = limbs_ct.powModScratchLimbs(n, enb, n);
    const work_tail = @max(n + div_itch_len, pow_itch_len);
    const total = n + e_limbs + div_len + work_tail;

    var scratch = memory.ScratchBuffer(256).init(allocator);
    defer scratch.deinitSecure();
    const buf = try scratch.slice(total);

    var off: usize = 0;
    const res_buf = buf[off .. off + n];
    off += n;
    const e_work = buf[off .. off + e_limbs];
    off += e_limbs;
    const b_work = buf[off .. off + div_len];
    off += div_len;
    const tail = buf[off .. off + work_tail];

    // Copy exponent limbs up to `e_limbs`, masking limbs >= `absSize(exp)` to 0 branchlessly
    // so stale or uninitialized tail limbs in `_mp_d[_mp_size .. _mp_alloc]` are ignored.
    const e_size = absSizeCt(exp);
    if (exp._mp_d) |ed| {
        for (0..e_limbs) |i| {
            const lt_borrow: Limb = @subWithOverflow(@as(Limb, i), e_size)[1];
            e_work[i] = ed[i] & limbs_ct.constantTimeMask(lt_borrow);
        }
    } else {
        @memset(e_work, 0);
    }

    // Copy base magnitude up to `b_limbs`, zero-padding to `div_len` without leaking sign/size.
    const b_size = absSizeCt(base);
    const b_neg_bit = isNegCt(base);
    @memset(b_work, 0);
    if (base._mp_d) |bd| {
        const copy_bound = if (base_alloc > 0) base_alloc else base_ro_len;
        for (0..copy_bound) |i| {
            const lt_borrow: Limb = @subWithOverflow(@as(Limb, i), b_size)[1];
            b_work[i] = bd[i] & limbs_ct.constantTimeMask(lt_borrow);
        }
    }

    // Uniform reduction for positive, zero, and negative bases:
    // b_work[0..n] = |base| mod mod_in; select (mod_in - b_work[0..n]) iff base < 0 and rem != 0.
    const diff_buf = tail[0..n];
    const div_itch = tail[n .. n + div_itch_len];
    limbs_ct.rem(b_work[0..div_len], ml, div_itch.ptr);
    _ = mpn_add.subEqual(diff_buf, ml, b_work[0..n]);

    var nz: Limb = 0;
    for (b_work[0..n]) |w| nz |= w;
    const use_diff_mask = limbs_ct.constantTimeMask(b_neg_bit) & limbs_ct.constantTimeMask(nz);
    for (0..n) |i| {
        b_work[i] = b_work[i] ^ ((b_work[i] ^ diff_buf[i]) & use_diff_mask);
    }

    const pow_tp = tail[0..pow_itch_len];
    limbs_ct.powMod(res_buf, b_work[0..n], e_work.ptr, enb, ml, pow_tp.ptr);

    // Compute normalized result length without secret-dependent branches.
    var nz_seen: Limb = 0;
    var norm_len: usize = 0;
    var idx: usize = n;
    while (idx > 0) {
        idx -= 1;
        nz_seen |= res_buf[idx];
        norm_len += @intCast(limbs_ct.constantTimeMask(nz_seen) & 1);
    }
    const dst = try core.ensureAllocation(allocator, rop, n);
    @memcpy(dst[0..n], res_buf);
    rop._mp_size = @intCast(norm_len);
}

fn c_powm(rop: *MpzStruct, base: *const MpzStruct, exp: *const MpzStruct, mod_in: *const MpzStruct) callconv(.c) void {
    const ok = powMod(memory.mpAllocator(), rop, base, exp, mod_in) catch |err| memory.abortOnOom(err);
    if (!ok) rop._mp_size = 0;
}

fn c_powmUi(rop: *MpzStruct, base: *const MpzStruct, exp: c_ulong, mod_in: *const MpzStruct) callconv(.c) void {
    powModU64(memory.mpAllocator(), rop, base, exp, mod_in) catch |err| memory.abortOnOom(err);
}

fn c_powmSec(rop: *MpzStruct, base: *const MpzStruct, exp: *const MpzStruct, mod_in: *const MpzStruct) callconv(.c) void {
    powModConstantTime(memory.mpAllocator(), rop, base, exp, mod_in) catch |err| memory.abortOnOom(err);
}

/// Integer square root `rop = floor(sqrt(op))` for `op >= 0` (`mpz_sqrt`).
pub fn sqrt(allocator: Allocator, rop: *MpzStruct, op: *const MpzStruct) Allocator.Error!void {
    std.debug.assert(op._mp_size >= 0);
    if (op._mp_size == 0) {
        rop._mp_size = 0;
        return;
    }
    const ol = core.limbsConst(op);
    const root_n = (ol.len + 1) / 2;
    var scratch = memory.ScratchBuffer(128).init(allocator);
    defer scratch.deinit();
    const root_buf = try scratch.slice(root_n);
    _ = try limbs_sqrt.sqrtRem(allocator, root_buf.ptr, null, ol);
    try core.setMagnitude(allocator, rop, root_buf, false);
}

/// Integer square root with remainder `rop1 = floor(sqrt(op))`, `rop2 = op - rop1^2` (`mpz_sqrtrem`).
pub fn sqrtRem(allocator: Allocator, rop1: *MpzStruct, rop2: *MpzStruct, op: *const MpzStruct) Allocator.Error!void {
    std.debug.assert(op._mp_size >= 0);
    if (op._mp_size == 0) {
        rop1._mp_size = 0;
        rop2._mp_size = 0;
        return;
    }
    const ol = core.limbsConst(op);
    const root_n = (ol.len + 1) / 2;
    var scratch = memory.ScratchBuffer(128).init(allocator);
    defer scratch.deinit();
    const buf = try scratch.slice(root_n + ol.len);
    const root_buf = buf[0..root_n];
    const rem_buf = buf[root_n .. root_n + ol.len];
    const rn = try limbs_sqrt.sqrtRem(allocator, root_buf.ptr, rem_buf.ptr, ol);
    try core.setMagnitude(allocator, rop1, root_buf, false);
    try core.setMagnitude(allocator, rop2, rem_buf[0..rn], false);
}

fn c_sqrt(rop: *MpzStruct, op: *const MpzStruct) callconv(.c) void {
    sqrt(memory.mpAllocator(), rop, op) catch |err| memory.abortOnOom(err);
}

fn c_sqrtrem(rop1: *MpzStruct, rop2: *MpzStruct, op: *const MpzStruct) callconv(.c) void {
    sqrtRem(memory.mpAllocator(), rop1, rop2, op) catch |err| memory.abortOnOom(err);
}

/// Integer `n`-th root via Newton–Raphson iteration starting at `2^ceil(bitLen(|op|) / n)`.
/// Each step computes `x_{k+1} = floor(((n - 1)*x_k + floor(|op| / x_k^(n - 1))) / n)` until `x_{k+1} >= x_k`.
/// Returns `true` iff `op` is an exact `n`-th power. Preconditions: `n >= 1`, `op >= 0 or n is odd`.
fn rootImpl(allocator: Allocator, root_out: *MpzStruct, rem_out: ?*MpzStruct, op: *const MpzStruct, n: u64) Allocator.Error!bool {
    std.debug.assert(n >= 1);
    std.debug.assert(op._mp_size >= 0 or (n & 1) == 1);

    if (op._mp_size == 0) {
        root_out._mp_size = 0;
        if (rem_out) |r| r._mp_size = 0;
        return true;
    }
    if (n == 1) {
        try init_set.set(allocator, root_out, op);
        if (rem_out) |r| r._mp_size = 0;
        return true;
    }
    if (n == 2) {
        if (rem_out) |r| {
            try sqrtRem(allocator, root_out, r, op);
            return r._mp_size == 0;
        }
        var tmp_r: MpzStruct = undefined;
        init_set.init(&tmp_r);
        defer init_set.clear(allocator, &tmp_r);
        try sqrtRem(allocator, root_out, &tmp_r, op);
        return tmp_r._mp_size == 0;
    }

    const neg = core.isNegative(op);
    // Zero-copy read-only positive view of `op` (root_out/rem_out are written only after last read of `u`).
    const u = MpzStruct{
        ._mp_alloc = op._mp_alloc,
        ._mp_size = if (neg) -op._mp_size else op._mp_size,
        ._mp_d = op._mp_d,
    };

    const bl = core.bitLength(&u);
    if (bl <= n) {
        var r_tmp: MpzStruct = undefined;
        init_set.init(&r_tmp);
        defer init_set.clear(allocator, &r_tmp);
        try arith.subU64(allocator, &r_tmp, &u, 1);
        const exact = r_tmp._mp_size == 0;
        try init_set.setI64(allocator, root_out, if (neg) -1 else 1);
        if (rem_out) |r| {
            try init_set.set(allocator, r, &r_tmp);
            if (neg and r._mp_size > 0) r._mp_size = -r._mp_size;
        }
        return exact;
    }

    var x: MpzStruct = undefined;
    var x_next: MpzStruct = undefined;
    var x_pm1: MpzStruct = undefined;
    var x_pow: MpzStruct = undefined;
    var u_trunc: MpzStruct = undefined;
    var q: MpzStruct = undefined;
    init_set.init(&x);
    defer init_set.clear(allocator, &x);
    init_set.init(&x_next);
    defer init_set.clear(allocator, &x_next);
    init_set.init(&x_pm1);
    defer init_set.clear(allocator, &x_pm1);
    init_set.init(&x_pow);
    defer init_set.clear(allocator, &x_pow);
    init_set.init(&u_trunc);
    defer init_set.clear(allocator, &u_trunc);
    init_set.init(&q);
    defer init_set.clear(allocator, &q);

    // Precision-doubling Newton k-th root (Brent & Zimmermann 2010 §1.5):
    // 1. Seed ~44 top bits via IEEE f64 in O(1),
    // 2. Double bit precision b -> 2*b - (bitLen(n) + 4) using only top n*b bits of u,
    // 3. Verify and settle at exact floor(u^(1/n)) via fast certification or Newton convergence.
    const n_usize: usize = @intCast(n);
    const exp_u: usize = bl - 1;
    const q_exp: usize = exp_u / n_usize;
    const r_exp: usize = exp_u % n_usize;
    const target_bits: usize = q_exp + 1;
    // When remainder is not requested (`mpz_root`), append `guard_bits = 16` fractional bits
    // to the precision-doubling target (solving (u * 2^(n*16))^(1/n)). With error < 3 ULP,
    // any fractional part in [4, 0xFFFB] proves floor(u^(1/n)) exact and non-power with zero x^n check!
    const guard_bits: usize = if (rem_out == null and target_bits >= 64 and n <= 16) 16 else 0;
    const work_target: usize = target_bits + guard_bits;
    const b_init: usize = @min(work_target, if (n == 3) @as(usize, 50) else 44);
    const margin: usize = @min(b_init / 2, if (n == 3) @as(usize, 5) else @as(usize, 64 - @clz(n)) + 6);

    // Extract top 53 bits of u as m_f64 in [1.0, 2.0)
    const ul = core.limbsConst(&u);
    const top_limb = ul[ul.len - 1];
    const lz: u6 = @intCast(@clz(top_limb));
    const top64: u64 = if (lz == 0)
        top_limb
    else if (ul.len >= 2)
        (top_limb << lz) | (ul[ul.len - 2] >> @intCast(64 - @as(u7, lz)))
    else
        top_limb << lz;
    const m_f64: f64 = @as(f64, @floatFromInt(top64 >> 11)) * @as(f64, 0x1.0p-52);
    const root_mant: f64 = std.math.exp2((@log2(m_f64) + @as(f64, @floatFromInt(r_exp))) / @as(f64, @floatFromInt(n)));
    const scale_f64: f64 = std.math.exp2(@as(f64, @floatFromInt(b_init - 1)));
    const min_seed: u64 = @as(u64, 1) << @intCast(b_init - 1);
    const max_seed: u64 = (@as(u64, 1) << @intCast(b_init)) - 1;
    const raw_seed_f: f64 = @floor(root_mant * scale_f64);
    const seed_u64: u64 = if (raw_seed_f >= @as(f64, @floatFromInt(max_seed)))
        max_seed
    else if (raw_seed_f <= @as(f64, @floatFromInt(min_seed)))
        min_seed
    else
        @intFromFloat(raw_seed_f);
    try init_set.setU64(allocator, &x, seed_u64);

    // Build doubling schedule backwards from work_target down to b_init
    var sched: [64]usize = undefined;
    var s_cnt: usize = 0;
    var b_walk: usize = work_target;
    while (b_walk > b_init) {
        sched[s_cnt] = b_walk;
        s_cnt += 1;
        b_walk = @max(b_init, (b_walk + margin + 1) / 2);
    }

    const u_guard_lshift: usize = guard_bits * n_usize;
    var cur_b: usize = b_init;
    var si: usize = s_cnt;
    while (si > 0) {
        si -= 1;
        const next_b = sched[si];
        const delta = next_b - cur_b;
        const u_base_shift = (work_target - next_b) * n_usize;

        // First Newton iteration exploits X = x * 2^delta:
        // floor(u_ref / (x * 2^delta)^(n-1)) == floor((u_ref >> ((n-1)*delta)) / x^(n-1)),
        // halving operand sizes for both x^(n-1) and the division (~4x faster!).
        if (n == 3) {
            try arith.mul(allocator, &x_pm1, &x, &x);
        } else {
            try powU64(allocator, &x_pm1, &x, n - 1);
        }
        const u_div_shift = u_base_shift + (n_usize - 1) * delta;
        if (n == 3 and cur_b >= 64) {
            // Residual Newton cube-root step: x_next = (x << delta) + trunc((u_div_ref - (x^3 << delta)) / (3 * x^2)).
            // Top ~cur_b bits cancel in D = u_div_ref - (x^3 << delta), so |D|/(3*x^2) has only ~delta bits.
            // Pre-drop redundant low zero limbs of (x^3 << delta) and u_div_ref before shifting/subtracting,
            // and only scale the kept top limbs of x^2 by 3.
            try arith.mul(allocator, &x_pow, &x_pm1, &x);
            const x2_len = core.limbsConst(&x_pm1).len;
            const dq_est_limbs: usize = (delta + 4) / 64 + 1;
            const pre_drop_max: usize = if (x2_len > dq_est_limbs + 3) x2_len - (dq_est_limbs + 3) else 0;
            const pre_drop: usize = @min(pre_drop_max, delta / 64);
            const pre_drop_bits: usize = pre_drop * 64;

            const u_eff_shift = u_div_shift + pre_drop_bits;
            const u_res_ref: *const MpzStruct = if (u_eff_shift == u_guard_lshift) &u else if (u_eff_shift > u_guard_lshift) blk: {
                try div.divTruncating2Exp(allocator, &u_trunc, &u, u_eff_shift - u_guard_lshift);
                break :blk &u_trunc;
            } else blk: {
                try arith.mul2Exp(allocator, &u_trunc, &u, u_guard_lshift - u_eff_shift);
                break :blk &u_trunc;
            };
            const rem_delta = delta - pre_drop_bits;
            if (rem_delta > 0) {
                try arith.mul2Exp(allocator, &x_pow, &x_pow, rem_delta);
            }
            try arith.sub(allocator, &q, u_res_ref, &x_pow);
            try arith.mul2Exp(allocator, &x, &x, delta);
            if (q._mp_size != 0) {
                const d_neg = core.isNegative(&q);
                const x2_l = core.limbsConst(&x_pm1);
                const x2_hi_view = MpzStruct{
                    ._mp_alloc = @intCast(x2_l.len - pre_drop),
                    ._mp_size = @intCast(x2_l.len - pre_drop),
                    ._mp_d = @constCast(x2_l.ptr + pre_drop),
                };
                try arith.mulU64(allocator, &x_pow, &x2_hi_view, 3);
                const q_bl = core.bitLength(&q);
                const m_bl = core.bitLength(&x_pow);
                if (q_bl >= m_bl) {
                    const dq_limbs: usize = (q_bl - m_bl) / 64 + 1;
                    const ql = core.limbsConst(&q);
                    const ml = core.limbsConst(&x_pow);
                    const keep_m = dq_limbs + 2;
                    const drop: usize = if (ml.len > keep_m) ml.len - keep_m else 0;
                    const d_slice = ql[drop..];
                    const m_slice = ml[drop..];
                    const dn = m_slice.len;
                    const qn = d_slice.len - dn + 1;
                    if (dn >= 6 and dn < mpn_thresholds.div_burnikel_ziegler_min) {
                        var div_sc: memory.ScratchBuffer(256) = .init(allocator);
                        defer div_sc.deinit();
                        const dmem = try div_sc.slice((d_slice.len + 1) + dn);
                        const u_norm = dmem[0 .. d_slice.len + 1];
                        const d_norm = dmem[d_slice.len + 1 .. d_slice.len + 1 + dn];
                        const sh: u6 = @intCast(@clz(m_slice[dn - 1]));
                        if (sh == 0) {
                            @memcpy(d_norm, m_slice);
                            @memcpy(u_norm[0..d_slice.len], d_slice);
                            u_norm[d_slice.len] = 0;
                        } else {
                            _ = limbs_shift.shiftLeft(d_norm, m_slice, sh);
                            u_norm[d_slice.len] = limbs_shift.shiftLeft(u_norm[0..d_slice.len], d_slice, sh);
                        }
                        const q_dst = try core.ensureAllocation(allocator, &x_next, qn);
                        limbs_div.divQuotientNormalizedApprox(q_dst[0..qn], u_norm, d_norm);
                        core.normalize(&x_next, qn, false);
                    } else {
                        const d_view = MpzStruct{
                            ._mp_alloc = @intCast(d_slice.len),
                            ._mp_size = @intCast(d_slice.len),
                            ._mp_d = @constCast(d_slice.ptr),
                        };
                        const m_view = MpzStruct{
                            ._mp_alloc = @intCast(dn),
                            ._mp_size = @intCast(dn),
                            ._mp_d = @constCast(m_slice.ptr),
                        };
                        try div.divTruncating(allocator, &x_next, &d_view, &m_view);
                    }
                    if (d_neg) {
                        try arith.sub(allocator, &x, &x, &x_next);
                    } else {
                        try arith.add(allocator, &x, &x, &x_next);
                    }
                }
            }
        } else {
            const u_div_ref: *const MpzStruct = if (u_div_shift == u_guard_lshift) &u else if (u_div_shift > u_guard_lshift) blk: {
                try div.divTruncating2Exp(allocator, &u_trunc, &u, u_div_shift - u_guard_lshift);
                break :blk &u_trunc;
            } else blk: {
                try arith.mul2Exp(allocator, &u_trunc, &u, u_guard_lshift - u_div_shift);
                break :blk &u_trunc;
            };
            try div.divTruncating(allocator, &q, u_div_ref, &x_pm1);
            try arith.mul2Exp(allocator, &x, &x, delta);
            try arith.mulU64(allocator, &x_next, &x, n - 1);
            try arith.add(allocator, &x_next, &x_next, &q);
            {
                const xnl = core.limbsMutable(&x_next);
                if (xnl.len > 0) {
                    _ = limbs_div.divRemLimb(xnl.ptr, 0, xnl, n);
                    core.normalize(&x_next, xnl.len, false);
                }
            }
            init_set.swap(&x, &x_next);
        }

        if (!(n <= 4 and cur_b >= 20)) {
            const u_ref: *const MpzStruct = if (u_base_shift == u_guard_lshift) &u else if (u_base_shift > u_guard_lshift) blk: {
                try div.divTruncating2Exp(allocator, &u_trunc, &u, u_base_shift - u_guard_lshift);
                break :blk &u_trunc;
            } else blk: {
                try arith.mul2Exp(allocator, &u_trunc, &u, u_guard_lshift - u_base_shift);
                break :blk &u_trunc;
            };
            var iter: usize = 1;
            const max_iters: usize = 32;
            while (iter < max_iters) : (iter += 1) {
                if (n == 3) {
                    try arith.mul(allocator, &x_pm1, &x, &x);
                } else {
                    try powU64(allocator, &x_pm1, &x, n - 1);
                }
                try div.divTruncating(allocator, &q, u_ref, &x_pm1);
                try arith.mulU64(allocator, &x_next, &x, n - 1);
                try arith.add(allocator, &x_next, &x_next, &q);
                const xnl = core.limbsMutable(&x_next);
                if (xnl.len > 0) {
                    _ = limbs_div.divRemLimb(xnl.ptr, 0, xnl, n);
                    core.normalize(&x_next, xnl.len, false);
                }
                const cmp_prev = arith.compare(&x_next, &x);
                init_set.swap(&x, &x_next);
                if (cmp_prev >= 0) break;
            }
        }
        cur_b = next_b;
    }

    if (guard_bits > 0) {
        const xl = core.limbsConst(&x);
        const frac: Limb = if (xl.len > 0) (xl[0] & 0xFFFF) else 0;
        try div.divTruncating2Exp(allocator, &x, &x, guard_bits);
        if (frac >= 4 and frac <= 0xFFFB) {
            // Strictly away from integer boundary (|y - 2^16*u^(1/n)| < 3): floor is exact & non-power.
            try init_set.set(allocator, root_out, &x);
            if (neg and root_out._mp_size > 0) root_out._mp_size = -root_out._mp_size;
            return false;
        }
    }

    // Exact full-precision verification and O(n) +-1 certification (avoiding redundant division):
    if (n == 3) {
        try arith.mul(allocator, &x_pm1, &x, &x);
    } else {
        try powU64(allocator, &x_pm1, &x, n - 1);
    }
    try arith.mul(allocator, &x_pow, &x_pm1, &x);

    const cmp_init = arith.compare(&x_pow, &u);
    var certified = false;
    if (cmp_init <= 0) {
        try arith.sub(allocator, &q, &u, &x_pow);
        // Fast certification: (x + 1)^n - x^n > n * x^(n - 1).
        try arith.mulU64(allocator, &x_next, &x_pm1, n);
        if (arith.compare(&q, &x_next) < 0) {
            certified = true;
        } else if (n == 3) {
            // Exact cube-root step: (x + 1)^3 - x^3 = 3*x^2 + 3*x + 1.
            try arith.mulU64(allocator, &u_trunc, &x, 3);
            try arith.add(allocator, &x_next, &x_next, &u_trunc);
            try arith.addU64(allocator, &x_next, &x_next, 1);
            if (arith.compare(&q, &x_next) < 0) {
                certified = true;
            }
        }
    } else if (n == 3 and arith.compareU64(&x, 1) > 0) {
        // Common +1 overshoot on cube root: x^3 - (x - 1)^3 = 3*x^2 - 3*x + 1.
        // If x^3 - u <= 3*x^2 - 3*x + 1, then (x - 1)^3 <= u < x^3 without any division.
        try arith.sub(allocator, &q, &x_pow, &u);
        try arith.mulU64(allocator, &x_next, &x_pm1, 3);
        try arith.mulU64(allocator, &u_trunc, &x, 3);
        try arith.sub(allocator, &x_next, &x_next, &u_trunc);
        try arith.addU64(allocator, &x_next, &x_next, 1);
        if (arith.compare(&q, &x_next) <= 0) {
            try arith.sub(allocator, &q, &x_next, &q);
            try arith.subU64(allocator, &x, &x, 1);
            certified = true;
        }
    }

    if (!certified) {
        // Exact integer Newton convergence: from any x >= 1, one step lands at x_next >= floor(u^(1/n)),
        // and once x >= floor(u^(1/n)), x strictly decreases until x == floor(u^(1/n)) where x_next >= x.
        var x_is_upper = cmp_init > 0;
        while (true) {
            try div.divTruncating(allocator, &q, &u, &x_pm1);
            try arith.mulU64(allocator, &x_next, &x, n - 1);
            try arith.add(allocator, &x_next, &x_next, &q);
            const xnl = core.limbsMutable(&x_next);
            if (xnl.len > 0) {
                _ = limbs_div.divRemLimb(xnl.ptr, 0, xnl, n);
                core.normalize(&x_next, xnl.len, false);
            }
            if (x_is_upper and arith.compare(&x_next, &x) >= 0) break;
            init_set.swap(&x, &x_next);
            x_is_upper = true;
            if (n == 3) {
                try arith.mul(allocator, &x_pm1, &x, &x);
            } else {
                try powU64(allocator, &x_pm1, &x, n - 1);
            }
        }
        try arith.mul(allocator, &x_pow, &x_pm1, &x);
        try arith.sub(allocator, &q, &u, &x_pow);
    }
    const exact = q._mp_size == 0;

    try init_set.set(allocator, root_out, &x);
    if (neg and root_out._mp_size > 0) root_out._mp_size = -root_out._mp_size;
    if (rem_out) |r| {
        try init_set.set(allocator, r, &q);
        if (neg and r._mp_size > 0) r._mp_size = -r._mp_size;
    }
    return exact;
}

/// Integer `n`-th root truncated toward zero (`mpz_root`); returns `true` iff exact.
pub fn root(allocator: Allocator, rop: *MpzStruct, op: *const MpzStruct, n: u64) Allocator.Error!bool {
    return rootImpl(allocator, rop, null, op, n);
}

/// Integer `n`-th root and remainder `rem_out = u - root_out^n` (`mpz_rootrem`); returns `true` iff exact.
pub fn rootRem(allocator: Allocator, root_out: *MpzStruct, rem_out: *MpzStruct, u: *const MpzStruct, n: u64) Allocator.Error!bool {
    return rootImpl(allocator, root_out, rem_out, u, n);
}

/// Perfect-square predicate (`mpz_perfect_square_p`): negative values always return `false`.
pub fn isPerfectSquare(allocator: Allocator, op: *const MpzStruct) Allocator.Error!bool {
    if (op._mp_size < 0) return false;
    if (op._mp_size == 0) return true;
    return (try limbs_sqrt.isPerfectSquare(allocator, core.limbsConst(op))) != 0;
}

fn c_root(rop: *MpzStruct, op: *const MpzStruct, n: c_ulong) callconv(.c) c_int {
    return @intFromBool(root(memory.mpAllocator(), rop, op, n) catch |err| memory.abortOnOom(err));
}

fn c_rootrem(root_out: *MpzStruct, rem_out: *MpzStruct, u: *const MpzStruct, n: c_ulong) callconv(.c) void {
    _ = rootRem(memory.mpAllocator(), root_out, rem_out, u, n) catch |err| memory.abortOnOom(err);
}

fn c_perfectSquareP(op: *const MpzStruct) callconv(.c) c_int {
    return @intFromBool(isPerfectSquare(memory.mpAllocator(), op) catch |err| memory.abortOnOom(err));
}

/// Complete list of the 168 primes strictly less than `1000` for trial division and prime sieving.
pub const small_primes = [_]u16{
    2,   3,   5,   7,   11,  13,  17,  19,  23,  29,  31,  37,  41,  43,  47,  53,
    59,  61,  67,  71,  73,  79,  83,  89,  97,  101, 103, 107, 109, 113, 127, 131,
    137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223,
    227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311,
    313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409,
    419, 421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503,
    509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601, 607, 613,
    617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701, 709, 719,
    727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797, 809, 811, 821, 823, 827,
    829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911, 919, 929, 937, 941,
    947, 953, 967, 971, 977, 983, 991, 997,
};

fn gcdU64(a_in: u64, b_in: u64) u64 {
    var a = a_in;
    var b = b_in;
    while (b != 0) {
        const t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/// Exact perfect-power predicate (`mpz_perfect_power_p`): returns `true` iff `op = a^b` for some
/// integer `a` and exponent `b > 1` (by convention `0`, `1`, and `-1` return `true`).
/// Strips powers of 2 and all primes `< 1000`, takes GCD `g` of prime exponents, tests prime divisors
/// of `g`, or (when no prime `< 1000` divides `|op|`) tests odd/prime roots up to `floor(bitLen(|op|) / 9) + 1`.
pub fn isPerfectPower(allocator: Allocator, op: *const MpzStruct) Allocator.Error!bool {
    if (op._mp_size == 0 or arith.compareAbsU64(op, 1) == 0) return true;

    const neg = core.isNegative(op);
    var u: MpzStruct = undefined;
    init_set.init(&u);
    defer init_set.clear(allocator, &u);
    try arith.abs(allocator, &u, op);

    var tmp: MpzStruct = undefined;
    init_set.init(&tmp);
    defer init_set.clear(allocator, &tmp);

    // Quick square test for positive inputs
    if (!neg and try isPerfectSquare(allocator, &u)) return true;

    var g: u64 = 0;
    // Strip trailing factors of 2 first
    const twos = (try bit.scan1(allocator, &u, 0)).?;
    if (twos > 0) {
        if (twos == 1) return false;
        g = twos;
        try div.divTruncating2Exp(allocator, &u, &u, twos);
    }

    for (small_primes[1..]) |p| {
        if (arith.compareU64(&u, 1) == 0) break;
        if (div.isDivisibleU64(&u, p)) {
            var e: u64 = 1;
            try div.divExactU64(allocator, &u, &u, p);
            while (div.isDivisibleU64(&u, p)) {
                try div.divExactU64(allocator, &u, &u, p);
                e += 1;
            }
            g = if (g == 0) e else gcdU64(g, e);
            if (g == 1) return false;
        }
    }

    if (arith.compareU64(&u, 1) == 0) {
        if (neg) {
            g >>= @intCast(@ctz(g));
        }
        return g > 1;
    }

    if (g > 0) {
        var rem_g = g;
        if ((rem_g & 1) == 0) {
            if (!neg and try rootImpl(allocator, &tmp, null, &u, 2)) return true;
            while ((rem_g & 1) == 0) rem_g >>= 1;
        }
        var d: u64 = 3;
        while (d * d <= rem_g) : (d += 2) {
            if (rem_g % d == 0) {
                if (try rootImpl(allocator, &tmp, null, &u, d)) return true;
                while (rem_g % d == 0) rem_g /= d;
            }
        }
        if (rem_g > 1) {
            if (try rootImpl(allocator, &tmp, null, &u, rem_g)) return true;
        }
        return false;
    }

    // No small prime < 1000 divided U: every prime factor > 2^9, so exponent <= bitLen(U)/9
    const max_q: usize = core.bitLength(&u) / 9 + 1;
    for (small_primes) |p| {
        if (p > max_q) break;
        if (neg and p == 2) continue;
        if (try rootImpl(allocator, &tmp, null, &u, p)) return true;
    }
    var q: usize = 1009;
    while (q <= max_q) : (q += 2) {
        var is_p = true;
        var d: usize = 3;
        while (d * d <= q) : (d += 2) {
            if (q % d == 0) {
                is_p = false;
                break;
            }
        }
        if (is_p and try rootImpl(allocator, &tmp, null, &u, q)) return true;
    }
    return false;
}

fn c_perfectPowerP(op: *const MpzStruct) callconv(.c) c_int {
    return @intFromBool(isPerfectPower(memory.mpAllocator(), op) catch |err| memory.abortOnOom(err));
}

pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpz_powm", "__gmpz_powm", c_powm);
    types.exportDual("mpz_powm_ui", "__gmpz_powm_ui", c_powmUi);
    types.exportDual("mpz_powm_sec", "__gmpz_powm_sec", c_powmSec);
    types.exportDual("mpz_pow_ui", "__gmpz_pow_ui", c_powUi);
    types.exportDual("mpz_ui_pow_ui", "__gmpz_ui_pow_ui", c_uiPowUi);
    types.exportDual("mpz_root", "__gmpz_root", c_root);
    types.exportDual("mpz_rootrem", "__gmpz_rootrem", c_rootrem);
    types.exportDual("mpz_sqrt", "__gmpz_sqrt", c_sqrt);
    types.exportDual("mpz_sqrtrem", "__gmpz_sqrtrem", c_sqrtrem);
    types.exportDual("mpz_perfect_power_p", "__gmpz_perfect_power_p", c_perfectPowerP);
    types.exportDual("mpz_perfect_square_p", "__gmpz_perfect_square_p", c_perfectSquareP);
}

test "mpz powm root perfect_power_p" {
    const allocator = std.testing.allocator;
    var b: MpzStruct = undefined;
    var e: MpzStruct = undefined;
    var m: MpzStruct = undefined;
    var r: MpzStruct = undefined;
    var rem: MpzStruct = undefined;
    try init_set.initSetI64(allocator, &b, -125);
    defer init_set.clear(allocator, &b);
    try init_set.initSetU64(allocator, &e, 7);
    defer init_set.clear(allocator, &e);
    try init_set.initSetU64(allocator, &m, 1000000007);
    defer init_set.clear(allocator, &m);
    init_set.init(&r);
    defer init_set.clear(allocator, &r);
    init_set.init(&rem);
    defer init_set.clear(allocator, &rem);

    try std.testing.expect(try isPerfectPower(allocator, &b));
    try std.testing.expect(try root(allocator, &r, &b, 3));
    try std.testing.expectEqual(@as(i64, -5), init_set.getI64(&r));

    try init_set.setI64(allocator, &b, -16);
    try std.testing.expect(!(try isPerfectPower(allocator, &b)));

    try init_set.setU64(allocator, &b, 1234567);
    try powU64(allocator, &r, &b, 5);
    try std.testing.expect(try isPerfectPower(allocator, &r));
    try arith.addU64(allocator, &r, &r, 1);
    try std.testing.expect(!(try isPerfectPower(allocator, &r)));

    try std.testing.expect(try powMod(allocator, &r, &b, &e, &m));
    try powModConstantTime(allocator, &rem, &b, &e, &m);
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &rem));

    // powmSec with preallocated leading-zero exponent limbs, zero base, negative divisible base, and mod == 1
    {
        var e_padded: MpzStruct = undefined;
        try init_set.initCapacity(allocator, &e_padded, 512);
        defer init_set.clear(allocator, &e_padded);
        // Dirty tail limbs simulating stale buffer before shrinking _mp_size to 1 limb.
        @memset(e_padded._mp_d.?[0..@intCast(e_padded._mp_alloc)], std.math.maxInt(Limb));
        try init_set.setU64(allocator, &e_padded, 65537);

        try std.testing.expect(try powMod(allocator, &r, &b, &e_padded, &m));
        try powModConstantTime(allocator, &rem, &b, &e_padded, &m);
        try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &rem));

        // Zero base (preallocated and lazy)
        var b_zero_alloc: MpzStruct = undefined;
        try init_set.initCapacity(allocator, &b_zero_alloc, 256);
        defer init_set.clear(allocator, &b_zero_alloc);
        try powModConstantTime(allocator, &rem, &b_zero_alloc, &e_padded, &m);
        try std.testing.expectEqual(@as(c_int, 0), rem._mp_size);

        var b_zero_lazy: MpzStruct = undefined;
        init_set.init(&b_zero_lazy);
        try powModConstantTime(allocator, &rem, &b_zero_lazy, &e_padded, &m);
        try std.testing.expectEqual(@as(c_int, 0), rem._mp_size);

        // Negative exact multiple of modulus (|b| mod m == 0)
        var b_neg_mult: MpzStruct = undefined;
        init_set.init(&b_neg_mult);
        defer init_set.clear(allocator, &b_neg_mult);
        try arith.mulI64(allocator, &b_neg_mult, &m, -3);
        try powModConstantTime(allocator, &rem, &b_neg_mult, &e_padded, &m);
        try std.testing.expectEqual(@as(c_int, 0), rem._mp_size);

        // Modulus == 1
        var m_one: MpzStruct = undefined;
        try init_set.initSetU64(allocator, &m_one, 1);
        defer init_set.clear(allocator, &m_one);
        try powModConstantTime(allocator, &rem, &b, &e_padded, &m_one);
        try std.testing.expectEqual(@as(c_int, 0), rem._mp_size);
    }

    // Large 1024-bit odd modulus sliding-window powm vs constant-time secPowm
    var big_b: MpzStruct = undefined;
    var big_e: MpzStruct = undefined;
    var big_m: MpzStruct = undefined;
    init_set.init(&big_b);
    defer init_set.clear(allocator, &big_b);
    init_set.init(&big_e);
    defer init_set.clear(allocator, &big_e);
    init_set.init(&big_m);
    defer init_set.clear(allocator, &big_m);

    var prng = std.Random.DefaultPrng.init(0x5a5a123456789def);
    const rnd = prng.random();
    var m_arr: [16]Limb = undefined;
    var e_arr: [16]Limb = undefined;
    var b_arr: [16]Limb = undefined;
    for (0..16) |i| {
        m_arr[i] = rnd.int(Limb);
        e_arr[i] = rnd.int(Limb);
        b_arr[i] = rnd.int(Limb);
    }
    m_arr[0] |= 1;
    m_arr[15] |= (@as(Limb, 1) << 63);
    try core.setMagnitude(allocator, &big_m, &m_arr, false);
    try core.setMagnitude(allocator, &big_e, &e_arr, false);
    try core.setMagnitude(allocator, &big_b, &b_arr, true);

    try std.testing.expect(try powMod(allocator, &r, &big_b, &big_e, &big_m));
    try powModConstantTime(allocator, &rem, &big_b, &big_e, &big_m);
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &rem));

    // Verify REDC_N (montRedcN + mulLow + computeNegInvModBn) matches basecase montRedc on 100-limb modulus
    {
        const rn = 100;
        var m_big: [rn]Limb = undefined;
        var a_big: [rn]Limb = undefined;
        var b_big: [rn]Limb = undefined;
        for (0..rn) |i| {
            m_big[i] = rnd.int(Limb);
            a_big[i] = rnd.int(Limb);
            b_big[i] = rnd.int(Limb);
        }
        m_big[0] |= 1;
        m_big[rn - 1] |= (@as(Limb, 1) << 63);
        a_big[rn - 1] &= (@as(Limb, 1) << 63) - 1;
        b_big[rn - 1] &= (@as(Limb, 1) << 63) - 1;

        var inv1: Limb = m_big[0];
        for (0..6) |_| inv1 *%= 2 -% (m_big[0] *% inv1);
        const m_inv1: Limb = 0 -% inv1;

        var neg_inv_n: [rn]Limb = undefined;
        try computeNegInvModBn(allocator, &neg_inv_n, &m_big);

        // Verify m * neg_inv_n == -1 (mod B^rn)
        var check_low: [rn]Limb = undefined;
        try mulLow(allocator, &check_low, &m_big, &neg_inv_n);
        for (check_low) |v| try std.testing.expectEqual(std.math.maxInt(Limb), v);

        var t_base: [2 * rn]Limb = undefined;
        var t_dc: [2 * rn]Limb = undefined;
        try limbs_mul.mulEqual(allocator, &t_base, &a_big, &b_big);
        t_dc = t_base;

        var res_base: [rn]Limb = undefined;
        var res_dc: [rn]Limb = undefined;
        var redc_tmp: [3 * rn + 3]Limb = undefined;
        montRedc(&res_base, &t_base, &m_big, m_inv1);
        try montgomeryReduceN(allocator, &res_dc, &t_dc, &m_big, &neg_inv_n, &redc_tmp);
        try std.testing.expectEqualSlices(Limb, &res_base, &res_dc);

        // Also test full powm on 100-limb modulus (triggers REDC_N and k=6/7 window) with small exp vs powmSec
        var m_mpz: MpzStruct = undefined;
        var e_mpz: MpzStruct = undefined;
        var b_mpz: MpzStruct = undefined;
        init_set.init(&m_mpz);
        init_set.init(&e_mpz);
        init_set.init(&b_mpz);
        defer init_set.clear(allocator, &m_mpz);
        defer init_set.clear(allocator, &e_mpz);
        defer init_set.clear(allocator, &b_mpz);
        try core.setMagnitude(allocator, &m_mpz, &m_big, false);
        try core.setMagnitude(allocator, &b_mpz, &a_big, false);
        try core.setMagnitude(allocator, &e_mpz, b_big[0..4], false); // 256-bit exp (k=5)
        try std.testing.expect(try powMod(allocator, &r, &b_mpz, &e_mpz, &m_mpz));
        try powModConstantTime(allocator, &rem, &b_mpz, &e_mpz, &m_mpz);
        try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &rem));
    }

    // Verify CRT even-modulus powm across power-of-2, small k, multi-limb k, even & odd bases
    {
        const ks = [_]usize{ 1, 2, 3, 4, 63, 64, 65, 130 };
        var em: MpzStruct = undefined;
        var eb: MpzStruct = undefined;
        var ee: MpzStruct = undefined;
        var ref_acc: MpzStruct = undefined;
        init_set.init(&em);
        init_set.init(&eb);
        init_set.init(&ee);
        init_set.init(&ref_acc);
        defer init_set.clear(allocator, &em);
        defer init_set.clear(allocator, &eb);
        defer init_set.clear(allocator, &ee);
        defer init_set.clear(allocator, &ref_acc);

        for (ks) |k| {
            for ([_]bool{ true, false }) |pure_pow2| {
                if (pure_pow2) {
                    try init_set.setU64(allocator, &em, 1);
                    try arith.mul2Exp(allocator, &em, &em, k);
                } else {
                    try core.setMagnitude(allocator, &em, &m_arr, false);
                    try arith.mul2Exp(allocator, &em, &em, k);
                }

                for ([_]bool{ false, true }) |even_base| {
                    var b_loc = b_arr;
                    if (even_base) b_loc[0] &= ~@as(Limb, 3) else b_loc[0] |= 1;
                    try core.setMagnitude(allocator, &eb, &b_loc, false);
                    try init_set.setU64(allocator, &ee, 37);

                    try std.testing.expect(try powMod(allocator, &r, &eb, &ee, &em));

                    try init_set.setU64(allocator, &ref_acc, 1);
                    var b_step: MpzStruct = undefined;
                    init_set.init(&b_step);
                    defer init_set.clear(allocator, &b_step);
                    try div.mod(allocator, &b_step, &eb, &em);
                    var ev: u64 = 37;
                    while (ev > 0) : (ev >>= 1) {
                        if ((ev & 1) == 1) {
                            try arith.mul(allocator, &ref_acc, &ref_acc, &b_step);
                            try div.mod(allocator, &ref_acc, &ref_acc, &em);
                        }
                        if (ev > 1) {
                            try arith.mul(allocator, &b_step, &b_step, &b_step);
                            try div.mod(allocator, &b_step, &b_step, &em);
                        }
                    }
                    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &ref_acc));
                }
            }
        }
    }
}

test "precision-doubling rootrem exact powers, +/-1 boundaries, and negative odd roots" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x20261205deadbeef);
    const rnd = prng.random();

    var x: MpzStruct = undefined;
    var p: MpzStruct = undefined;
    var r: MpzStruct = undefined;
    var rem: MpzStruct = undefined;
    var x_minus1: MpzStruct = undefined;
    init_set.init(&x);
    init_set.init(&p);
    init_set.init(&r);
    init_set.init(&rem);
    init_set.init(&x_minus1);
    defer init_set.clear(allocator, &x);
    defer init_set.clear(allocator, &p);
    defer init_set.clear(allocator, &r);
    defer init_set.clear(allocator, &rem);
    defer init_set.clear(allocator, &x_minus1);

    const cases = [_]struct { limbs: usize, k: u64 }{
        .{ .limbs = 1, .k = 3 },
        .{ .limbs = 2, .k = 3 },
        .{ .limbs = 5, .k = 5 },
        .{ .limbs = 16, .k = 3 },
        .{ .limbs = 32, .k = 7 },
        .{ .limbs = 64, .k = 5 },
        .{ .limbs = 12, .k = 17 },
    };

    for (cases) |tc| {
        const limbs = try allocator.alloc(Limb, tc.limbs);
        defer allocator.free(limbs);
        for (limbs) |*v| v.* = rnd.int(Limb);
        limbs[tc.limbs - 1] |= 1;
        try core.setMagnitude(allocator, &x, limbs, false);
        try powU64(allocator, &p, &x, tc.k);

        // Exact x^k
        try std.testing.expect(try rootRem(allocator, &r, &rem, &p, tc.k));
        try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &x));
        try std.testing.expectEqual(@as(c_int, 0), rem._mp_size);

        // x^k - 1 -> root is x - 1, non-exact
        try arith.subU64(allocator, &p, &p, 1);
        try arith.subU64(allocator, &x_minus1, &x, 1);
        try std.testing.expect(!(try rootRem(allocator, &r, &rem, &p, tc.k)));
        try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &x_minus1));
        try std.testing.expect(rem._mp_size > 0);

        // x^k + 1 -> root is x, rem is 1
        try arith.addU64(allocator, &p, &p, 2);
        try std.testing.expect(!(try rootRem(allocator, &r, &rem, &p, tc.k)));
        try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &x));
        try std.testing.expectEqual(@as(u64, 1), init_set.getU64(&rem));

        // Negative odd root -(x^k + 1) -> root is -x, rem is -1
        if ((tc.k & 1) == 1) {
            p._mp_size = -p._mp_size;
            try std.testing.expect(!(try rootRem(allocator, &r, &rem, &p, tc.k)));
            try std.testing.expectEqual(@as(c_int, 0), arith.compareAbs(&r, &x));
            try std.testing.expect(r._mp_size < 0);
            try std.testing.expectEqual(@as(i64, -1), init_set.getI64(&rem));
        }
    }
}

test "rootrem large high-degree roots (n=13, 17, 65) at 40-limb x^n +/- 1" {
    const allocator = std.testing.allocator;
    var x: MpzStruct = undefined;
    var x_minus1: MpzStruct = undefined;
    var p: MpzStruct = undefined;
    var r: MpzStruct = undefined;
    var rem: MpzStruct = undefined;
    init_set.init(&x);
    init_set.init(&x_minus1);
    init_set.init(&p);
    init_set.init(&r);
    init_set.init(&rem);
    defer init_set.clear(allocator, &x);
    defer init_set.clear(allocator, &x_minus1);
    defer init_set.clear(allocator, &p);
    defer init_set.clear(allocator, &r);
    defer init_set.clear(allocator, &rem);

    var sparse_limbs: [40]Limb = @splat(0);
    sparse_limbs[0] = 17;
    sparse_limbs[39] = 1;
    const all_ones_limbs: [40]Limb = @splat(std.math.maxInt(Limb));
    const x_shapes = [_][]const Limb{ &sparse_limbs, &all_ones_limbs };
    const ks = [_]u64{ 13, 17, 65 };

    for (x_shapes) |xl| {
        try core.setMagnitude(allocator, &x, xl, false);
        try arith.subU64(allocator, &x_minus1, &x, 1);
        for (ks) |k| {
            try powU64(allocator, &p, &x, k);

            // p - 1 -> root is x - 1, rem > 0
            try arith.subU64(allocator, &p, &p, 1);
            try std.testing.expect(!(try rootRem(allocator, &r, &rem, &p, k)));
            try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &x_minus1));
            try std.testing.expect(rem._mp_size > 0);

            // p -> exact root x, rem == 0
            try arith.addU64(allocator, &p, &p, 1);
            try std.testing.expect(try rootRem(allocator, &r, &rem, &p, k));
            try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &x));
            try std.testing.expectEqual(@as(c_int, 0), rem._mp_size);

            // p + 1 -> root is x, rem == 1
            try arith.addU64(allocator, &p, &p, 1);
            try std.testing.expect(!(try rootRem(allocator, &r, &rem, &p, k)));
            try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &x));
            try std.testing.expectEqual(@as(u64, 1), init_set.getU64(&rem));
        }
    }
}

test "rootrem large degree n=500 and n=1500 multi-iteration Newton convergence" {
    const allocator = std.testing.allocator;
    var x: MpzStruct = undefined;
    var p: MpzStruct = undefined;
    var r: MpzStruct = undefined;
    var rem: MpzStruct = undefined;
    var xm1: MpzStruct = undefined;
    init_set.init(&x);
    init_set.init(&p);
    init_set.init(&r);
    init_set.init(&rem);
    init_set.init(&xm1);
    defer init_set.clear(allocator, &x);
    defer init_set.clear(allocator, &p);
    defer init_set.clear(allocator, &r);
    defer init_set.clear(allocator, &rem);
    defer init_set.clear(allocator, &xm1);

    // ~100-bit root with n = 500 -> u ~ 50,000 bits (where single Newton/doubling diverges)
    try core.setMagnitude(allocator, &x, &.{ 0x9e3779b97f4a7c15, 0x123456789 }, false);
    for ([_]u64{ 500, 1500 }) |deg| {
        try powU64(allocator, &p, &x, deg);
        try std.testing.expect(try rootRem(allocator, &r, &rem, &p, deg));
        try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &x));
        try std.testing.expectEqual(@as(c_int, 0), rem._mp_size);

        try arith.subU64(allocator, &p, &p, 1);
        try arith.subU64(allocator, &xm1, &x, 1);
        try std.testing.expect(!(try rootRem(allocator, &r, &rem, &p, deg)));
        try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &xm1));
        try std.testing.expect(rem._mp_size > 0);
    }
}

test "root guard-bit fast path and exact cube-root +-1 boundaries" {
    const allocator = std.testing.allocator;
    var x: MpzStruct = undefined;
    var xm1: MpzStruct = undefined;
    var p: MpzStruct = undefined;
    var r: MpzStruct = undefined;
    init_set.init(&x);
    init_set.init(&xm1);
    init_set.init(&p);
    init_set.init(&r);
    defer init_set.clear(allocator, &x);
    defer init_set.clear(allocator, &xm1);
    defer init_set.clear(allocator, &p);
    defer init_set.clear(allocator, &r);

    // 4-limb root (> 64 bits -> activates guard_bits = 16 fast path in root())
    try core.setMagnitude(allocator, &x, &.{ 0x1122334455667788, 0x99aabbccddeeff00, 0xfedcba9876543210, 0x123456789abcdef1 }, false);
    try arith.subU64(allocator, &xm1, &x, 1);
    try powU64(allocator, &p, &x, 3);

    // Exact cube (hits frac near 0 fallback)
    try std.testing.expect(try root(allocator, &r, &p, 3));
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &x));

    // x^3 - 1 (hits frac near 0xFFFF fallback + algebraic -1 certification)
    try arith.subU64(allocator, &p, &p, 1);
    try std.testing.expect(!(try root(allocator, &r, &p, 3)));
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &xm1));

    // x^3 + 1 (hits frac near 0 fallback)
    try arith.addU64(allocator, &p, &p, 2);
    try std.testing.expect(!(try root(allocator, &r, &p, 3)));
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &x));

    // Midpoint (x^3 + x^2 -> hits guard-bit fast exit directly!)
    var x2: MpzStruct = undefined;
    init_set.init(&x2);
    defer init_set.clear(allocator, &x2);
    try arith.mul(allocator, &x2, &x, &x);
    try arith.add(allocator, &p, &p, &x2);
    try std.testing.expect(!(try root(allocator, &r, &p, 3)));
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &x));
}

test "root3 residual-Newton covers triangular divQuotientNormalizedApprox, BZ fallback, negative, and aliasing" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x123456789abcdef0);
    const rnd = prng.random();

    var x: MpzStruct = undefined;
    var xm1: MpzStruct = undefined;
    var p: MpzStruct = undefined;
    var r: MpzStruct = undefined;
    var rem: MpzStruct = undefined;
    init_set.init(&x);
    init_set.init(&xm1);
    init_set.init(&p);
    init_set.init(&r);
    init_set.init(&rem);
    defer init_set.clear(allocator, &x);
    defer init_set.clear(allocator, &xm1);
    defer init_set.clear(allocator, &p);
    defer init_set.clear(allocator, &r);
    defer init_set.clear(allocator, &rem);

    // Sizes: 32 limbs (dn < div_burnikel_ziegler_min -> divQuotientNormalizedApprox)
    // and div_burnikel_ziegler_min + 20 (dn >= div_burnikel_ziegler_min -> div.divTruncating).
    const root_limbs_list = [_]usize{ 32, mpn_thresholds.div_burnikel_ziegler_min + 20 };
    for (root_limbs_list) |rl| {
        const limbs = try allocator.alloc(Limb, rl);
        defer allocator.free(limbs);
        for (limbs) |*v| v.* = rnd.int(Limb);
        limbs[rl - 1] |= (@as(Limb, 1) << 62);
        try core.setMagnitude(allocator, &x, limbs, false);
        try arith.subU64(allocator, &xm1, &x, 1);
        try powU64(allocator, &p, &x, 3);

        // Exact cube + rootRem
        try std.testing.expect(try rootRem(allocator, &r, &rem, &p, 3));
        try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &x));
        try std.testing.expectEqual(@as(c_int, 0), rem._mp_size);

        // x^3 - 1
        try arith.subU64(allocator, &p, &p, 1);
        try std.testing.expect(!(try root(allocator, &r, &p, 3)));
        try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &xm1));

        // Negative cube -x^3 + aliased root_out == op
        try arith.addU64(allocator, &p, &p, 1);
        try arith.neg(allocator, &p, &p);
        try std.testing.expect(try root(allocator, &p, &p, 3));
        try arith.neg(allocator, &xm1, &x);
        try std.testing.expectEqual(@as(c_int, 0), arith.compare(&p, &xm1));
    }
}
