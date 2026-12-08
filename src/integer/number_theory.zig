// SPDX-License-Identifier: MIT OR Apache-2.0
//! Number-theoretic and combinatorial functions (`mpz_*`): GCD/LCM, modular inverse,
//! Kronecker/Jacobi/Legendre symbols, factor removal, Baillie–PSW primality testing,
//! factorials, primorial, binomial coefficients, Fibonacci, and Lucas numbers.
//!
//! Algorithms and literature:
//! - GCD / extended GCD: Josef Stein (1967); D. H. Lehmer (1938); Niels Möller (2008) via `mpn/gcd.zig`.
//! - Kronecker symbol (`kronecker`): Henri Cohen, *A Course in Computational Algebraic Number Theory*,
//!   Springer GTM 138, 1993, §1.4.2, Algorithm 1.4.10; odd denominators delegate to sub-quadratic
//!   `mpn_gcd.jacobiFast` (Möller 2010) after factor-of-2 and sign reduction.
//! - Factor removal (`remove`): $O(\log v)$ binary repeated-squaring ladder `p^(2^k)`.
//! - Primality (`probabPrimeP`) & prime search (`nextprime` / `prevprime`):
//!   - Grouped `u64` prime-product trial division (`< 1000`) and 1024-candidate odd-residue
//!     window sieve over odd primes `< 4096` (`nextprime` / `prevprime`).
//!   - Deterministic bases `{2, 7, 61}` for `n < 2^32`: Gerhard Jaeschke, "On Strong Pseudoprimes
//!     to Several Bases", Math. Comp. 61(204), 1993, pp. 915–926.
//!   - Strong Lucas + Miller–Rabin Baillie–PSW test: Robert Baillie and Samuel S. Wagstaff Jr.,
//!     "Lucas Pseudoprimes", Math. Comp. 35(152), 1980; Carl Pomerance, John L. Selfridge, and
//!     Samuel S. Wagstaff Jr., "The Pseudoprimes to `25 * 10^9`", Math. Comp. 35(151), 1980;
//!     Gary L. Miller (1976); Michael O. Rabin (1980).
//! - Factorials / primorial (`prodRange`, `prodSlice`): Borodin & Moenck (1974) / Brent & Zimmermann
//!   (2010, §4.9) binary product tree splitting down to `<= 8`-factor `u128` leaves.
//! - Binomial (`binU64`): Ronald L. Graham, Donald E. Knuth, Oren Patashnik, *Concrete Mathematics*, §5.1.
//! - Fibonacci & Lucas (`fib2U64`, `lucnum2U64`): Edsger W. Dijkstra (EWD654, 1978); Daisuke Takahashi,
//!   "A fast algorithm for computing large Fibonacci numbers", Info. Process. Lett. 75, 2000.
//!
//! C ABI contracts follow the public GNU MP manual.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const mpn_add = @import("../limbs/add_sub.zig");
const limbs_div = @import("../limbs/division.zig");
const limbs_gcd = @import("../limbs/gcd.zig");
const mpn_kernels = @import("../limbs/kernels.zig");
const limbs_mul = @import("../limbs/multiplication.zig");
const limbs_shift = @import("../limbs/shift_bit.zig");
const mpn_thresholds = @import("../limbs/thresholds.zig");
const core = @import("core.zig");
const init_set = @import("init_set.zig");
const arith = @import("arithmetic.zig");
const div = @import("division.zig");
const pow_root = @import("power_root.zig");

const Limb = types.Limb;
const BitCnt = types.BitCount;
const MpzStruct = types.MpzStruct;

var mr_rng_seq: if (@bitSizeOf(usize) >= 64) std.atomic.Value(u64) else u64 =
    if (@bitSizeOf(usize) >= 64) .init(0x243f6a8885a308d3) else 0x243f6a8885a308d3;

fn mixSplitMix64(x_in: u64) u64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// Count trailing zero bits in limb slice `limbs` (`limbs.len * 64` if all zero).
fn tzLimbs(limbs: []const Limb) usize {
    for (limbs, 0..) |w, i| {
        if (w != 0) return i * 64 + @as(usize, @ctz(w));
    }
    return limbs.len * 64;
}

/// Greatest common divisor `rop = gcd(op1, op2) >= 0` (`mpz_gcd`).
/// Factors out common powers of 2 via `tzLimbs`, strips remaining 2-adic parts so both
/// operands passed to `mpn_gcd.gcd` are odd, then shifts back by `min(k1, k2)`.
pub fn gcd(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) memory.Allocator.Error!void {
    if (op1._mp_size == 0) {
        try arith.abs(allocator, rop, op2);
        return;
    }
    if (op2._mp_size == 0) {
        try arith.abs(allocator, rop, op1);
        return;
    }

    const k1 = tzLimbs(core.limbsConst(op1));
    const k2 = tzLimbs(core.limbsConst(op2));
    const k = @min(k1, k2);

    var u: MpzStruct = undefined;
    init_set.init(&u);
    defer init_set.clear(allocator, &u);
    var v: MpzStruct = undefined;
    init_set.init(&v);
    defer init_set.clear(allocator, &v);

    try div.divTruncating2Exp(allocator, &u, op1, k1);
    try div.divTruncating2Exp(allocator, &v, op2, k2);
    if (u._mp_size < 0) u._mp_size = -u._mp_size;
    if (v._mp_size < 0) v._mp_size = -v._mp_size;

    if (arith.compare(&u, &v) < 0) {
        init_set.swap(&u, &v);
    }

    const ul = core.limbsMutable(&u);
    const vl = core.limbsMutable(&v);
    var scratch: memory.ScratchBuffer(64) = .init(allocator);
    defer scratch.deinit();
    const g_buf = try scratch.slice(vl.len);
    const gn = try limbs_gcd.gcd(allocator, g_buf.ptr, ul, vl);

    try core.setMagnitude(allocator, rop, g_buf[0..gn], false);
    if (k > 0) {
        try arith.mul2Exp(allocator, rop, rop, k);
    }
}

/// GCD with `u64` scalar `op2` (`mpz_gcd_ui`): stores into `rop_opt` if non-null and returns the GCD
/// if it fits in `u64` (`0` if `op2 == 0` and `|op1| >= 2^64`, per the public GNU MP manual).
pub fn gcdU64(allocator: memory.Allocator, rop_opt: ?*MpzStruct, op1: *const MpzStruct, op2: u64) memory.Allocator.Error!u64 {
    if (op2 == 0) {
        if (rop_opt) |r| try arith.abs(allocator, r, op1);
        return if (core.magnitudeLength(op1) <= 1) init_set.getU64(op1) else 0;
    }
    if (op1._mp_size == 0) {
        if (rop_opt) |r| try init_set.setU64(allocator, r, op2);
        return op2;
    }
    const g: u64 = limbs_gcd.gcdLimb(core.limbsConst(op1), op2);
    if (rop_opt) |r| try init_set.setU64(allocator, r, g);
    return g;
}

/// Extended Euclidean algorithm (`mpz_gcdext`): computes `g_out = gcd(a, b) >= 0`, `s_out`, and
/// optional `t_out` satisfying `a * s + b * t = g` via `mpn_gcd.gcdext` plus exact cofactor division.
pub fn extendedGcd(
    allocator: memory.Allocator,
    g_out: *MpzStruct,
    s_out_opt: ?*MpzStruct,
    t_out_opt: ?*MpzStruct,
    a: *const MpzStruct,
    b: *const MpzStruct,
) memory.Allocator.Error!void {
    const a_sgn = arith.sign(a);
    const b_sgn = arith.sign(b);

    if (a_sgn == 0 and b_sgn == 0) {
        g_out._mp_size = 0;
        if (s_out_opt) |s| s._mp_size = 0;
        if (t_out_opt) |t| t._mp_size = 0;
        return;
    }
    if (a_sgn == 0) {
        try arith.abs(allocator, g_out, b);
        if (s_out_opt) |s| s._mp_size = 0;
        if (t_out_opt) |t| try init_set.setI64(allocator, t, b_sgn);
        return;
    }
    if (b_sgn == 0) {
        try arith.abs(allocator, g_out, a);
        if (s_out_opt) |s| try init_set.setI64(allocator, s, a_sgn);
        if (t_out_opt) |t| t._mp_size = 0;
        return;
    }

    var a_copy = try core.copyToTemporary(allocator, a);
    defer init_set.clear(allocator, &a_copy);
    var b_copy = try core.copyToTemporary(allocator, b);
    defer init_set.clear(allocator, &b_copy);

    const al = core.limbsConst(&a_copy);
    const bl = core.limbsConst(&b_copy);

    var g_res: MpzStruct = undefined;
    init_set.init(&g_res);
    defer init_set.clear(allocator, &g_res);
    var s_res: MpzStruct = undefined;
    init_set.init(&s_res);
    defer init_set.clear(allocator, &s_res);
    var t_res: MpzStruct = undefined;
    init_set.init(&t_res);
    defer init_set.clear(allocator, &t_res);

    const swapped = al.len < bl.len;
    const u_src = if (swapped) bl else al;
    const v_src = if (swapped) al else bl;

    var scratch: memory.ScratchBuffer(128) = .init(allocator);
    defer scratch.deinit();
    const buf = try scratch.slice(u_src.len + v_src.len + v_src.len + v_src.len + 2);
    var off: usize = 0;
    const u_buf = buf[off .. off + u_src.len];
    off += u_src.len;
    const v_buf = buf[off .. off + v_src.len];
    off += v_src.len;
    const g_buf = buf[off .. off + v_src.len];
    off += v_src.len;
    const cof_buf = buf[off .. off + v_src.len + 2];

    @memcpy(u_buf, u_src);
    @memcpy(v_buf, v_src);

    var cof_sn: types.Size = 0;
    const gn = try limbs_gcd.extendedGcd(allocator, g_buf.ptr, cof_buf.ptr, &cof_sn, u_buf, v_buf);
    try core.setMagnitude(allocator, &g_res, g_buf[0..gn], false);

    const cof_len: usize = @intCast(if (cof_sn < 0) -cof_sn else cof_sn);
    const cof_neg = cof_sn < 0;

    if (!swapped) {
        const s_neg = if (a_sgn < 0) !cof_neg else cof_neg;
        try core.setMagnitude(allocator, &s_res, cof_buf[0..cof_len], s_neg);
        if (t_out_opt != null) {
            // t = (g - a * s) / b
            try arith.mul(allocator, &t_res, &a_copy, &s_res);
            try arith.sub(allocator, &t_res, &g_res, &t_res);
            try div.divExact(allocator, &t_res, &t_res, &b_copy);
        }
    } else {
        const t_neg = if (b_sgn < 0) !cof_neg else cof_neg;
        try core.setMagnitude(allocator, &t_res, cof_buf[0..cof_len], t_neg);
        // s = (g - b * t) / a
        try arith.mul(allocator, &s_res, &b_copy, &t_res);
        try arith.sub(allocator, &s_res, &g_res, &s_res);
        try div.divExact(allocator, &s_res, &s_res, &a_copy);
    }

    try init_set.set(allocator, g_out, &g_res);
    if (s_out_opt) |s| try init_set.set(allocator, s, &s_res);
    if (t_out_opt) |t| try init_set.set(allocator, t, &t_res);
}

/// Least common multiple `rop = lcm(op1, op2) >= 0` (`mpz_lcm`), `0` if either input is `0`.
pub fn lcm(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) memory.Allocator.Error!void {
    if (op1._mp_size == 0 or op2._mp_size == 0) {
        rop._mp_size = 0;
        return;
    }
    var g: MpzStruct = undefined;
    init_set.init(&g);
    defer init_set.clear(allocator, &g);
    var q: MpzStruct = undefined;
    init_set.init(&q);
    defer init_set.clear(allocator, &q);

    try gcd(allocator, &g, op1, op2);
    try div.divExact(allocator, &q, op1, &g);
    try arith.mul(allocator, rop, &q, op2);
    if (rop._mp_size < 0) rop._mp_size = -rop._mp_size;
}

/// Least common multiple with unsigned 64-bit scalar `op2` (`mpz_lcm_ui`).
pub fn lcmU64(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: u64) memory.Allocator.Error!void {
    if (op1._mp_size == 0 or op2 == 0) {
        rop._mp_size = 0;
        return;
    }
    const g = try gcdU64(allocator, null, op1, op2);
    const factor = op2 / g;
    try arith.mulU64(allocator, rop, op1, factor);
    if (rop._mp_size < 0) rop._mp_size = -rop._mp_size;
}

/// Modular multiplicative inverse `rop = op1^(-1) mod |op2|` (`mpz_invert`; returns `true` iff invertible).
/// Edge cases per the public GNU MP manual: if `op2 == 0`, invertible iff `|op1| == 1` (`rop = op1`);
/// if `|op2| == 1`, always returns `true` with `rop = 0`. Otherwise normalizes `rop` into `[0, |op2| - 1]`.
pub fn invert(allocator: memory.Allocator, rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) memory.Allocator.Error!bool {
    if (op2._mp_size == 0) {
        if (arith.compareAbsU64(op1, 1) == 0) {
            try init_set.set(allocator, rop, op1);
            return true;
        }
        return false;
    }
    if (arith.compareAbsU64(op2, 1) == 0) {
        rop._mp_size = 0;
        return true;
    }
    if (op1._mp_size == 0) return false;

    // Reduce op1 into [0, |op2| - 1] only when negative or |op1| >= |op2|.
    var a_reduced: MpzStruct = undefined;
    init_set.init(&a_reduced);
    defer init_set.clear(allocator, &a_reduced);

    const mod_limbs = core.limbsConst(op2);
    const un = mod_limbs.len;
    const a_limbs: []const Limb = if (op1._mp_size > 0 and arith.compareAbs(op1, op2) < 0)
        core.limbsConst(op1)
    else blk: {
        try div.mod(allocator, &a_reduced, op1, op2);
        if (a_reduced._mp_size == 0) return false;
        break :blk core.limbsConst(&a_reduced);
    };
    const vn = a_limbs.len;
    std.debug.assert(un >= vn and vn >= 1);

    // Direct cofactor-of-v extended GCD: computes t with t * a == g (mod |op2|) and |t| < |op2|,
    // eliminating the back-solve (g - |op2|*s)/a multiplication/divExact and trailing mod.
    var sc: memory.ScratchBuffer(256) = .init(allocator);
    defer sc.deinit();
    const mem = try sc.slice(un + (un + 2) + un + vn);
    const g_buf = mem[0..un];
    const t_buf = mem[un .. 2 * un + 2];
    const u_copy = mem[2 * un + 2 .. 3 * un + 2];
    const v_copy = mem[3 * un + 2 .. 3 * un + 2 + vn];
    @memcpy(u_copy, mod_limbs);
    @memcpy(v_copy, a_limbs);

    var tn: types.Size = 0;
    const g_len = try limbs_gcd.extendedGcdSecondCofactor(allocator, g_buf.ptr, t_buf.ptr, &tn, u_copy, v_copy);
    if (g_len != 1 or g_buf[0] != 1) return false;

    if (tn >= 0) {
        const t_len: usize = @intCast(tn);
        if (t_len > un or (t_len == un and limbs_shift.compare(t_buf[0..un], u_copy) >= 0)) {
            _ = mpn_add.sub(t_buf[0..t_len], t_buf[0..t_len], u_copy);
            var nl = t_len;
            while (nl > 0 and t_buf[nl - 1] == 0) nl -= 1;
            try core.setMagnitude(allocator, rop, t_buf[0..nl], false);
        } else {
            try core.setMagnitude(allocator, rop, t_buf[0..t_len], false);
        }
    } else {
        const t_len: usize = @intCast(-tn);
        const dst = try core.ensureAllocation(allocator, rop, un);
        const br = mpn_add.sub(dst[0..un], u_copy, t_buf[0..t_len]);
        std.debug.assert(br == 0);
        core.normalize(rop, un, false);
    }
    return true;
}

/// Generalized Kronecker symbol `(a / b) in {-1, 0, +1}` via Henri Cohen (1993) Algorithm 1.4.10.
/// Handles arbitrary integer `b` (0, -1, 2, odd composites) using mod-8 2-adic reciprocity and
/// mod-4 quadratic reciprocity (`mpz_kronecker`).
pub fn kronecker(allocator: memory.Allocator, a_in: *const MpzStruct, b_in: *const MpzStruct) memory.Allocator.Error!c_int {
    if (b_in._mp_size == 0) {
        return @intFromBool(arith.compareAbsU64(a_in, 1) == 0);
    }
    if (a_in._mp_size == 0) {
        return @intFromBool(arith.compareAbsU64(b_in, 1) == 0);
    }
    const al_in = core.limbsConst(a_in);
    const bl_in = core.limbsConst(b_in);
    if ((al_in[0] & 1) == 0 and (bl_in[0] & 1) == 0) {
        return 0;
    }

    // Zero-copy fast path when b is already odd
    if ((bl_in[0] & 1) == 1) {
        var k: c_int = 1;
        if (b_in._mp_size < 0 and a_in._mp_size < 0) k = -k;
        if (a_in._mp_size < 0 and (bl_in[0] & 3) == 3) k = -k;
        const j = try limbs_gcd.jacobiFast(allocator, al_in, bl_in);
        return k * j;
    }

    var b = try core.copyToTemporary(allocator, b_in);
    defer init_set.clear(allocator, &b);

    var k: c_int = 1;
    const v0 = tzLimbs(bl_in);
    try div.divTruncating2Exp(allocator, &b, &b, v0);
    if ((v0 & 1) == 1) {
        const a_mod8: u3 = @truncate(al_in[0]);
        if (a_mod8 == 3 or a_mod8 == 5) k = -k;
    }

    if (b._mp_size < 0) {
        b._mp_size = -b._mp_size;
        if (a_in._mp_size < 0) k = -k;
    }
    const bl = core.limbsConst(&b);
    if (a_in._mp_size < 0 and (bl[0] & 3) == 3) k = -k;

    const j = try limbs_gcd.jacobiFast(allocator, al_in, bl);
    return k * j;
}

/// Jacobi symbol `(a / b)` (`mpz_jacobi`), aliasing `kronecker`.
pub fn jacobi(allocator: memory.Allocator, a: *const MpzStruct, b: *const MpzStruct) memory.Allocator.Error!c_int {
    return kronecker(allocator, a, b);
}

/// Legendre symbol `(a / p)` (`mpz_legendre`), aliasing `kronecker`.
pub fn legendre(allocator: memory.Allocator, a: *const MpzStruct, p: *const MpzStruct) memory.Allocator.Error!c_int {
    return kronecker(allocator, a, p);
}

/// Kronecker symbol `(a / b)` for signed 64-bit `b` (`mpz_kronecker_si`).
pub fn kroneckerI64(allocator: memory.Allocator, a: *const MpzStruct, b: i64) memory.Allocator.Error!c_int {
    const b_limb = [_]Limb{@abs(b)};
    const bz = MpzStruct{
        ._mp_alloc = 0,
        ._mp_size = if (b == 0) 0 else (if (b < 0) @as(c_int, -1) else 1),
        ._mp_d = @constCast(&b_limb),
    };
    return kronecker(allocator, a, &bz);
}

/// Kronecker symbol `(a / b)` for unsigned 64-bit `b` (`mpz_kronecker_ui`).
pub fn kroneckerU64(allocator: memory.Allocator, a: *const MpzStruct, b: u64) memory.Allocator.Error!c_int {
    const b_limb = [_]Limb{b};
    const bz = MpzStruct{
        ._mp_alloc = 0,
        ._mp_size = if (b == 0) 0 else 1,
        ._mp_d = @constCast(&b_limb),
    };
    return kronecker(allocator, a, &bz);
}

/// Kronecker symbol `(a / b)` for signed 64-bit `a` (`mpz_si_kronecker`).
pub fn i64Kronecker(allocator: memory.Allocator, a: i64, b: *const MpzStruct) memory.Allocator.Error!c_int {
    const a_limb = [_]Limb{@abs(a)};
    const az = MpzStruct{
        ._mp_alloc = 0,
        ._mp_size = if (a == 0) 0 else (if (a < 0) @as(c_int, -1) else 1),
        ._mp_d = @constCast(&a_limb),
    };
    return kronecker(allocator, &az, b);
}

/// Kronecker symbol `(a / b)` for unsigned 64-bit `a` (`mpz_ui_kronecker`).
pub fn u64Kronecker(allocator: memory.Allocator, a: u64, b: *const MpzStruct) memory.Allocator.Error!c_int {
    const a_limb = [_]Limb{a};
    const az = MpzStruct{
        ._mp_alloc = 0,
        ._mp_size = if (a == 0) 0 else 1,
        ._mp_d = @constCast(&a_limb),
    };
    return kronecker(allocator, &az, b);
}

/// Strip all factors of `f` from `op`, storing `rop = op / f^count` and returning multiplicity `count`
/// (`mpz_remove`). Uses an $O(\log count)$ repeated-squaring power stack `p_stack[k] = |f|^(2^k)`
/// when `|f| > 2`, or direct bit shift for `|f| == 2`. Leaves `op` untouched with `count == 0` when `|f| <= 1` or `op == 0`.
pub fn removeFactor(allocator: memory.Allocator, rop: *MpzStruct, op: *const MpzStruct, f: *const MpzStruct) memory.Allocator.Error!usize {
    if (op._mp_size == 0 or arith.compareAbsU64(f, 1) <= 0) {
        try init_set.set(allocator, rop, op);
        return 0;
    }

    if (arith.compareAbsU64(f, 2) == 0) {
        const twos = tzLimbs(core.limbsConst(op));
        try div.divTruncating2Exp(allocator, rop, op, twos);
        if (f._mp_size < 0 and (twos & 1) == 1) {
            try arith.neg(allocator, rop, rop);
        }
        return twos;
    }

    var x = try core.copyToTemporary(allocator, op);
    defer init_set.clear(allocator, &x);
    var p: MpzStruct = undefined;
    init_set.init(&p);
    defer init_set.clear(allocator, &p);
    var q: MpzStruct = undefined;
    init_set.init(&q);
    defer init_set.clear(allocator, &q);
    var rem: MpzStruct = undefined;
    init_set.init(&rem);
    defer init_set.clear(allocator, &rem);

    try arith.abs(allocator, &p, f);
    var count: usize = 0;

    // Repeated squaring up then down for fast removal of large multiplicities
    var p_stack: [64]MpzStruct = undefined;
    var k: usize = 0;
    try init_set.initSet(allocator, &p_stack[0], &p);
    defer {
        for (0 .. k + 1) |idx| init_set.clear(allocator, &p_stack[idx]);
    }

    while (true) {
        try div.divRemTruncating(allocator, &q, &rem, &x, &p_stack[k]);
        if (rem._mp_size != 0) break;
        init_set.swap(&x, &q);
        count += @as(usize, 1) << @intCast(k);
        if (k + 1 >= p_stack.len) break;
        init_set.init(&p_stack[k + 1]);
        k += 1;
        try arith.mul(allocator, &p_stack[k], &p_stack[k - 1], &p_stack[k - 1]);
        if (arith.compareAbs(&x, &p_stack[k]) < 0) break;
    }

    var idx: usize = k;
    while (idx > 0) {
        idx -= 1;
        try div.divRemTruncating(allocator, &q, &rem, &x, &p_stack[idx]);
        if (rem._mp_size == 0) {
            init_set.swap(&x, &q);
            count += @as(usize, 1) << @intCast(idx);
        }
    }

    try init_set.set(allocator, rop, &x);
    if (f._mp_size < 0 and (count & 1) == 1) {
        try arith.neg(allocator, rop, rop);
    }
    return count;
}

/// Single-base Miller–Rabin strong probable-prime check (`n - 1 = 2^s * d`) for arbitrary `base in [2, n - 2]`.
/// Returns `true` if `n` passes (`base` is NOT a witness), `false` if proven composite.
fn millerRabinWitnessMpz(
    allocator: memory.Allocator,
    n: *const MpzStruct,
    n_minus_1: *const MpzStruct,
    d: *const MpzStruct,
    s: usize,
    b: *const MpzStruct,
) memory.Allocator.Error!bool {
    var x: MpzStruct = undefined;
    init_set.init(&x);
    defer init_set.clear(allocator, &x);

    _ = try pow_root.powMod(allocator, &x, b, d, n);
    if (arith.compareU64(&x, 1) == 0 or arith.compare(&x, n_minus_1) == 0) return true;

    for (1..s) |_| {
        try arith.mul(allocator, &x, &x, &x);
        try div.mod(allocator, &x, &x, n);
        if (arith.compare(&x, n_minus_1) == 0) return true;
        if (arith.compareU64(&x, 1) == 0) return false;
    }
    return false;
}

/// Single-base Miller–Rabin strong probable-prime check (`n - 1 = 2^s * d`) for `u64` base.
fn millerRabinWitness(allocator: memory.Allocator, n: *const MpzStruct, n_minus_1: *const MpzStruct, d: *const MpzStruct, s: usize, base: u64) memory.Allocator.Error!bool {
    const b_limb = [_]Limb{base};
    const b = MpzStruct{ ._mp_alloc = 0, ._mp_size = 1, ._mp_d = @constCast(&b_limb) };
    return millerRabinWitnessMpz(allocator, n, n_minus_1, d, s, &b);
}

/// Dedicated base-2 Miller–Rabin witness test in Montgomery form (`2^d mod n` via squaring +
/// O(len) doubling `modAdd(x, x, x, n)` — zero general multiplications and zero window precomputation).
fn millerRabinBase2(
    allocator: memory.Allocator,
    n: *const MpzStruct,
    d: *const MpzStruct,
    s: usize,
) memory.Allocator.Error!bool {
    const nl = core.limbsConst(n);
    const len = nl.len;
    std.debug.assert(len >= 1 and (nl[0] & 1) == 1);

    var inv0: Limb = nl[0];
    inline for (0..5) |_| {
        inv0 *%= 2 -% nl[0] *% inv0;
    }
    const m_inv: Limb = 0 -% inv0;

    const use_redc_n = len >= mpn_thresholds.montgomery_reduce_n_min;
    const redc_extra: usize = if (use_redc_n) 4 * len + 3 else 0;

    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    // x (len), r1 (len), n_minus_r1 (len), prod (2*len), b_len (len+1), redc_extra
    const raw = try scratch.slice(6 * len + 1 + redc_extra);
    var off: usize = 0;
    const x = raw[off .. off + len];
    off += len;
    const r1 = raw[off .. off + len];
    off += len;
    const n_minus_r1 = raw[off .. off + len];
    off += len;
    const prod = raw[off .. off + 2 * len];
    off += 2 * len;
    const b_len = raw[off .. off + len + 1];
    off += len + 1;

    var neg_inv_n: ?[]const Limb = null;
    var redc_tmp: []Limb = &.{};
    if (use_redc_n) {
        const nin = raw[off .. off + len];
        off += len;
        redc_tmp = raw[off .. off + 3 * len + 3];
        try limbs_mul.negateInvertModBasePower(allocator, nin, nl);
        neg_inv_n = nin;
    }

    // r1 = R mod n (Montgomery representation of 1), n_minus_r1 = (-1) * R mod n
    @memset(b_len[0..len], 0);
    b_len[len] = 1;
    var q2: [2]Limb = undefined;
    try limbs_div.divRem(allocator, &q2, r1.ptr, 0, b_len, nl);
    modNegLimbs(n_minus_r1, r1, nl);

    // Compute x = 2^d * R mod n from MSB to LSB: start with x = 2 * R mod n (for top 1-bit of d)
    modAddLimbs(x, r1, r1, nl);
    const d_limbs = core.limbsConst(d);
    const bl = core.bitLength(d);
    var bit_idx: usize = bl - 1;
    while (bit_idx > 0) {
        bit_idx -= 1;
        try limbs_mul.square(allocator, prod, x);
        try lucasMontRedc(allocator, x, prod, nl, m_inv, neg_inv_n, redc_tmp);
        if (((d_limbs[bit_idx >> 6] >> @as(u6, @truncate(bit_idx))) & 1) != 0) {
            modAddLimbs(x, x, x, nl);
        }
    }

    if (limbs_shift.compare(x, r1) == 0 or limbs_shift.compare(x, n_minus_r1) == 0) return true;

    for (1..s) |_| {
        try limbs_mul.square(allocator, prod, x);
        try lucasMontRedc(allocator, x, prod, nl, m_inv, neg_inv_n, redc_tmp);
        if (limbs_shift.compare(x, n_minus_r1) == 0) return true;
        if (limbs_shift.compare(x, r1) == 0) return false;
    }
    return false;
}

/// Compile-time packing of odd primes `< 1000` into `u64` products (`prod < 2^64`) for
/// grouped trial division (~24 multi-limb `mod1` scans instead of 167).
const PrimeGroup = struct {
    prod: u64,
    start: usize,
    end: usize,
};

const odd_small_primes = pow_root.small_primes[1..];

const odd_prime_groups = blk: {
    @setEvalBranchQuota(10000);
    var groups: [64]PrimeGroup = undefined;
    var count: usize = 0;
    var idx: usize = 0;
    while (idx < odd_small_primes.len) {
        const start = idx;
        var prod: u64 = 1;
        while (idx < odd_small_primes.len) {
            const p: u64 = odd_small_primes[idx];
            if (std.math.maxInt(u64) / p < prod) break;
            prod *= p;
            idx += 1;
        }
        groups[count] = .{ .prod = prod, .start = start, .end = idx };
        count += 1;
    }
    break :blk groups[0..count].*;
};

/// Extended odd prime table `< 4096` (563 odd primes) packed into `~95` `u64` products
/// for deep `nextprime`/`prevprime` window sieving (~90.5% composite elimination before MR).
const sieve_odd_primes = blk: {
    @setEvalBranchQuota(100000);
    var primes: [600]u16 = undefined;
    var count: usize = 0;
    var n: usize = 3;
    while (n < 4096) : (n += 2) {
        var is_p = true;
        var d: usize = 3;
        while (d * d <= n) : (d += 2) {
            if (n % d == 0) {
                is_p = false;
                break;
            }
        }
        if (is_p) {
            primes[count] = @intCast(n);
            count += 1;
        }
    }
    break :blk primes[0..count].*;
};

const sieve_prime_groups = blk: {
    @setEvalBranchQuota(20000);
    var groups: [160]PrimeGroup = undefined;
    var count: usize = 0;
    var idx: usize = 0;
    while (idx < sieve_odd_primes.len) {
        const start = idx;
        var prod: u64 = 1;
        while (idx < sieve_odd_primes.len) {
            const p: u64 = sieve_odd_primes[idx];
            if (std.math.maxInt(u64) / p < prod) break;
            prod *= p;
            idx += 1;
        }
        groups[count] = .{ .prod = prod, .start = start, .end = idx };
        count += 1;
    }
    break :blk groups[0..count].*;
};

inline fn gcd64(a_in: u64, b_in: u64) u64 {
    var a = a_in;
    var b = b_in;
    if (a == 0) return b;
    if (b == 0) return a;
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

inline fn isZeroLimbs(a: []const Limb) bool {
    for (a) |w| {
        if (w != 0) return false;
    }
    return true;
}

inline fn modAddLimbs(dst: []Limb, a: []const Limb, b: []const Limb, m: []const Limb) void {
    const c = mpn_add.addEqual(dst, a, b);
    if (c != 0 or limbs_shift.compare(dst, m) >= 0) {
        _ = mpn_add.subEqual(dst, dst, m);
    }
}

inline fn modSubLimbs(dst: []Limb, a: []const Limb, b: []const Limb, m: []const Limb) void {
    const br = mpn_add.subEqual(dst, a, b);
    if (br != 0) {
        _ = mpn_add.addEqual(dst, dst, m);
    }
}

inline fn modNegLimbs(dst: []Limb, a: []const Limb, m: []const Limb) void {
    if (isZeroLimbs(a)) {
        @memset(dst, 0);
    } else {
        _ = mpn_add.subEqual(dst, m, a);
    }
}

/// Compute `dst = (a * k_in) mod m` for small unsigned `k_in` via `O(log k_in)` modular additions.
/// Requires `dst`, `a`, and `tmp` mutually disjoint (`len == m.len`).
fn mulSmallU64Mod(dst: []Limb, a: []const Limb, k_in: u64, m: []const Limb, tmp: []Limb) void {
    if (k_in == 0 or isZeroLimbs(a)) {
        @memset(dst, 0);
        return;
    }
    @memset(dst, 0);
    @memcpy(tmp, a);
    var k = k_in;
    while (k > 0) {
        if ((k & 1) != 0) modAddLimbs(dst, dst, tmp, m);
        k >>= 1;
        if (k > 0) modAddLimbs(tmp, tmp, tmp, m);
    }
}

/// Montgomery reduction helper for primality tests (`REDC_2` below `mont_redc_n_min`, `REDC_N` above).
fn lucasMontRedc(
    allocator: memory.Allocator,
    res: []Limb,
    prod: []Limb,
    m: []const Limb,
    m_inv: Limb,
    neg_inv_n: ?[]const Limb,
    redc_tmp: []Limb,
) memory.Allocator.Error!void {
    if (neg_inv_n) |nin| {
        try pow_root.montgomeryReduceN(allocator, res, prod, m, nin, redc_tmp);
    } else {
        mpn_kernels.montgomeryReduce1(res, prod, m, m_inv);
    }
}

/// Baillie–Fiori–Wagstaff (2021) Montgomery-form V-only Strong Lucas probable-prime test (`Q = 1`).
/// Chooses smallest `P >= 3` (`D = P^2 - 4`) with `(D/n) == -1`, then evaluates `(V_d, V_{d+1})`
/// via a Montgomery ladder (1 mul + 1 sqr per bit, zero `Qk` squaring, zero `tdivQr` inside the loop).
/// Checks `V_d == 0`, `U_d == 0` (via `2 * V_{d+1} == P * V_d mod n`), or `V_{d * 2^r} == 0` (`r < s`).
fn strongLucasTest(allocator: memory.Allocator, n: *const MpzStruct) memory.Allocator.Error!bool {
    if (try pow_root.isPerfectSquare(allocator, n)) return false;

    // Select smallest P >= 3 with D = P^2 - 4 such that (D/n) == -1 (guaranteed gcd(D, n) == 1).
    var p_val: u64 = 3;
    while (true) {
        const d_val: i64 = @intCast(p_val * p_val - 4);
        const kron = try i64Kronecker(allocator, d_val, n);
        if (kron == 0) {
            if (arith.compareAbsU64(n, @intCast(d_val)) > 0) return false;
        }
        if (kron == -1) break;
        p_val += 1;
    }

    var n_plus_1: MpzStruct = undefined;
    init_set.init(&n_plus_1);
    defer init_set.clear(allocator, &n_plus_1);
    var d_odd: MpzStruct = undefined;
    init_set.init(&d_odd);
    defer init_set.clear(allocator, &d_odd);

    try arith.addU64(allocator, &n_plus_1, n, 1);
    const s = tzLimbs(core.limbsConst(&n_plus_1));
    try div.divTruncating2Exp(allocator, &d_odd, &n_plus_1, s);

    const nl = core.limbsConst(n);
    const len = nl.len;
    std.debug.assert(len >= 1 and (nl[0] & 1) == 1);

    // Compute m_inv = -nl[0]^(-1) mod 2^64
    var inv0: Limb = nl[0];
    inline for (0..5) |_| {
        inv0 *%= 2 -% nl[0] *% inv0;
    }
    const m_inv: Limb = 0 -% inv0;

    const use_redc_n = len >= mpn_thresholds.montgomery_reduce_n_min;
    const redc_extra: usize = if (use_redc_n) 4 * len + 3 else 0;

    var scratch: memory.ScratchBuffer(512) = .init(allocator);
    defer scratch.deinit();
    // v0, v1, t1, t2, r1, r2_val, p_mont (7*len), prod (2*len), b_len (len+1), redc_extra
    const raw = try scratch.slice(10 * len + 1 + redc_extra);
    var off: usize = 0;
    const v0 = raw[off .. off + len];
    off += len;
    const v1 = raw[off .. off + len];
    off += len;
    const t1 = raw[off .. off + len];
    off += len;
    const t2 = raw[off .. off + len];
    off += len;
    const r1 = raw[off .. off + len];
    off += len;
    const r2_val = raw[off .. off + len];
    off += len;
    const p_mont = raw[off .. off + len];
    off += len;
    const prod = raw[off .. off + 2 * len];
    off += 2 * len;
    const b_len = raw[off .. off + len + 1];
    off += len + 1;

    var neg_inv_n: ?[]const Limb = null;
    var redc_tmp: []Limb = &.{};
    if (use_redc_n) {
        const nin = raw[off .. off + len];
        off += len;
        redc_tmp = raw[off .. off + 3 * len + 3];
        try limbs_mul.negateInvertModBasePower(allocator, nin, nl);
        neg_inv_n = nin;
    }

    // r1 = R mod n, r2_val = 2*R mod n, p_mont = P*R mod n
    @memset(b_len[0..len], 0);
    b_len[len] = 1;
    var q2_init: [2]Limb = undefined;
    try limbs_div.divRem(allocator, &q2_init, r1.ptr, 0, b_len, nl);
    modAddLimbs(r2_val, r1, r1, nl);
    mulSmallU64Mod(p_mont, r1, p_val, nl, t1);

    // Initial state for k = 1 (MSB of d_odd): v0 = V_1 = P, v1 = V_2 = P^2 - 2
    @memcpy(v0, p_mont);
    try limbs_mul.square(allocator, prod, v0);
    try lucasMontRedc(allocator, v1, prod, nl, m_inv, neg_inv_n, redc_tmp);
    modSubLimbs(v1, v1, r2_val, nl);

    const d_limbs = core.limbsConst(&d_odd);
    const bl = core.bitLength(&d_odd);
    var bit_idx: usize = bl - 1;
    while (bit_idx > 0) {
        bit_idx -= 1;
        // Cross step: t1 = V_{2k+1} = V_k * V_{k+1} - P
        try limbs_mul.mulEqual(allocator, prod, v0, v1);
        try lucasMontRedc(allocator, t1, prod, nl, m_inv, neg_inv_n, redc_tmp);
        modSubLimbs(t1, t1, p_mont, nl);

        const eb = (d_limbs[bit_idx >> 6] >> @as(u6, @truncate(bit_idx))) & 1;
        if (eb == 0) {
            // V_{2k} = V_k^2 - 2, V_{2k+1} = t1
            try limbs_mul.square(allocator, prod, v0);
            try lucasMontRedc(allocator, v0, prod, nl, m_inv, neg_inv_n, redc_tmp);
            modSubLimbs(v0, v0, r2_val, nl);
            @memcpy(v1, t1);
        } else {
            // V_{2k+2} = V_{k+1}^2 - 2, V_{2k+1} = t1
            try limbs_mul.square(allocator, prod, v1);
            try lucasMontRedc(allocator, v1, prod, nl, m_inv, neg_inv_n, redc_tmp);
            modSubLimbs(v1, v1, r2_val, nl);
            @memcpy(v0, t1);
        }
    }

    // Strong Lucas check 1: V_d == 0 (mod n)
    if (isZeroLimbs(v0)) return true;

    // Strong Lucas check 2: U_d == 0 (mod n) <=> 2 * V_{d+1} == P * V_d (mod n) (since gcd(D, n) == 1)
    modAddLimbs(t1, v1, v1, nl);
    mulSmallU64Mod(t2, v0, p_val, nl, r1);
    if (limbs_shift.compare(t1, t2) == 0) return true;

    // Strong Lucas check 3: V_{d * 2^r} == 0 (mod n) for 1 <= r < s
    for (1..s) |_| {
        try limbs_mul.square(allocator, prod, v0);
        try lucasMontRedc(allocator, v0, prod, nl, m_inv, neg_inv_n, redc_tmp);
        modSubLimbs(v0, v0, r2_val, nl);
        if (isZeroLimbs(v0)) return true;
    }
    return false;
}

/// Core probable-prime test assuming `n > 997` is positive, odd, and has no prime factor `< 1000`.
fn probabPrimeCore(allocator: memory.Allocator, n: *const MpzStruct, reps: c_int) memory.Allocator.Error!c_int {
    if (arith.compareU64(n, 1009 * 1009) < 0) return 2;

    var n_minus_1: MpzStruct = undefined;
    init_set.init(&n_minus_1);
    defer init_set.clear(allocator, &n_minus_1);
    var d: MpzStruct = undefined;
    init_set.init(&d);
    defer init_set.clear(allocator, &d);

    try arith.subU64(allocator, &n_minus_1, n, 1);
    const s = tzLimbs(core.limbsConst(&n_minus_1));
    try div.divTruncating2Exp(allocator, &d, &n_minus_1, s);

    // Deterministic bases {2, 7, 61} for all n < 2^32 (Jaeschke 1993)
    if (core.bitLength(n) <= 32) {
        const det_bases = [_]u64{ 2, 7, 61 };
        for (det_bases) |b| {
            if (!(try millerRabinWitness(allocator, n, &n_minus_1, &d, s, b))) return 0;
        }
        return 2;
    }

    // Baillie-PSW (dedicated base-2 Montgomery MR + Montgomery strong Lucas)
    if (!(try millerRabinBase2(allocator, n, &d, s))) return 0;
    if (!(try strongLucasTest(allocator, n))) return 0;

    // Per public GNU MP manual: Baillie-PSW accounts for the first 24 rounds; run reps - 24
    // randomized Miller-Rabin rounds with uniform bases in [2, n - 2].
    const extra_rounds: usize = if (reps > 24) @intCast(reps - 24) else 0;
    if (extra_rounds > 0) {
        var n_minus_3: MpzStruct = undefined;
        var base_mpz: MpzStruct = undefined;
        init_set.init(&n_minus_3);
        defer init_set.clear(allocator, &n_minus_3);
        init_set.init(&base_mpz);
        defer init_set.clear(allocator, &base_mpz);
        try arith.subU64(allocator, &n_minus_3, n, 3);

        const n_limbs = core.magnitudeLength(n);
        var scratch: memory.ScratchBuffer(64) = .init(allocator);
        defer scratch.deinit();
        const rand_limbs = try scratch.slice(n_limbs);

        var os_rand: u64 = 0;
        if (builtin.os.tag == .linux) {
            _ = std.os.linux.getrandom(std.mem.asBytes(&os_rand), @sizeOf(u64), 0);
        }
        const seq_val: u64 = if (@bitSizeOf(usize) >= 64)
            mr_rng_seq.fetchAdd(0x9e3779b97f4a7c15, .monotonic)
        else blk: {
            const prev = mr_rng_seq;
            mr_rng_seq +%= 0x9e3779b97f4a7c15;
            break :blk prev;
        };
        var seed: u64 = seq_val ^
            @as(u64, @intFromPtr(&os_rand)) ^ os_rand;
        for (core.limbsConst(n)) |limb| {
            seed = mixSplitMix64(seed ^ limb);
        }
        var prng = std.Random.DefaultPrng.init(mixSplitMix64(seed));
        const rng = prng.random();

        for (0..extra_rounds) |_| {
            for (rand_limbs) |*w| w.* = rng.int(u64);
            try core.setMagnitude(allocator, &base_mpz, rand_limbs, false);
            try div.mod(allocator, &base_mpz, &base_mpz, &n_minus_3);
            try arith.addU64(allocator, &base_mpz, &base_mpz, 2);
            if (!(try millerRabinWitnessMpz(allocator, n, &n_minus_1, &d, s, &base_mpz))) return 0;
        }
    }

    return 1;
}

/// Primality test (`mpz_probab_prime_p` semantics): returns `2` (definitely prime),
/// `1` (probably prime), or `0` (composite).
///
/// Strategy:
/// 1. Grouped `u64` prime-product trial division by all primes `< 1000` (proves primality `2` for `|n| < 1009^2`),
/// 2. Deterministic Miller–Rabin bases `{2, 7, 61}` for `|n| <= 2^32` (Jaeschke 1993 -> `2`),
/// 3. Baillie–PSW (`base-2` Miller–Rabin + Montgomery `strongLucasTest`),
/// 4. `max(0, reps - 24)` extra deterministic small-prime Miller–Rabin rounds (`1`).
pub fn isProbablePrime(allocator: memory.Allocator, n_in: *const MpzStruct, reps: c_int) memory.Allocator.Error!c_int {
    if (n_in._mp_size == 0) return 0;

    var n: MpzStruct = undefined;
    init_set.init(&n);
    defer init_set.clear(allocator, &n);
    try arith.abs(allocator, &n, n_in);

    if (arith.compareU64(&n, 2) < 0) return 0;

    const nl = core.limbsConst(&n);
    if (nl.len == 1 and nl[0] <= 997) {
        const v = nl[0];
        for (pow_root.small_primes) |p| {
            if (v == p) return 2;
            if (v < p) return 0;
        }
        return 0;
    }

    if ((nl[0] & 1) == 0) return 0;

    for (odd_prime_groups) |g| {
        const r = limbs_div.modLimb(nl, g.prod);
        if (r == 0 or gcd64(r, g.prod) != 1) return 0;
    }

    return probabPrimeCore(allocator, &n, reps);
}

/// Extended odd-prime window search for large candidates (`bitLen > 384`), shared by `nextprime`
/// (`dir_up = true`) and `prevprime` (`dir_up = false`). Builds a dynamic Eratosthenes sieve up to
/// `32768..262144` (eliminating ~93–95% of odd composites before Miller–Rabin), packs primes into
/// `u64` products for initial `mod1` residue extraction, and advances residues in O(1) across 8192-span windows.
fn sieveExtendedSearch(
    allocator: memory.Allocator,
    rop: *MpzStruct,
    cand: *MpzStruct,
    comptime dir_up: bool,
) memory.Allocator.Error!c_int {
    const bit_len = core.bitLength(cand);
    const sieve_limit: usize = if (bit_len >= 4096)
        4194304
    else if (bit_len >= 2048)
        262144
    else if (bit_len >= 1024)
        65536
    else
        32768;

    // Odd-only Eratosthenes bit-sieve: bit k represents odd integer (2*k + 3).
    const half_n = (sieve_limit - 3) / 2;
    const bit_bytes = try allocator.alloc(u8, (half_n + 7) / 8 + 1);
    defer allocator.free(bit_bytes);
    @memset(bit_bytes, 0);

    var k: usize = 0;
    while (true) : (k += 1) {
        const p = 2 * k + 3;
        if (p * p >= sieve_limit) break;
        if ((bit_bytes[k >> 3] & (@as(u8, 1) << @as(u3, @truncate(k)))) == 0) {
            var m = (p * p - 3) / 2;
            while (m < half_n) : (m += p) {
                bit_bytes[m >> 3] |= @as(u8, 1) << @as(u3, @truncate(m));
            }
        }
    }

    var prime_count: usize = 0;
    for (0..half_n) |idx| {
        if ((bit_bytes[idx >> 3] & (@as(u8, 1) << @as(u3, @truncate(idx)))) == 0) {
            prime_count += 1;
        }
    }

    const Entry = struct { p: u32, rem: u32 };
    const entries = try allocator.alloc(Entry, prime_count);
    defer allocator.free(entries);

    // Pack odd primes into u64 products and extract initial residues via grouped mpn_div.mod1
    const cl = core.limbsConst(cand);
    var group_ps: [16]u32 = undefined;
    var g_len: usize = 0;
    var g_prod: u64 = 1;
    var out_idx: usize = 0;

    for (0..half_n) |idx| {
        if ((bit_bytes[idx >> 3] & (@as(u8, 1) << @as(u3, @truncate(idx)))) != 0) continue;
        const p: u32 = @intCast(2 * idx + 3);
        if (g_len == group_ps.len or std.math.maxInt(u64) / @as(u64, p) < g_prod) {
            const rg = limbs_div.modLimb(cl, g_prod);
            for (group_ps[0..g_len]) |gp| {
                entries[out_idx] = .{ .p = gp, .rem = @intCast(rg % gp) };
                out_idx += 1;
            }
            g_len = 0;
            g_prod = 1;
        }
        group_ps[g_len] = p;
        g_len += 1;
        g_prod *= p;
    }
    if (g_len > 0) {
        const rg = limbs_div.modLimb(cl, g_prod);
        for (group_ps[0..g_len]) |gp| {
            entries[out_idx] = .{ .p = gp, .rem = @intCast(rg % gp) };
            out_idx += 1;
        }
    }
    std.debug.assert(out_idx == prime_count);

    const window_odds: usize = 4096;
    const window_span: u64 = 2 * window_odds;
    var test_cand: MpzStruct = undefined;
    init_set.init(&test_cand);
    defer init_set.clear(allocator, &test_cand);

    while (true) {
        var sieve: [window_odds / 64]u64 = @splat(0);
        for (entries) |e| {
            const p: u64 = e.p;
            const rp: u64 = e.rem;
            var j: usize = if (dir_up) blk: {
                if (rp == 0) break :blk 0;
                const diff = p - rp;
                break :blk @intCast(if ((diff & 1) == 0) diff >> 1 else (diff + p) >> 1);
            } else @intCast(if ((rp & 1) == 0) rp >> 1 else (rp + p) >> 1);

            const p_step: usize = e.p;
            while (j < window_odds) : (j += p_step) {
                sieve[j >> 6] |= @as(u64, 1) << @as(u6, @truncate(j));
            }
        }

        for (0 .. window_odds / 64) |w| {
            var survivors = ~sieve[w];
            while (survivors != 0) {
                const bit_pos: u6 = @intCast(@ctz(survivors));
                survivors &= survivors - 1;
                const j: u64 = @as(u64, w) * 64 + bit_pos;
                if (dir_up) {
                    try arith.addU64(allocator, &test_cand, cand, 2 * j);
                } else {
                    try arith.subU64(allocator, &test_cand, cand, 2 * j);
                }
                const res = try probabPrimeCore(allocator, &test_cand, 25);
                if (res > 0) {
                    try init_set.set(allocator, rop, &test_cand);
                    return res;
                }
            }
        }

        if (dir_up) {
            try arith.addU64(allocator, cand, cand, window_span);
            for (entries) |*e| {
                const p: u64 = e.p;
                e.rem = @intCast((@as(u64, e.rem) + window_span) % p);
            }
        } else {
            try arith.subU64(allocator, cand, cand, window_span);
            for (entries) |*e| {
                const p: u64 = e.p;
                const step_mod = window_span % p;
                const r: u64 = e.rem;
                e.rem = @intCast(if (r >= step_mod) r - step_mod else r + p - step_mod);
            }
        }
    }
}

/// Set `rop` to the smallest probable/proven prime strictly greater than `op` (`mpz_nextprime`).
/// Uses a dynamic odd-residue prime sieve (`< 4096` for small/medium, up to `< 262144` for large
/// bit widths) to skip ~90.5–94.8% of odd composites before Baillie–PSW testing.
pub fn nextPrime(allocator: memory.Allocator, rop: *MpzStruct, op: *const MpzStruct) memory.Allocator.Error!void {
    if (arith.compareI64(op, 2) < 0) {
        try init_set.setU64(allocator, rop, 2);
        return;
    }

    var cand: MpzStruct = undefined;
    init_set.init(&cand);
    defer init_set.clear(allocator, &cand);

    try arith.addU64(allocator, &cand, op, 1);
    if (init_set.isEven(&cand) != 0) {
        try arith.addU64(allocator, &cand, &cand, 1);
    }

    if (core.bitLength(&cand) > 384) {
        _ = try sieveExtendedSearch(allocator, rop, &cand, true);
        return;
    }

    // Small values <= 4096: direct scan
    while (arith.compareU64(&cand, 4096) <= 0) {
        if ((try isProbablePrime(allocator, &cand, 25)) > 0) {
            try init_set.set(allocator, rop, &cand);
            return;
        }
        try arith.addU64(allocator, &cand, &cand, 2);
    }

    // Sieved 1024-odd-candidate window (span 2048) over all 563 odd primes < 4096
    const window_odds: usize = 1024;
    var test_cand: MpzStruct = undefined;
    init_set.init(&test_cand);
    defer init_set.clear(allocator, &test_cand);

    while (true) {
        var sieve: [window_odds / 64]u64 = @splat(0);
        const cl = core.limbsConst(&cand);
        for (sieve_prime_groups) |g| {
            const rg = limbs_div.modLimb(cl, g.prod);
            for (sieve_odd_primes[g.start..g.end]) |p_u16| {
                const p: u64 = p_u16;
                const rp = rg % p;
                var j: usize = undefined;
                if (rp == 0) {
                    j = 0;
                } else {
                    const diff = p - rp;
                    j = @intCast(if ((diff & 1) == 0) diff >> 1 else (diff + p) >> 1);
                }
                const p_step: usize = @intCast(p);
                while (j < window_odds) : (j += p_step) {
                    sieve[j >> 6] |= @as(u64, 1) << @as(u6, @truncate(j));
                }
            }
        }

        for (0 .. window_odds / 64) |w| {
            var survivors = ~sieve[w];
            while (survivors != 0) {
                const bit_pos: u6 = @intCast(@ctz(survivors));
                survivors &= survivors - 1;
                const j: u64 = @as(u64, w) * 64 + bit_pos;
                try arith.addU64(allocator, &test_cand, &cand, 2 * j);
                if ((try probabPrimeCore(allocator, &test_cand, 25)) > 0) {
                    try init_set.set(allocator, rop, &test_cand);
                    return;
                }
            }
        }

        try arith.addU64(allocator, &cand, &cand, 2 * window_odds);
    }
}

/// Set `rop` to the greatest prime strictly less than `op` (`mpz_prevprime`), returning `probabPrimeP`
/// status (`0` if `op <= 2`, else `1` or `2`). Uses a 1024-candidate downward odd-residue sieve over all odd primes `< 4096` above 6144.
pub fn previousPrime(allocator: memory.Allocator, rop: *MpzStruct, op: *const MpzStruct) memory.Allocator.Error!c_int {
    if (arith.compareI64(op, 2) <= 0) return 0;
    if (arith.compareI64(op, 3) == 0) {
        try init_set.setU64(allocator, rop, 2);
        return 2;
    }

    var cand: MpzStruct = undefined;
    init_set.init(&cand);
    defer init_set.clear(allocator, &cand);

    try arith.subU64(allocator, &cand, op, 1);
    if (init_set.isEven(&cand) != 0) {
        try arith.subU64(allocator, &cand, &cand, 1);
    }

    if (core.bitLength(&cand) > 384) {
        return sieveExtendedSearch(allocator, rop, &cand, false);
    }

    const window_odds: usize = 1024;
    var test_cand: MpzStruct = undefined;
    init_set.init(&test_cand);
    defer init_set.clear(allocator, &test_cand);

    while (arith.compareU64(&cand, 6144) > 0) {
        var sieve: [window_odds / 64]u64 = @splat(0);
        const cl = core.limbsConst(&cand);
        for (sieve_prime_groups) |g| {
            const rg = limbs_div.modLimb(cl, g.prod);
            for (sieve_odd_primes[g.start..g.end]) |p_u16| {
                const p: u64 = p_u16;
                const rp = rg % p;
                var j: usize = @intCast(if ((rp & 1) == 0) rp >> 1 else (rp + p) >> 1);
                const p_step: usize = @intCast(p);
                while (j < window_odds) : (j += p_step) {
                    sieve[j >> 6] |= @as(u64, 1) << @as(u6, @truncate(j));
                }
            }
        }

        for (0 .. window_odds / 64) |w| {
            var survivors = ~sieve[w];
            while (survivors != 0) {
                const bit_pos: u6 = @intCast(@ctz(survivors));
                survivors &= survivors - 1;
                const j: u64 = @as(u64, w) * 64 + bit_pos;
                try arith.subU64(allocator, &test_cand, &cand, 2 * j);
                const res = try probabPrimeCore(allocator, &test_cand, 25);
                if (res > 0) {
                    try init_set.set(allocator, rop, &test_cand);
                    return res;
                }
            }
        }

        try arith.subU64(allocator, &cand, &cand, 2 * window_odds);
    }

    while (arith.compareU64(&cand, 2) >= 0) {
        const res = try isProbablePrime(allocator, &cand, 25);
        if (res > 0) {
            try init_set.set(allocator, rop, &cand);
            return res;
        }
        try arith.subU64(allocator, &cand, &cand, 2);
    }
    return 0;
}

fn mulLimbInplace(allocator: memory.Allocator, rop: *MpzStruct, val: Limb) memory.Allocator.Error!void {
    if (rop._mp_size == 0 or val == 0) {
        rop._mp_size = 0;
        return;
    }
    const n = core.magnitudeLength(rop);
    const neg_res = core.isNegative(rop);
    const dst = try core.ensureAllocation(allocator, rop, n + 1);
    dst[n] = limbs_mul.mulLimb(dst[0..n], dst[0..n], val);
    core.normalize(rop, n + 1, neg_res);
}

/// Balanced binary-splitting product tree over arithmetic progression `{lo, lo + step, ..., <= hi}`
/// with a `<= 8`-factor `u128` basecase leaf (falling back to single-limb `mul1` if `u128` overflows).
fn prodRange(allocator: memory.Allocator, rop: *MpzStruct, lo: u64, hi: u64, step: u64) memory.Allocator.Error!void {
    if (lo > hi) {
        try init_set.setU64(allocator, rop, 1);
        return;
    }
    if (lo == 0) {
        rop._mp_size = 0;
        return;
    }
    const count = (hi - lo) / step + 1;
    if (count == 1) {
        try core.setMagnitude(allocator, rop, &.{lo}, false);
        return;
    }
    if (count <= 8) {
        var prod: u128 = 1;
        var ok = true;
        var i: u64 = 0;
        while (i < count) : (i += 1) {
            const v = lo + i * step;
            if (std.math.maxInt(u128) / @as(u128, v) < prod) {
                ok = false;
                break;
            }
            prod *= v;
        }
        if (ok) {
            const limbs = [_]Limb{ @truncate(prod), @truncate(prod >> 64) };
            try core.setMagnitude(allocator, rop, &limbs, false);
            return;
        }
        try init_set.setU64(allocator, rop, 1);
        i = 0;
        while (i < count) : (i += 1) {
            const v = lo + i * step;
            try mulLimbInplace(allocator, rop, v);
        }
        return;
    }

    const half = count / 2;
    const mid = lo + (half - 1) * step;
    var left: MpzStruct = undefined;
    init_set.init(&left);
    defer init_set.clear(allocator, &left);
    var right: MpzStruct = undefined;
    init_set.init(&right);
    defer init_set.clear(allocator, &right);
    try prodRange(allocator, &left, lo, mid, step);
    try prodRange(allocator, &right, mid + step, hi, step);
    try arith.mul(allocator, rop, &left, &right);
}

/// Comptime odd-only prime bitset up to 8191 (512 bytes) eliminating heap allocation
/// and runtime sieving in `factorialU64`, `primorialU64`, and `binomialU64U64` for `n <= 8191`.
const small_odd_sieve_limit: usize = 8191;
const small_odd_sieve_bits: [((small_odd_sieve_limit - 1) >> 4) + 1]u8 = blk: {
    @setEvalBranchQuota(200000);
    const max_idx = (small_odd_sieve_limit - 1) >> 1;
    var bits: [(max_idx >> 3) + 1]u8 = @splat(0);
    bits[0] |= 1;
    var p: usize = 3;
    while (p * p <= small_odd_sieve_limit) : (p += 2) {
        const p_idx = p >> 1;
        if (((bits[p_idx >> 3] >> @as(u3, @truncate(p_idx))) & 1) == 0) {
            var j = (p * p) >> 1;
            while (j <= max_idx) : (j += p) {
                bits[j >> 3] |= @as(u8, 1) << @as(u3, @truncate(j));
            }
        }
    }
    break :blk bits;
};

const OddSieve = struct {
    bits: []const u8,
    max_odd_idx: usize, // represents odd number 2 * max_odd_idx + 1 <= limit
    owned: bool,

    fn init(allocator: memory.Allocator, limit: usize) memory.Allocator.Error!OddSieve {
        const max_idx: usize = if (limit >= 1) (limit - 1) >> 1 else 0;
        if (limit <= small_odd_sieve_limit) {
            return .{ .bits = &small_odd_sieve_bits, .max_odd_idx = max_idx, .owned = false };
        }
        const n_bytes = (max_idx >> 3) + 1;
        const raw = try memory.allocBytes(allocator, n_bytes);
        const bits = raw[0..n_bytes];
        @memset(bits, 0);
        // Bit 0 represents 1 (not prime)
        bits[0] |= 1;

        var p: usize = 3;
        while (p * p <= limit) : (p += 2) {
            const p_idx = p >> 1;
            if (((bits[p_idx >> 3] >> @as(u3, @truncate(p_idx))) & 1) == 0) {
                var j = (p * p) >> 1;
                while (j <= max_idx) : (j += p) {
                    bits[j >> 3] |= @as(u8, 1) << @as(u3, @truncate(j));
                }
            }
        }
        return .{ .bits = bits, .max_odd_idx = max_idx, .owned = true };
    }

    fn deinit(self: *OddSieve, allocator: memory.Allocator) void {
        if (self.owned) {
            memory.freeBytes(allocator, @constCast(self.bits.ptr), self.bits.len);
        }
    }

    inline fn isPrimeIdx(self: OddSieve, idx: usize) bool {
        return ((self.bits[idx >> 3] >> @as(u3, @truncate(idx))) & 1) == 0;
    }
};

const LimbVec = struct {
    inline_buf: [8]Limb = undefined,
    heap_buf: []Limb = &.{},
    len: usize = 0,

    fn deinit(self: *LimbVec, allocator: memory.Allocator) void {
        if (self.heap_buf.len > 0) memory.freeLimbs(allocator, self.heap_buf);
        self.heap_buf = &.{};
        self.len = 0;
    }

    fn append(self: *LimbVec, allocator: memory.Allocator, val: Limb) memory.Allocator.Error!void {
        if (self.heap_buf.len == 0) {
            if (self.len < self.inline_buf.len) {
                self.inline_buf[self.len] = val;
                self.len += 1;
                return;
            }
            const new_buf = try memory.allocLimbs(allocator, 64);
            @memcpy(new_buf[0..self.len], self.inline_buf[0..self.len]);
            self.heap_buf = new_buf;
        } else if (self.len == self.heap_buf.len) {
            const new_cap: usize = self.heap_buf.len * 2;
            const new_buf = try memory.allocLimbs(allocator, new_cap);
            @memcpy(new_buf[0..self.len], self.heap_buf[0..self.len]);
            memory.freeLimbs(allocator, self.heap_buf);
            self.heap_buf = new_buf;
        }
        self.heap_buf[self.len] = val;
        self.len += 1;
    }

    inline fn slice(self: *const LimbVec) []const Limb {
        return if (self.heap_buf.len > 0) self.heap_buf[0..self.len] else self.inline_buf[0..self.len];
    }
};

const fac_u64_table = [_]u64{
    1,
    1,
    2,
    6,
    24,
    120,
    720,
    5040,
    40320,
    362880,
    3628800,
    39916800,
    479001600,
    6227020800,
    87178291200,
    1307674368000,
    20922789888000,
    355687428096000,
    6402373705728000,
    121645100408832000,
    2432902008176640000,
};

fn prodPrimeBuckets(
    allocator: memory.Allocator,
    rop: *MpzStruct,
    lists: *[64]LimbVec,
    accs: *[64]u64,
    max_bit: usize,
    e2: usize,
) memory.Allocator.Error!void {
    for (0 .. max_bit + 1) |b| {
        if (accs[b] > 1) {
            try lists[b].append(allocator, accs[b]);
            accs[b] = 1;
        }
    }

    var res: MpzStruct = undefined;
    init_set.init(&res);
    defer init_set.clear(allocator, &res);
    try init_set.setU64(allocator, &res, 1);

    var tmp: MpzStruct = undefined;
    init_set.init(&tmp);
    defer init_set.clear(allocator, &tmp);

    var has_val = false;
    var b: usize = max_bit + 1;
    while (b > 0) {
        b -= 1;
        if (has_val) {
            try arith.mul(allocator, &res, &res, &res);
        }
        if (lists[b].len > 0) {
            try prodSlice(allocator, &tmp, lists[b].slice());
            if (!has_val) {
                init_set.swap(&res, &tmp);
                has_val = true;
            } else {
                try arith.mul(allocator, &res, &res, &tmp);
            }
        }
    }

    if (e2 == 0) {
        init_set.swap(rop, &res);
    } else {
        try arith.mul2Exp(allocator, rop, &res, e2);
    }
}

inline fn pushFactorBit(
    allocator: memory.Allocator,
    lists: *[64]LimbVec,
    accs: *[64]u64,
    bit: usize,
    p: u64,
) memory.Allocator.Error!void {
    const a = accs[bit];
    const mres = @mulWithOverflow(a, p);
    if (mres[1] == 0) {
        accs[bit] = mres[0];
    } else {
        try lists[bit].append(allocator, a);
        accs[bit] = p;
    }
}

/// Exact factorial `rop = n!` (`mpz_fac_ui`) via prime-factorization binary splitting.
pub fn factorialU64(allocator: memory.Allocator, rop: *MpzStruct, n: u64) memory.Allocator.Error!void {
    if (n < fac_u64_table.len) {
        try init_set.setU64(allocator, rop, fac_u64_table[@intCast(n)]);
        return;
    }
    if (n < 64) {
        try prodRange(allocator, rop, 1, n, 1);
        return;
    }

    const limit: usize = @intCast(n);
    var sieve = try OddSieve.init(allocator, limit);
    defer sieve.deinit(allocator);

    var lists: [64]LimbVec = @splat(.{});
    defer {
        for (&lists) |*lv| lv.deinit(allocator);
    }
    var accs: [64]u64 = @splat(1);

    const half_n: u64 = n >> 1;
    const sqrt_n: u64 = std.math.sqrt(n);
    var max_bit: usize = 0;

    // 1. Small odd primes p <= sqrt(n): full Legendre exponent
    const sqrt_idx: usize = @intCast(@min((sqrt_n -| 1) >> 1, sieve.max_odd_idx));
    var idx: usize = 1;
    while (idx <= sqrt_idx) : (idx += 1) {
        if (!sieve.isPrimeIdx(idx)) continue;
        const p: u64 = 2 * @as(u64, idx) + 1;
        var q = n / p;
        var e: u64 = 0;
        while (q > 0) {
            e += q;
            q /= p;
        }
        var rem_e = e;
        while (rem_e != 0) {
            const b: usize = @ctz(rem_e);
            if (b > max_bit) max_bit = b;
            try pushFactorBit(allocator, &lists, &accs, b, p);
            rem_e &= rem_e - 1;
        }
    }

    // 2. Medium odd primes sqrt(n) < p <= n/2: e = n / p (single division)
    const half_idx: usize = @intCast(@min((half_n -| 1) >> 1, sieve.max_odd_idx));
    while (idx <= half_idx) : (idx += 1) {
        if (!sieve.isPrimeIdx(idx)) continue;
        const p: u64 = 2 * @as(u64, idx) + 1;
        var rem_e: u64 = n / p;
        while (rem_e != 0) {
            const b: usize = @ctz(rem_e);
            if (b > max_bit) max_bit = b;
            try pushFactorBit(allocator, &lists, &accs, b, p);
            rem_e &= rem_e - 1;
        }
    }

    // 3. Large odd primes n/2 < p <= n: e == 1 always (zero divisions!)
    var acc0: u64 = accs[0];
    while (idx <= sieve.max_odd_idx) : (idx += 1) {
        if (!sieve.isPrimeIdx(idx)) continue;
        const p: u64 = 2 * @as(u64, idx) + 1;
        const mres = @mulWithOverflow(acc0, p);
        if (mres[1] == 0) {
            acc0 = mres[0];
        } else {
            try lists[0].append(allocator, acc0);
            acc0 = p;
        }
    }
    accs[0] = acc0;

    const e2: usize = @intCast(n - @popCount(n));
    try prodPrimeBuckets(allocator, rop, &lists, &accs, max_bit, e2);
}

/// Double factorial `rop = n!!` (`mpz_2fac_ui`).
pub fn doubleFactorialU64(allocator: memory.Allocator, rop: *MpzStruct, n: u64) memory.Allocator.Error!void {
    if (n <= 1) {
        try init_set.setU64(allocator, rop, 1);
        return;
    }
    if ((n & 1) == 0) {
        const m = n >> 1;
        try factorialU64(allocator, rop, m);
        try arith.mul2Exp(allocator, rop, rop, @intCast(m));
        return;
    }
    try prodRange(allocator, rop, 1, n, 2);
}

/// `m`-step multifactorial `rop = n!^(m) = n * (n - m) * ...` (`mpz_mfac_uiui`; `0!^(m) = 1`).
pub fn multiFactorialU64(allocator: memory.Allocator, rop: *MpzStruct, n: u64, m: u64) memory.Allocator.Error!void {
    if (n == 0) {
        try init_set.setU64(allocator, rop, 1);
        return;
    }
    if (m == 0) {
        try init_set.setU64(allocator, rop, n);
        return;
    }
    const start: u64 = ((n - 1) % m) + 1;
    try prodRange(allocator, rop, start, n, m);
}

/// Balanced binary-splitting product tree over slice `items` (`<= 8`-element `u128` leaves).
fn prodSlice(allocator: memory.Allocator, rop: *MpzStruct, items: []const u64) memory.Allocator.Error!void {
    if (items.len == 0) {
        try init_set.setU64(allocator, rop, 1);
        return;
    }
    if (items.len == 1) {
        try core.setMagnitude(allocator, rop, &.{items[0]}, false);
        return;
    }
    if (items.len == 2) {
        const prod: u128 = @as(u128, items[0]) * items[1];
        const limbs = [_]Limb{ @truncate(prod), @truncate(prod >> 64) };
        try core.setMagnitude(allocator, rop, &limbs, false);
        return;
    }
    if (items.len <= 16) {
        const dst = try core.ensureAllocation(allocator, rop, items.len);
        dst[0] = items[0];
        var cur_len: usize = 1;
        for (items[1..]) |v| {
            const c = limbs_mul.mulLimb(dst[0..cur_len], dst[0..cur_len], v);
            if (c != 0) {
                dst[cur_len] = c;
                cur_len += 1;
            }
        }
        core.normalize(rop, cur_len, false);
        return;
    }
    const mid = items.len / 2;
    var left: MpzStruct = undefined;
    init_set.init(&left);
    defer init_set.clear(allocator, &left);
    var right: MpzStruct = undefined;
    init_set.init(&right);
    defer init_set.clear(allocator, &right);
    try prodSlice(allocator, &left, items[0..mid]);
    try prodSlice(allocator, &right, items[mid..]);
    try arith.mul(allocator, rop, &left, &right);
}

/// Primorial `rop = n# = prod_{p <= n, p prime} p` (`mpz_primorial_ui`), sieving primes up to `n`
/// via Sieve of Eratosthenes and multiplying with `prodSlice`.
pub fn primorialU64(allocator: memory.Allocator, rop: *MpzStruct, n: u64) memory.Allocator.Error!void {
    if (n < 2) {
        try init_set.setU64(allocator, rop, 1);
        return;
    }
    if (n == 2) {
        try init_set.setU64(allocator, rop, 2);
        return;
    }
    const limit: usize = @intCast(n);
    var sieve = try OddSieve.init(allocator, limit);
    defer sieve.deinit(allocator);

    var chunks: LimbVec = .{};
    defer chunks.deinit(allocator);

    var acc: u64 = 2;
    var idx: usize = 1;
    while (idx <= sieve.max_odd_idx) : (idx += 1) {
        if (!sieve.isPrimeIdx(idx)) continue;
        const p: u64 = 2 * @as(u64, idx) + 1;
        const mres = @mulWithOverflow(acc, p);
        if (mres[1] == 0) {
            acc = mres[0];
        } else {
            try chunks.append(allocator, acc);
            acc = p;
        }
    }
    try chunks.append(allocator, acc);
    try prodSlice(allocator, rop, chunks.slice());
}

/// Exact binomial coefficient `rop = C(n, k)` for unsigned integers (`mpz_bin_uiui`).
/// Uses symmetry `k = min(k, n - k)` and exact sequential multiplication/division `(res * (n - k + i)) / i`.
pub fn binomialU64U64(allocator: memory.Allocator, rop: *MpzStruct, n: u64, k_in: u64) memory.Allocator.Error!void {
    if (k_in > n) {
        rop._mp_size = 0;
        return;
    }
    const k = @min(k_in, n - k_in);
    if (k == 0) {
        try init_set.setU64(allocator, rop, 1);
        return;
    }
    if (k == 1) {
        try init_set.setU64(allocator, rop, n);
        return;
    }

    // Small k: fast direct multiplicative loop
    if (k < 32) {
        try init_set.setU64(allocator, rop, 1);
        var i: u64 = 1;
        while (i <= k) : (i += 1) {
            try arith.mulU64(allocator, rop, rop, n - k + i);
            try div.divExactU64(allocator, rop, rop, i);
        }
        return;
    }

    // Prime-factorization binomial (Legendre/Kummer) when sieving up to n is cheap
    if (n <= 4_000_000 and n <= 16 * k) {
        const limit: usize = @intCast(n);
        var sieve = try OddSieve.init(allocator, limit);
        defer sieve.deinit(allocator);

        var lists: [64]LimbVec = @splat(.{});
        defer {
            for (&lists) |*lv| lv.deinit(allocator);
        }
        var accs: [64]u64 = @splat(1);

        const m = n - k; // m >= k >= n/2 (Wait: m >= n/2 since k <= n/2)
        const half_n: u64 = n >> 1;
        const sqrt_n: u64 = std.math.sqrt(n);
        var max_bit: usize = 0;

        // 1. Small odd primes p <= sqrt(n): full Kummer/Legendre exponent
        const sqrt_idx: usize = @intCast(@min((sqrt_n -| 1) >> 1, sieve.max_odd_idx));
        var idx: usize = 1;
        while (idx <= sqrt_idx) : (idx += 1) {
            if (!sieve.isPrimeIdx(idx)) continue;
            const p: u64 = 2 * @as(u64, idx) + 1;
            var e: u64 = 0;
            var a = n;
            var b = k;
            var c = m;
            while (a >= p) {
                a /= p;
                b /= p;
                c /= p;
                e += a - b - c;
            }
            var rem_e = e;
            while (rem_e != 0) {
                const bit: usize = @ctz(rem_e);
                if (bit > max_bit) max_bit = bit;
                try pushFactorBit(allocator, &lists, &accs, bit, p);
                rem_e &= rem_e - 1;
            }
        }

        // 2a. Medium odd primes sqrt(n) < p <= n/3: e in {0, 1}, e == 1 iff (n % p) < (k % p).
        // Since n <= 4_000_000 < 2^32, 32-bit modulo halves hardware division latency.
        const third_n: u64 = n / 3;
        const third_idx: usize = @intCast(@min((third_n -| 1) >> 1, sieve.max_odd_idx));
        const half_idx: usize = @intCast(@min((half_n -| 1) >> 1, sieve.max_odd_idx));
        const n32: u32 = @intCast(n);
        const k32: u32 = @intCast(k);
        var acc0: u64 = accs[0];
        while (idx <= third_idx) : (idx += 1) {
            if (!sieve.isPrimeIdx(idx)) continue;
            const p32: u32 = @intCast(2 * idx + 1);
            if ((n32 % p32) < (k32 % p32)) {
                const p: u64 = p32;
                const mres = @mulWithOverflow(acc0, p);
                if (mres[1] == 0) {
                    acc0 = mres[0];
                } else {
                    try lists[0].append(allocator, acc0);
                    acc0 = p;
                }
            }
        }

        // 2b. Primes in (n/3, n/2]: floor(n/p) == 2, so e == 1 iff p > max(k, floor(m/2)) (zero divisions!).
        const mid_lo_idx: usize = @max(third_idx + 1, @as(usize, @intCast((@max(k, m >> 1) + 1) >> 1)));
        idx = mid_lo_idx;
        while (idx <= half_idx) : (idx += 1) {
            if (!sieve.isPrimeIdx(idx)) continue;
            const p: u64 = 2 * @as(u64, idx) + 1;
            const mres = @mulWithOverflow(acc0, p);
            if (mres[1] == 0) {
                acc0 = mres[0];
            } else {
                try lists[0].append(allocator, acc0);
                acc0 = p;
            }
        }

        // 3. Primes in (n/2, n - k] have e == 0 (skip!).
        // 4. Primes in (n - k, n] have e == 1 ALWAYS (zero divisions!).
        // First odd > m is (m + 1) if m is even, or (m + 2) if m is odd => idx = (m + 1) >> 1.
        const hi_start_idx: usize = @max(half_idx + 1, @as(usize, @intCast((m + 1) >> 1)));
        idx = hi_start_idx;
        while (idx <= sieve.max_odd_idx) : (idx += 1) {
            if (!sieve.isPrimeIdx(idx)) continue;
            const p: u64 = 2 * @as(u64, idx) + 1;
            const mres = @mulWithOverflow(acc0, p);
            if (mres[1] == 0) {
                acc0 = mres[0];
            } else {
                try lists[0].append(allocator, acc0);
                acc0 = p;
            }
        }
        accs[0] = acc0;

        // Power of 2 via Kummer's theorem: popcount(k) + popcount(n - k) - popcount(n)
        const e2: usize = @intCast(@as(u64, @popCount(k)) + @as(u64, @popCount(m)) - @as(u64, @popCount(n)));
        try prodPrimeBuckets(allocator, rop, &lists, &accs, max_bit, e2);
        return;
    }

    // Large n >> k: balanced product tree + fast factorial + single exact division
    var num: MpzStruct = undefined;
    init_set.init(&num);
    defer init_set.clear(allocator, &num);
    var den: MpzStruct = undefined;
    init_set.init(&den);
    defer init_set.clear(allocator, &den);

    try prodRange(allocator, &num, n - k + 1, n, 1);
    try factorialU64(allocator, &den, k);
    try div.divExact(allocator, rop, &num, &den);
}

fn prodRangeMpz(allocator: memory.Allocator, rop: *MpzStruct, base: *const MpzStruct, count: u64) memory.Allocator.Error!void {
    if (count == 0) {
        try init_set.setU64(allocator, rop, 1);
        return;
    }
    if (count == 1) {
        try init_set.set(allocator, rop, base);
        return;
    }
    if (count <= 4) {
        var cur: MpzStruct = undefined;
        init_set.init(&cur);
        defer init_set.clear(allocator, &cur);
        try init_set.set(allocator, rop, base);
        var i: u64 = 1;
        while (i < count) : (i += 1) {
            try arith.addU64(allocator, &cur, base, i);
            try arith.mul(allocator, rop, rop, &cur);
        }
        return;
    }

    const half = count / 2;
    var left: MpzStruct = undefined;
    init_set.init(&left);
    defer init_set.clear(allocator, &left);
    var right: MpzStruct = undefined;
    init_set.init(&right);
    defer init_set.clear(allocator, &right);
    var mid_base: MpzStruct = undefined;
    init_set.init(&mid_base);
    defer init_set.clear(allocator, &mid_base);

    try prodRangeMpz(allocator, &left, base, half);
    try arith.addU64(allocator, &mid_base, base, half);
    try prodRangeMpz(allocator, &right, &mid_base, count - half);
    try arith.mul(allocator, rop, &left, &right);
}

/// Exact binomial coefficient `rop = C(n_in, k)` (`mpz_bin_ui`).
/// Handles negative `n_in` via the upper-negation identity `C(-m, k) = (-1)^k * C(m + k - 1, k)`
/// (Graham, Knuth, Patashnik *Concrete Mathematics*, §5.1).
pub fn binomialU64(allocator: memory.Allocator, rop: *MpzStruct, n_in: *const MpzStruct, k: u64) memory.Allocator.Error!void {
    if (k == 0) {
        try init_set.setU64(allocator, rop, 1);
        return;
    }

    if (n_in._mp_size < 0) {
        var pos_n: MpzStruct = undefined;
        init_set.init(&pos_n);
        defer init_set.clear(allocator, &pos_n);
        try arith.neg(allocator, &pos_n, n_in);
        try arith.addU64(allocator, &pos_n, &pos_n, k - 1);
        try binomialU64(allocator, rop, &pos_n, k);
        if ((k & 1) == 1 and rop._mp_size > 0) rop._mp_size = -rop._mp_size;
        return;
    }

    if (arith.compareU64(n_in, k) < 0) {
        rop._mp_size = 0;
        return;
    }
    if (core.magnitudeLength(n_in) <= 1) {
        try binomialU64U64(allocator, rop, init_set.getU64(n_in), k);
        return;
    }

    if (k >= 16) {
        var start: MpzStruct = undefined;
        init_set.init(&start);
        defer init_set.clear(allocator, &start);
        try arith.subU64(allocator, &start, n_in, k - 1);

        var num: MpzStruct = undefined;
        init_set.init(&num);
        defer init_set.clear(allocator, &num);
        var den: MpzStruct = undefined;
        init_set.init(&den);
        defer init_set.clear(allocator, &den);

        try prodRangeMpz(allocator, &num, &start, k);
        try factorialU64(allocator, &den, k);
        try div.divExact(allocator, rop, &num, &den);
        return;
    }

    var n_copy = try core.copyToTemporary(allocator, n_in);
    defer init_set.clear(allocator, &n_copy);
    var num: MpzStruct = undefined;
    init_set.init(&num);
    defer init_set.clear(allocator, &num);

    try init_set.setU64(allocator, rop, 1);
    var i: u64 = 1;
    while (i <= k) : (i += 1) {
        try arith.subU64(allocator, &num, &n_copy, k - i);
        try arith.mul(allocator, rop, rop, &num);
        try div.divExactU64(allocator, rop, rop, i);
    }
}

/// Compile-time table of single-limb Fibonacci numbers `F_0 .. F_93` (`F_93 < 2^64 < F_94`).
const FIB_U64_TABLE: [94]u64 = blk: {
    var tbl: [94]u64 = undefined;
    tbl[0] = 0;
    tbl[1] = 1;
    for (2..94) |i| {
        tbl[i] = tbl[i - 1] + tbl[i - 2];
    }
    break :blk tbl;
};

/// Compute consecutive Fibonacci pair `(fn_out, fn1_out) = (F_n, F_{n-1})` (`mpz_fib2_ui`)
/// via Takahashi's 2-squaring MSB-to-LSB fast doubling:
///   `A = F_k^2`, `B = F_{k-1}^2`,
///   `F_{2k-1} = A + B`, `F_{2k} = 3*A - 2*B + 2*(-1)^k`, `F_{2k+1} = F_{2k} + F_{2k-1}`
/// (Takahashi 2000; zero full multiplications per doubling step, seeded directly from `FIB_U64_TABLE`).
/// Convention for `n == 0`: `(F_0 = 0, F_{-1} = 1)`.
pub fn fibonacci2U64(allocator: memory.Allocator, fn_out: *MpzStruct, fn1_out: *MpzStruct, n: u64) memory.Allocator.Error!void {
    if (n == 0) {
        fn_out._mp_size = 0;
        try init_set.setU64(allocator, fn1_out, 1);
        return;
    }
    if (n <= 93) {
        try init_set.setU64(allocator, fn_out, FIB_U64_TABLE[@intCast(n)]);
        try init_set.setU64(allocator, fn1_out, FIB_U64_TABLE[@intCast(n - 1)]);
        return;
    }

    // Shift n right to find the largest prefix <= 93 (in 47..93), seeding in O(1).
    var shift: u6 = 0;
    var prefix: u64 = n;
    while (prefix > 93) {
        prefix >>= 1;
        shift += 1;
    }

    var fk: MpzStruct = undefined;
    try init_set.initSetU64(allocator, &fk, FIB_U64_TABLE[@intCast(prefix)]);
    defer init_set.clear(allocator, &fk);
    var fk1: MpzStruct = undefined;
    try init_set.initSetU64(allocator, &fk1, FIB_U64_TABLE[@intCast(prefix - 1)]);
    defer init_set.clear(allocator, &fk1);
    var sq_k: MpzStruct = undefined;
    init_set.init(&sq_k);
    defer init_set.clear(allocator, &sq_k);
    var sq_k1: MpzStruct = undefined;
    init_set.init(&sq_k1);
    defer init_set.clear(allocator, &sq_k1);
    var f2k: MpzStruct = undefined;
    init_set.init(&f2k);
    defer init_set.clear(allocator, &f2k);
    var f2k1: MpzStruct = undefined;
    init_set.init(&f2k1);
    defer init_set.clear(allocator, &f2k1);

    var k_odd: bool = (prefix & 1) != 0;
    var bit_idx: usize = shift;
    while (bit_idx > 0) {
        bit_idx -= 1;
        // 2 squarings only: sq_k = F_k^2, sq_k1 = F_{k-1}^2
        try arith.mul(allocator, &sq_k, &fk, &fk);
        try arith.mul(allocator, &sq_k1, &fk1, &fk1);

        // f2k1 = F_{2k-1} = A + B
        try arith.add(allocator, &f2k1, &sq_k, &sq_k1);

        // f2k = F_{2k} = 3*A - 2*B + 2*(-1)^k = 2*(A - B) + A +/- 2
        try arith.sub(allocator, &f2k, &sq_k, &sq_k1);
        try arith.mul2Exp(allocator, &f2k, &f2k, 1);
        try arith.add(allocator, &f2k, &f2k, &sq_k);
        if (k_odd) {
            try arith.subU64(allocator, &f2k, &f2k, 2);
        } else {
            try arith.addU64(allocator, &f2k, &f2k, 2);
        }

        const next_odd = ((n >> @intCast(bit_idx)) & 1) != 0;
        if (next_odd) {
            // (F_{2k+1}, F_{2k}) = (f2k + f2k1, f2k)
            try arith.add(allocator, &fk, &f2k, &f2k1);
            init_set.swap(&fk1, &f2k);
        } else {
            // (F_{2k}, F_{2k-1})
            init_set.swap(&fk, &f2k);
            init_set.swap(&fk1, &f2k1);
        }
        k_odd = next_odd;
    }

    init_set.swap(fn_out, &fk);
    init_set.swap(fn1_out, &fk1);
}

/// Compute single Fibonacci number `fn_out = F_n` (`mpz_fib_ui`).
/// Uses `fibonacci2U64(n >> 1)` followed by a single multiplication for the final (largest) step:
/// - `n = 2k`: `F_{2k} = F_k * (F_k + 2*F_{k-1})`
/// - `n = 2k + 1`: `F_{2k+1} = (2*F_k + F_{k-1}) * (2*F_k - F_{k-1}) + 2*(-1)^k`.
pub fn fibonacciU64(allocator: memory.Allocator, fn_out: *MpzStruct, n: u64) memory.Allocator.Error!void {
    if (n <= 93) {
        try init_set.setU64(allocator, fn_out, FIB_U64_TABLE[@intCast(n)]);
        return;
    }
    const k: u64 = n >> 1;
    var fk: MpzStruct = undefined;
    var fk1: MpzStruct = undefined;
    var t1: MpzStruct = undefined;
    var t2: MpzStruct = undefined;
    init_set.init(&fk);
    defer init_set.clear(allocator, &fk);
    init_set.init(&fk1);
    defer init_set.clear(allocator, &fk1);
    init_set.init(&t1);
    defer init_set.clear(allocator, &t1);
    init_set.init(&t2);
    defer init_set.clear(allocator, &t2);

    try fibonacci2U64(allocator, &fk, &fk1, k);
    if ((n & 1) == 0) {
        try arith.mul2Exp(allocator, &t1, &fk1, 1);
        try arith.add(allocator, &t1, &t1, &fk);
        try arith.mul(allocator, fn_out, &fk, &t1);
    } else {
        try arith.mul2Exp(allocator, &t1, &fk, 1);
        try arith.sub(allocator, &t2, &t1, &fk1);
        try arith.add(allocator, &t1, &t1, &fk1);
        try arith.mul(allocator, fn_out, &t1, &t2);
        if ((k & 1) != 0) {
            try arith.subU64(allocator, fn_out, fn_out, 2);
        } else {
            try arith.addU64(allocator, fn_out, fn_out, 2);
        }
    }
}

/// Compute consecutive Lucas pair `(ln_out, ln1_out) = (L_n, L_{n-1})` (`mpz_lucnum2_ui`)
/// directly from `fib2U64` via `L_n = F_n + 2*F_{n-1}` and `L_{n-1} = 2*F_n - F_{n-1}` (`(2, -1)` at `n == 0`).
pub fn lucas2U64(allocator: memory.Allocator, ln_out: *MpzStruct, ln1_out: *MpzStruct, n: u64) memory.Allocator.Error!void {
    if (n == 0) {
        try init_set.setU64(allocator, ln_out, 2);
        try init_set.setI64(allocator, ln1_out, -1);
        return;
    }
    var fk: MpzStruct = undefined;
    init_set.init(&fk);
    defer init_set.clear(allocator, &fk);
    var fk1: MpzStruct = undefined;
    init_set.init(&fk1);
    defer init_set.clear(allocator, &fk1);
    var t: MpzStruct = undefined;
    init_set.init(&t);
    defer init_set.clear(allocator, &t);

    try fibonacci2U64(allocator, &fk, &fk1, n);
    // L(n) = F(n) + 2*F(n-1), L(n-1) = 2*F(n) - F(n-1)
    try arith.mul2Exp(allocator, &t, &fk1, 1);
    try arith.add(allocator, ln_out, &fk, &t);

    try arith.mul2Exp(allocator, &t, &fk, 1);
    try arith.sub(allocator, ln1_out, &t, &fk1);
}

/// Compute single Lucas number `ln_out = L_n` (`mpz_lucnum_ui`).
pub fn lucasU64(allocator: memory.Allocator, ln_out: *MpzStruct, n: u64) memory.Allocator.Error!void {
    var ln1: MpzStruct = undefined;
    init_set.init(&ln1);
    defer init_set.clear(allocator, &ln1);
    try lucas2U64(allocator, ln_out, &ln1, n);
}

// C ABI wrappers

fn c_probabPrimeP(n_in: *const MpzStruct, reps: c_int) callconv(.c) c_int {
    return isProbablePrime(memory.mpAllocator(), n_in, reps) catch |e| memory.abortOnOom(e);
}
fn c_nextprime(rop: *MpzStruct, op: *const MpzStruct) callconv(.c) void {
    nextPrime(memory.mpAllocator(), rop, op) catch |e| memory.abortOnOom(e);
}
fn c_prevprime(rop: *MpzStruct, op: *const MpzStruct) callconv(.c) c_int {
    return previousPrime(memory.mpAllocator(), rop, op) catch |e| memory.abortOnOom(e);
}
fn c_gcd(rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) callconv(.c) void {
    gcd(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_gcdUi(rop_opt: ?*MpzStruct, op1: *const MpzStruct, op2: c_ulong) callconv(.c) c_ulong {
    const abs_n = core.magnitudeLength(op1);
    const abs_fits_ulong = abs_n == 0 or (abs_n == 1 and op1._mp_d.?[0] <= std.math.maxInt(c_ulong));
    const res = gcdU64(memory.mpAllocator(), rop_opt, op1, op2) catch |e| memory.abortOnOom(e);
    if (op2 == 0 and !abs_fits_ulong) return 0;
    return @truncate(res);
}
fn c_gcdext(g_out: *MpzStruct, s_out_opt: ?*MpzStruct, t_out_opt: ?*MpzStruct, a: *const MpzStruct, b: *const MpzStruct) callconv(.c) void {
    extendedGcd(memory.mpAllocator(), g_out, s_out_opt, t_out_opt, a, b) catch |e| memory.abortOnOom(e);
}
fn c_lcm(rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) callconv(.c) void {
    lcm(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_lcmUi(rop: *MpzStruct, op1: *const MpzStruct, op2: c_ulong) callconv(.c) void {
    lcmU64(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e);
}
fn c_invert(rop: *MpzStruct, op1: *const MpzStruct, op2: *const MpzStruct) callconv(.c) c_int {
    return @intFromBool(invert(memory.mpAllocator(), rop, op1, op2) catch |e| memory.abortOnOom(e));
}
fn c_jacobi(a: *const MpzStruct, b: *const MpzStruct) callconv(.c) c_int {
    return jacobi(memory.mpAllocator(), a, b) catch |e| memory.abortOnOom(e);
}
fn c_legendre(a: *const MpzStruct, p: *const MpzStruct) callconv(.c) c_int {
    return legendre(memory.mpAllocator(), a, p) catch |e| memory.abortOnOom(e);
}
fn c_kronecker(a: *const MpzStruct, b: *const MpzStruct) callconv(.c) c_int {
    return kronecker(memory.mpAllocator(), a, b) catch |e| memory.abortOnOom(e);
}
fn c_kroneckerSi(a: *const MpzStruct, b: c_long) callconv(.c) c_int {
    return kroneckerI64(memory.mpAllocator(), a, b) catch |e| memory.abortOnOom(e);
}
fn c_kroneckerUi(a: *const MpzStruct, b: c_ulong) callconv(.c) c_int {
    return kroneckerU64(memory.mpAllocator(), a, b) catch |e| memory.abortOnOom(e);
}
fn c_siKronecker(a: c_long, b: *const MpzStruct) callconv(.c) c_int {
    return i64Kronecker(memory.mpAllocator(), a, b) catch |e| memory.abortOnOom(e);
}
fn c_uiKronecker(a: c_ulong, b: *const MpzStruct) callconv(.c) c_int {
    return u64Kronecker(memory.mpAllocator(), a, b) catch |e| memory.abortOnOom(e);
}
fn c_remove(rop: *MpzStruct, op: *const MpzStruct, f: *const MpzStruct) callconv(.c) BitCnt {
    const res = removeFactor(memory.mpAllocator(), rop, op, f) catch |e| memory.abortOnOom(e);
    return @intCast(res);
}
fn c_facUi(rop: *MpzStruct, n: c_ulong) callconv(.c) void {
    factorialU64(memory.mpAllocator(), rop, n) catch |e| memory.abortOnOom(e);
}
fn c_twoFacUi(rop: *MpzStruct, n: c_ulong) callconv(.c) void {
    doubleFactorialU64(memory.mpAllocator(), rop, n) catch |e| memory.abortOnOom(e);
}
fn c_mfacUiui(rop: *MpzStruct, n: c_ulong, m: c_ulong) callconv(.c) void {
    multiFactorialU64(memory.mpAllocator(), rop, n, m) catch |e| memory.abortOnOom(e);
}
fn c_primorialUi(rop: *MpzStruct, n: c_ulong) callconv(.c) void {
    primorialU64(memory.mpAllocator(), rop, n) catch |e| memory.abortOnOom(e);
}
fn c_binUi(rop: *MpzStruct, n_in: *const MpzStruct, k: c_ulong) callconv(.c) void {
    binomialU64(memory.mpAllocator(), rop, n_in, k) catch |e| memory.abortOnOom(e);
}
fn c_binUiui(rop: *MpzStruct, n: c_ulong, k: c_ulong) callconv(.c) void {
    binomialU64U64(memory.mpAllocator(), rop, n, k) catch |e| memory.abortOnOom(e);
}
fn c_fibUi(fn_out: *MpzStruct, n: c_ulong) callconv(.c) void {
    fibonacciU64(memory.mpAllocator(), fn_out, n) catch |e| memory.abortOnOom(e);
}
fn c_fib2Ui(fn_out: *MpzStruct, fn1_out: *MpzStruct, n: c_ulong) callconv(.c) void {
    fibonacci2U64(memory.mpAllocator(), fn_out, fn1_out, n) catch |e| memory.abortOnOom(e);
}
fn c_lucnumUi(ln_out: *MpzStruct, n: c_ulong) callconv(.c) void {
    lucasU64(memory.mpAllocator(), ln_out, n) catch |e| memory.abortOnOom(e);
}
fn c_lucnum2Ui(ln_out: *MpzStruct, ln1_out: *MpzStruct, n: c_ulong) callconv(.c) void {
    lucas2U64(memory.mpAllocator(), ln_out, ln1_out, n) catch |e| memory.abortOnOom(e);
}

pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpz_probab_prime_p", "__gmpz_probab_prime_p", c_probabPrimeP);
    types.exportDual("mpz_nextprime", "__gmpz_nextprime", c_nextprime);
    types.exportDual("mpz_prevprime", "__gmpz_prevprime", c_prevprime);

    types.exportDual("mpz_gcd", "__gmpz_gcd", c_gcd);
    types.exportDual("mpz_gcd_ui", "__gmpz_gcd_ui", c_gcdUi);
    types.exportDual("mpz_gcdext", "__gmpz_gcdext", c_gcdext);
    types.exportDual("mpz_lcm", "__gmpz_lcm", c_lcm);
    types.exportDual("mpz_lcm_ui", "__gmpz_lcm_ui", c_lcmUi);
    types.exportDual("mpz_invert", "__gmpz_invert", c_invert);
    types.exportDual("mpz_jacobi", "__gmpz_jacobi", c_jacobi);
    types.exportDual("mpz_legendre", "__gmpz_legendre", c_legendre);
    types.exportDual("mpz_kronecker", "__gmpz_kronecker", c_kronecker);
    types.exportDual("mpz_kronecker_si", "__gmpz_kronecker_si", c_kroneckerSi);
    types.exportDual("mpz_kronecker_ui", "__gmpz_kronecker_ui", c_kroneckerUi);
    types.exportDual("mpz_si_kronecker", "__gmpz_si_kronecker", c_siKronecker);
    types.exportDual("mpz_ui_kronecker", "__gmpz_ui_kronecker", c_uiKronecker);
    types.exportDual("mpz_remove", "__gmpz_remove", c_remove);

    types.exportDual("mpz_fac_ui", "__gmpz_fac_ui", c_facUi);
    types.exportDual("mpz_2fac_ui", "__gmpz_2fac_ui", c_twoFacUi);
    types.exportDual("mpz_mfac_uiui", "__gmpz_mfac_uiui", c_mfacUiui);
    types.exportDual("mpz_primorial_ui", "__gmpz_primorial_ui", c_primorialUi);
    types.exportDual("mpz_bin_ui", "__gmpz_bin_ui", c_binUi);
    types.exportDual("mpz_bin_uiui", "__gmpz_bin_uiui", c_binUiui);
    types.exportDual("mpz_fib_ui", "__gmpz_fib_ui", c_fibUi);
    types.exportDual("mpz_fib2_ui", "__gmpz_fib2_ui", c_fib2Ui);
    types.exportDual("mpz_lucnum_ui", "__gmpz_lucnum_ui", c_lucnumUi);
    types.exportDual("mpz_lucnum2_ui", "__gmpz_lucnum2_ui", c_lucnum2Ui);
}

test "mpz gcdext, primes, bin, fib, lucnum" {
    const alloc = std.testing.allocator;
    var g: MpzStruct = undefined;
    init_set.init(&g);
    defer init_set.clear(alloc, &g);
    var s: MpzStruct = undefined;
    init_set.init(&s);
    defer init_set.clear(alloc, &s);
    var t: MpzStruct = undefined;
    init_set.init(&t);
    defer init_set.clear(alloc, &t);
    var a: MpzStruct = undefined;
    try init_set.initSetI64(alloc, &a, 240);
    defer init_set.clear(alloc, &a);
    var b: MpzStruct = undefined;
    try init_set.initSetI64(alloc, &b, -46);
    defer init_set.clear(alloc, &b);

    try extendedGcd(alloc, &g, &s, &t, &a, &b);
    try std.testing.expectEqual(@as(i64, 2), init_set.getI64(&g));
    // Verify a*s + b*t == g
    try arith.mul(alloc, &a, &a, &s);
    try arith.mul(alloc, &b, &b, &t);
    try arith.add(alloc, &a, &a, &b);
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&a, &g));

    // Carmichael number 561 and strong Lucas pseudoprime check (341550071728321 = 10670053 * 32010157)
    try init_set.setU64(alloc, &a, 561);
    try std.testing.expectEqual(@as(c_int, 0), try isProbablePrime(alloc, &a, 25));
    try core.setMagnitude(alloc, &a, &.{341550071728321}, false);
    try std.testing.expectEqual(@as(c_int, 0), try isProbablePrime(alloc, &a, 25));
    try init_set.setU64(alloc, &a, (1 << 31) - 1); // M31 = 2147483647
    try std.testing.expectEqual(@as(c_int, 2), try isProbablePrime(alloc, &a, 25));

    // Fib(10) = 55, Luc(10) = 123
    try fibonacci2U64(alloc, &a, &b, 10);
    try std.testing.expectEqual(@as(i64, 55), init_set.getI64(&a));
    try std.testing.expectEqual(@as(i64, 34), init_set.getI64(&b));
    try lucas2U64(alloc, &a, &b, 10);
    try std.testing.expectEqual(@as(i64, 123), init_set.getI64(&a));
    try std.testing.expectEqual(@as(i64, 76), init_set.getI64(&b));

    // bin(-5, 3) = (-1)^3 * bin(7, 3) = -35
    try init_set.setI64(alloc, &a, -5);
    try binomialU64(alloc, &b, &a, 3);
    try std.testing.expectEqual(@as(i64, -35), init_set.getI64(&b));
}

test "combinatorics: prime-split fac, bin_uiui, bin_ui, odd-sieve primorial" {
    const alloc = std.testing.allocator;
    var a: MpzStruct = undefined;
    var b: MpzStruct = undefined;
    var c: MpzStruct = undefined;
    var d: MpzStruct = undefined;
    init_set.init(&a);
    init_set.init(&b);
    init_set.init(&c);
    init_set.init(&d);
    defer init_set.clear(alloc, &a);
    defer init_set.clear(alloc, &b);
    defer init_set.clear(alloc, &c);
    defer init_set.clear(alloc, &d);

    // 1. facU64 vs prodRange across small, boundary, and large sizes
    const fac_ns = [_]u64{ 0, 1, 2, 20, 21, 63, 64, 65, 100, 255, 256, 257, 1000 };
    for (fac_ns) |n| {
        try factorialU64(alloc, &a, n);
        try prodRange(alloc, &b, 1, n, 1);
        try std.testing.expectEqual(@as(c_int, 0), arith.compare(&a, &b));
    }

    // 2. twoFacU64 even/odd check: n!! * (n-1)!! == n!
    for ([_]u64{ 10, 64, 65, 128, 129 }) |n| {
        try doubleFactorialU64(alloc, &a, n);
        try doubleFactorialU64(alloc, &b, n - 1);
        try arith.mul(alloc, &c, &a, &b);
        try factorialU64(alloc, &d, n);
        try std.testing.expectEqual(@as(c_int, 0), arith.compare(&c, &d));
    }

    // 3. binU64U64 identity: bin(n, k) * k! * (n-k)! == n! (covers sieve & large n>>k paths)
    const bin_cases = [_]struct { n: u64, k: u64 }{
        .{ .n = 64, .k = 32 },
        .{ .n = 100, .k = 49 },
        .{ .n = 100, .k = 50 },
        .{ .n = 101, .k = 50 },
        .{ .n = 102, .k = 51 },
        .{ .n = 300, .k = 32 },
        .{ .n = 500, .k = 200 },
        .{ .n = 1000, .k = 500 },
        .{ .n = 1000, .k = 35 }, // n > 16*k -> prodRange + divexact path!
    };
    for (bin_cases) |tc| {
        try binomialU64U64(alloc, &a, tc.n, tc.k);
        try factorialU64(alloc, &b, tc.k);
        try factorialU64(alloc, &c, tc.n - tc.k);
        try arith.mul(alloc, &a, &a, &b);
        try arith.mul(alloc, &a, &a, &c);
        try factorialU64(alloc, &d, tc.n);
        try std.testing.expectEqual(@as(c_int, 0), arith.compare(&a, &d));
    }

    // 4. binU64 (multi-limb n, k >= 16) vs Pascal's identity: bin(n, k) = bin(n-1, k) + bin(n-1, k-1)
    try core.setMagnitude(alloc, &a, &.{ 0x123456789abcdef0, 0x0fedcba987654321 }, false);
    try binomialU64(alloc, &b, &a, 40);
    try arith.subU64(alloc, &a, &a, 1);
    try binomialU64(alloc, &c, &a, 40);
    try binomialU64(alloc, &d, &a, 39);
    try arith.add(alloc, &c, &c, &d);
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&b, &c));

    // 5. primorialU64 against trial division up to 200
    try primorialU64(alloc, &a, 200);
    try init_set.setU64(alloc, &b, 1);
    var x: u64 = 2;
    while (x <= 200) : (x += 1) {
        var is_p = true;
        var f: u64 = 2;
        while (f * f <= x) : (f += 1) {
            if (x % f == 0) {
                is_p = false;
                break;
            }
        }
        if (is_p) try arith.mulU64(alloc, &b, &b, x);
    }
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&a, &b));
}

test "strongLucasTest and nextprime/prevprime on primes with small top limb and (5/p)=+1" {
    const alloc = std.testing.allocator;
    var a: MpzStruct = undefined;
    var r: MpzStruct = undefined;
    var expected: MpzStruct = undefined;
    init_set.init(&a);
    init_set.init(&r);
    init_set.init(&expected);
    defer init_set.clear(alloc, &a);
    defer init_set.clear(alloc, &r);
    defer init_set.clear(alloc, &expected);

    // 1-limb primes < 2^61 with (5/p) = +1 (exercises mulSmallSignedMod n == 1 with D = -7, Q = 2)
    try init_set.setU64(alloc, &a, 341550071728321); // strong pseudoprime (composite)
    try std.testing.expectEqual(@as(c_int, 0), try isProbablePrime(alloc, &a, 25));

    try nextPrime(alloc, &r, &a);
    try std.testing.expectEqual(@as(u64, 0x136a352b2c8e9), init_set.getU64(&r));
    try std.testing.expect((try isProbablePrime(alloc, &r, 25)) > 0);

    const prev_rc1 = try previousPrime(alloc, &r, &a);
    try std.testing.expect(prev_rc1 > 0);
    try std.testing.expectEqual(@as(u64, 0x136a352b2c8a1), init_set.getU64(&r));
    try std.testing.expect((try isProbablePrime(alloc, &r, 25)) > 0);

    try init_set.setU64(alloc, &a, (@as(u64, 1) << 61) - 1);
    const prev_rc2 = try previousPrime(alloc, &r, &a);
    try std.testing.expect(prev_rc2 > 0);
    try std.testing.expectEqual(@as(u64, 0x1fffffffffffffe1), init_set.getU64(&r));
    try std.testing.expect((try isProbablePrime(alloc, &r, 25)) > 0);

    // 2-limb prime 2^64 + 13 has top limb 1 and mod 5 == 4 ((5/p) = +1), exercising multi-limb hi == 0 >= 2*m
    try core.setMagnitude(alloc, &a, &.{ 0, 1 }, false);
    try core.setMagnitude(alloc, &expected, &.{ 13, 1 }, false);
    try std.testing.expect((try isProbablePrime(alloc, &expected, 25)) > 0);
    try nextPrime(alloc, &r, &a);
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &expected));
}

test "prodRange, binU64U64, and mfacU64 near maxInt(u64)" {
    const alloc = std.testing.allocator;
    const max = std.math.maxInt(u64);
    var a: MpzStruct = undefined;
    var b: MpzStruct = undefined;
    var c: MpzStruct = undefined;
    var n_mpz: MpzStruct = undefined;
    init_set.init(&a);
    init_set.init(&b);
    init_set.init(&c);
    init_set.init(&n_mpz);
    defer init_set.clear(alloc, &a);
    defer init_set.clear(alloc, &b);
    defer init_set.clear(alloc, &c);
    defer init_set.clear(alloc, &n_mpz);

    // lo == 0 must yield 0 without overflowing (hi - lo) / step + 1
    try prodRange(alloc, &a, 0, max, 1);
    try std.testing.expectEqual(@as(c_int, 0), a._mp_size);

    // count <= 8 ending at maxInt(u64)
    try prodRange(alloc, &a, max - 5, max, 1);
    try init_set.setU64(alloc, &b, 1);
    for (0..6) |off| {
        try arith.mulU64(alloc, &b, &b, max - 5 + @as(u64, @intCast(off)));
    }
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&a, &b));

    // mfacU64 ending at maxInt(u64)
    try multiFactorialU64(alloc, &a, max, max - 1);
    try std.testing.expectEqual(max, init_set.getU64(&a));

    // binU64U64 and binU64 with n == maxInt(u64) and k == 35 (> 8-factor prodRange tree)
    try binomialU64U64(alloc, &a, max, 35);
    try core.setMagnitude(alloc, &n_mpz, &.{max}, false);
    try binomialU64(alloc, &b, &n_mpz, 35);
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&a, &b));

    try factorialU64(alloc, &c, 35);
    try arith.mul(alloc, &a, &a, &c);
    try prodRange(alloc, &c, max - 34, max, 1);
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&a, &c));
}

test "c_gcdUi negative zero, prodRange maxInt(u64) step, and probabPrimeP >50 reps" {
    const alloc = std.testing.allocator;
    var a: MpzStruct = undefined;
    var r: MpzStruct = undefined;
    init_set.init(&a);
    init_set.init(&r);
    defer init_set.clear(alloc, &a);
    defer init_set.clear(alloc, &r);

    // gcdU64(-5, 0) unaliased & aliased must return 5 and set r = 5
    try init_set.setI64(alloc, &a, -5);
    try std.testing.expectEqual(@as(u64, 5), try gcdU64(alloc, &r, &a, 0));
    try std.testing.expectEqual(@as(i64, 5), init_set.getI64(&r));
    try std.testing.expectEqual(@as(u64, 5), try gcdU64(alloc, &a, &a, 0));
    try std.testing.expectEqual(@as(i64, 5), init_set.getI64(&a));

    if (comptime builtin.link_libc) {
        const c_alloc = memory.mpAllocator();
        var ca: MpzStruct = undefined;
        var cr: MpzStruct = undefined;
        init_set.init(&ca);
        init_set.init(&cr);
        defer init_set.clear(c_alloc, &ca);
        defer init_set.clear(c_alloc, &cr);

        try init_set.setI64(c_alloc, &ca, -5);
        try std.testing.expectEqual(@as(c_ulong, 5), c_gcdUi(&cr, &ca, 0));
        try std.testing.expectEqual(@as(i64, 5), init_set.getI64(&cr));
        try std.testing.expectEqual(@as(c_ulong, 5), c_gcdUi(&ca, &ca, 0));
        try std.testing.expectEqual(@as(i64, 5), init_set.getI64(&ca));

        // -(2^64 + 5) exceeds c_ulong so c_gcdUi returns 0 and stores abs
        try core.setMagnitude(c_alloc, &ca, &.{ 5, 1 }, true);
        try std.testing.expectEqual(@as(c_ulong, 0), c_gcdUi(&cr, &ca, 0));
        try std.testing.expect(cr._mp_size == 2);
    }

    // prodRange & mfacU64 final iteration must not overflow u64 near maxInt(u64)
    const max_u = std.math.maxInt(u64);
    try multiFactorialU64(alloc, &r, max_u, max_u - 7); // start = ((max_u - 1) % (max_u - 7)) + 1 = 7 -> 7 * max_u
    try init_set.setU64(alloc, &a, max_u);
    try arith.mulU64(alloc, &a, &a, 7);
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &a));

    // >8 factors in prodRange fallback leaf ending at max_u (2 * 9.. ending at max_u via step = 2)
    try prodRange(alloc, &r, max_u - 18, max_u, 2); // 10 factors ending at max_u
    try init_set.setU64(alloc, &a, 1);
    var k: u64 = 0;
    while (k < 10) : (k += 1) {
        try arith.mulU64(alloc, &a, &a, max_u - 18 + 2 * k);
    }
    try std.testing.expectEqual(@as(c_int, 0), arith.compare(&r, &a));

    // probabPrimeP with reps = 80 runs randomized MR beyond BPW (24 + 56 rounds)
    try init_set.setU64(alloc, &a, 1);
    try arith.mul2Exp(alloc, &a, &a, 89);
    try arith.subU64(alloc, &a, &a, 1); // M89 (prime)
    try std.testing.expectEqual(@as(c_int, 1), try isProbablePrime(alloc, &a, 80));

    try arith.mulU64(alloc, &a, &a, 3); // composite
    try std.testing.expectEqual(@as(c_int, 0), try isProbablePrime(alloc, &a, 80));

    // Extended sieve path (bitLen > 384): nextprime(2^512) and prevprime(2^512) round-trip
    // Known exact gaps: 2^512 + 75 is prime, 2^512 - 569 is prime.
    {
        var b: MpzStruct = undefined;
        init_set.init(&b);
        defer init_set.clear(alloc, &b);

        try init_set.setU64(alloc, &a, 1);
        try arith.mul2Exp(alloc, &a, &a, 512);
        try nextPrime(alloc, &r, &a);
        try std.testing.expect(try isProbablePrime(alloc, &r, 25) >= 1);
        try arith.sub(alloc, &b, &r, &a);
        try std.testing.expectEqual(@as(u64, 75), init_set.getU64(&b));
        // prevprime(nextprime(2^512)) == prevprime(2^512) == 2^512 - 569
        try std.testing.expectEqual(@as(c_int, 1), try previousPrime(alloc, &b, &r));
        try std.testing.expect(try isProbablePrime(alloc, &b, 25) >= 1);
        try arith.sub(alloc, &r, &a, &b);
        try std.testing.expectEqual(@as(u64, 569), init_set.getU64(&r));
    }
}

test "binomialU64U64 Pascal identity across small_odd_sieve, (n/3,n/2] split, and runtime sieve" {
    const alloc = std.testing.allocator;
    var c_nk: MpzStruct = undefined;
    var c_a: MpzStruct = undefined;
    var c_b: MpzStruct = undefined;
    var sum: MpzStruct = undefined;
    init_set.init(&c_nk);
    init_set.init(&c_a);
    init_set.init(&c_b);
    init_set.init(&sum);
    defer init_set.clear(alloc, &c_nk);
    defer init_set.clear(alloc, &c_a);
    defer init_set.clear(alloc, &c_b);
    defer init_set.clear(alloc, &sum);

    // Covers small_odd_sieve (n <= 8191), Step 2a/2b/4 boundaries (k < n/2, k == n/2),
    // LimbVec inline->heap growth (n=4000,k=2000), and runtime OddSieve (n=9000 > 8191).
    const pairs = [_][2]u64{
        .{ 100, 32 },
        .{ 100, 35 },
        .{ 110, 32 },
        .{ 4000, 2000 },
        .{ 8191, 3000 },
        .{ 9000, 4500 },
    };
    for (pairs) |pr| {
        const n = pr[0];
        const k = pr[1];
        try binomialU64U64(alloc, &c_nk, n, k);
        try binomialU64U64(alloc, &c_a, n - 1, k - 1);
        try binomialU64U64(alloc, &c_b, n - 1, k);
        try arith.add(alloc, &sum, &c_a, &c_b);
        try std.testing.expectEqual(@as(c_int, 0), arith.compare(&c_nk, &sum));
    }
}

test "invert boundary, aliasing, negative, non-invertible, and large HGCD cases" {
    const alloc = std.testing.allocator;
    var a: MpzStruct = undefined;
    var m: MpzStruct = undefined;
    var r: MpzStruct = undefined;
    var prod: MpzStruct = undefined;
    init_set.init(&a);
    init_set.init(&m);
    init_set.init(&r);
    init_set.init(&prod);
    defer init_set.clear(alloc, &a);
    defer init_set.clear(alloc, &m);
    defer init_set.clear(alloc, &r);
    defer init_set.clear(alloc, &prod);

    // Edge cases: m == 0, |m| == 1, a == 0
    try init_set.setI64(alloc, &m, 0);
    try init_set.setI64(alloc, &a, -1);
    try std.testing.expect(try invert(alloc, &r, &a, &m));
    try std.testing.expectEqual(@as(i64, -1), init_set.getI64(&r));
    try init_set.setI64(alloc, &a, 2);
    try std.testing.expect(!(try invert(alloc, &r, &a, &m)));
    try init_set.setI64(alloc, &m, -1);
    try std.testing.expect(try invert(alloc, &r, &a, &m));
    try std.testing.expectEqual(@as(c_int, 0), arith.sign(&r));
    try init_set.setI64(alloc, &m, 17);
    try init_set.setI64(alloc, &a, 0);
    try std.testing.expect(!(try invert(alloc, &r, &a, &m)));

    // Non-invertible (gcd > 1) and negative / > m / aliased cases
    try init_set.setI64(alloc, &m, 15);
    try init_set.setI64(alloc, &a, 6);
    try std.testing.expect(!(try invert(alloc, &r, &a, &m)));
    try init_set.setI64(alloc, &a, -101);
    try init_set.setI64(alloc, &m, -17);
    try std.testing.expect(try invert(alloc, &r, &a, &m));
    try std.testing.expectEqual(@as(u64, 1), init_set.getU64(&r)); // -101 == 1 (mod 17)

    // Aliased rop == op1 and rop == op2
    try init_set.setU64(alloc, &a, 1234567);
    try init_set.setU64(alloc, &m, 1000000007);
    try std.testing.expect(try invert(alloc, &a, &a, &m));
    try arith.mulU64(alloc, &prod, &a, 1234567);
    try div.mod(alloc, &prod, &prod, &m);
    try std.testing.expectEqual(@as(u64, 1), init_set.getU64(&prod));

    try init_set.setU64(alloc, &a, 1234567);
    try init_set.setU64(alloc, &m, 1000000007);
    try std.testing.expect(try invert(alloc, &m, &a, &m));
    try arith.mulU64(alloc, &prod, &m, 1234567);
    try init_set.setU64(alloc, &a, 1000000007);
    try div.mod(alloc, &prod, &prod, &a);
    try std.testing.expectEqual(@as(u64, 1), init_set.getU64(&prod));

    // Multi-limb (4, 32, and HGCD-tier) positive & negative inputs
    const thresholds = @import("../limbs/thresholds.zig");
    const limb_counts = [_]usize{ 4, 32, thresholds.gcd_half_min + 10 };
    var prng = std.Random.DefaultPrng.init(0x13579bdf2468ace0);
    const rnd = prng.random();
    for (limb_counts) |nl| {
        const mbuf = try alloc.alloc(Limb, nl);
        defer alloc.free(mbuf);
        const abuf = try alloc.alloc(Limb, nl);
        defer alloc.free(abuf);
        for (mbuf) |*x| x.* = rnd.int(Limb);
        mbuf[nl - 1] |= (@as(Limb, 1) << 63);
        mbuf[0] |= 1;
        try core.setMagnitude(alloc, &m, mbuf, false);

        for (abuf) |*x| x.* = rnd.int(Limb);
        abuf[nl - 1] >>= 1;
        abuf[0] |= 1;
        // Advance a by 2 until coprime with odd m (no slow prime search needed at HGCD sizes)
        var g_chk: MpzStruct = undefined;
        init_set.init(&g_chk);
        defer init_set.clear(alloc, &g_chk);
        try core.setMagnitude(alloc, &a, abuf, false);
        while (true) {
            try gcd(alloc, &g_chk, &a, &m);
            if (arith.compareAbsU64(&g_chk, 1) == 0) break;
            try arith.addU64(alloc, &a, &a, 2);
        }
        for ([_]bool{ false, true }) |neg_a| {
            if (neg_a) a._mp_size = -a._mp_size;
            try std.testing.expect(try invert(alloc, &r, &a, &m));
            try std.testing.expect(arith.sign(&r) > 0);
            try std.testing.expect(arith.compare(&r, &m) < 0);
            try arith.mul(alloc, &prod, &r, &a);
            try div.mod(alloc, &prod, &prod, &m);
            try std.testing.expectEqual(@as(u64, 1), init_set.getU64(&prod));
            if (neg_a) a._mp_size = -a._mp_size;
        }
    }
}
