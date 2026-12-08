// SPDX-License-Identifier: MIT OR Apache-2.0
// Clean-room Schönhage–Strassen (1971) ring FFT multiplication & squaring over Z/(2^M + 1)Z.
// Uses radix-2 DIF forward / DIT inverse transforms (no bit-reversal permutations) where every
// root of unity is an exact power of 2 (pure shifts and add/sub, zero modular multiplications in
// the transform), single-ring arithmetic (no CRT), and recursive basecase/Toom pointwise products.
const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const add_sub = @import("add_sub.zig");
const shift_bit = @import("shift_bit.zig");
const mul_fast = @import("multiplication_fast.zig");
const mul_base = @import("multiplication.zig");

const Limb = types.Limb;

/// Canonical Fermat ring element in Z/(2^M + 1)Z where M = 64 * L:
/// stored in `L + 1` limbs `x[0..L+1]` with `x[L] in {0, 1}` and `x[L] == 1 => x[0..L] == 0`
/// (representing `2^M == -1 mod (2^M + 1)`).
inline fn assertCanonical(x: []const Limb, L: usize) void {
    std.debug.assert(x[L] <= 1);
    if (x[L] == 1) {
        for (x[0..L]) |v| std.debug.assert(v == 0);
    }
}

/// `dst = (a + b) mod (2^M + 1)`. Safe for aliasing `dst == a` or `dst == b`.
fn fermatAdd(dst: []Limb, a: []const Limb, b: []const Limb, L: usize) void {
    assertCanonical(a, L);
    assertCanonical(b, L);
    const a_hi = a[L];
    const b_hi = b[L];
    const c = add_sub.addEqual(dst[0..L], a[0..L], b[0..L]) + a_hi + b_hi;
    if (c == 0) {
        dst[L] = 0;
    } else {
        const br = add_sub.subLimb(dst[0..L], dst[0..L], c);
        if (br != 0) {
            dst[L] = add_sub.addLimb(dst[0..L], dst[0..L], 1);
        } else {
            dst[L] = 0;
        }
    }
    assertCanonical(dst, L);
}

/// `dst = (a - b) mod (2^M + 1)`. Safe for aliasing `dst == a` or `dst == b`.
fn fermatSub(dst: []Limb, a: []const Limb, b: []const Limb, L: usize) void {
    assertCanonical(a, L);
    assertCanonical(b, L);
    const a_hi = a[L];
    const b_hi = b[L];
    const br = add_sub.subEqual(dst[0..L], a[0..L], b[0..L]);
    const d: i64 = @as(i64, @intCast(a_hi)) - @as(i64, @intCast(b_hi)) - @as(i64, @intCast(br));
    if (d == 0) {
        dst[L] = 0;
    } else if (d > 0) {
        std.debug.assert(d == 1);
        dst[L] = 1;
    } else {
        std.debug.assert(d == -1);
        dst[L] = add_sub.addLimb(dst[0..L], dst[0..L], 1);
    }
    assertCanonical(dst, L);
}

/// `dst = (-a) mod (2^M + 1)`. Safe for aliasing `dst == a`.
fn fermatNeg(dst: []Limb, a: []const Limb, L: usize) void {
    assertCanonical(a, L);
    if (a[L] != 0) {
        @memset(dst[0 .. L + 1], 0);
        dst[0] = 1;
        return;
    }
    var nz: Limb = 0;
    for (0..L) |i| nz |= a[i];
    if (nz == 0) {
        @memset(dst[0 .. L + 1], 0);
        return;
    }
    for (0..L) |i| dst[i] = ~a[i];
    dst[L] = add_sub.addLimb(dst[0..L], dst[0..L], 2);
    assertCanonical(dst, L);
}

/// Fused zero-memset `dst = (a * 2^shift_bits) mod (2^M + 1)` with `dst` disjoint from `a`.
/// Performs a single shift/copy pass directly into `dst` followed by in-place sign-wrap carry,
/// eliminating temporary `pos_buf`/`wrap_buf` allocations and zero-fills.
fn fermatMul2ExpDisjoint(
    noalias dst: []Limb,
    noalias a: []const Limb,
    shift_bits_in: usize,
    L: usize,
) void {
    assertCanonical(a, L);
    std.debug.assert(dst.ptr != a.ptr);
    const M = 64 * L;
    var s = shift_bits_in % (2 * M);
    var neg = false;
    if (s >= M) {
        s -= M;
        neg = true;
    }
    if (s == 0) {
        if (neg) {
            fermatNeg(dst, a, L);
        } else {
            @memcpy(dst[0 .. L + 1], a[0 .. L + 1]);
        }
        return;
    }

    const limb_s = s >> 6;
    const bit_s: u6 = @truncate(s);

    // Special case: a == 2^M == -1 => a * (+/- 2^s) == (-/+ 2^s)
    if (a[L] != 0) {
        @branchHint(.unlikely);
        @memset(dst[0 .. L + 1], 0);
        dst[limb_s] = @as(Limb, 1) << bit_s;
        if (!neg) fermatNeg(dst, dst, L);
        return;
    }

    const lo_n = L - limb_s;
    var c_hi: Limb = 0;
    if (bit_s == 0) {
        // Pure limb rotation (no bit shifts): pos in dst[limb_s..L], wrap in dst[0..limb_s]
        @memcpy(dst[limb_s..L], a[0..lo_n]);
        @memcpy(dst[0..limb_s], a[lo_n..L]);
    } else if (limb_s == 0) {
        c_hi = shift_bit.shiftLeft(dst[0..L], a[0..L], bit_s);
    } else {
        const c_lo = shift_bit.shiftLeft(dst[limb_s..L], a[0..lo_n], bit_s);
        c_hi = shift_bit.shiftLeft(dst[0..limb_s], a[lo_n..L], bit_s);
        dst[0] |= c_lo;
    }

    if (!neg) {
        // Compute (pos - wrap) mod (2^M + 1):
        // pos occupies dst[limb_s..L], wrap occupies dst[0..limb_s] + c_hi * B^limb_s.
        // Fast carry-free two's complement of dst[0..limb_s]: after the first non-zero limb
        // (almost always limb 0), all higher limbs are pure bitwise NOT (auto-vectorizes to SIMD).
        var br: Limb = 0;
        var idx: usize = 0;
        while (idx < limb_s and dst[idx] == 0) : (idx += 1) {}
        if (idx < limb_s) {
            dst[idx] = 0 -% dst[idx];
            for (dst[idx + 1 .. limb_s]) |*v| v.* = ~v.*;
            br = 1;
        }
        const sub_v: Limb = c_hi + br;
        const top_br = if (sub_v != 0) add_sub.subLimb(dst[limb_s..L], dst[limb_s..L], sub_v) else 0;
        dst[L] = if (top_br != 0) add_sub.addLimb(dst[0..L], dst[0..L], 1) else 0;
    } else {
        // Compute (wrap - pos) mod (2^M + 1):
        // dst[0..limb_s] already holds positive wrap; subtract pos on dst[limb_s..L].
        const s0 = @subWithOverflow(c_hi, dst[limb_s]);
        dst[limb_s] = s0[0];
        var br: Limb = s0[1];
        if (br != 0) {
            // 0 - x - 1 == ~x with borrow=1 unconditionally (pure SIMD bitwise NOT).
            for (dst[limb_s + 1 .. L]) |*v| v.* = ~v.*;
        } else {
            var idx: usize = limb_s + 1;
            while (idx < L and dst[idx] == 0) : (idx += 1) {}
            if (idx < L) {
                dst[idx] = 0 -% dst[idx];
                for (dst[idx + 1 .. L]) |*v| v.* = ~v.*;
                br = 1;
            }
        }
        dst[L] = if (br != 0) add_sub.addLimb(dst[0..L], dst[0..L], 1) else 0;
    }
    assertCanonical(dst, L);
}

/// Pointwise Fermat product: `dst = (a * b) mod (2^M + 1)`. Safe for `dst == a`.
fn fermatMul(
    allocator: memory.Allocator,
    dst: []Limb,
    a: []const Limb,
    b: []const Limb,
    L: usize,
    prod_buf: []Limb,
) memory.Allocator.Error!void {
    assertCanonical(a, L);
    assertCanonical(b, L);
    if (a[L] != 0) {
        if (b[L] != 0) {
            @memset(dst[0 .. L + 1], 0);
            dst[0] = 1;
        } else {
            fermatNeg(dst, b, L);
        }
        return;
    }
    if (b[L] != 0) {
        fermatNeg(dst, a, L);
        return;
    }
    try mul_fast.mulEqualDispatch(allocator, prod_buf[0 .. 2 * L], a[0..L], b[0..L]);
    const br = add_sub.subEqual(dst[0..L], prod_buf[0..L], prod_buf[L .. 2 * L]);
    dst[L] = if (br != 0) add_sub.addLimb(dst[0..L], dst[0..L], 1) else 0;
    assertCanonical(dst, L);
}

/// Pointwise Fermat squaring: `dst = a^2 mod (2^M + 1)`. Safe for `dst == a`.
fn fermatSqr(
    allocator: memory.Allocator,
    dst: []Limb,
    a: []const Limb,
    L: usize,
    prod_buf: []Limb,
) memory.Allocator.Error!void {
    assertCanonical(a, L);
    if (a[L] != 0) {
        @memset(dst[0 .. L + 1], 0);
        dst[0] = 1;
        return;
    }
    try mul_fast.squareDispatch(allocator, prod_buf[0 .. 2 * L], a[0..L]);
    const br = add_sub.subEqual(dst[0..L], prod_buf[0..L], prod_buf[L .. 2 * L]);
    dst[L] = if (br != 0) add_sub.addLimb(dst[0..L], dst[0..L], 1) else 0;
    assertCanonical(dst, L);
}

/// Single radix-4 DIF pass at transform length `len` (`len >= 4`).
fn difRadix4Pass(buf: []Limb, K: usize, len: usize, L: usize, tmp: *[5][]Limb) void {
    const stride = L + 1;
    const two_M = 128 * L;
    const half_M = 32 * L;
    const q = len >> 2;
    const w_step = two_M / len;
    const t0 = tmp[0];
    const t1 = tmp[1];
    const t2 = tmp[2];
    const t3 = tmp[3];
    const t4 = tmp[4];

    var block: usize = 0;
    while (block < K) : (block += len) {
        // j == 0: all outer twiddles are 1
        {
            const x0 = buf[block * stride .. (block + 1) * stride];
            const x1 = buf[(block + q) * stride .. (block + q + 1) * stride];
            const x2 = buf[(block + 2 * q) * stride .. (block + 2 * q + 1) * stride];
            const x3 = buf[(block + 3 * q) * stride .. (block + 3 * q + 1) * stride];
            fermatAdd(t0, x0, x2, L);
            fermatSub(t1, x0, x2, L);
            fermatAdd(t2, x1, x3, L);
            fermatSub(t4, x1, x3, L);
            fermatMul2ExpDisjoint(t3, t4, half_M, L);
            fermatAdd(x0, t0, t2, L);
            fermatSub(x1, t0, t2, L);
            fermatAdd(x2, t1, t3, L);
            fermatSub(x3, t1, t3, L);
        }
        for (1..q) |j| {
            const x0 = buf[(block + j) * stride .. (block + j + 1) * stride];
            const x1 = buf[(block + j + q) * stride .. (block + j + q + 1) * stride];
            const x2 = buf[(block + j + 2 * q) * stride .. (block + j + 2 * q + 1) * stride];
            const x3 = buf[(block + j + 3 * q) * stride .. (block + j + 3 * q + 1) * stride];
            fermatAdd(t0, x0, x2, L);
            fermatSub(t1, x0, x2, L);
            fermatAdd(t2, x1, x3, L);
            fermatSub(t4, x1, x3, L);
            fermatMul2ExpDisjoint(t3, t4, half_M, L);
            fermatAdd(x0, t0, t2, L);
            fermatSub(t4, t0, t2, L);
            fermatMul2ExpDisjoint(x1, t4, 2 * j * w_step, L);
            fermatAdd(t4, t1, t3, L);
            fermatMul2ExpDisjoint(x2, t4, j * w_step, L);
            fermatSub(t4, t1, t3, L);
            fermatMul2ExpDisjoint(x3, t4, 3 * j * w_step, L);
        }
    }
}

/// Single radix-4 DIT inverse pass at transform length `len` (`len >= 4`).
fn ditRadix4Pass(buf: []Limb, K: usize, len: usize, L: usize, tmp: *[5][]Limb) void {
    const stride = L + 1;
    const two_M = 128 * L;
    const three_half_M = 96 * L;
    const q = len >> 2;
    const w_step = two_M / len;
    const t0 = tmp[0];
    const t1 = tmp[1];
    const t2 = tmp[2];
    const t3 = tmp[3];
    const t4 = tmp[4];

    var block: usize = 0;
    while (block < K) : (block += len) {
        // j == 0: all outer twiddles are 1
        {
            const x0 = buf[block * stride .. (block + 1) * stride];
            const x1 = buf[(block + q) * stride .. (block + q + 1) * stride];
            const x2 = buf[(block + 2 * q) * stride .. (block + 2 * q + 1) * stride];
            const x3 = buf[(block + 3 * q) * stride .. (block + 3 * q + 1) * stride];
            fermatAdd(t0, x0, x1, L);
            fermatSub(t1, x0, x1, L);
            fermatAdd(t2, x2, x3, L);
            fermatSub(t4, x2, x3, L);
            fermatMul2ExpDisjoint(t3, t4, three_half_M, L);
            fermatAdd(x0, t0, t2, L);
            fermatSub(x2, t0, t2, L);
            fermatAdd(x1, t1, t3, L);
            fermatSub(x3, t1, t3, L);
        }
        for (1..q) |j| {
            const x0 = buf[(block + j) * stride .. (block + j + 1) * stride];
            const x1 = buf[(block + j + q) * stride .. (block + j + q + 1) * stride];
            const x2 = buf[(block + j + 2 * q) * stride .. (block + j + 2 * q + 1) * stride];
            const x3 = buf[(block + j + 3 * q) * stride .. (block + j + 3 * q + 1) * stride];
            fermatMul2ExpDisjoint(t4, x1, two_M - 2 * j * w_step, L);
            fermatAdd(t0, x0, t4, L);
            fermatSub(t1, x0, t4, L);
            fermatMul2ExpDisjoint(t3, x2, two_M - j * w_step, L);
            fermatMul2ExpDisjoint(t4, x3, two_M - 3 * j * w_step, L);
            fermatAdd(t2, t3, t4, L);
            fermatSub(t4, t3, t4, L);
            fermatMul2ExpDisjoint(t3, t4, three_half_M, L);
            fermatAdd(x0, t0, t2, L);
            fermatSub(x2, t0, t2, L);
            fermatAdd(x1, t1, t3, L);
            fermatSub(x3, t1, t3, L);
        }
    }
}

/// Top-level DIF stages from `K` down to `2 * tile` (leaving `tile`-sized sub-blocks ready for L1).
fn fftForwardDifOuter(
    buf: []Limb,
    K: usize,
    L: usize,
    used_chunks: usize,
    tile: usize,
    tmp: *[5][]Limb,
) void {
    const stride = L + 1;
    const two_M = 128 * L;
    const t_diff = tmp[0];
    var len = K;

    // Top-stage zero-skipping when upper half is all zero
    if (len > tile and len >= 2 and used_chunks <= len / 2) {
        const half = len >> 1;
        const w_step = two_M / len;
        if (used_chunks > 0) {
            @memcpy(buf[half * stride .. (half + 1) * stride], buf[0..stride]);
            for (1..used_chunks) |j| {
                const u = buf[j * stride .. (j + 1) * stride];
                const v = buf[(j + half) * stride .. (j + half + 1) * stride];
                fermatMul2ExpDisjoint(v, u, j * w_step, L);
            }
        }
        len = half;
    }

    while (len >= 4 * tile) : (len >>= 2) {
        difRadix4Pass(buf, K, len, L, tmp);
    }

    if (len > tile) {
        const half = len >> 1;
        const w_step = two_M / len;
        var block: usize = 0;
        while (block < K) : (block += len) {
            {
                const u = buf[block * stride .. (block + 1) * stride];
                const v = buf[(block + half) * stride .. (block + half + 1) * stride];
                fermatSub(t_diff, u, v, L);
                fermatAdd(u, u, v, L);
                @memcpy(v, t_diff);
            }
            for (1..half) |j| {
                const u = buf[(block + j) * stride .. (block + j + 1) * stride];
                const v = buf[(block + j + half) * stride .. (block + j + half + 1) * stride];
                fermatSub(t_diff, u, v, L);
                fermatAdd(u, u, v, L);
                fermatMul2ExpDisjoint(v, t_diff, j * w_step, L);
            }
        }
    }
}

/// L1-resident DIF forward stages on a single `tile`-element block (`len = tile .. 2`).
fn fftForwardDifTile(
    sub: []Limb,
    tile: usize,
    L: usize,
    tmp: *[5][]Limb,
) void {
    const stride = L + 1;
    const t_diff = tmp[0];
    var len = tile;
    while (len >= 4) : (len >>= 2) {
        difRadix4Pass(sub, tile, len, L, tmp);
    }
    if (len == 2) {
        var block: usize = 0;
        while (block < tile) : (block += 2) {
            const u = sub[block * stride .. (block + 1) * stride];
            const v = sub[(block + 1) * stride .. (block + 2) * stride];
            fermatSub(t_diff, u, v, L);
            fermatAdd(u, u, v, L);
            @memcpy(v, t_diff);
        }
    }
}

/// L1-resident DIT inverse stages on a single `tile`-element block (`len = 2 .. tile`).
fn fftInverseDitTile(
    sub: []Limb,
    tile: usize,
    L: usize,
    tmp: *[5][]Limb,
) void {
    const stride = L + 1;
    const t_v = tmp[0];
    var len: usize = 1;
    // Match odd log2(tile) with initial radix-2 pass so remaining passes are all radix-4
    if ((@ctz(tile) & 1) == 1) {
        var block: usize = 0;
        while (block < tile) : (block += 2) {
            const u = sub[block * stride .. (block + 1) * stride];
            const v = sub[(block + 1) * stride .. (block + 2) * stride];
            @memcpy(t_v, v);
            fermatSub(v, u, t_v, L);
            fermatAdd(u, u, t_v, L);
        }
        len = 2;
    }
    while (len * 4 <= tile) {
        len <<= 2;
        ditRadix4Pass(sub, tile, len, L, tmp);
    }
}

/// Outer DIT inverse stages from `2 * tile` up to `K`.
fn fftInverseDitOuter(
    buf: []Limb,
    K: usize,
    L: usize,
    tile: usize,
    tmp: *[5][]Limb,
) void {
    const stride = L + 1;
    const two_M = 128 * L;
    const t_v = tmp[0];
    var len: usize = tile;
    while (len * 4 <= K) {
        len <<= 2;
        ditRadix4Pass(buf, K, len, L, tmp);
    }
    if (len < K) {
        len <<= 1;
        const half = len >> 1;
        const w_step = two_M / len;
        var block: usize = 0;
        while (block < K) : (block += len) {
            {
                const u = buf[block * stride .. (block + 1) * stride];
                const v = buf[(block + half) * stride .. (block + half + 1) * stride];
                @memcpy(t_v, v);
                fermatSub(v, u, t_v, L);
                fermatAdd(u, u, t_v, L);
            }
            for (1..half) |j| {
                const u = buf[(block + j) * stride .. (block + j + 1) * stride];
                const v = buf[(block + j + half) * stride .. (block + j + half + 1) * stride];
                fermatMul2ExpDisjoint(t_v, v, two_M - j * w_step, L);
                fermatSub(v, u, t_v, L);
                fermatAdd(u, u, t_v, L);
            }
        }
    }
}

/// Choose largest power-of-2 tile <= K whose working set fits cleanly inside ~24 KB L1d cache.
fn chooseL1Tile(K: usize, L: usize, two_buffers: bool) usize {
    const elem_bytes = (L + 1) * @sizeOf(Limb) * (if (two_buffers) @as(usize, 2) else 1);
    const budget: usize = 24 * 1024;
    var tile: usize = 1;
    while (tile * 2 <= K and (tile * 2) * elem_bytes <= budget) {
        tile *= 2;
    }
    return tile;
}

const SsaParams = struct {
    k: u6,
    K: usize,
    m: usize, // chunk size in limbs
    L: usize, // ring modulus 2^(64*L) + 1
    ka: usize,
    kb: usize,
};

fn chooseParams(a_len: usize, b_len: usize) SsaParams {
    const P = a_len + b_len;
    const k: u6 = if (P <= 512)
        5
    else if (P <= 1024)
        6
    else if (P <= 2048)
        7
    else if (P <= 6144)
        8
    else if (P <= 20480)
        9
    else if (P <= 81920)
        10
    else if (P <= 262144)
        11
    else if (P <= 1048576)
        12
    else
        13;

    const K: usize = @as(usize, 1) << @as(std.math.Log2Int(usize), @intCast(k));
    var m: usize = @max(@as(usize, 1), (P + K - 1) / K);
    while (((a_len + m - 1) / m) + ((b_len + m - 1) / m) - 1 > K) {
        m += 1;
    }
    const ka = (a_len + m - 1) / m;
    const kb = (b_len + m - 1) / m;
    const min_k: u64 = @intCast(@min(ka, kb));
    const extra_bits: usize = @as(usize, 64 - @clz(min_k)) + 1;
    const min_bits: usize = 128 * m + extra_bits;
    const raw_L: usize = (min_bits + 63) / 64;
    const align_L: usize = if (k <= 7) 1 else (@as(usize, 1) << @intCast(k - 7));
    const L = ((raw_L + align_L - 1) / align_L) * align_L;
    std.debug.assert((128 * L) % K == 0);
    return .{ .k = k, .K = K, .m = m, .L = L, .ka = ka, .kb = kb };
}

fn packChunks(buf: []Limb, src: []const Limb, K: usize, m: usize, L: usize) void {
    const stride = L + 1;
    @memset(buf[0 .. K * stride], 0);
    var idx: usize = 0;
    var off: usize = 0;
    while (off < src.len) : (idx += 1) {
        const take = @min(m, src.len - off);
        @memcpy(buf[idx * stride .. idx * stride + take], src[off .. off + take]);
        off += take;
    }
}

fn scaleAndRecombine(
    rp: []Limb,
    buf: []Limb,
    n_out_chunks: usize,
    m: usize,
    L: usize,
    k: u6,
    tmp_buf: []Limb,
) void {
    const stride = L + 1;
    const inv_k_shift = 128 * L - @as(usize, k);
    @memset(rp, 0);

    for (0..n_out_chunks) |i| {
        const xi = buf[i * stride .. (i + 1) * stride];
        fermatMul2ExpDisjoint(tmp_buf, xi, inv_k_shift, L);
        std.debug.assert(tmp_buf[L] == 0);
        var clen = L;
        while (clen > 0 and tmp_buf[clen - 1] == 0) : (clen -= 1) {}
        if (clen > 0) {
            const off = i * m;
            std.debug.assert(off + clen <= rp.len);
            const c = add_sub.add(rp[off..rp.len], rp[off..rp.len], tmp_buf[0..clen]);
            std.debug.assert(c == 0);
        }
    }
}

/// Schönhage–Strassen multiplication: `rp[0 .. a.len + b.len] = a * b`.
pub fn mulSchonhageStrassen(allocator: memory.Allocator, rp: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    std.debug.assert(a.len >= 1 and b.len >= 1 and rp.len == a.len + b.len);
    const p = chooseParams(a.len, b.len);
    const stride = p.L + 1;
    const total = 2 * p.K * stride + 5 * stride + 2 * p.L;
    const mem = try memory.allocLimbs(allocator, total);
    defer memory.freeLimbs(allocator, mem);

    var off: usize = 0;
    const buf_a = mem[off .. off + p.K * stride];
    off += p.K * stride;
    const buf_b = mem[off .. off + p.K * stride];
    off += p.K * stride;
    var tmps: [5][]Limb = undefined;
    for (0..5) |i| {
        tmps[i] = mem[off .. off + stride];
        off += stride;
    }
    const prod_buf = mem[off .. off + 2 * p.L];

    packChunks(buf_a, a, p.K, p.m, p.L);
    packChunks(buf_b, b, p.K, p.m, p.L);

    const tile = chooseL1Tile(p.K, p.L, true);
    fftForwardDifOuter(buf_a, p.K, p.L, p.ka, tile, &tmps);
    fftForwardDifOuter(buf_b, p.K, p.L, p.kb, tile, &tmps);

    // L1-fused tile loop: inner forward DIF -> pointwise fermatMul -> inner inverse DIT
    var blk: usize = 0;
    while (blk < p.K) : (blk += tile) {
        const sub_a = buf_a[blk * stride .. (blk + tile) * stride];
        const sub_b = buf_b[blk * stride .. (blk + tile) * stride];
        fftForwardDifTile(sub_a, tile, p.L, &tmps);
        fftForwardDifTile(sub_b, tile, p.L, &tmps);
        for (0..tile) |i| {
            const ai = sub_a[i * stride .. (i + 1) * stride];
            const bi = sub_b[i * stride .. (i + 1) * stride];
            try fermatMul(allocator, ai, ai, bi, p.L, prod_buf);
        }
        fftInverseDitTile(sub_a, tile, p.L, &tmps);
    }

    fftInverseDitOuter(buf_a, p.K, p.L, tile, &tmps);
    scaleAndRecombine(rp, buf_a, p.ka + p.kb - 1, p.m, p.L, p.k, tmps[0]);
}

/// Schönhage–Strassen squaring: `rp[0 .. 2 * a.len] = a^2` (single forward + single inverse FFT!).
pub fn squareSchonhageStrassen(allocator: memory.Allocator, rp: []Limb, a: []const Limb) memory.Allocator.Error!void {
    std.debug.assert(a.len >= 1 and rp.len == 2 * a.len);
    const p = chooseParams(a.len, a.len);
    const stride = p.L + 1;
    const total = p.K * stride + 5 * stride + 2 * p.L;
    const mem = try memory.allocLimbs(allocator, total);
    defer memory.freeLimbs(allocator, mem);

    var off: usize = 0;
    const buf_a = mem[off .. off + p.K * stride];
    off += p.K * stride;
    var tmps: [5][]Limb = undefined;
    for (0..5) |i| {
        tmps[i] = mem[off .. off + stride];
        off += stride;
    }
    const prod_buf = mem[off .. off + 2 * p.L];

    packChunks(buf_a, a, p.K, p.m, p.L);

    const tile = chooseL1Tile(p.K, p.L, false);
    fftForwardDifOuter(buf_a, p.K, p.L, p.ka, tile, &tmps);

    // L1-fused tile loop: inner forward DIF -> pointwise fermatSqr -> inner inverse DIT
    var blk: usize = 0;
    while (blk < p.K) : (blk += tile) {
        const sub_a = buf_a[blk * stride .. (blk + tile) * stride];
        fftForwardDifTile(sub_a, tile, p.L, &tmps);
        for (0..tile) |i| {
            const ai = sub_a[i * stride .. (i + 1) * stride];
            try fermatSqr(allocator, ai, ai, p.L, prod_buf);
        }
        fftInverseDitTile(sub_a, tile, p.L, &tmps);
    }

    fftInverseDitOuter(buf_a, p.K, p.L, tile, &tmps);
    scaleAndRecombine(rp, buf_a, 2 * p.ka - 1, p.m, p.L, p.k, tmps[0]);
}

test "SSA Fermat ring arithmetic and FFT mul/sqr match schoolbook" {
    const alloc = std.testing.allocator;
    const max = std.math.maxInt(Limb);
    var prng = std.Random.DefaultPrng.init(0x13579bdf2468ace0);
    const rnd = prng.random();

    // 1. Fermat ring corner cases (L = 2 -> mod 2^128 + 1)
    {
        const L: usize = 2;
        var zero = [_]Limb{ 0, 0, 0 };
        var one = [_]Limb{ 1, 0, 0 };
        var neg1 = [_]Limb{ 0, 0, 1 }; // 2^128 == -1
        var max_m = [_]Limb{ max, max, 0 }; // 2^128 - 1 == -2
        var out: [3]Limb = undefined;

        fermatAdd(&out, &neg1, &one, L);
        try std.testing.expectEqualSlices(Limb, &zero, &out);

        fermatAdd(&out, &neg1, &neg1, L);
        try std.testing.expectEqualSlices(Limb, &max_m, &out);

        fermatSub(&out, &zero, &one, L);
        try std.testing.expectEqualSlices(Limb, &neg1, &out);

        fermatSub(&out, &neg1, &zero, L);
        try std.testing.expectEqualSlices(Limb, &neg1, &out);

        fermatMul2ExpDisjoint(&out, &one, 128, L);
        try std.testing.expectEqualSlices(Limb, &neg1, &out);

        fermatMul2ExpDisjoint(&out, &neg1, 128, L);
        try std.testing.expectEqualSlices(Limb, &one, &out);

        // Verify shift round-trip: x * 2^s * 2^(2M - s) == x for random x, neg1, and varied shifts
        var x = [_]Limb{ rnd.int(Limb), rnd.int(Limb), 0 };
        for ([_]usize{ 0, 1, 7, 63, 64, 65, 127, 128, 129, 192, 255 }) |s| {
            var y: [3]Limb = undefined;
            fermatMul2ExpDisjoint(&y, &x, s, L);
            fermatMul2ExpDisjoint(&out, &y, 256 - s, L);
            try std.testing.expectEqualSlices(Limb, &x, &out);

            fermatMul2ExpDisjoint(&y, &neg1, s, L);
            fermatMul2ExpDisjoint(&out, &y, 256 - s, L);
            try std.testing.expectEqualSlices(Limb, &neg1, &out);
        }
    }

    // 2. Full SSA mul and sqr against schoolbook / Toom across varied sizes and shapes
    inline for (.{ 16, 33, 64, 128, 257, 512, 1024 }) |n| {
        const a = try alloc.alloc(Limb, n);
        defer alloc.free(a);
        const b = try alloc.alloc(Limb, n);
        defer alloc.free(b);
        const r_ssa = try alloc.alloc(Limb, 2 * n);
        defer alloc.free(r_ssa);
        const r_ref = try alloc.alloc(Limb, 2 * n);
        defer alloc.free(r_ref);

        for (0..n) |i| {
            a[i] = rnd.int(Limb);
            b[i] = rnd.int(Limb);
        }
        try mulSchonhageStrassen(alloc, r_ssa, a, b);
        try mul_fast.mulEqualDispatch(alloc, r_ref, a, b);
        try std.testing.expectEqualSlices(Limb, r_ref, r_ssa);

        try squareSchonhageStrassen(alloc, r_ssa, a);
        try mul_fast.squareDispatch(alloc, r_ref, a);
        try std.testing.expectEqualSlices(Limb, r_ref, r_ssa);

        // All-0xFFFF extremes
        @memset(a, max);
        try squareSchonhageStrassen(alloc, r_ssa, a);
        try mul_fast.squareDispatch(alloc, r_ref, a);
        try std.testing.expectEqualSlices(Limb, r_ref, r_ssa);
    }

    // 3. Unbalanced SSA multiplication
    {
        var a: [300]Limb = undefined;
        var b: [180]Limb = undefined;
        for (&a) |*v| v.* = rnd.int(Limb);
        for (&b) |*v| v.* = rnd.int(Limb);
        var r_ssa: [480]Limb = undefined;
        var r_ref: [480]Limb = undefined;
        try mulSchonhageStrassen(alloc, &r_ssa, &a, &b);
        _ = mul_base.mulBasecase(&r_ref, &a, &b);
        try std.testing.expectEqualSlices(Limb, &r_ref, &r_ssa);
    }
}
