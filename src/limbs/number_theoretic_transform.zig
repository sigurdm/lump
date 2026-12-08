// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room 2-prime 62/61-bit Number-Theoretic Transform (NTT) for large MPN multiplication.
//!
//! Splits 64-bit limbs into 32-bit coefficients (up to `2^56` transform length under `P2`),
//! pairs Gentleman-Sande (DIF) forward transforms with Cooley-Tukey (DIT) inverse transforms
//! so bit-reversal permutations cancel out, uses L1-cache-blocked radix-4 butterflies with
//! Harvey/Shoup lazy arithmetic in `[0, 2P)`, computes twiddle factors via division-free
//! Möller-Granlund preconditioning, fuses Montgomery pointwise multiplication with `N^-1`,
//! and reconstructs 64-bit limbs via division-free Garner CRT.
//!
//! References:
//! - J. W. Cooley & J. W. Tukey (1965), *Math. Comp.* 19(90):297–301 (DIT).
//! - W. M. Gentleman & G. Sande (1966), *AFIPS Proc.* 29:563–578 (DIF).
//! - D. Harvey (2014), "Faster Arithmetic for Number-Theoretic Transforms", *J. Symb. Comput.* 60:113–119.
//! - N. Möller & T. Granlund (2011), *IEEE Trans. Comput.* 60(2):165–175.
//! - P. L. Montgomery (1985), *Math. Comp.* 44(170):519–521.
//! - H. L. Garner (1959), *IRE Trans. Electron. Comput.* EC-8(2):140–147.

const std = @import("std");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const mul_base = @import("multiplication.zig");

const Limb = types.Limb;

// Two 62/61-bit NTT-friendly primes with 4*P < 2^64 (leaving headroom for [0, 2P) lazy sums):
//   P1 = 29 * 2^57 + 1 (primitive root G1 = 3, verified via factors {2, 29} of P1 - 1),
//   P2 = 27 * 2^56 + 1 (primitive root G2 = 5, verified via factors {2, 3} of P2 - 1).
// CRT range P1 * P2 > 2^122.57 handles exact convolutions up to min(ma, mb) <= ~4.4e17 words
// (> P2's full 2^56 transform bound). Moreover 2*P2 < P1 < 3*P2, enabling division-free mod P2.
const P1: u64 = 4179340454199820289; // 29 * 2^57 + 1
const G1: u64 = 3;
const P2: u64 = 1945555039024054273; // 27 * 2^56 + 1
const G2: u64 = 5;
const INV_P1_MOD_P2: u64 = 313799199842589398; // P1^(-1) mod P2

comptime {
    std.debug.assert(P1 < (@as(u64, 1) << 62));
    std.debug.assert(P2 < (@as(u64, 1) << 62));
    std.debug.assert(((@as(u128, P1 % P2) * INV_P1_MOD_P2) % P2) == 1);
}

const Twiddle = struct {
    w: u64,
    wp: u64,
};

fn PrimeField(comptime P: u64, comptime G: u64) type {
    return struct {
        const TWO_P: u64 = 2 * P;
        const LZ: u6 = @intCast(@clz(P));
        const P_NORM: u64 = P << LZ;

        // Möller-Granlund (2011) precomputed 2-by-1 reciprocal for P_NORM:
        // V_RECIP = floor((2^128 - 1) / P_NORM) - 2^64.
        const V_RECIP: u64 = blk: {
            const max_u128: u128 = std.math.maxInt(u128);
            const q: u128 = max_u128 / P_NORM;
            break :blk @intCast(q - (@as(u128, 1) << 64));
        };

        // Negative Hensel/Montgomery inverse: P_INV_NEG = -P^(-1) mod 2^64 (6 Newton steps).
        const P_INV_NEG: u64 = blk: {
            @setEvalBranchQuota(10000);
            var inv: u64 = 1;
            for (0..6) |_| {
                inv *%= 2 -% (P *% inv);
            }
            const neg = 0 -% inv;
            std.debug.assert((P *% neg) == std.math.maxInt(u64));
            break :blk neg;
        };

        const R1: u64 = @intCast((@as(u128, 1) << 64) % P);
        const R2: u64 = @intCast((@as(u128, R1) * R1) % P);
        const R3: u64 = @intCast((@as(u128, R2) * R1) % P);

        // 4th roots of unity: IMAG^2 = -1 mod P, I_IMAG = -IMAG mod P (so IMAG * I_IMAG = 1 mod P).
        const IMAG: u64 = powModComptime(G, (P - 1) / 4);
        const IMAG_P: u64 = @intCast((@as(u128, IMAG) << 64) / P);
        const I_IMAG: u64 = P - IMAG;
        const I_IMAG_P: u64 = @intCast((@as(u128, I_IMAG) << 64) / P);

        fn powModComptime(base_in: u64, exp_in: u64) u64 {
            @setEvalBranchQuota(50000);
            var res: u128 = 1;
            var b: u128 = base_in % P;
            var e = exp_in;
            while (e > 0) {
                if ((e & 1) == 1) res = (res * b) % P;
                b = (b * b) % P;
                e >>= 1;
            }
            return @intCast(res);
        }

        inline fn reduceP(x: u64) u64 {
            return if (x >= P) x - P else x;
        }

        inline fn reduce2P(x: u64) u64 {
            return if (x >= TWO_P) x - TWO_P else x;
        }

        /// Division-free Shoup precondition: floor((w * 2^64) / P) for 0 <= w < P.
        /// Uses Möller-Granlund (2011) Alg. 4 on ((w << LZ) * 2^64) / P_NORM with low limb u0 = 0
        /// (since u < P_NORM * 2^64, q_est < 2^128 - 1 and q1 <= 2^64 - 2).
        inline fn shoupPrecon(w: u64) u64 {
            const hi_u: u64 = w << LZ;
            const q_est: u128 = @as(u128, V_RECIP) * hi_u + (@as(u128, hi_u) << 64);
            var q: u64 = @truncate(q_est >> 64);
            q +%= 1;
            // Remainder r = (u1 * 2^64) - q * P_NORM = -(q * P_NORM) mod 2^64 when q is exact or +1.
            var r: u64 = 0 -% (q *% P_NORM);
            if (r > @as(u64, @truncate(q_est))) {
                q -%= 1;
                r +%= P_NORM;
            }
            if (r >= P_NORM) {
                q +%= 1;
            }
            return q;
        }

        /// Harvey (2014) / Shoup lazy modular multiply: given x in [0, 2^64) and w in [0, P)
        /// with wp = floor(w * 2^64 / P), returns (x * w) mod P in [0, 2*P).
        /// Proof: x*w/P - q <= x*(w*2^64/P - wp)/2^64 + 1 < 2, and 0 <= x*w - q*P < 2*P < 2^64,
        /// so wrapping 64-bit subtraction yields the exact non-negative residue in [0, 2*P).
        inline fn mulModLazy(x: u64, w: u64, wp: u64) u64 {
            const q: u64 = @truncate((@as(u128, x) * wp) >> 64);
            return (x *% w) -% (q *% P);
        }

        /// Exact Montgomery multiply for inputs with a * b < P * 2^64 (u = t + m*P < 2*P*2^64 < 2^128).
        inline fn montMul(a: u64, b: u64) u64 {
            const t: u128 = @as(u128, a) * b;
            const m: u64 = @as(u64, @truncate(t)) *% P_INV_NEG;
            const u: u128 = t + @as(u128, m) * P;
            const res: u64 = @intCast(u >> 64);
            return if (res >= P) res - P else res;
        }

        fn powMod(base_in: u64, exp_in: u64) u64 {
            var res: u64 = R1;
            var b: u64 = montMul(base_in, R2);
            var e = exp_in;
            while (e > 0) {
                if ((e & 1) == 1) res = montMul(res, b);
                e >>= 1;
                if (e > 0) b = montMul(b, b);
            }
            return montMul(res, 1);
        }

        /// Fill `tw[0..q]` with `w_step^j` (j = 0..q-1) and their Shoup preconditions.
        fn fillTwiddles(tw: []Twiddle, w_step: u64) void {
            const w_step_p = shoupPrecon(w_step);
            var cur: u64 = 1;
            for (tw) |*entry| {
                entry.* = .{ .w = cur, .wp = shoupPrecon(cur) };
                cur = reduceP(mulModLazy(cur, w_step, w_step_p));
            }
        }

        /// Fill radix-4 twiddle triples (w1 = w^j, w2 = w^(2j), w3 = w^(3j)) into `tw[0..3*q]`.
        fn fillRadix4Twiddles(tw: []Twiddle, w_step: u64, q: usize) void {
            const w1_step = w_step;
            const w1_step_p = shoupPrecon(w1_step);
            const w2_step = reduceP(mulModLazy(w1_step, w1_step, w1_step_p));
            const w2_step_p = shoupPrecon(w2_step);
            const w3_step = reduceP(mulModLazy(w2_step, w1_step, w1_step_p));
            const w3_step_p = shoupPrecon(w3_step);

            var c1: u64 = 1;
            var c2: u64 = 1;
            var c3: u64 = 1;
            for (0..q) |j| {
                tw[3 * j + 0] = .{ .w = c1, .wp = shoupPrecon(c1) };
                tw[3 * j + 1] = .{ .w = c2, .wp = shoupPrecon(c2) };
                tw[3 * j + 2] = .{ .w = c3, .wp = shoupPrecon(c3) };
                c1 = reduceP(mulModLazy(c1, w1_step, w1_step_p));
                c2 = reduceP(mulModLazy(c2, w2_step, w2_step_p));
                c3 = reduceP(mulModLazy(c3, w3_step, w3_step_p));
            }
        }

        /// Build all forward DIF twiddles into a single flat slice `tw_all[0..n]` once per transform
        /// so `convolveMul` reuses the exact same table for both operands without recomputation.
        fn buildForwardTwiddles(tw_all: []Twiddle, n: usize) void {
            var off: usize = 0;
            var len: usize = n;
            const log2_n: u6 = @intCast(@ctz(n));
            if ((log2_n & 1) == 1) {
                const half = len >> 1;
                fillTwiddles(tw_all[off .. off + half], powMod(G, (P - 1) / len));
                off += half;
                len = half;
            }
            while (len >= 16) : (len >>= 2) {
                const q = len >> 2;
                fillRadix4Twiddles(tw_all[off .. off + 3 * q], powMod(G, (P - 1) / len), q);
                off += 3 * q;
            }
        }

        // Tile 1024 = 4^5: 8 KB data + 1020 Twiddles (~16 KB across len=16..1024) = 24 KB <= 32 KB L1d.
        const L1_TILE: usize = 1024;

        /// Precompute inverse twiddles for all stages in order `[len = 16, 64, ..., top_radix4_len, (n if odd log2)]`.
        fn buildInverseTwiddles(tw_all: []Twiddle, n: usize) void {
            const log2_n: u6 = @intCast(@ctz(n));
            const top_radix4_len: usize = if ((log2_n & 1) == 1) (n >> 1) else n;
            var off: usize = 0;
            var len: usize = 16;
            while (len <= top_radix4_len) : (len <<= 2) {
                const q = len >> 2;
                fillRadix4Twiddles(tw_all[off .. off + 3 * q], powMod(G, (P - 1) - (P - 1) / len), q);
                off += 3 * q;
            }
            if ((log2_n & 1) == 1) {
                const half = n >> 1;
                fillTwiddles(tw_all[off .. off + half], powMod(G, (P - 1) - (P - 1) / n));
            }
        }

        // Radix-4 Gentleman-Sande DIF butterfly maintaining outputs in [0, 2*P) (4*P < 2^64).
        // Outputs p0..p3 correspond to frequency cosets k == 0, 2, 1, 3 mod 4 (matching base-2
        // bit-reversal order so any odd top radix-2 stage composes seamlessly); hence p1 uses w^(2j)
        // (`tw2`) and p2 uses w^j (`tw1`).
        inline fn difRadix4Pass(buf: []u64, len: usize, tw: []const Twiddle) void {
            const q = len >> 2;
            var i: usize = 0;
            while (i < buf.len) : (i += len) {
                const p0 = buf[i .. i + q];
                const p1 = buf[i + q .. i + 2 * q];
                const p2 = buf[i + 2 * q .. i + 3 * q];
                const p3 = buf[i + 3 * q .. i + 4 * q];
                for (0..q) |j| {
                    const x0 = p0[j];
                    const x1 = p1[j];
                    const x2 = p2[j];
                    const x3 = p3[j];

                    const t0 = reduce2P(x0 + x2);
                    const t1 = reduce2P(x1 + x3);
                    const t2 = reduce2P(x0 + TWO_P - x2);
                    const t3 = mulModLazy(x1 + TWO_P - x3, IMAG, IMAG_P);

                    const tw1 = tw[3 * j + 0];
                    const tw2 = tw[3 * j + 1];
                    const tw3 = tw[3 * j + 2];

                    p0[j] = reduce2P(t0 + t1);
                    p1[j] = mulModLazy(t0 + TWO_P - t1, tw2.w, tw2.wp);
                    p2[j] = mulModLazy(t2 + t3, tw1.w, tw1.wp);
                    p3[j] = mulModLazy(t2 + TWO_P - t3, tw3.w, tw3.wp);
                }
            }
        }

        inline fn difLen4Pass(buf: []u64) void {
            var i: usize = 0;
            while (i < buf.len) : (i += 4) {
                const x0 = buf[i + 0];
                const x1 = buf[i + 1];
                const x2 = buf[i + 2];
                const x3 = buf[i + 3];
                const t0 = reduce2P(x0 + x2);
                const t1 = reduce2P(x1 + x3);
                const t2 = reduce2P(x0 + TWO_P - x2);
                const t3 = mulModLazy(x1 + TWO_P - x3, IMAG, IMAG_P);
                buf[i + 0] = reduce2P(t0 + t1);
                buf[i + 1] = reduce2P(t0 + TWO_P - t1);
                buf[i + 2] = reduce2P(t2 + t3);
                buf[i + 3] = reduce2P(t2 + TWO_P - t3);
            }
        }

        inline fn ditLen4Pass(buf: []u64) void {
            var idx0: usize = 0;
            while (idx0 < buf.len) : (idx0 += 4) {
                const a0 = buf[idx0 + 0];
                const a1 = buf[idx0 + 1];
                const a2 = buf[idx0 + 2];
                const a3 = buf[idx0 + 3];
                const t0 = reduce2P(a0 + a1);
                const t1 = reduce2P(a0 + TWO_P - a1);
                const t2 = reduce2P(a2 + a3);
                const t3 = mulModLazy(a2 + TWO_P - a3, I_IMAG, I_IMAG_P);
                buf[idx0 + 0] = reduce2P(t0 + t2);
                buf[idx0 + 1] = reduce2P(t1 + t3);
                buf[idx0 + 2] = reduce2P(t0 + TWO_P - t2);
                buf[idx0 + 3] = reduce2P(t1 + TWO_P - t3);
            }
        }

        // Radix-4 Cooley-Tukey DIT butterfly: exact inverse of `difRadix4Pass` using
        // `I_IMAG = -IMAG = IMAG^(-1) mod P` (M_DIT * M_DIF = 4 * I_4) in [0, 2*P).
        inline fn ditRadix4Pass(buf: []u64, len: usize, tw: []const Twiddle) void {
            const q = len >> 2;
            var i: usize = 0;
            while (i < buf.len) : (i += len) {
                const p0 = buf[i .. i + q];
                const p1 = buf[i + q .. i + 2 * q];
                const p2 = buf[i + 2 * q .. i + 3 * q];
                const p3 = buf[i + 3 * q .. i + 4 * q];
                for (0..q) |j| {
                    const tw1 = tw[3 * j + 0];
                    const tw2 = tw[3 * j + 1];
                    const tw3 = tw[3 * j + 2];

                    const a0 = p0[j];
                    const a1 = mulModLazy(p1[j], tw2.w, tw2.wp);
                    const a2 = mulModLazy(p2[j], tw1.w, tw1.wp);
                    const a3 = mulModLazy(p3[j], tw3.w, tw3.wp);

                    const t0 = reduce2P(a0 + a1);
                    const t1 = reduce2P(a0 + TWO_P - a1);
                    const t2 = reduce2P(a2 + a3);
                    const t3 = mulModLazy(a2 + TWO_P - a3, I_IMAG, I_IMAG_P);

                    p0[j] = reduce2P(t0 + t2);
                    p1[j] = reduce2P(t1 + t3);
                    p2[j] = reduce2P(t0 + TWO_P - t2);
                    p3[j] = reduce2P(t1 + TWO_P - t3);
                }
            }
        }

        /// Gentleman-Sande (DIF) forward NTT: natural order in -> bit-reversed order out, values in [0, 2*P).
        /// Uses L1-cache-blocked tiling for all bottom stages `<= L1_TILE`.
        fn nttForwardDif(buf: []u64, tw_all: []const Twiddle, nonzero_words: usize) void {
            const n = buf.len;
            var off: usize = 0;
            var len: usize = n;
            var first_stage = true;

            const log2_n: u6 = @intCast(@ctz(n));
            if ((log2_n & 1) == 1) {
                const half = len >> 1;
                const tw = tw_all[off .. off + half];
                off += half;
                if (nonzero_words <= half) {
                    for (0..nonzero_words) |j| {
                        const u = buf[j];
                        buf[j + half] = mulModLazy(u, tw[j].w, tw[j].wp);
                    }
                } else {
                    for (0..half) |j| {
                        const u = buf[j];
                        const v = buf[j + half];
                        buf[j] = reduce2P(u + v);
                        buf[j + half] = mulModLazy(u + TWO_P - v, tw[j].w, tw[j].wp);
                    }
                }
                len = half;
                first_stage = false;
            }

            // Outer (large) stages above L1_TILE
            while (len > L1_TILE) : (len >>= 2) {
                const q = len >> 2;
                const tw = tw_all[off .. off + 3 * q];
                off += 3 * q;

                // Zero-padded first-stage shortcut: inputs beyond nonzero_words are 0 (x2 = x3 = 0).
                if (first_stage and nonzero_words <= 2 * q) {
                    const p0 = buf[0..q];
                    const p1 = buf[q .. 2 * q];
                    const p2 = buf[2 * q .. 3 * q];
                    const p3 = buf[3 * q .. 4 * q];
                    for (0..q) |j| {
                        const x0 = p0[j];
                        const x1 = p1[j];
                        const t3 = mulModLazy(x1, IMAG, IMAG_P);
                        const tw1 = tw[3 * j + 0];
                        const tw2 = tw[3 * j + 1];
                        const tw3 = tw[3 * j + 2];
                        p0[j] = reduce2P(x0 + x1);
                        p1[j] = mulModLazy(x0 + TWO_P - x1, tw2.w, tw2.wp);
                        p2[j] = mulModLazy(x0 + t3, tw1.w, tw1.wp);
                        p3[j] = mulModLazy(x0 + TWO_P - t3, tw3.w, tw3.wp);
                    }
                    first_stage = false;
                    continue;
                }
                first_stage = false;
                difRadix4Pass(buf, len, tw);
            }

            // L1-cache-resident tiled pass for all remaining stages (len <= L1_TILE)
            if (len >= 4) {
                const tile = len;
                var block: usize = 0;
                while (block < n) : (block += tile) {
                    const sub = buf[block .. block + tile];
                    var sub_off = off;
                    var sub_len = tile;
                    while (sub_len >= 16) : (sub_len >>= 2) {
                        const q = sub_len >> 2;
                        const tw = tw_all[sub_off .. sub_off + 3 * q];
                        sub_off += 3 * q;
                        difRadix4Pass(sub, sub_len, tw);
                    }
                    difLen4Pass(sub);
                }
            }
        }

        /// Run the L1-cache-resident bottom inverse stages (`4 .. tile`) on a single tile.
        inline fn ditInverseTile(sub: []u64, tw_inv: []const Twiddle, tile: usize) void {
            if (tile < 4) return;
            ditLen4Pass(sub);
            var off: usize = 0;
            var len: usize = 16;
            while (len <= tile) : (len <<= 2) {
                const q = len >> 2;
                ditRadix4Pass(sub, len, tw_inv[off .. off + 3 * q]);
                off += 3 * q;
            }
        }

        /// Run the remaining outer inverse stages (`> tile`) plus optional odd radix-2 top stage.
        fn ditInverseOuter(buf: []u64, tw_inv: []const Twiddle, tile: usize) void {
            const n = buf.len;
            const log2_n: u6 = @intCast(@ctz(n));
            const top_radix4_len: usize = if ((log2_n & 1) == 1) (n >> 1) else n;

            // Compute twiddle offset past the tile stages (`16 .. tile`)
            var off: usize = 0;
            var tlen: usize = 16;
            while (tlen <= tile) : (tlen <<= 2) {
                off += 3 * (tlen >> 2);
            }

            var len: usize = @max(@as(usize, 16), tile << 2);
            while (len <= top_radix4_len) : (len <<= 2) {
                const q = len >> 2;
                ditRadix4Pass(buf, len, tw_inv[off .. off + 3 * q]);
                off += 3 * q;
            }

            if ((log2_n & 1) == 1) {
                const half = n >> 1;
                const tw = tw_inv[off .. off + half];
                for (0..half) |j| {
                    const u = buf[j];
                    const v = mulModLazy(buf[j + half], tw[j].w, tw[j].wp);
                    buf[j] = reduce2P(u + v);
                    buf[j + half] = reduce2P(u + TWO_P - v);
                }
            }
        }

        fn loadWords(dst: []u64, src: []const Limb) void {
            for (0..src.len) |i| {
                const w = src[i];
                dst[2 * i] = @as(u32, @truncate(w));
                dst[2 * i + 1] = @as(u32, @truncate(w >> 32));
            }
            @memset(dst[2 * src.len ..], 0);
        }

        fn convolveMul(c_out: []u64, tmp: []u64, tw_scratch: []Twiddle, a: []const Limb, b: []const Limb) void {
            const n = c_out.len;
            loadWords(c_out, a);
            loadWords(tmp, b);
            buildForwardTwiddles(tw_scratch, n);
            nttForwardDif(c_out, tw_scratch, 2 * a.len);
            nttForwardDif(tmp, tw_scratch, 2 * b.len);

            // Build inverse twiddles once and fuse pointwise product + L1-resident bottom inverse tiles.
            // Trick: `montMul(x, y)` gives x*y*R^(-1) mod P, and multiplying by `inv_n_r = N^(-1)*R mod P`
            // cancels R^(-1) and applies N^(-1) in one step without entering Montgomery form.
            buildInverseTwiddles(tw_scratch, n);
            const inv_n = powMod(@intCast(n), P - 2);
            const inv_n_r = montMul(inv_n, R2); // inv_n * R mod P
            const inv_n_r_p = shoupPrecon(inv_n_r);

            const log2_n: u6 = @intCast(@ctz(n));
            const top_radix4_len: usize = if ((log2_n & 1) == 1) (n >> 1) else n;
            const tile: usize = @min(top_radix4_len, L1_TILE);

            if (tile >= 4) {
                var block: usize = 0;
                while (block < n) : (block += tile) {
                    const sub = c_out[block .. block + tile];
                    const sub_tmp = tmp[block .. block + tile];
                    for (0..tile) |j| {
                        const x = reduceP(sub[j]);
                        const y = reduceP(sub_tmp[j]);
                        sub[j] = mulModLazy(montMul(x, y), inv_n_r, inv_n_r_p);
                    }
                    ditInverseTile(sub, tw_scratch, tile);
                }
            } else {
                for (0..n) |i| {
                    const x = reduceP(c_out[i]);
                    const y = reduceP(tmp[i]);
                    c_out[i] = mulModLazy(montMul(x, y), inv_n_r, inv_n_r_p);
                }
            }
            ditInverseOuter(c_out, tw_scratch, tile);
        }

        fn convolveSqr(c_out: []u64, tw_scratch: []Twiddle, a: []const Limb) void {
            const n = c_out.len;
            loadWords(c_out, a);
            buildForwardTwiddles(tw_scratch, n);
            nttForwardDif(c_out, tw_scratch, 2 * a.len);

            buildInverseTwiddles(tw_scratch, n);
            const inv_n = powMod(@intCast(n), P - 2);
            const inv_n_r = montMul(inv_n, R2);
            const inv_n_r_p = shoupPrecon(inv_n_r);

            const log2_n: u6 = @intCast(@ctz(n));
            const top_radix4_len: usize = if ((log2_n & 1) == 1) (n >> 1) else n;
            const tile: usize = @min(top_radix4_len, L1_TILE);

            if (tile >= 4) {
                var block: usize = 0;
                while (block < n) : (block += tile) {
                    const sub = c_out[block .. block + tile];
                    for (sub) |*slot| {
                        const x = reduceP(slot.*);
                        slot.* = mulModLazy(montMul(x, x), inv_n_r, inv_n_r_p);
                    }
                    ditInverseTile(sub, tw_scratch, tile);
                }
            } else {
                for (c_out) |*slot| {
                    const x = reduceP(slot.*);
                    slot.* = mulModLazy(montMul(x, x), inv_n_r, inv_n_r_p);
                }
            }
            ditInverseOuter(c_out, tw_scratch, tile);
        }
    };
}

const F1 = PrimeField(P1, G1);
const F2 = PrimeField(P2, G2);
const INV_P1_MOD_P2_P: u64 = @intCast((@as(u128, INV_P1_MOD_P2) << 64) / P2);

// Garner (1959) CRT reconstruction from 32-bit coefficient residues (c1 mod P1, c2 mod P2)
// into 64-bit limbs `rp`: c = r1 + k*P1 where k = (r2 - r1)*P1^(-1) mod P2.
// Polynomial product of ma and mb 32-bit words has degree <= ma+mb-2 = nwords-2, so idx = nwords-1
// receives only carry propagation. Steady-state carry < P1*P2/(2^32-1) < 2^91 ensures u128 cannot overflow.
fn reconstructCrt(rp: []Limb, c1: []const u64, c2: []const u64, nwords: usize) void {
    var carry: u128 = 0;
    for (0..nwords) |idx| {
        if (idx < nwords - 1) {
            const r1 = F1.reduceP(c1[idx]);
            const r2 = F2.reduceP(c2[idx]);
            // Since 2*P2 < P1 < 3*P2, r1 mod P2 needs at most two conditional subtractions (no division).
            var r1_mod_p2 = r1;
            if (r1_mod_p2 >= 2 * P2) r1_mod_p2 -= 2 * P2;
            if (r1_mod_p2 >= P2) r1_mod_p2 -= P2;

            const diff = if (r2 >= r1_mod_p2) r2 - r1_mod_p2 else r2 + P2 - r1_mod_p2;
            const k = F2.reduceP(F2.mulModLazy(diff, INV_P1_MOD_P2, INV_P1_MOD_P2_P));
            carry += @as(u128, r1) + @as(u128, k) * P1;
        }
        const word32: u64 = @as(u32, @truncate(carry));
        carry >>= 32;
        if ((idx & 1) == 0) {
            rp[idx >> 1] = word32;
        } else {
            rp[idx >> 1] |= word32 << 32;
        }
    }
    std.debug.assert(carry == 0);
}

/// Multiplies `a * b` via 2-prime 32-bit-word NTT into `rp` (`a.len, b.len >= 1`, `rp.len == a.len + b.len`).
/// Allocates `5 * fft_len` limbs of scratch (`3 * fft_len` data + `fft_len` Twiddle pairs); inputs are
/// fully loaded before `reconstructCrt` writes `rp`, though callers follow disjoint-output MPN rules.
pub fn mulNumberTheoreticTransform(allocator: memory.Allocator, rp: []Limb, a: []const Limb, b: []const Limb) memory.Allocator.Error!void {
    std.debug.assert(a.len >= 1 and b.len >= 1);
    std.debug.assert(rp.len == a.len + b.len);
    const ma = 2 * a.len;
    const mb = 2 * b.len;
    const nwords = ma + mb;
    const fft_len = @max(@as(usize, 2), std.math.ceilPowerOfTwoAssert(usize, nwords));

    // All stages pack simultaneously into tw_scratch: total entries = fft_len - 4 < fft_len
    // for fft_len >= 8 (1 for fft_len == 2, 0 for fft_len == 4).
    const tw_limbs = fft_len * 2; // sizeof(Twiddle) == 2 * sizeof(Limb)
    const buf = try memory.allocLimbs(allocator, 3 * fft_len + tw_limbs);
    defer memory.freeLimbs(allocator, buf);

    const c1 = buf[0..fft_len];
    const c2 = buf[fft_len .. 2 * fft_len];
    const tmp = buf[2 * fft_len .. 3 * fft_len];
    const tw_scratch: []Twiddle = @as([*]Twiddle, @ptrCast(buf[3 * fft_len ..].ptr))[0..fft_len];

    F1.convolveMul(c1, tmp, tw_scratch, a, b);
    F2.convolveMul(c2, tmp, tw_scratch, a, b);
    reconstructCrt(rp, c1, c2, nwords);
}

/// Squares `a * a` via 2-prime 32-bit-word NTT into `rp` (`a.len >= 1`, `rp.len == 2 * a.len`).
/// Uses `4 * fft_len` limbs of scratch (saves one operand buffer vs `mulNtt`).
pub fn squareNumberTheoreticTransform(allocator: memory.Allocator, rp: []Limb, a: []const Limb) memory.Allocator.Error!void {
    std.debug.assert(a.len >= 1 and rp.len == 2 * a.len);
    const nwords = 4 * a.len;
    const fft_len = @max(@as(usize, 2), std.math.ceilPowerOfTwoAssert(usize, nwords));

    const tw_limbs = fft_len * 2;
    const buf = try memory.allocLimbs(allocator, 2 * fft_len + tw_limbs);
    defer memory.freeLimbs(allocator, buf);

    const c1 = buf[0..fft_len];
    const c2 = buf[fft_len .. 2 * fft_len];
    const tw_scratch: []Twiddle = @as([*]Twiddle, @ptrCast(buf[2 * fft_len ..].ptr))[0..fft_len];

    F1.convolveSqr(c1, tw_scratch, a);
    F2.convolveSqr(c2, tw_scratch, a);
    reconstructCrt(rp, c1, c2, nwords);
}

test "NTT multiplication and squaring match schoolbook" {
    const max = std.math.maxInt(Limb);

    // Verify Shoup preconditioner matches exact 128-bit division on edge values
    for ([_]u64{ 0, 1, 2, 3, P1 / 2, P1 - 2, P1 - 1 }) |w| {
        try std.testing.expectEqual(@as(u64, @intCast((@as(u128, w) << 64) / P1)), F1.shoupPrecon(w));
    }
    for ([_]u64{ 0, 1, 2, 5, P2 / 2, P2 - 2, P2 - 1 }) |w| {
        try std.testing.expectEqual(@as(u64, @intCast((@as(u128, w) << 64) / P2)), F2.shoupPrecon(w));
    }

    // Exercise both even and odd log2(fft_len) sizes, including > L1_TILE (512 -> fft 2048, 1024 -> fft 4096)
    inline for (.{ 1, 2, 3, 4, 8, 16, 32, 64, 128, 200, 512, 1024 }) |n| {
        var a: [n]Limb = undefined;
        var b: [n]Limb = undefined;
        var rp_ntt: [2 * n]Limb = undefined;
        var rp_ref: [2 * n]Limb = undefined;
        var sq_ntt: [2 * n]Limb = undefined;
        var sq_ref: [2 * n]Limb = undefined;

        for (0..n) |i| {
            a[i] = max -% (@as(Limb, i) *% 0x9e3779b97f4a7c15);
            b[i] = 0x123456789abcdef0 +% (@as(Limb, i) *% 0xbf58476d1ce4e5b9);
        }

        try mulNumberTheoreticTransform(std.testing.allocator, &rp_ntt, &a, &b);
        _ = mul_base.mulBasecase(&rp_ref, &a, &b);
        try std.testing.expectEqualSlices(Limb, &rp_ref, &rp_ntt);

        try squareNumberTheoreticTransform(std.testing.allocator, &sq_ntt, &a);
        mul_base.squareBasecase(&sq_ref, &a);
        try std.testing.expectEqualSlices(Limb, &sq_ref, &sq_ntt);
    }

    // Extreme all-0xFFFF... test
    var all_max: [64]Limb = undefined;
    @memset(&all_max, max);
    var p_ntt: [128]Limb = undefined;
    var p_ref: [128]Limb = undefined;
    try squareNumberTheoreticTransform(std.testing.allocator, &p_ntt, &all_max);
    mul_base.squareBasecase(&p_ref, &all_max);
    try std.testing.expectEqualSlices(Limb, &p_ref, &p_ntt);
}
