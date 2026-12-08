// SPDX-License-Identifier: MIT OR Apache-2.0
//! Limb-count crossover thresholds for sub-quadratic MPN algorithms.
//!
//! All values are measured in 64-bit limbs and empirically tuned for x86-64
//! BMI2+ADX kernels. Each threshold follows the `<` / `>=` convention: sizes
//! `n < min` run the lower algorithm and sizes `n >= min` promote.
//!
//! Required invariants (enforced by assertions in `multiplication_fast.zig`):
//! - Structural minimums: `mul_karatsuba_min, square_karatsuba_min >= 4`;
//!   `mul_toom3_min, square_toom3_min >= 9`;
//!   `mul_toom4_min, square_toom4_min >= 16`;
//!   `mul_toom6_min, square_toom6_min >= 36`.
//! - Monotonicity: `karatsuba <= toom3 <= toom4 <= toom6 <= schonhage_strassen` for both `mul_*` and `square_*`.
//! - `square_karatsuba_min` (66) exceeds `mul_karatsuba_min` (30) because
//!   `squareBasecase` already halves off-diagonal products via squaring symmetry.

/// Schoolbook -> Karatsuba/Toom-22 multiplication crossover (`multiplication_fast.zig`; Karatsuba & Ofman 1962).
pub const mul_karatsuba_min: usize = 30;
/// Schoolbook -> Karatsuba/Toom-2 squaring crossover (`multiplication_fast.zig`; Karatsuba & Ofman 1962).
pub const square_karatsuba_min: usize = 66;
/// Toom-22 -> Toom-33 multiplication crossover (`multiplication_fast.zig`; Toom 1963; Bodrato 2007).
pub const mul_toom3_min: usize = 128;
/// Toom-2 -> Toom-3 squaring crossover (`multiplication_fast.zig`; Toom 1963; Bodrato 2007).
pub const square_toom3_min: usize = 96;
/// Toom-33 -> Toom-44 multiplication crossover (`multiplication_fast.zig`; Bodrato & Zanoni 2007).
pub const mul_toom4_min: usize = 384;
/// Toom-3 -> Toom-4 squaring crossover (`multiplication_fast.zig`; Bodrato & Zanoni 2007).
pub const square_toom4_min: usize = 576;
/// Toom-44 -> 11-point Toom-6h multiplication crossover (`multiplication_fast.zig`; Bodrato 2007).
pub const mul_toom6_min: usize = 768;
/// Toom-4 -> 11-point Toom-6h squaring crossover (`multiplication_fast.zig`; Bodrato 2007).
pub const square_toom6_min: usize = 768;
/// Toom-6h -> Schönhage–Strassen ring FFT multiplication crossover (`multiplication_fast.zig`/`schonhage_strassen.zig`).
pub const mul_schonhage_strassen_min: usize = 1792;
/// Toom-6h -> Schönhage–Strassen ring FFT squaring crossover (`multiplication_fast.zig`/`schonhage_strassen.zig`).
pub const square_schonhage_strassen_min: usize = 1408;

/// Knuth Algorithm D basecase -> Burnikel-Ziegler (1998) recursive division (`division.zig`/`division_divide_and_conquer.zig`).
pub const div_burnikel_ziegler_min: usize = 96;
/// Multi-block Burnikel-Ziegler -> Newton-Raphson / Barrett precomputed-reciprocal division (`division_divide_and_conquer.zig`).
pub const div_barrett_min: usize = 768;
/// Quadratic Hensel -> divide-and-conquer 2-adic exact division (`division.zig`; Jebelean 1993; Brent & Zimmermann 2010 §1.4.4).
pub const exact_div_divide_and_conquer_min: usize = 48;

/// Binary/Euclidean -> 128-bit double-word Lehmer (1938) / Möller (2008) GCD crossover (`gcd_fast.zig`).
pub const gcd_lehmer_min: usize = 3;
/// Lehmer -> 2-call recursive Schönhage/Möller (2008) Half-GCD crossover (`gcd_fast.zig`).
pub const gcd_half_min: usize = 160;

/// Quadratic -> divide-and-conquer binary power-tower base conversion (`radix_conversion_divide_and_conquer.zig`; Brent & Zimmermann 2010 §1.7).
pub const format_digits_divide_and_conquer_min: usize = 28;
/// Quadratic -> divide-and-conquer binary power-tower string parsing (`radix_conversion_divide_and_conquer.zig`; Brent & Zimmermann 2010 §1.7).
pub const parse_digits_divide_and_conquer_min: usize = 96;

/// Basecase REDC_4 -> sub-quadratic Hensel/Mulders REDC_N Montgomery reduction (`src/integer/power_root.zig`; Montgomery 1985; Brent & Zimmermann 2010 §2.4).
pub const montgomery_reduce_n_min: usize = 120;
