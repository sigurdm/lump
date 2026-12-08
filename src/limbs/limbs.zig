// SPDX-License-Identifier: MIT OR Apache-2.0
//! Low-level unsigned multi-limb arithmetic (`mpn`) subsystem.
//!
//! Represents non-negative integers in radix $B = 2^{64}$ (`Limb = u64`) with
//! little-endian limb ordering (`x[0]` is least significant, value $\sum_{i=0}^{n-1} x_i B^i$).
//! Callers manage all operand/output limb buffers; outputs must be disjoint from
//! inputs unless a routine explicitly documents safe in-place or directional overlap.
//!
//! ## Submodules
//! - Public C-ABI-facing modules: `add_sub`, `multiplication`, `shift_bit`, `division`, `square_root`,
//!   `gcd`, `radix_conversion`, and constant-time `constant_time`.
//! - Internal algorithmic/dispatch modules: `thresholds`, `kernels`, `multiplication_fast`,
//!   `number_theoretic_transform`, `schonhage_strassen`, `division_divide_and_conquer`,
//!   `gcd_fast`, and `radix_conversion_divide_and_conquer`.
//!
//! C-ABI signatures and semantics follow the public GNU MP manual.

const std = @import("std");

pub const add_sub = @import("add_sub.zig");
pub const multiplication = @import("multiplication.zig");
pub const shift_bit = @import("shift_bit.zig");
pub const division = @import("division.zig");
pub const square_root = @import("square_root.zig");
pub const gcd = @import("gcd.zig");
pub const radix_conversion = @import("radix_conversion.zig");
pub const radix_conversion_divide_and_conquer = @import("radix_conversion_divide_and_conquer.zig");
pub const constant_time = @import("constant_time.zig");
pub const thresholds = @import("thresholds.zig");
pub const number_theoretic_transform = @import("number_theoretic_transform.zig");
pub const schonhage_strassen = @import("schonhage_strassen.zig");
pub const multiplication_fast = @import("multiplication_fast.zig");
pub const division_divide_and_conquer = @import("division_divide_and_conquer.zig");
pub const gcd_fast = @import("gcd_fast.zig");
pub const kernels = @import("kernels.zig");

/// Registers all public dual-named `mpn_*` / `__gmpn_*` C-ABI symbols across the
/// 8 public MPN modules (internal engines such as `multiplication_fast` and
/// `number_theoretic_transform` are invoked internally and do not export standalone C symbols).
pub fn exportSymbols(comptime _: void) void {
    add_sub.exportSymbols({});
    multiplication.exportSymbols({});
    shift_bit.exportSymbols({});
    division.exportSymbols({});
    square_root.exportSymbols({});
    gcd.exportSymbols({});
    radix_conversion.exportSymbols({});
    constant_time.exportSymbols({});
}

test {
    _ = add_sub;
    _ = multiplication;
    _ = shift_bit;
    _ = division;
    _ = square_root;
    _ = gcd;
    _ = radix_conversion;
    _ = constant_time;
    _ = thresholds;
    _ = number_theoretic_transform;
    _ = multiplication_fast;
    _ = division_divide_and_conquer;
    _ = gcd_fast;
    _ = radix_conversion_divide_and_conquer;
    _ = kernels;
}
