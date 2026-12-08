// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-precision floating-point (`mpf_*`) subsystem aggregator.
//!
//! Combines `core` (radix-`2^64` `MpfStruct` representation and normalization),
//! `init_set` (precision management, assignments, string/float conversions), and
//! `arithmetic` (guarded-precision floating-point arithmetic, roots, rounding, comparisons).

pub const core = @import("core.zig");
pub const init_set = @import("init_set.zig");
pub const arithmetic = @import("arithmetic.zig");

/// Export all C ABI `mpf_*` / `__gmpf_*` and `mpz_set_f` symbols from submodules.
/// Note: `core` provides internal helpers only and defines no C ABI exports.
pub fn exportSymbols(comptime _: void) void {
    init_set.exportSymbols({});
    arithmetic.exportSymbols({});
}

test {
    _ = init_set;
    _ = arithmetic;
}
