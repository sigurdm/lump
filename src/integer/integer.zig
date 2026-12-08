// SPDX-License-Identifier: MIT OR Apache-2.0
//! Arbitrary-precision integer (`mpz_*`) subsystem aggregator.
//!
//! Groups internal representation (`core`), constructors/conversions (`init_set`),
//! signed-magnitude arithmetic (`arithmetic`), truncated/floored/ceiled division (`division`),
//! modular exponentiation and roots (`power_root`), number-theoretic functions (`number_theory`),
//! infinite two's-complement bit operations (`bitwise`), and raw word serialization (`io`).

pub const core = @import("core.zig");
pub const init_set = @import("init_set.zig");
pub const arithmetic = @import("arithmetic.zig");
pub const division = @import("division.zig");
pub const power_root = @import("power_root.zig");
pub const number_theory = @import("number_theory.zig");
pub const bitwise = @import("bitwise.zig");
pub const io = @import("io.zig");

/// Export all C ABI `mpz_*` / `__gmpz_*` symbols from submodules into the link unit.
/// Note: `core` provides internal helpers only and defines no C ABI exports.
pub fn exportSymbols(comptime _: void) void {
    init_set.exportSymbols({});
    arithmetic.exportSymbols({});
    division.exportSymbols({});
    power_root.exportSymbols({});
    number_theory.exportSymbols({});
    bitwise.exportSymbols({});
    io.exportSymbols({});
}

test {
    _ = init_set;
    _ = arithmetic;
    _ = division;
    _ = power_root;
    _ = number_theory;
    _ = bitwise;
    _ = io;
}
