// SPDX-License-Identifier: MIT OR Apache-2.0
//! C-ABI library root for `libgmp` (for the pure-Zig API without `libc` or C exports, see `src/lump.zig`).
//!
//! Exports standard GMP 6.3 global ABI symbols (`mp_bits_per_limb` and `gmp_version`)
//! under both unprefixed and `__gmp*` names, and registers every
//! subsystem's C-ABI symbols at comptime.

const std = @import("std");
pub const types = @import("types.zig");
pub const memory = @import("memory.zig");
pub const limbs = @import("limbs/limbs.zig");
pub const integer = @import("integer/integer.zig");
pub const rational = @import("rational/rational.zig");
pub const float = @import("float/float.zig");
pub const random = @import("random/random.zig");
pub const c_stdio = @import("c_stdio.zig");

/// Limb width in bits exported to C callers (`64` on all supported targets).
const bits_per_limb_val: c_int = types.LIMB_BITS;
/// GMP API compatibility version string exported as `gmp_version`.
const version_str: [*:0]const u8 = "6.3.0";

// Export global variables and every subsystem's functions under both public names
// (for direct FFI callers) and `__g*` names (matching `<gmp.h>` ABI linkage).
comptime {
    @export(&bits_per_limb_val, .{ .name = "mp_bits_per_limb" });
    @export(&bits_per_limb_val, .{ .name = "__gmp_bits_per_limb" });
    @export(&version_str, .{ .name = "gmp_version" });
    @export(&version_str, .{ .name = "__gmp_version" });
    memory.exportSymbols({});
    limbs.exportSymbols({});
    integer.exportSymbols({});
    rational.exportSymbols({});
    float.exportSymbols({});
    random.exportSymbols({});
    c_stdio.exportSymbols({});
}

// Aggregate all subsystem unit tests, fuzz tests, and branch-edge tests into `lump-tests`.
test {
    _ = types;
    _ = memory;
    _ = limbs;
    _ = integer;
    _ = rational;
    _ = float;
    _ = random;
    _ = c_stdio;
    _ = @import("fuzz_tests.zig");
    _ = @import("limbs/branch_tests.zig");
}
