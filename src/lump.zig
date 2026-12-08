// SPDX-License-Identifier: MIT OR Apache-2.0
//! Idiomatic pure-Zig multi-precision arithmetic library.
//!
//! Uses explicit `std.mem.Allocator`, native Zig integer widths, and fallible
//! `Allocator.Error` returns with zero `libc` dependency and zero C symbol exports.
//!
//! ## Submodules & Conventions
//! - High-level types: `Int` (arbitrary signed integers + zero-alloc `Int.Const` views),
//!   `Rational` (canonical fractions), `Float` (limb-radix precision floats), and `Random`
//!   (non-cryptographic deterministic MT19937 / LCG PRNGs).
//! - Low-level slice engines: `limbs` (unsigned `u64` array arithmetic) and `constant_time`
//!   (side-channel-silent / constant-time arithmetic with caller-supplied scratch).
//! - Explicit allocator rule: every mutating method and `deinit` must receive the same
//!   `Allocator` used when the value acquired heap memory.
//! - Aliasing & OOM safety: high-level operations support destination/operand aliasing
//!   unless documented otherwise and preserve valid states on `error.OutOfMemory`.

const types = @import("types.zig");
const memory = @import("memory.zig");

/// 64-bit unsigned radix-$2^{64}$ digit type used across all multi-precision representations.
pub const Limb = types.Limb;
/// Arbitrary-precision signed integer (`src/zig/Int.zig`).
pub const Int = @import("zig/Int.zig").Int;
/// Arbitrary-precision canonical rational fraction (`src/zig/Rational.zig`).
pub const Rational = @import("zig/Rational.zig").Rational;
/// Arbitrary-precision limb-radix floating-point number (`src/zig/Float.zig`).
pub const Float = @import("zig/Float.zig").Float;
/// Deterministic non-cryptographic pseudo-random number generator (`src/zig/Random.zig`).
pub const Random = @import("zig/Random.zig").Random;
/// Low-level unsigned little-endian limb-slice operations (`src/zig/limbs.zig`).
pub const limbs = @import("zig/limbs.zig");
/// Side-channel-silent constant-time limb operations (`src/zig/constant_time.zig`).
pub const constant_time = @import("zig/constant_time.zig");

/// Low-level C-ABI struct types and hook allocator for explicit FFI interop.
/// Calling `mpAllocator()` in a target without `libc` links against `std.c`.
pub const c = struct {
    /// C-compatible `mpz_t` element layout (`__mpz_struct`).
    pub const MpzStruct = types.MpzStruct;
    /// C-compatible `mpq_t` element layout (`__mpq_struct`).
    pub const MpqStruct = types.MpqStruct;
    /// C-compatible `mpf_t` element layout (`__mpf_struct`).
    pub const MpfStruct = types.MpfStruct;
    /// C-compatible opaque `gmp_randstate_t` element layout (`__gmp_randstate_struct`).
    pub const RandStateStruct = types.RandStateStruct;
    /// Returns an `Allocator` backed by `mp_set_memory_functions` hooks (`fromRaw`/`toRaw` must match).
    pub const mpAllocator = memory.mpAllocator;
};

test {
    _ = @import("zig/tests.zig");
}
