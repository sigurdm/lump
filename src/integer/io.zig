// SPDX-License-Identifier: MIT OR Apache-2.0
//! Raw word-array integer import/export serialization (`mpz_import`, `mpz_export`).
//!
//! Follows the public GNU MP manual word-array layout (`count`, `order` `+/-1`, byte `size`,
//! per-word `endian` `1`/`0`/`-1`, and top `nails` zero/ignored bits per word).
//! Note: binary FILE* `mpz_out_raw` / `mpz_inp_raw` serialization lives separately in `src/c_stdio.zig`.

const std = @import("std");
const builtin = @import("builtin");
const types = @import("../types.zig");
const memory = @import("../memory.zig");
const core = @import("core.zig");
const init_set = @import("init_set.zig");

const Limb = types.Limb;
const MpzStruct = types.MpzStruct;

/// Resolve `endian == 0` to native CPU byte order (`-1` little-endian, `1` big-endian).
fn effectiveEndian(endian: c_int) c_int {
    if (endian != 0) return endian;
    return if (builtin.cpu.arch.endian() == .little) -1 else 1;
}

/// Import non-negative integer from raw word array `op_ptr` (`mpz_import` semantics).
/// `order`: `1` = MSW-first words, `-1` = LSW-first words; `endian`: `1` = BE, `-1` = LE, `0` = host;
/// top `nails` bits of each `size`-byte word are masked off (`numb_bits = 8*size - nails`).
/// Allocates `+1` extra guard limb beyond `ceil(total_bits / 64)` so unaligned byte writes never
/// step past `dst[limb_idx + 1]`.
pub fn importBytes(
    allocator: memory.Allocator,
    rop: *MpzStruct,
    count: usize,
    order: c_int,
    size: usize,
    endian: c_int,
    nails: usize,
    op_ptr: ?*const anyopaque,
) memory.Allocator.Error!void {
    if (count == 0 or size == 0 or op_ptr == null) {
        rop._mp_size = 0;
        return;
    }

    const op: [*]const u8 = @ptrCast(op_ptr.?);
    const eff_endian = effectiveEndian(endian);
    const word_bits = std.math.mul(usize, size, 8) catch return error.OutOfMemory;
    if (nails >= word_bits) {
        rop._mp_size = 0;
        return;
    }
    const numb_bits = word_bits - nails;

    const total_bits = std.math.mul(usize, count, numb_bits) catch return error.OutOfMemory;
    const limbs_needed = std.math.add(usize, types.bitsToLimbs(total_bits), 1) catch return error.OutOfMemory;
    const dst = try core.ensureAllocation(allocator, rop, limbs_needed);
    @memset(dst[0..limbs_needed], 0);

    for (0..count) |w| {
        const word_idx = if (order == -1) w else (count - 1 - w);
        const word_off = word_idx * size;
        const word_bit_base = w * numb_bits;

        var b: usize = 0;
        while (b < size) : (b += 1) {
            const w_bit = b * 8;
            if (w_bit >= numb_bits) break;

            const byte_idx = if (eff_endian == -1) (word_off + b) else (word_off + (size - 1 - b));
            const raw_byte: u64 = op[byte_idx];
            const take = @min(@as(usize, 8), numb_bits - w_bit);
            const mask: u64 = if (take == 8) 0xff else (@as(u64, 1) << @intCast(take)) - 1;
            const val = raw_byte & mask;
            if (val == 0) continue;

            const global_bit = word_bit_base + w_bit;
            const limb_idx = global_bit / 64;
            const bit_off: u6 = @intCast(global_bit % 64);
            dst[limb_idx] |= val << bit_off;
            if (@as(usize, bit_off) + take > 64) {
                dst[limb_idx + 1] |= val >> @intCast(64 - @as(u7, bit_off));
            }
        }
    }

    core.normalize(rop, limbs_needed, false);
}

/// Export `|op|` as a raw word array (`mpz_export` semantics), ignoring sign and zeroing nail bits.
/// Writes word count to `countp` if non-null; if `rop_opt == null` and `op != 0`, allocates an
/// exact `count * size` buffer with `allocator` (when `op == 0`, sets `*countp = 0` and returns
/// `rop_opt` directly without allocating).
pub fn exportBytes(
    allocator: memory.Allocator,
    rop_opt: ?*anyopaque,
    countp: ?*usize,
    order: c_int,
    size: usize,
    endian: c_int,
    nails: usize,
    op: *const MpzStruct,
) memory.Allocator.Error!?*anyopaque {
    if (op._mp_size == 0) {
        if (countp) |cp| cp.* = 0;
        return rop_opt;
    }

    const eff_endian = effectiveEndian(endian);
    const word_bits = size * 8;
    std.debug.assert(nails < word_bits);
    const numb_bits = word_bits - nails;

    const bl = core.bitLength(op);
    const count = (bl + numb_bits - 1) / numb_bits;
    if (countp) |cp| cp.* = count;

    const total_bytes = count * size;
    const out: [*]u8 = if (rop_opt) |p| @ptrCast(p) else try memory.allocBytes(allocator, total_bytes);
    @memset(out[0..total_bytes], 0);

    const limbs = core.limbsConst(op);
    for (0..count) |w| {
        const word_idx = if (order == -1) w else (count - 1 - w);
        const word_off = word_idx * size;
        const word_bit_base = w * numb_bits;

        var b: usize = 0;
        while (b < size) : (b += 1) {
            const w_bit = b * 8;
            if (w_bit >= numb_bits) break;

            const global_bit = word_bit_base + w_bit;
            if (global_bit >= bl) break;

            const limb_idx = global_bit / 64;
            const bit_off: u6 = @intCast(global_bit % 64);
            var byte_val: u64 = limbs[limb_idx] >> bit_off;
            const take = @min(@as(usize, 8), numb_bits - w_bit);
            if (@as(usize, bit_off) + take > 64 and limb_idx + 1 < limbs.len) {
                byte_val |= limbs[limb_idx + 1] << @intCast(64 - @as(u7, bit_off));
            }
            const mask: u64 = if (take == 8) 0xff else (@as(u64, 1) << @intCast(take)) - 1;
            const byte_idx = if (eff_endian == -1) (word_off + b) else (word_off + (size - 1 - b));
            out[byte_idx] = @intCast(byte_val & mask);
        }
    }

    return out;
}

// C ABI wrappers

fn c_mpzImport(
    rop: *MpzStruct,
    count: usize,
    order: c_int,
    size: usize,
    endian: c_int,
    nails: usize,
    op_ptr: ?*const anyopaque,
) callconv(.c) void {
    importBytes(memory.mpAllocator(), rop, count, order, size, endian, nails, op_ptr) catch |e| memory.abortOnOom(e);
}

fn c_mpzExport(
    rop_opt: ?*anyopaque,
    countp: ?*usize,
    order: c_int,
    size: usize,
    endian: c_int,
    nails: usize,
    op: *const MpzStruct,
) callconv(.c) ?*anyopaque {
    return exportBytes(memory.mpAllocator(), rop_opt, countp, order, size, endian, nails, op) catch |e| memory.abortOnOom(e);
}

/// Export C ABI `mpz_import` and `mpz_export` symbols into the link unit.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpz_import", "__gmpz_import", c_mpzImport);
    types.exportDual("mpz_export", "__gmpz_export", c_mpzExport);
}

test "mpz import/export with nails and non-power-of-two word sizes" {
    const alloc = std.testing.allocator;
    const bytes = [_]u8{ 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc };
    var z: MpzStruct = undefined;
    init_set.init(&z);
    defer init_set.clear(alloc, &z);

    // 2 words of 3 bytes each, big-endian word & byte, 4 nail bits
    try importBytes(alloc, &z, 2, 1, 3, 1, 4, &bytes);
    var out_bytes: [6]u8 = undefined;
    var cnt: usize = 0;
    _ = try exportBytes(alloc, &out_bytes, &cnt, 1, 3, 1, 4, &z);
    try std.testing.expectEqual(@as(usize, 2), cnt);
    // Word 0 top 4 bits masked off (0x12 -> 0x02), word 1 top 4 bits masked off (0x78 -> 0x08)
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0x02, 0x34, 0x56, 0x08, 0x9a, 0xbc }, &out_bytes);
}
