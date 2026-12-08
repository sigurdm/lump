// SPDX-License-Identifier: MIT OR Apache-2.0
//! C `<stdio.h>` stream I/O and binary raw serialization (`mpz_out_raw`/`mpz_inp_raw`).
//!
//! Implements GMP's stream text and binary I/O functions over C `FILE *` streams
//! using `memory.mpAllocator()`. Standard streams (`stdin`/`stdout`) are fetched
//! via `src/c_shim.c` to insulate Zig code from platform C stdio macro differences
//! across glibc, musl, macOS, and Windows.

const std = @import("std");
const types = @import("types.zig");
const memory = @import("memory.zig");
const integer_core = @import("integer/core.zig");
const integer_init = @import("integer/init_set.zig");
const integer_arith = @import("integer/arithmetic.zig");
const integer_io = @import("integer/io.zig");
const float_init = @import("float/init_set.zig");

const MpzStruct = types.MpzStruct;
const MpqStruct = types.MpqStruct;
const MpfStruct = types.MpfStruct;

// `stdin`/`stdout` expand differently across C runtimes, so `c_shim.c` resolves them.
extern "c" fn lump_internal_stdin() *std.c.FILE;
extern "c" fn lump_internal_stdout() *std.c.FILE;
extern "c" fn fgetc(stream: *std.c.FILE) c_int;
extern "c" fn fputc(c: c_int, stream: *std.c.FILE) c_int;
extern "c" fn ungetc(c: c_int, stream: *std.c.FILE) c_int;

/// Writes `op` to `stream_opt` (or `stdout` if null) in `base` (`2..62`, `-2..-36`, or `0` -> `10`).
/// Returns bytes written, or `0` on write error.
pub fn integerWriteString(stream_opt: ?*std.c.FILE, base: c_int, op: *const MpzStruct) callconv(.c) usize {
    if (base != 0 and (base < -36 or (base > -2 and base < 2) or base > 62)) return 0;
    const stream = stream_opt orelse lump_internal_stdout();
    const allocator = memory.mpAllocator();
    const s = integer_init.formatStringAlloc(allocator, base, op) catch |err| memory.abortOnOom(err);
    defer allocator.free(s);
    if (std.c.fwrite(s.ptr, 1, s.len, stream) != s.len) return 0;
    return s.len;
}

/// Reads a base-`base_in` integer from `stream_opt` (`stdin` if null) into `rop`.
/// Skips leading whitespace (included in the returned byte count), auto-detects
/// `0x`/`0b`/`0` when `base_in == 0`, pushes back the first non-digit via `ungetc`
/// only when at least one digit/zero-prefix was consumed (matching GMP's stream
/// progression on invalid tokens), and returns total bytes consumed (`0` on EOF or invalid syntax).
pub fn integerReadString(rop: *MpzStruct, stream_opt: ?*std.c.FILE, base_in: c_int) callconv(.c) usize {
    if (base_in != 0 and (base_in < 2 or base_in > 62)) return 0;

    const stream = stream_opt orelse lump_internal_stdin();
    const eof: c_int = -1;
    var nread: usize = 0;
    var c = fgetc(stream);
    while (c != eof and float_init.isSpace(@intCast(c))) {
        nread += 1;
        c = fgetc(stream);
    }
    if (c == eof) return 0;

    const allocator = memory.mpAllocator();
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);

    if (c == '-') {
        buf.append(allocator, '-') catch |err| memory.abortOnOom(err);
        nread += 1;
        c = fgetc(stream);
    }

    var base = base_in;
    var saw_zero_prefix = false;
    if (base == 0) {
        if (c == '0') {
            saw_zero_prefix = true;
            nread += 1;
            c = fgetc(stream);
            if (c == 'x' or c == 'X') {
                nread += 1;
                base = 16;
                c = fgetc(stream);
            } else if (c == 'b' or c == 'B') {
                nread += 1;
                base = 2;
                c = fgetc(stream);
            } else {
                base = 8;
            }
        } else {
            base = 10;
        }
    }

    var saw_digit = false;
    while (c != eof) {
        const ch: u8 = @intCast(c);
        if (float_init.decodeDigit(ch, base) == null) {
            if (saw_digit or saw_zero_prefix) {
                _ = ungetc(c, stream);
            }
            break;
        }
        saw_digit = true;
        buf.append(allocator, ch) catch |err| memory.abortOnOom(err);
        nread += 1;
        c = fgetc(stream);
    }

    if (!saw_digit) {
        if (saw_zero_prefix) {
            rop._mp_size = 0;
            return nread;
        }
        return 0;
    }

    const res = integer_init.parseSlice(allocator, rop, buf.items, base) catch |err| memory.abortOnOom(err);
    if (res != .ok) return 0;
    return nread;
}

/// Writes `op` in GMP's portable binary `mpz_out_raw` format: a 4-byte big-endian
/// signed two's-complement `i32` byte count (negated when `op < 0`, `0` for zero)
/// followed by `count` big-endian magnitude bytes (`count < 2^31`). Returns `4 + count`, or `0` on I/O error.
pub fn integerWriteRaw(stream_opt: ?*std.c.FILE, op: *const MpzStruct) callconv(.c) usize {
    const stream = stream_opt orelse lump_internal_stdout();
    const allocator = memory.mpAllocator();

    const count: usize = if (op._mp_size == 0) 0 else blk: {
        const bl = integer_core.bitLength(op);
        break :blk (bl + 7) / 8;
    };
    if (count > std.math.maxInt(i32)) return 0;
    const sz_i32: i32 = if (integer_core.isNegative(op)) -@as(i32, @intCast(count)) else @as(i32, @intCast(count));
    const sz_u32: u32 = @bitCast(sz_i32);
    const hdr = [_]u8{
        @truncate(sz_u32 >> 24),
        @truncate(sz_u32 >> 16),
        @truncate(sz_u32 >> 8),
        @truncate(sz_u32),
    };
    if (std.c.fwrite(&hdr, 1, 4, stream) != 4) return 0;
    if (count == 0) return 4;

    var written_cnt: usize = 0;
    const raw_ptr = integer_io.exportBytes(allocator, null, &written_cnt, 1, 1, 1, 0, op) catch |err| memory.abortOnOom(err);
    defer if (raw_ptr) |p| memory.freeBytes(allocator, @ptrCast(p), written_cnt);

    const bytes: [*]const u8 = @ptrCast(raw_ptr.?);
    if (std.c.fwrite(bytes, 1, count, stream) != count) return 0;
    return 4 + count;
}

/// Reads a binary `mpz_out_raw` payload from `stream_opt` into `rop`.
/// Returns total bytes read (`4 + count`), or `0` on premature EOF/I/O error.
pub fn integerReadRaw(rop: *MpzStruct, stream_opt: ?*std.c.FILE) callconv(.c) usize {
    const stream = stream_opt orelse lump_internal_stdin();
    var hdr: [4]u8 = undefined;
    if (std.c.fread(&hdr, 1, 4, stream) != 4) return 0;

    const sz_u32 = (@as(u32, hdr[0]) << 24) | (@as(u32, hdr[1]) << 16) | (@as(u32, hdr[2]) << 8) | @as(u32, hdr[3]);
    const sz_i32: i32 = @bitCast(sz_u32);
    if (sz_i32 == 0) {
        rop._mp_size = 0;
        return 4;
    }

    // Widen i32 to i64 before negation so INT32_MIN cannot overflow.
    const neg = sz_i32 < 0;
    const total_bytes: usize = @intCast(if (neg) -@as(i64, sz_i32) else @as(i64, sz_i32));
    const allocator = memory.mpAllocator();

    // Read small inputs on the stack, and stream larger payloads in bounded
    // chunks so truncated untrusted headers fail cleanly without eager huge allocations.
    var stack_chunk: [4096]u8 = undefined;
    if (total_bytes <= stack_chunk.len) {
        if (std.c.fread(&stack_chunk, 1, total_bytes, stream) != total_bytes) return 0;
        integer_io.importBytes(allocator, rop, total_bytes, 1, 1, 1, 0, &stack_chunk) catch |err| memory.abortOnOom(err);
    } else {
        var data: std.ArrayList(u8) = .empty;
        defer data.deinit(allocator);
        var remaining = total_bytes;
        while (remaining > 0) {
            const want = @min(remaining, stack_chunk.len);
            if (std.c.fread(&stack_chunk, 1, want, stream) != want) return 0;
            data.appendSlice(allocator, stack_chunk[0..want]) catch |err| memory.abortOnOom(err);
            remaining -= want;
        }
        integer_io.importBytes(allocator, rop, total_bytes, 1, 1, 1, 0, data.items.ptr) catch |err| memory.abortOnOom(err);
    }

    if (neg and rop._mp_size > 0) rop._mp_size = -rop._mp_size;
    return 4 + total_bytes;
}

/// Writes `op` in `base` (`num` or `num/den`, omitting `/1` when denominator is 1).
pub fn rationalWriteString(stream_opt: ?*std.c.FILE, base: c_int, op: *const MpqStruct) callconv(.c) usize {
    const stream = stream_opt orelse lump_internal_stdout();
    const w1 = integerWriteString(stream, base, &op._mp_num);
    if (w1 == 0) return 0;
    if (integer_arith.compareU64(&op._mp_den, 1) == 0) return w1;
    if (fputc('/', stream) != '/') return 0;
    const w2 = integerWriteString(stream, base, &op._mp_den);
    if (w2 == 0) return 0;
    return w1 + 1 + w2;
}

/// Reads `"num"` or `"num/den"` from `stream_opt` into `rop` without canonicalizing
/// (matching GMP `mpq_inp_str`; sets denominator to `1` if `/` is absent).
pub fn rationalReadString(rop: *MpqStruct, stream_opt: ?*std.c.FILE, base: c_int) callconv(.c) usize {
    const stream = stream_opt orelse lump_internal_stdin();
    const n1 = integerReadString(&rop._mp_num, stream, base);
    if (n1 == 0) return 0;
    const c = fgetc(stream);
    if (c == '/') {
        const n2 = integerReadString(&rop._mp_den, stream, base);
        if (n2 == 0) return 0;
        return n1 + 1 + n2;
    }
    if (c != -1) _ = ungetc(c, stream);
    integer_init.setU64(memory.mpAllocator(), &rop._mp_den, 1) catch |err| memory.abortOnOom(err);
    return n1;
}

/// Writes `op` as `[-]0.<digits><sep><exp>` (`'e'` for `|base| <= 10`, `'@'` otherwise;
/// zero formats as `"0.e0"` or `"0.@0"`). Returns bytes written, or `0` on error.
pub fn floatWriteString(stream_opt: ?*std.c.FILE, base_in: c_int, n_digits: usize, op: *const MpfStruct) callconv(.c) usize {
    const stream = stream_opt orelse lump_internal_stdout();
    const base = if (base_in == 0) @as(c_int, 10) else base_in;
    const abs_base: u32 = @abs(base);
    if (abs_base < 2 or abs_base > 62) return 0;
    const allocator = memory.mpAllocator();

    const res = float_init.extractDigitsAlloc(allocator, base, n_digits, op) catch |err| memory.abortOnOom(err);
    defer allocator.free(res.digits);

    var written: usize = 0;
    if (res.neg) {
        if (fputc('-', stream) != '-') return 0;
        written += 1;
    }
    if (std.c.fwrite("0.", 1, 2, stream) != 2) return 0;
    written += 2;
    if (res.digits.len > 0) {
        if (std.c.fwrite(res.digits.ptr, 1, res.digits.len, stream) != res.digits.len) return 0;
        written += res.digits.len;
    }

    var exp_buf: [32]u8 = undefined;
    const sep: u8 = if (abs_base <= 10) 'e' else '@';
    const exp_str = std.fmt.bufPrint(&exp_buf, "{c}{d}", .{ sep, res.exp }) catch return 0;
    if (std.c.fwrite(exp_str.ptr, 1, exp_str.len, stream) != exp_str.len) return 0;
    written += exp_str.len;
    return written;
}

/// Reads a floating-point token (`[ - ]digits[.digits][(@|e|E)[+-]exp]`) from
/// `stream_opt` into `rop`. Negative `base_in` interprets the exponent in base `|base_in|`.
/// Unlike `mpf_set_str`, embedded whitespace terminates scanning via `ungetc`.
pub fn floatReadString(rop: *MpfStruct, stream_opt: ?*std.c.FILE, base_in: c_int) callconv(.c) usize {
    const exp_in_base = base_in < 0;
    const base_mag: u32 = @abs(base_in);
    const base: c_int = if (base_mag == 0) 10 else if (base_mag > 62) return 0 else @intCast(base_mag);
    if (base < 2 or base > 62) return 0;

    const stream = stream_opt orelse lump_internal_stdin();
    const eof: c_int = -1;
    var nread: usize = 0;
    var c = fgetc(stream);
    while (c != eof and float_init.isSpace(@intCast(c))) {
        nread += 1;
        c = fgetc(stream);
    }
    if (c == eof) return 0;

    const allocator = memory.mpAllocator();
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);

    if (c == '-') {
        buf.append(allocator, '-') catch |err| memory.abortOnOom(err);
        nread += 1;
        c = fgetc(stream);
    }

    var saw_dot = false;
    var saw_digit = false;
    while (c != eof) {
        const ch: u8 = @intCast(c);
        if (ch == '.' and !saw_dot) {
            saw_dot = true;
        } else if ((ch == '@') or (base <= 10 and (ch == 'e' or ch == 'E'))) {
            if (!saw_digit) {
                _ = ungetc(c, stream);
                return 0;
            }
            buf.append(allocator, ch) catch |err| memory.abortOnOom(err);
            nread += 1;
            c = fgetc(stream);
            if (c == '-' or c == '+') {
                buf.append(allocator, @intCast(c)) catch |err| memory.abortOnOom(err);
                nread += 1;
                c = fgetc(stream);
            }
            const exp_base: c_int = if (exp_in_base) base else 10;
            var saw_ed = false;
            while (c != eof) {
                const ech: u8 = @intCast(c);
                if (float_init.decodeDigit(ech, exp_base) == null) {
                    _ = ungetc(c, stream);
                    break;
                }
                saw_ed = true;
                buf.append(allocator, ech) catch |err| memory.abortOnOom(err);
                nread += 1;
                c = fgetc(stream);
            }
            if (!saw_ed) return 0;
            break;
        } else if (float_init.decodeDigit(ch, base) != null) {
            saw_digit = true;
        } else {
            _ = ungetc(c, stream);
            break;
        }

        buf.append(allocator, ch) catch |err| memory.abortOnOom(err);
        nread += 1;
        c = fgetc(stream);
    }

    if (!saw_digit) return 0;
    const res = float_init.parseSlice(allocator, rop, buf.items, base_in) catch |err| memory.abortOnOom(err);
    if (res != .ok) return 0;
    return nread;
}

/// Registers `mp{z,q,f}_{out,inp}_str` and `mpz_{out,inp}_raw` dual C-ABI exports.
pub fn exportSymbols(comptime _: void) void {
    types.exportDual("mpz_out_str", "__gmpz_out_str", integerWriteString);
    types.exportDual("mpz_inp_str", "__gmpz_inp_str", integerReadString);
    types.exportDual("mpz_out_raw", "__gmpz_out_raw", integerWriteRaw);
    types.exportDual("mpz_inp_raw", "__gmpz_inp_raw", integerReadRaw);

    types.exportDual("mpq_out_str", "__gmpq_out_str", rationalWriteString);
    types.exportDual("mpq_inp_str", "__gmpq_inp_str", rationalReadString);

    types.exportDual("mpf_out_str", "__gmpf_out_str", floatWriteString);
    types.exportDual("mpf_inp_str", "__gmpf_inp_str", floatReadString);
}
