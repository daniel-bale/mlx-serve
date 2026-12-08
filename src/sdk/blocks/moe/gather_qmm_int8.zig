const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const log = @import("../../util/log.zig");
const lane_qmm = @import("../qmm/lane_qmm.zig");
const gather_qmm_nax = @import("gather_qmm_nax.zig");
const verify_qmm_nax = @import("../linear/verify_qmm_nax.zig");

pub const HEAD = kernelSource("kernels/moe/gqmm_int8_head.metal");
pub const BODY = kernelSource("kernels/moe/gqmm_int8.metal");

pub const BM: c_int = 64;
const BN: c_int = 64;
const MAX_EXPERTS: c_int = 2048;

pub const Arms = struct {
    gate_up: bool = false,
    down: bool = false,

    pub fn any(self: Arms) bool {
        return self.gate_up or self.down;
    }
};

pub const Projection = enum { gate_up, down };

const State = struct {
    arms: Arms = .{},
    served: [2]u64 = .{ 0, 0 },
    served_rows: [2]u64 = .{ 0, 0 },
    declined: [2]u64 = .{ 0, 0 },
};

pub const state_shared = @import("../../util/shared.zig").Shared(State, "gqmm_int8", .{}, @This());

fn state() *State {
    return state_shared.get();
}

pub fn arms() Arms {
    return state().arms;
}

pub fn setArms(a: Arms) void {
    state().arms = a;
}

pub fn servedCalls(p: Projection) u64 {
    return state().served[@intFromEnum(p)];
}

pub fn servedRows(p: Projection) u64 {
    return state().served_rows[@intFromEnum(p)];
}

pub fn declinedCalls(p: Projection) u64 {
    return state().declined[@intFromEnum(p)];
}

pub fn resetCounters() void {
    state().served = .{ 0, 0 };
    state().served_rows = .{ 0, 0 };
    state().declined = .{ 0, 0 };
}

pub fn parseArms(value: ?[]const u8) ?Arms {
    const v = value orelse return .{ .gate_up = true, .down = true };
    var out: Arms = .{};
    var it = std.mem.tokenizeAny(u8, v, ", ");
    var seen = false;
    while (it.next()) |tok| {
        seen = true;
        if (std.mem.eql(u8, tok, "all")) {
            out = .{ .gate_up = true, .down = true };
        } else if (std.mem.eql(u8, tok, "gateup")) {
            out.gate_up = true;
        } else if (std.mem.eql(u8, tok, "down")) {
            out.down = true;
        } else return null;
    }
    return if (seen) out else null;
}

pub const Quantized = struct {
    vals: mlx.mlx_array,
    scales: mlx.mlx_array,

    pub fn deinit(self: Quantized) void {
        _ = mlx.mlx_array_free(self.vals);
        _ = mlx.mlx_array_free(self.scales);
    }
};

pub fn quantize(x: mlx.mlx_array, s: mlx.mlx_stream) !Quantized {
    const xs = mlx.getShape(x);
    const k = xs[xs.len - 1];
    var rows: c_int = 1;
    for (xs[0 .. xs.len - 1]) |d| rows *= d;
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ rows, k }, 2, s));
    var xc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xc);
    try mlx.check(mlx.mlx_contiguous(&xc, x2, false, s));
    const q = try lane_qmm.int8QuantizeRows(xc, k, 8, s);
    return .{ .vals = q[0], .scales = q[1] };
}

pub fn bankFits(w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, k: c_int, bits: u32, group: u32) bool {
    if (bits != 8 or group != 64 or bi.ctx == null) return false;
    if (mlx.mlx_array_dtype(w) != .uint32 or mlx.mlx_array_dtype(sc) != .bfloat16 or mlx.mlx_array_dtype(bi) != .bfloat16) return false;
    if (mlx.mlx_array_ndim(w) != 3 or mlx.mlx_array_ndim(sc) != 3 or mlx.mlx_array_ndim(bi) != 3) return false;
    const ws = mlx.getShape(w);
    const ss = mlx.getShape(sc);
    if (!std.mem.eql(c_int, ss, mlx.getShape(bi))) return false;
    if (ws[0] <= 0 or ws[0] > MAX_EXPERTS or @rem(ws[1], BN) != 0 or @rem(k, 64) != 0) return false;
    return ws[2] * 4 == k and ss[0] == ws[0] and ss[1] == ws[1] and ss[2] == @divExact(k, 64);
}

const KernelKey = struct { k: c_int, n: c_int, mapped: bool };
var kernels: std.AutoHashMapUnmanaged(KernelKey, mlx.mlx_fast_metal_kernel) = .{};
var header: ?[:0]const u8 = null;

fn kernelHeader() ![:0]const u8 {
    if (header) |h| return h;
    const h = try std.mem.concatWithSentinel(std.heap.c_allocator, u8, &.{ try lane_qmm.prefillHeader(), HEAD }, 0);
    header = h;
    return h;
}

fn kernelFor(key: KernelKey) !mlx.mlx_fast_metal_kernel {
    if (kernels.get(key)) |k| return k;
    const a = std.heap.c_allocator;
    const consts = try std.fmt.allocPrint(a, "#define MAPPED {d}\n  constexpr int K = {d};\n  constexpr int N = {d};\n", .{ @intFromBool(key.mapped), key.k, key.n });
    defer a.free(consts);
    const source = try std.mem.concatWithSentinel(a, u8, &.{ consts, BODY }, 0);
    defer a.free(source);
    const name = try std.fmt.allocPrintSentinel(a, "msv_gqmm_int8_k{d}_n{d}_m{d}", .{ key.k, key.n, @intFromBool(key.mapped) }, 0);
    defer a.free(name);
    const names = [_][*:0]const u8{ "XQ", "XS", "W", "ST", "BT", "tiles", "tile_count", "RMAP" };
    const outs = [_][*:0]const u8{"Y"};
    const in_vec = mlx.mlx_vector_string_new_data(&names, names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name.ptr, in_vec, out_vec, source.ptr, (try kernelHeader()).ptr, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    try kernels.put(a, key, k);
    return k;
}

fn launch(q: Quantized, row_map: ?mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, k: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const m = mlx.getShape(idx)[0];
    const e = mlx.getShape(w)[0];
    const n = mlx.getShape(w)[1];
    const t = try gather_qmm_nax.scanTiles(idx, m, e, BM, s);
    defer t.deinit();
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ m, 1, n }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(n, BN) * 128, t.max_tiles, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    const inputs = [_]mlx.mlx_array{ q.vals, q.scales, w, sc, bi, t.tiles, t.count, row_map orelse idx };
    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, try kernelFor(.{ .k = k, .n = n, .mapped = row_map != null }), in_vec, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    return y;
}

const Declined = enum { not_nax, layout, routing };

fn decline(p: Projection, why: Declined) ?mlx.mlx_array {
    state().declined[@intFromEnum(p)] += 1;
    const Once = struct {
        var logged: [3]bool = .{ false, false, false };
    };
    if (!Once.logged[@intFromEnum(why)]) {
        Once.logged[@intFromEnum(why)] = true;
        log.info("[moe] int8 expert prefill declined ({s}); the fp sorted kernels serve it\n", .{@tagName(why)});
    }
    return null;
}

pub fn sortedGather(p: Projection, q: Quantized, row_map: ?mlx.mlx_array, w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, idx: mlx.mlx_array, k: c_int, bits: u32, group: u32, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!verify_qmm_nax.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return decline(p, .not_nax);
    if (!bankFits(w, sc, bi, k, bits, group)) return decline(p, .layout);
    if (mlx.mlx_array_dtype(idx) != .uint32 or mlx.mlx_array_ndim(idx) != 1) return decline(p, .routing);
    const m = mlx.getShape(idx)[0];
    if (m < 16) return decline(p, .routing);
    if (row_map) |map| {
        if (map.ctx == null or mlx.mlx_array_dtype(map) != .uint32 or mlx.mlx_array_ndim(map) != 1 or mlx.getShape(map)[0] != m) return decline(p, .routing);
    } else if (mlx.getShape(q.vals)[0] < m) return decline(p, .routing);
    const y = try launch(q, row_map, w, sc, bi, idx, k, s);
    errdefer _ = mlx.mlx_array_free(y);
    state().served[@intFromEnum(p)] += 1;
    state().served_rows[@intFromEnum(p)] += @intCast(m);
    log.debug("[moe-int8] {s} rows={d} experts={d} n={d} k={d}\n", .{ @tagName(p), m, mlx.getShape(w)[0], mlx.getShape(w)[1], k });
    const Once = struct {
        var logged: [2]bool = .{ false, false };
    };
    if (!Once.logged[@intFromEnum(p)]) {
        Once.logged[@intFromEnum(p)] = true;
        log.info("[moe] int8 expert prefill engaged: {s} (8-bit g64 banks, rows quantized to int8 per 64-group; LOSSY; --int8-moe)\n", .{if (p == .gate_up) "gate+up" else "down"});
    }
    return y;
}

const testing = std.testing;

test "int8 moe arms: bare is both, names pick one, anything else is refused" {
    try testing.expectEqual(Arms{ .gate_up = true, .down = true }, parseArms(null).?);
    try testing.expectEqual(Arms{ .gate_up = true, .down = true }, parseArms("all").?);
    try testing.expectEqual(Arms{ .gate_up = true }, parseArms("gateup").?);
    try testing.expectEqual(Arms{ .down = true }, parseArms("down").?);
    try testing.expectEqual(Arms{ .gate_up = true, .down = true }, parseArms("gateup,down").?);
    try testing.expect(parseArms("") == null);
    try testing.expect(parseArms("up") == null);
    try testing.expect(parseArms("down,sideways") == null);
}

fn randomBf16(shape: []const c_int, seed: u64, std_dev: f32, s: mlx.mlx_stream) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_random_normal(&out, shape.ptr, shape.len, .bfloat16, 0, std_dev, key, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

fn toF32(a: mlx.mlx_array, s: mlx.mlx_stream) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, a, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const n = mlx.mlx_array_size(f);
    const out = try testing.allocator.alloc(f32, n);
    @memcpy(out, mlx.mlx_array_data_float32(f).?[0..n]);
    return out;
}

fn rintEven(x: f32) f32 {
    const f = @floor(x);
    const d = x - f;
    if (d < 0.5) return f;
    if (d > 0.5) return f + 1;
    return if (@mod(f, 2) == 0) f else f + 1;
}

test "int8 moe quantizer: codes, group scales and scaled sums equal the per-64-group rint(x * 127 / amax) reference" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const rows: c_int = 70;
    const k: c_int = 192;
    const x = try randomBf16(&.{ rows, k }, 11, 1.5, s);
    defer _ = mlx.mlx_array_free(x);
    const q = try quantize(x, s);
    defer q.deinit();
    const xf = try toF32(x, s);
    defer testing.allocator.free(xf);
    const codes = try toF32(q.vals, s);
    defer testing.allocator.free(codes);
    const sc = try toF32(q.scales, s);
    defer testing.allocator.free(sc);
    const kg: usize = @intCast(@divExact(k, 64));
    try testing.expectEqual(@as(usize, 128 * @as(usize, @intCast(k))), codes.len);
    for (0..@as(usize, @intCast(rows))) |r| {
        for (0..kg) |g| {
            const base = r * @as(usize, @intCast(k)) + g * 64;
            var amax: f32 = 0;
            for (xf[base .. base + 64]) |v| amax = @max(amax, @abs(v));
            const inv: f32 = if (amax > 0) 127.0 / amax else 0.0;
            var qsum: f32 = 0;
            for (0..64) |i| {
                const want = rintEven(xf[base + i] * inv);
                try testing.expectEqual(want, codes[base + i]);
                qsum += want;
            }
            const scale = amax / 127.0;
            try testing.expectEqual(scale, sc[r * 2 * kg + g]);
            try testing.expectApproxEqAbs(scale * qsum, sc[r * 2 * kg + kg + g], 1e-6 * @max(1.0, @abs(scale * qsum)));
        }
    }
    for (codes[@as(usize, @intCast(rows)) * @as(usize, @intCast(k)) ..]) |c| try testing.expectEqual(@as(f32, 0), c);
}

const OracleBank = struct { w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array, deq: mlx.mlx_array };

fn oracleBank(experts: c_int, n: c_int, k: c_int, seed: u64, s: mlx.mlx_stream) !OracleBank {
    const wf = try randomBf16(&.{ experts, n, k }, seed, 0.05, s);
    defer _ = mlx.mlx_array_free(wf);
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, wf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, s));
    var out: OracleBank = .{ .w = mlx.mlx_array_new(), .sc = mlx.mlx_array_new(), .bi = mlx.mlx_array_new(), .deq = mlx.mlx_array_new() };
    errdefer freeBank(out);
    try mlx.check(mlx.mlx_vector_array_get(&out.w, q, 0));
    try mlx.check(mlx.mlx_vector_array_get(&out.sc, q, 1));
    try mlx.check(mlx.mlx_vector_array_get(&out.bi, q, 2));
    var dq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dq);
    try mlx.check(mlx.mlx_dequantize(&dq, out.w, out.sc, out.bi, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, mlx.mlx_optional_dtype.none(), s));
    try mlx.check(mlx.mlx_astype(&out.deq, dq, .float32, s));
    for ([_]mlx.mlx_array{ out.w, out.sc, out.bi, out.deq }) |a| try mlx.check(mlx.mlx_array_eval(a));
    return out;
}

fn freeBank(b: OracleBank) void {
    for ([_]mlx.mlx_array{ b.w, b.sc, b.bi, b.deq }) |a| {
        _ = mlx.mlx_array_free(a);
    }
}

fn productReference(xdeq: mlx.mlx_array, row_map: ?mlx.mlx_array, deq: mlx.mlx_array, idx: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    var rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows);
    if (row_map) |map| try mlx.check(mlx.mlx_take_axis(&rows, xdeq, map, 0, s)) else try mlx.check(mlx.mlx_array_set(&rows, xdeq));
    var wsel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wsel);
    try mlx.check(mlx.mlx_take_axis(&wsel, deq, idx, 0, s));
    const m = mlx.getShape(idx)[0];
    const k = mlx.getShape(rows)[1];
    var head = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(head);
    try mlx.check(mlx.mlx_slice(&head, rows, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ m, k }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var r3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r3);
    try mlx.check(mlx.mlx_reshape(&r3, head, &[_]c_int{ m, 1, k }, 3, s));
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose_axes(&wt, wsel, &[_]c_int{ 0, 2, 1 }, 3, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_matmul(&out, r3, wt, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

fn maxAbs(a: []const f32) f32 {
    var m: f32 = 0;
    for (a) |v| m = @max(m, @abs(v));
    return m;
}

fn maxDiff(a: []const f32, b: []const f32) f32 {
    var m: f32 = 0;
    for (a, b) |x, y| m = @max(m, @abs(x - y));
    return m;
}

fn oracleCase(tokens: c_int, experts: c_int, n: c_int, k: c_int, mapped: bool, seed: u64, s: mlx.mlx_stream) !void {
    const bank = try oracleBank(experts, n, k, seed, s);
    defer freeBank(bank);
    const top: usize = 2;
    const m: c_int = tokens * @as(c_int, @intCast(top));
    const ids = try testing.allocator.alloc(u32, @intCast(m));
    defer testing.allocator.free(ids);
    const tok = try testing.allocator.alloc(u32, @intCast(m));
    defer testing.allocator.free(tok);
    const pairs = try testing.allocator.alloc(u64, @intCast(m));
    defer testing.allocator.free(pairs);
    var prng = std.Random.DefaultPrng.init(seed);
    for (pairs, 0..) |*p, i| {
        const skewed = prng.random().uintLessThan(u32, 4) == 0;
        const e: u32 = if (skewed) 1 else prng.random().uintLessThan(u32, @intCast(experts));
        p.* = (@as(u64, e) << 32) | @as(u64, @intCast(i / top));
    }
    std.mem.sort(u64, pairs, {}, std.sort.asc(u64));
    for (pairs, 0..) |p, i| {
        ids[i] = @intCast(p >> 32);
        tok[i] = @intCast(p & 0xffffffff);
    }
    const idx = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{m}, 1, .uint32);
    defer _ = mlx.mlx_array_free(idx);
    const map = mlx.mlx_array_new_data(tok.ptr, &[_]c_int{m}, 1, .uint32);
    defer _ = mlx.mlx_array_free(map);
    const x = try randomBf16(&.{ tokens, k }, seed + 1, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    var xin = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(xin);
    if (mapped) try mlx.check(mlx.mlx_array_set(&xin, x)) else try mlx.check(mlx.mlx_take_axis(&xin, x, map, 0, s));
    const q = try quantize(xin, s);
    defer q.deinit();
    const got = try launch(q, if (mapped) map else null, bank.w, bank.sc, bank.bi, idx, k, s);
    defer _ = mlx.mlx_array_free(got);
    const xdeq = try lane_qmm.int8Activation(xin, k, s);
    defer _ = mlx.mlx_array_free(xdeq);
    const ref = try productReference(xdeq, if (mapped) map else null, bank.deq, idx, s);
    defer _ = mlx.mlx_array_free(ref);
    const gv = try toF32(got, s);
    defer testing.allocator.free(gv);
    const rv = try toF32(ref, s);
    defer testing.allocator.free(rv);
    try testing.expectEqual(rv.len, gv.len);
    const tol = 0.01 * maxAbs(rv);
    try testing.expect(maxDiff(gv, rv) <= tol);

    const wrong_ids = try testing.allocator.alloc(u32, ids.len);
    defer testing.allocator.free(wrong_ids);
    for (ids, 0..) |e, i| wrong_ids[i] = (e + 1) % @as(u32, @intCast(experts));
    const wrong_idx = mlx.mlx_array_new_data(wrong_ids.ptr, &[_]c_int{m}, 1, .uint32);
    defer _ = mlx.mlx_array_free(wrong_idx);
    const wrong = try productReference(xdeq, if (mapped) map else null, bank.deq, wrong_idx, s);
    defer _ = mlx.mlx_array_free(wrong);
    const wv = try toF32(wrong, s);
    defer testing.allocator.free(wv);
    try testing.expect(maxDiff(gv, wv) > 4 * tol);
}

test "int8 moe gather: sorted rows against 8-bit g64 expert banks equal the int8 activation's float product, mapped and in order, ragged and skewed runs" {
    const device = @import("../../../mlx/device.zig");
    if (mlx.noGpuBackend() or !device.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    for ([_]bool{ true, false }) |mapped| {
        try oracleCase(97, 8, 128, 256, mapped, 21, s);
        try oracleCase(300, 16, 192, 512, mapped, 22, s);
        try oracleCase(64, 4, 64, 64, mapped, 23, s);
    }
}
