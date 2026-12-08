const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const log = @import("../../util/log.zig");
const lane_qmm = @import("../qmm/lane_qmm.zig");
const gather_qmm_nax = @import("gather_qmm_nax.zig");
const verify_qmm_nax = @import("../linear/verify_qmm_nax.zig");
const device_mod = @import("../../../mlx/device.zig");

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

pub const COST_GATE_UP: u8 = 8;
pub const COST_DOWN: u8 = 16;

pub const MIN_TOKENS: c_int = 512;

pub fn asked(verify_rows: bool) u8 {
    if (verify_rows) return 0;
    const set = arms();
    return (if (set.gate_up) COST_GATE_UP else 0) | (if (set.down) COST_DOWN else 0);
}

pub const Trace = struct {
    pub const CAP = 64;
    pub const MAX_LAYER = 128;
    pub const Run = struct {
        start: u32,
        len: u32,
        count: u32 = 1,
        gate_up_asked: u128 = 0,
        gate_up: u128 = 0,
        down_asked: u128 = 0,
        down: u128 = 0,

        fn sameLayers(a: Run, b: Run) bool {
            return a.gate_up_asked == b.gate_up_asked and a.gate_up == b.gate_up and a.down_asked == b.down_asked and a.down == b.down;
        }
    };
    pub const Line = struct { text: []const u8, shown: u32, omitted: u32 };

    staged: [2]Run = undefined,
    n_staged: u8 = 0,
    runs: [CAP]Run = undefined,
    n: u8 = 0,
    lost: u32 = 0,

    pub fn note(self: *Trace, start: usize, len: usize, layer: usize, want: u8, ran: u8) void {
        if (want & (COST_GATE_UP | COST_DOWN) == 0) return;
        if (layer >= MAX_LAYER) {
            self.lost +|= 1;
            return;
        }
        const open = self.n_staged > 0 and self.staged[self.n_staged - 1].start == start and self.staged[self.n_staged - 1].len == len;
        if (!open) {
            if (self.n_staged == self.staged.len) {
                self.lost +|= 1;
                return;
            }
            self.staged[self.n_staged] = .{ .start = @intCast(start), .len = @intCast(len) };
            self.n_staged += 1;
        }
        const bit = @as(u128, 1) << @intCast(layer);
        const r = &self.staged[self.n_staged - 1];
        if (want & COST_GATE_UP != 0) r.gate_up_asked |= bit;
        if (want & COST_DOWN != 0) r.down_asked |= bit;
        if (ran & COST_GATE_UP != 0) r.gate_up |= bit;
        if (ran & COST_DOWN != 0) r.down |= bit;
    }

    pub fn stageFrom(self: *Trace, o: *const Trace) void {
        self.lost +|= o.lost;
        for (o.staged[0..o.n_staged]) |r| {
            if (self.n_staged == self.staged.len) {
                self.lost +|= 1;
                continue;
            }
            self.staged[self.n_staged] = r;
            self.n_staged += 1;
        }
    }

    pub fn commit(self: *Trace) void {
        if (self.n_staged == 0) return;
        const r = self.staged[0];
        self.staged[0] = self.staged[1];
        self.n_staged -= 1;
        if (self.n > 0) {
            const last = &self.runs[self.n - 1];
            if (last.len == r.len and last.sameLayers(r) and @as(u64, last.start) + @as(u64, last.len) * last.count == r.start) {
                last.count += 1;
                return;
            }
        }
        if (self.n == CAP) {
            self.lost +|= 1;
            return;
        }
        self.runs[self.n] = r;
        self.n += 1;
    }

    pub fn take(self: *Trace) ?Trace {
        var t = self.*;
        t.n_staged = 0;
        self.n_staged = 0;
        self.n = 0;
        self.lost = 0;
        return if (t.n == 0 and t.lost == 0) null else t;
    }

    fn layers(buf: []u8, mask: u128) []const u8 {
        var n: usize = 0;
        var i: usize = 0;
        while (i < MAX_LAYER) {
            if (mask >> @intCast(i) & 1 == 0) {
                i += 1;
                continue;
            }
            var j = i;
            while (j + 1 < MAX_LAYER and mask >> @intCast(j + 1) & 1 == 1) j += 1;
            const sep: []const u8 = if (n > 0) "," else "";
            const piece = (if (j == i) std.fmt.bufPrint(buf[n..], "{s}{d}", .{ sep, i }) else std.fmt.bufPrint(buf[n..], "{s}{d}-{d}", .{ sep, i, j })) catch {
                const dots = "...";
                const at = @min(n, buf.len - dots.len);
                @memcpy(buf[at..][0..dots.len], dots);
                return buf[0 .. at + dots.len];
            };
            n += piece.len;
            i = j + 1;
        }
        return buf[0..n];
    }

    fn item(out: []u8, r: Run) []const u8 {
        var a: [320]u8 = undefined;
        var b: [320]u8 = undefined;
        var c: [320]u8 = undefined;
        var d: [320]u8 = undefined;
        const gate_miss = r.gate_up_asked & ~r.gate_up;
        const down_miss = r.down_asked & ~r.down;
        var n: usize = (std.fmt.bufPrint(out, " | {d}+{d} x{d} gate_up=[{s}] down=[{s}]", .{ r.start, r.len, r.count, layers(&a, r.gate_up), layers(&b, r.down) }) catch return out[0..0]).len;
        if (gate_miss != 0) n += (std.fmt.bufPrint(out[n..], " gate_up_declined=[{s}]", .{layers(&c, gate_miss)}) catch return out[0..0]).len;
        if (down_miss != 0) n += (std.fmt.bufPrint(out[n..], " down_declined=[{s}]", .{layers(&d, down_miss)}) catch return out[0..0]).len;
        return out[0..n];
    }

    fn written(r: anyerror![]u8) usize {
        return if (r) |v| v.len else |_| 0;
    }

    pub fn line(self: *const Trace, out: []u8) Line {
        const reserve = 48;
        var total: u32 = 0;
        for (self.runs[0..self.n]) |r| total += r.count;
        var n: usize = (std.fmt.bufPrint(out, "[moe-int8] prefill chunks={d}", .{total}) catch return .{ .text = out[0..0], .shown = 0, .omitted = total }).len;
        var shown: u32 = 0;
        var buf: [1536]u8 = undefined;
        for (self.runs[0..self.n]) |r| {
            const text = item(&buf, r);
            if (text.len == 0 or n + text.len + reserve > out.len) break;
            @memcpy(out[n..][0..text.len], text);
            n += text.len;
            shown += r.count;
        }
        if (shown < total) n += written(std.fmt.bufPrint(out[n..], " | omitted={d}", .{total - shown}));
        if (self.lost > 0) n += written(std.fmt.bufPrint(out[n..], " | lost={d}", .{self.lost}));
        return .{ .text = out[0..n], .shown = shown, .omitted = total - shown };
    }
};

pub fn effectiveArms(model_type: []const u8, nax: bool, set: Arms) Arms {
    return if (nax and std.mem.startsWith(u8, model_type, "qwen4")) set else .{};
}

pub fn armsCode(a: Arms) u8 {
    return @as(u8, @intFromBool(a.gate_up)) | (@as(u8, @intFromBool(a.down)) << 1);
}

pub fn namespace(buf: []u8, base: ?[]const u8, a: Arms) ?[]const u8 {
    const tag = switch (armsCode(a)) {
        0 => return base,
        1 => "int8-moe-gateup-v1",
        2 => "int8-moe-down-v1",
        else => "int8-moe-all-v1",
    };
    return std.fmt.bufPrint(buf, "{s}{s}{s}", .{ base orelse "", if (base != null) "+" else "", tag }) catch base;
}

pub fn settingsKey(h: anytype, a: Arms) void {
    if (a.any()) {
        h.update("\x03int8-moe");
        h.update(&[_]u8{armsCode(a)});
    }
}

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
    return state().served[@backingInt(p)];
}

pub fn servedRows(p: Projection) u64 {
    return state().served_rows[@backingInt(p)];
}

pub fn declinedCalls(p: Projection) u64 {
    return state().declined[@backingInt(p)];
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
    rows: c_int,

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
    return .{ .vals = q[0], .scales = q[1], .rows = rows };
}

pub const Bank = struct { w: mlx.mlx_array, sc: mlx.mlx_array, bi: mlx.mlx_array };

pub fn bankFits(b: Bank, experts: c_int, k: c_int, bits: u32, group: u32) bool {
    if (b.w.ctx == null or b.sc.ctx == null or b.bi.ctx == null) return false;
    if (bits != 8 or group != 64 or k <= 0 or @rem(k, 64) != 0 or experts <= 0 or experts > MAX_EXPERTS) return false;
    if (mlx.mlx_array_dtype(b.w) != .uint32 or mlx.mlx_array_dtype(b.sc) != .bfloat16 or mlx.mlx_array_dtype(b.bi) != .bfloat16) return false;
    if (mlx.mlx_array_ndim(b.w) != 3 or mlx.mlx_array_ndim(b.sc) != 3 or mlx.mlx_array_ndim(b.bi) != 3) return false;
    const ws = mlx.getShape(b.w);
    const ss = mlx.getShape(b.sc);
    if (!std.mem.eql(c_int, ss, mlx.getShape(b.bi))) return false;
    if (ws[0] != experts or ws[1] <= 0 or @rem(ws[1], BN) != 0) return false;
    return ws[2] * 4 == k and ss[0] == ws[0] and ss[1] == ws[1] and ss[2] == @divExact(k, 64);
}

pub const SOURCES = [2][:0]const u8{ "#define MAPPED 0\n" ++ BODY, "#define MAPPED 1\n" ++ BODY };
pub const NAMES = [2][:0]const u8{ "msv_gqmm_int8", "msv_gqmm_int8_map" };
pub const INPUTS = [_][*:0]const u8{ "XQ", "XS", "W", "ST", "BT", "tiles", "tile_count", "RMAP" };
var kernels: [2]?mlx.mlx_fast_metal_kernel = .{ null, null };
var header: ?[:0]const u8 = null;

pub fn kernelHeader() ![:0]const u8 {
    if (header) |h| return h;
    const h = try std.mem.concatWithSentinel(std.heap.c_allocator, u8, &.{ try lane_qmm.prefillHeader(), HEAD }, 0);
    header = h;
    return h;
}

fn kernelFor(mapped: bool) !mlx.mlx_fast_metal_kernel {
    const at = @intFromBool(mapped);
    if (kernels[at]) |k| return k;
    const outs = [_][*:0]const u8{"Y"};
    const in_vec = mlx.mlx_vector_string_new_data(&INPUTS, INPUTS.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(NAMES[at].ptr, in_vec, out_vec, SOURCES[at].ptr, (try kernelHeader()).ptr, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    kernels[at] = k;
    return k;
}

fn launch(q: Quantized, row_map: ?mlx.mlx_array, b: Bank, idx: mlx.mlx_array, k: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const m = mlx.getShape(idx)[0];
    const e = mlx.getShape(b.w)[0];
    const n = mlx.getShape(b.w)[1];
    const t = try gather_qmm_nax.scanTiles(idx, m, e, BM, s);
    defer t.deinit();
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ m, 1, n }, 3, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, @divExact(n, BN) * 128, t.max_tiles, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", n));
    const inputs = [_]mlx.mlx_array{ q.vals, q.scales, b.w, b.sc, b.bi, t.tiles, t.count, row_map orelse idx };
    const in_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(in_vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, try kernelFor(row_map != null), in_vec, cfg, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outs, 0));
    return y;
}

const Declined = enum { not_nax, input, layout, routing };

fn decline(p: Projection, why: Declined) bool {
    state().declined[@backingInt(p)] += 1;
    const Once = struct {
        var logged: [4]bool = .{ false, false, false, false };
    };
    if (!Once.logged[@backingInt(why)]) {
        Once.logged[@backingInt(why)] = true;
        log.info("[moe] int8 expert prefill declined ({s}); the fp sorted kernels serve it\n", .{@tagName(why)});
    }
    return false;
}

fn layoutDeclined(x: mlx.mlx_array, experts: c_int, banks: []const Bank, bits: u32, group: u32) ?Declined {
    if (x.ctx == null or mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_ndim(x) < 2) return .input;
    const xs = mlx.getShape(x);
    const k = xs[xs.len - 1];
    if (k <= 0 or @rem(k, 64) != 0) return .input;
    for (banks) |b| {
        if (!bankFits(b, experts, k, bits, group)) return .layout;
        if (mlx.getShape(b.w)[1] != mlx.getShape(banks[0].w)[1]) return .layout;
    }
    return null;
}

pub fn preflight(p: Projection, x: mlx.mlx_array, experts: c_int, banks: []const Bank, bits: u32, group: u32, s: mlx.mlx_stream) bool {
    if (!verify_qmm_nax.verifyQmmNaxAvailable() or !mlx.streamIsGpu(s)) return decline(p, .not_nax);
    if (layoutDeclined(x, experts, banks, bits, group)) |why| return decline(p, why);
    return true;
}

pub fn sortedGather(q: Quantized, row_map: ?mlx.mlx_array, b: Bank, idx: mlx.mlx_array, experts: c_int, k: c_int, s: mlx.mlx_stream) !?mlx.mlx_array {
    if (!bankFits(b, experts, k, 8, 64)) return null;
    if (mlx.mlx_array_dtype(idx) != .uint32 or mlx.mlx_array_ndim(idx) != 1) return null;
    const m = mlx.getShape(idx)[0];
    if (m < 16 or q.rows <= 0) return null;
    if (row_map) |map| {
        if (map.ctx == null or mlx.mlx_array_dtype(map) != .uint32 or mlx.mlx_array_ndim(map) != 1 or mlx.getShape(map)[0] != m) return null;
    } else if (q.rows != m) return null;
    return try launch(q, row_map, b, idx, k, s);
}

fn record(p: Projection, rows: c_int, b: Bank, k: c_int) void {
    state().served[@backingInt(p)] += 1;
    state().served_rows[@backingInt(p)] += @intCast(rows);
    log.debug("[moe-int8] {s} rows={d} experts={d} n={d} k={d}\n", .{ @tagName(p), rows, mlx.getShape(b.w)[0], mlx.getShape(b.w)[1], k });
    const Once = struct {
        var logged: [2]bool = .{ false, false };
    };
    if (!Once.logged[@backingInt(p)]) {
        Once.logged[@backingInt(p)] = true;
        log.info("[moe] int8 expert prefill engaged: {s} (8-bit g64 banks, rows quantized to int8 per 64-group; LOSSY; --int8-moe)\n", .{if (p == .gate_up) "gate+up" else "down"});
    }
}

pub fn gateUp(q: Quantized, row_map: mlx.mlx_array, gate: Bank, up: Bank, idx: mlx.mlx_array, experts: c_int, k: c_int, s: mlx.mlx_stream) !?[2]mlx.mlx_array {
    const g = (try sortedGather(q, row_map, gate, idx, experts, k, s)) orelse {
        _ = decline(.gate_up, .routing);
        return null;
    };
    errdefer _ = mlx.mlx_array_free(g);
    const u = (try sortedGather(q, row_map, up, idx, experts, k, s)) orelse {
        _ = mlx.mlx_array_free(g);
        _ = decline(.gate_up, .routing);
        return null;
    };
    record(.gate_up, mlx.getShape(idx)[0], gate, k);
    return .{ g, u };
}

pub fn down(q: Quantized, b: Bank, idx: mlx.mlx_array, experts: c_int, k: c_int, s: mlx.mlx_stream) !?mlx.mlx_array {
    const y = (try sortedGather(q, null, b, idx, experts, k, s)) orelse {
        _ = decline(.down, .routing);
        return null;
    };
    record(.down, mlx.getShape(idx)[0], b, k);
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

test "int8 moe identity: off keeps the old namespace and key, each other mode is its own" {
    var bufs: [4][96]u8 = undefined;
    const modes = [_]Arms{ .{}, .{ .gate_up = true }, .{ .down = true }, .{ .gate_up = true, .down = true } };
    for ([_]?[]const u8{ null, "layout-v2", "layout-v2+int8-prefill-v1" }) |base| {
        var seen: [4]?[]const u8 = undefined;
        for (modes, &bufs, 0..) |m, *buf, i| {
            seen[i] = namespace(buf, base, m);
            try testing.expectEqualStrings(seen[i] orelse "", namespace(&bufs[i], base, m) orelse "");
        }
        try testing.expectEqual(base == null, seen[0] == null);
        if (base) |b| try testing.expectEqualStrings(b, seen[0].?);
        for (1..4) |i| for (0..i) |j| try testing.expect(!std.mem.eql(u8, seen[i].?, seen[j] orelse ""));
    }
    var keys: [4]u64 = undefined;
    var plain = std.hash.Wyhash.init(7);
    plain.update("settings");
    const off_key = plain.final();
    for (modes, &keys) |m, *k| {
        var h = std.hash.Wyhash.init(7);
        h.update("settings");
        settingsKey(&h, m);
        k.* = h.final();
    }
    try testing.expectEqual(off_key, keys[0]);
    for (1..4) |i| for (0..i) |j| try testing.expect(keys[i] != keys[j]);
}

fn tracing(widths: []const usize, layer_count: usize, want: u8, ran: u8) Trace {
    var t: Trace = .{};
    var at: usize = 0;
    for (widths) |w| {
        for (0..layer_count) |layer| t.note(at, w, layer, want, ran);
        t.commit();
        at += w;
    }
    return t;
}

test "int8 moe trace: three grouped 1024-token slots each keep their own span, layers and declines" {
    var slots: [3]Trace = .{ .{}, .{}, .{} };
    for (&slots, 0..) |*t, i| {
        for (0..40) |layer| t.note(0, 1024, layer, COST_GATE_UP | COST_DOWN, if (i == 1 and layer % 2 == 1) 0 else COST_GATE_UP | COST_DOWN);
    }
    for (&slots) |*t| {
        try testing.expectEqual(@as(u8, 1), t.n_staged);
        t.commit();
    }
    var buf: [1024]u8 = undefined;
    const first = slots[0].line(&buf);
    try testing.expectEqualStrings("[moe-int8] prefill chunks=1 | 0+1024 x1 gate_up=[0-39] down=[0-39]", first.text);
    var other: [1024]u8 = undefined;
    const second = slots[1].line(&other);
    try testing.expect(std.mem.indexOf(u8, second.text, "gate_up=[0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38] down=[0,2,4") != null);
    try testing.expect(std.mem.indexOf(u8, second.text, "gate_up_declined=[1,3,5") != null);
    try testing.expectEqualStrings(first.text, slots[2].line(&buf).text);
}

test "int8 moe trace: a forward whose evaluation failed is never committed, and the next chunk starts clean" {
    var t: Trace = .{};
    for (0..4) |layer| t.note(0, 512, layer, COST_DOWN, COST_DOWN);
    try testing.expectEqual(@as(?Trace, null), t.take());
    for (0..4) |layer| t.note(512, 1024, layer, COST_DOWN, 0);
    t.commit();
    var buf: [512]u8 = undefined;
    const got = t.take().?;
    try testing.expectEqualStrings("[moe-int8] prefill chunks=1 | 512+1024 x1 gate_up=[] down=[] down_declined=[0-3]", got.line(&buf).text);
}

test "int8 moe trace: chunk widths and offsets stay apart, only equal neighbours merge, a chunk that declined everything is kept" {
    var buf: [512]u8 = undefined;
    const widening = tracing(&.{ 512, 1024 }, 3, COST_GATE_UP, COST_GATE_UP);
    const narrowing = tracing(&.{ 1024, 512 }, 3, COST_GATE_UP, COST_GATE_UP);
    try testing.expectEqualStrings("[moe-int8] prefill chunks=2 | 0+512 x1 gate_up=[0-2] down=[] | 512+1024 x1 gate_up=[0-2] down=[]", widening.line(&buf).text);
    try testing.expectEqualStrings("[moe-int8] prefill chunks=2 | 0+1024 x1 gate_up=[0-2] down=[] | 1024+512 x1 gate_up=[0-2] down=[]", narrowing.line(&buf).text);
    const same = tracing(&.{ 512, 512, 512 }, 2, COST_DOWN, COST_DOWN);
    try testing.expectEqualStrings("[moe-int8] prefill chunks=3 | 0+512 x3 gate_up=[] down=[0-1]", same.line(&buf).text);
    const declined = tracing(&.{512}, 2, COST_GATE_UP | COST_DOWN, 0);
    try testing.expectEqualStrings("[moe-int8] prefill chunks=1 | 0+512 x1 gate_up=[] down=[] gate_up_declined=[0-1] down_declined=[0-1]", declined.line(&buf).text);
    var none: Trace = .{};
    none.note(0, 64, 3, 0, 0);
    try testing.expectEqual(@as(u8, 0), none.n_staged);
}

test "int8 moe trace: a full meter buffer reports what it left out, and a full record reports what it lost" {
    var t: Trace = .{};
    var at: usize = 0;
    for (0..64) |chunk| {
        for (0..40) |layer| t.note(at, 512, layer, COST_GATE_UP | COST_DOWN, if (chunk % 2 == 0) COST_GATE_UP else COST_DOWN);
        t.commit();
        at += 512;
    }
    try testing.expectEqual(@as(u8, 64), t.n);
    var buf: [1024]u8 = undefined;
    const got = t.line(&buf);
    try testing.expect(got.omitted > 0 and got.shown > 0);
    try testing.expectEqual(@as(u32, 64), got.shown + got.omitted);
    var want: [32]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, got.text, std.fmt.bufPrint(&want, "omitted={d}", .{got.omitted}) catch unreachable) != null);
    try testing.expect(got.text.len <= buf.len);
    for (0..3) |extra| {
        for (0..2) |layer| t.note(at + extra * 512, 512, layer, COST_DOWN, COST_DOWN);
        t.commit();
    }
    try testing.expectEqual(@as(u32, 3), t.lost);
    try testing.expect(std.mem.indexOf(u8, t.line(&buf).text, "lost=3") != null);
    const taken = t.take().?;
    try testing.expectEqual(@as(u32, 3), taken.lost);
    try testing.expectEqual(@as(?Trace, null), t.take());
}

test "int8 moe trace: a layer past the record and a staged hand-over keep their loss count" {
    var local: Trace = .{};
    local.note(0, 600, Trace.MAX_LAYER, COST_DOWN, COST_DOWN);
    local.note(0, 600, 1, COST_DOWN, COST_DOWN);
    var engine: Trace = .{};
    engine.stageFrom(&local);
    engine.commit();
    var buf: [512]u8 = undefined;
    try testing.expectEqualStrings("[moe-int8] prefill chunks=1 | 0+600 x1 gate_up=[] down=[1] | lost=1", engine.line(&buf).text);
}

test "int8 moe trace: a span below the width floor is asked and declined, a verify block is not asked" {
    setArms(.{ .down = true });
    defer setArms(.{});
    try testing.expectEqual(COST_DOWN, asked(false));
    try testing.expectEqual(@as(u8, 0), asked(true));
    var t: Trace = .{};
    for (0..2) |layer| t.note(0, 511, layer, asked(false), 0);
    t.commit();
    var buf: [512]u8 = undefined;
    try testing.expectEqualStrings("[moe-int8] prefill chunks=1 | 0+511 x1 gate_up=[] down=[] down_declined=[0-1]", t.line(&buf).text);
}

test "int8 moe trace: the chunk is committed before the tail that follows it" {
    var t: Trace = .{};
    for (0..2) |layer| t.note(0, 1024, layer, COST_DOWN, COST_DOWN);
    for (0..2) |layer| t.note(1024, 600, layer, COST_DOWN, 0);
    t.commit();
    try testing.expectEqual(@as(u8, 1), t.n_staged);
    var solo: Trace = .{};
    solo.stageFrom(&t);
    try testing.expectEqual(@as(u8, 1), solo.n_staged);
    t.commit();
    var buf: [512]u8 = undefined;
    try testing.expectEqualStrings("[moe-int8] prefill chunks=2 | 0+1024 x1 gate_up=[] down=[0-1] | 1024+600 x1 gate_up=[] down=[] down_declined=[0-1]", t.line(&buf).text);
}

test "int8 moe identity: only a qwen4 model on a NAX GPU takes the switch into its cache identity" {
    const all = Arms{ .gate_up = true, .down = true };
    try testing.expectEqual(all, effectiveArms("qwen4_moe", true, all));
    try testing.expectEqual(all, effectiveArms("qwen4_exp", true, all));
    try testing.expectEqual(Arms{}, effectiveArms("qwen4_moe", false, all));
    try testing.expectEqual(Arms{}, effectiveArms("qwen3_5_moe", true, all));
    try testing.expectEqual(Arms{}, effectiveArms("llama", true, all));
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
    var r3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r3);
    try mlx.check(mlx.mlx_reshape(&r3, rows, &[_]c_int{ m, 1, k }, 3, s));
    var wt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wt);
    try mlx.check(mlx.mlx_transpose_axes(&wt, wsel, &[_]c_int{ 0, 2, 1 }, 3, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_matmul(&out, r3, wt, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

fn maxAbs(a: []const f32) !f32 {
    var m: f32 = 0;
    for (a) |v| {
        if (!std.math.isFinite(v)) return error.NonFinite;
        m = @max(m, @abs(v));
    }
    return m;
}

fn finiteMaxDiff(a: []const f32, b: []const f32) !f32 {
    var m: f32 = 0;
    for (a, b) |x, y| {
        if (!std.math.isFinite(x) or !std.math.isFinite(y)) return error.NonFinite;
        m = @max(m, @abs(x - y));
    }
    return m;
}

fn int8Reference(x: []const f32, k: usize, out: []f32) void {
    for (0..x.len / k) |r| for (0..k / 64) |g| {
        const group = x[r * k + g * 64 ..][0..64];
        var amax: f32 = 0;
        for (group) |v| amax = @max(amax, @abs(v));
        for (group, out[r * k + g * 64 ..][0..64]) |v, *o| o.* = if (amax > 0) rintEven(v * (127.0 / amax)) * (amax / 127.0) else 0;
    };
}

fn hostArray(vals: []const f32, shape: []const c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const f = mlx.mlx_array_new_data(vals.ptr, shape.ptr, @intCast(shape.len), .float32);
    defer _ = mlx.mlx_array_free(f);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, f, .bfloat16, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

const Case = struct { tokens: c_int, experts: c_int, n: c_int, k: c_int, tail: usize, mapped: bool, seed: u64 };

fn oracleCase(c: Case, s: mlx.mlx_stream) !void {
    const a = testing.allocator;
    const bank = try oracleBank(c.experts, c.n, c.k, c.seed, s);
    defer freeBank(bank);
    const m: usize = 2 * @as(usize, @intCast(c.tokens));
    const ids = try a.alloc(u32, m);
    defer a.free(ids);
    const tok = try a.alloc(u32, m);
    defer a.free(tok);
    var prng = std.Random.DefaultPrng.init(c.seed);
    const head = m - c.tail;
    for (ids[0..head]) |*e| e.* = if (prng.random().uintLessThan(u32, 4) == 0) 1 else prng.random().uintLessThan(u32, @intCast(c.experts - 1));
    std.mem.sort(u32, ids[0..head], {}, std.sort.asc(u32));
    @memset(ids[head..], @intCast(c.experts - 1));
    for (tok, 0..) |*t, i| t.* = @intCast((i * 7 + 3) % @as(usize, @intCast(c.tokens)));
    const idx = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(m)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(idx);
    const map = mlx.mlx_array_new_data(tok.ptr, &[_]c_int{@intCast(m)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(map);

    const k: usize = @intCast(c.k);
    const x = try randomBf16(&.{ c.tokens, c.k }, c.seed + 1, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    const xt = try toF32(x, s);
    defer a.free(xt);
    @memset(xt[64..128], 0);
    const xz = try hostArray(xt, &.{ c.tokens, c.k }, s);
    defer _ = mlx.mlx_array_free(xz);
    const rows_host = if (c.mapped) xt else try a.alloc(f32, m * k);
    defer if (!c.mapped) a.free(rows_host);
    if (!c.mapped) for (tok, 0..) |t, i| @memcpy(rows_host[i * k ..][0..k], xt[@as(usize, t) * k ..][0..k]);
    const xin = if (c.mapped) xz else try hostArray(rows_host, &.{ @intCast(m), c.k }, s);
    defer if (!c.mapped) {
        _ = mlx.mlx_array_free(xin);
    };

    const q = try quantize(xin, s);
    defer q.deinit();
    const b = Bank{ .w = bank.w, .sc = bank.sc, .bi = bank.bi };
    const got = (try sortedGather(q, if (c.mapped) map else null, b, idx, c.experts, c.k, s)).?;
    defer _ = mlx.mlx_array_free(got);
    const deq = try a.alloc(f32, rows_host.len);
    defer a.free(deq);
    int8Reference(rows_host, k, deq);
    const xdeq = try hostArray(deq, &.{ @intCast(rows_host.len / k), c.k }, s);
    defer _ = mlx.mlx_array_free(xdeq);
    const ref = try productReference(xdeq, if (c.mapped) map else null, bank.deq, idx, s);
    defer _ = mlx.mlx_array_free(ref);
    const gv = try toF32(got, s);
    defer a.free(gv);
    const rv = try toF32(ref, s);
    defer a.free(rv);
    try testing.expectEqual(rv.len, gv.len);
    const tol = 0.01 * try maxAbs(rv);
    try testing.expect(try finiteMaxDiff(gv, rv) <= tol);

    const wrong_ids = try a.alloc(u32, m);
    defer a.free(wrong_ids);
    for (ids, wrong_ids) |e, *w| w.* = (e + 1) % @as(u32, @intCast(c.experts));
    const wrong_idx = mlx.mlx_array_new_data(wrong_ids.ptr, &[_]c_int{@intCast(m)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(wrong_idx);
    const wrong = try productReference(xdeq, if (c.mapped) map else null, bank.deq, wrong_idx, s);
    defer _ = mlx.mlx_array_free(wrong);
    const wv = try toF32(wrong, s);
    defer a.free(wv);
    try testing.expect(try finiteMaxDiff(gv, wv) > 4 * tol);
}

test "int8 moe gather: sorted rows against 8-bit g64 expert banks equal the int8 activation's float product, mapped and in order, duplicate token routes, a zero activation group and final runs of 1 to 64 rows" {
    if (mlx.noGpuBackend() or !device_mod.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    for ([_]bool{ true, false }) |mapped| {
        for ([_]usize{ 1, 15, 16, 17, 63, 64 }, 0..) |tail, i| {
            try oracleCase(.{ .tokens = 150, .experts = 8, .n = 128, .k = 256, .tail = tail, .mapped = mapped, .seed = 21 + i }, s);
        }
        try oracleCase(.{ .tokens = 300, .experts = 16, .n = 192, .k = 512, .tail = 33, .mapped = mapped, .seed = 40 }, s);
        try oracleCase(.{ .tokens = 64, .experts = 4, .n = 64, .k = 64, .tail = 17, .mapped = mapped, .seed = 41 }, s);
    }
}

test "int8 moe oracle: a planted NaN or Inf in either side fails the comparison" {
    const nan = std.math.nan(f32);
    try testing.expectError(error.NonFinite, finiteMaxDiff(&.{ 1, nan, 3 }, &.{ 1, 2, 3 }));
    try testing.expectError(error.NonFinite, finiteMaxDiff(&.{ 1, 2, 3 }, &.{ 1, 2, std.math.inf(f32) }));
    try testing.expectError(error.NonFinite, maxAbs(&.{ 1, nan }));
    try testing.expectEqual(@as(f32, 0.5), try finiteMaxDiff(&.{ 1, 2 }, &.{ 1, 2.5 }));
}

test "int8 moe reference: an all-zero activation group quantizes to zeros" {
    var x: [128]f32 = @splat(0);
    for (x[64..], 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) - 30;
    var out: [128]f32 = undefined;
    int8Reference(&x, 128, &out);
    for (out[0..64]) |v| try testing.expectEqual(@as(f32, 0), v);
    try testing.expect(out[127] != 0);
}

fn zeros(comptime T: type, comptime n: usize) [n]T {
    return @splat(0);
}

const Fake = struct {
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,

    fn init(experts: c_int, n: c_int, k: c_int, group: c_int) Fake {
        const w = mlx.mlx_array_new_data(&zeros(u32, 4 * 128 * 16), &[_]c_int{ experts, n, @divTrunc(k, 4) }, 3, .uint32);
        const sb = [_]c_int{ experts, n, @divTrunc(k, group) };
        return .{
            .w = w,
            .sc = mlx.mlx_array_new_data(&zeros(u16, 4 * 128 * 3), &sb, 3, .bfloat16),
            .bi = mlx.mlx_array_new_data(&zeros(u16, 4 * 128 * 3), &sb, 3, .bfloat16),
        };
    }

    fn deinit(self: Fake) void {
        for ([_]mlx.mlx_array{ self.w, self.sc, self.bi }) |a| {
            _ = mlx.mlx_array_free(a);
        }
    }

    fn bank(self: Fake) Bank {
        return .{ .w = self.w, .sc = self.sc, .bi = self.bi };
    }
};

test "int8 moe layout: an unsupported bank, activation or expert count declines before any quantizer or kernel" {
    const good = Fake.init(4, 64, 64, 64);
    defer good.deinit();
    const x = mlx.mlx_array_new_data(&zeros(u16, 16 * 64), &[_]c_int{ 16, 64 }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    const x16 = mlx.mlx_array_new_data(&zeros(u16, 16 * 64), &[_]c_int{ 16, 64 }, 2, .float16);
    defer _ = mlx.mlx_array_free(x16);
    const x96 = mlx.mlx_array_new_data(&zeros(u16, 16 * 96), &[_]c_int{ 16, 96 }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x96);
    try testing.expectEqual(@as(?Declined, null), layoutDeclined(x, 4, &.{ good.bank(), good.bank() }, 8, 64));
    try testing.expectEqual(@as(?Declined, .input), layoutDeclined(x16, 4, &.{good.bank()}, 8, 64));
    try testing.expectEqual(@as(?Declined, .input), layoutDeclined(x96, 4, &.{good.bank()}, 8, 64));
    try testing.expectEqual(@as(?Declined, .layout), layoutDeclined(x, 4, &.{good.bank()}, 4, 64));
    try testing.expectEqual(@as(?Declined, .layout), layoutDeclined(x, 4, &.{good.bank()}, 8, 32));
    try testing.expectEqual(@as(?Declined, .layout), layoutDeclined(x, 5, &.{good.bank()}, 8, 64));
    const g32 = Fake.init(4, 64, 64, 32);
    defer g32.deinit();
    try testing.expectEqual(@as(?Declined, .layout), layoutDeclined(x, 4, &.{g32.bank()}, 8, 64));
    const small = Fake.init(2, 64, 64, 64);
    defer small.deinit();
    try testing.expectEqual(@as(?Declined, .layout), layoutDeclined(x, 4, &.{ good.bank(), small.bank() }, 8, 64));
    const wide = Fake.init(4, 128, 64, 64);
    defer wide.deinit();
    try testing.expectEqual(@as(?Declined, .layout), layoutDeclined(x, 4, &.{ good.bank(), wide.bank() }, 8, 64));
    var no_scales = good.bank();
    no_scales.sc = .{ .ctx = null };
    try testing.expectEqual(@as(?Declined, .layout), layoutDeclined(x, 4, &.{no_scales}, 8, 64));
    var no_bias = good.bank();
    no_bias.bi = .{ .ctx = null };
    try testing.expectEqual(@as(?Declined, .layout), layoutDeclined(x, 4, &.{ good.bank(), no_bias }, 8, 64));
}

test "int8 moe preflight: no NAX or a CPU stream declines with zero served and the decline counted" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const good = Fake.init(4, 64, 64, 64);
    defer good.deinit();
    const x = mlx.mlx_array_new_data(&zeros(u16, 16 * 64), &[_]c_int{ 16, 64 }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    resetCounters();
    const cpu = mlx.mlx_default_cpu_stream_new();
    try testing.expect(!preflight(.gate_up, x, 4, &.{ good.bank(), good.bank() }, 8, 64, cpu));
    if (!verify_qmm_nax.verifyQmmNaxAvailable()) try testing.expect(!preflight(.down, x, 4, &.{good.bank()}, 8, 64, mlx.gpuStream()));
    try testing.expectEqual(@as(u64, 0), servedCalls(.gate_up) + servedCalls(.down));
    try testing.expect(declinedCalls(.gate_up) == 1);
}

test "int8 moe gateUp: a gate that launches and an up that declines hands back nothing and counts no engagement" {
    if (mlx.noGpuBackend() or !device_mod.naxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const gate = try oracleBank(8, 64, 64, 5, s);
    defer freeBank(gate);
    const up = try oracleBank(4, 64, 64, 6, s);
    defer freeBank(up);
    const x = try randomBf16(&.{ 32, 64 }, 7, 1.0, s);
    defer _ = mlx.mlx_array_free(x);
    const q = try quantize(x, s);
    defer q.deinit();
    var ids: [32]u32 = undefined;
    for (&ids, 0..) |*e, i| e.* = @intCast(i / 4);
    var tok: [32]u32 = undefined;
    for (&tok, 0..) |*t, i| t.* = @intCast(i);
    const idx = mlx.mlx_array_new_data(&ids, &[_]c_int{32}, 1, .uint32);
    defer _ = mlx.mlx_array_free(idx);
    const map = mlx.mlx_array_new_data(&tok, &[_]c_int{32}, 1, .uint32);
    defer _ = mlx.mlx_array_free(map);
    resetCounters();
    const got = try gateUp(q, map, .{ .w = gate.w, .sc = gate.sc, .bi = gate.bi }, .{ .w = up.w, .sc = up.sc, .bi = up.bi }, idx, 8, 64, s);
    try testing.expect(got == null);
    try testing.expectEqual(@as(u64, 0), servedCalls(.gate_up));
    try testing.expectEqual(@as(u64, 1), declinedCalls(.gate_up));
}
