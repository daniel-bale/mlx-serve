//! Parity proof for the qwen4_exp plugin: on a tiny random pack, the table's forward (prefill, decode across the QSA
//! budget, verify, a later chunk, layer and stream captures, batched rows) is bit-equal to the legacy forward the
//! engine ran (`Transformer.forwardWith` / `forwardMoeBatchedDecode`, recorded on the tapes), on the engine's slot caches and on the
//! model's own.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const model = @import("../../sdk/config/model.zig");
const sdk = @import("../../sdk/root.zig");
const engine_cache_ops = @import("../../engines/mlx/kv/cache_ops.zig");
const Trunk = @import("trunk.zig").Trunk;
const ForwardCtx = @import("../../engines/mlx/forward_ctx.zig").ForwardCtx;
const CaptureLayers = @import("../../engines/mlx/forward_ctx.zig").CaptureLayers;
const KVCache = @import("../../engines/mlx/kv/cache.zig").KVCache;
const SSMCacheEntry = @import("../../engines/mlx/ssm/entry.zig").SSMCacheEntry;
const nextSsmMemberGen = @import("../../engines/mlx/ssm/group.zig").nextSsmMemberGen;
const ssmFreeQsaState = @import("qsa/history.zig").ssmFreeQsaState;
const q4 = @import("plugin.zig");
const fwd = @import("forward.zig");
const fixture = @import("fixture.zig");
const Oracle = @import("oracle_test.zig").Oracle;

const testing = std.testing;
const Array = mlx.mlx_array;

/// A slot's engine caches: what `Slot.init` allocates for a GDN trunk.
const Caches = struct {
    kv: KVCache,
    ssm: []SSMCacheEntry,
    pos: u32 = 0,
    slot: engine_cache_ops.Slot = undefined,

    fn init(layers: u32) !Caches {
        const ssm = try testing.allocator.alloc(SSMCacheEntry, layers);
        const gen = nextSsmMemberGen();
        for (ssm) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false, .member_gen = gen };
        return .{ .kv = try KVCache.init(testing.allocator, layers), .ssm = ssm };
    }

    fn deinit(c: *Caches, xfm: *Trunk) void {
        xfm.ssmGroupDrop(c.ssm);
        for (c.ssm) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
            ssmFreeQsaState(e);
        }
        testing.allocator.free(c.ssm);
        c.kv.deinit();
    }

    fn handle(c: *Caches) abi.Handle {
        c.slot = .{ .kv = &c.kv, .ssm = c.ssm };
        return c.slot.handle();
    }
};

/// A pack on disk, loaded twice on the GPU stream: a bare trunk module and the plugin's table.
const Twin = struct {
    tmp: testing.TmpDir,
    cfg: model.ModelConfig,
    weights: model.Weights,
    xfm: Trunk,
    parsed: abi.Parsed = .{},
    m: *anyopaque,

    fn open(files: []const sdk.fixture.File) !*Twin {
        const a = testing.allocator;
        const io = testing.io;
        const t = try a.create(Twin);
        errdefer a.destroy(t);
        t.tmp = testing.tmpDir(.{});
        errdefer t.tmp.cleanup();
        for (files) |f| try t.tmp.dir.writeFile(io, .{ .sub_path = f.name, .data = f.bytes });
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = buf[0..try t.tmp.dir.realPath(io, &buf)];
        t.cfg = try model.parseConfigLegacy(io, a, dir);
        errdefer t.cfg.deinit(a);
        t.weights = try model.loadModelWeights(io, a, dir, &t.cfg, false);
        errdefer t.weights.deinit();
        model.resolveWeightPrefix(&t.cfg, &t.weights);
        t.xfm = try Trunk.init(io, a, t.cfg, &t.weights);
        errdefer t.xfm.deinit();
        t.xfm.prepare();
        const mem: sdk.fixture.MemDir = .{ .files = files };
        const pd = mem.packDir();
        try testing.expect(q4.table.parse(&pd, .of(files[0].bytes), .{}, null, false, &t.parsed).isOk());
        var why: abi.Verdict = .{};
        t.m = q4.table.load(&.{ .model_dir = .of(dir), .dir = &pd, .parsed = &t.parsed, .stream = .{ .ctx = mlx.gpuStream().ctx } }, &why) orelse {
            std.debug.print("load: {s}\n", .{why.why.slice()});
            return error.PluginLoad;
        };
        return t;
    }

    fn close(t: *Twin) void {
        q4.table.unload(t.m);
        q4.table.free_parsed(&t.parsed);
        t.xfm.deinit();
        t.weights.deinit();
        t.cfg.deinit(testing.allocator);
        t.tmp.cleanup();
        testing.allocator.destroy(t);
    }

    /// The plugin's trunk module: the engine slots it batched are dropped from its group.
    fn inner(t: *Twin) *Trunk {
        return &@as(*q4.Model, @ptrCast(@alignCast(t.m))).trunk;
    }

    fn ids(toks: []const u32) Array {
        var buf: [32]i32 = undefined;
        for (toks, 0..) |id, k| buf[k] = @intCast(id);
        return mlx.mlx_array_new_data(&buf, &[_]c_int{ 1, @intCast(toks.len) }, 2, .int32);
    }

    /// The legacy forward's logits `[S, V]` on `c`, as the engine calls it; the stream and layer 2 when asked.
    fn legacy(t: *Twin, c: *Caches, mode: abi.Mode, toks: []const u32, stream: ?*Array, layer2: ?*Array) !Array {
        const x = ids(toks);
        defer _ = mlx.mlx_array_free(x);
        var off: usize = c.pos;
        var cap_out = [_]Array{mlx.mlx_array_new()};
        defer _ = mlx.mlx_array_free(cap_out[0]);
        var cl: CaptureLayers = .{ .ids = &.{2}, .out = &cap_out };
        var ctx: ForwardCtx = .{ .cache = &c.kv, .moe_seq_offset = &off, .ssm_entries = c.ssm, .capture_hidden = null, .capture_hidden_all = stream, .capture_layers = if (layer2 != null) &cl else null, .vision_embeddings = null, .spec_verify = mode == .verify, .capture_ssm_seq = mode == .verify };
        const l = try t.xfm.forwardWith(&ctx, x);
        defer _ = mlx.mlx_array_free(l);
        if (layer2) |dst| _ = mlx.mlx_array_set(dst, cap_out[0]);
        c.pos += @intCast(toks.len);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&o, l, &[_]c_int{ @intCast(toks.len), -1 }, 2, mlx.gpuStream()));
        return o;
    }

    /// The table's logits `[S, V]`: on the engine's caches `c`, or (null) the model's own slot 0.
    fn plugin(t: *Twin, c: ?*Caches, pos: u32, mode: abi.Mode, toks: []const u32, out: *abi.ForwardOut, capture: bool) !Array {
        const h = [_]abi.Handle{if (c) |cc| cc.handle() else null};
        const v = q4.table.forward(t.m, &.{
            .mode = mode,
            .logits = .all_rows,
            .want_hidden = capture,
            .rows = @intCast(toks.len),
            .tokens = .of(toks),
            .positions = .of(&.{pos}),
            .caches = if (c != null) .of(&h) else .{},
            .cache_ops = if (c != null) &engine_cache_ops.ops else null,
            .capture_layers = if (capture) .of(&.{2}) else .{},
        }, out);
        if (!v.isOk()) {
            std.debug.print("forward: {s}\n", .{v.why.slice()});
            return error.PluginForward;
        }
        if (c) |cc| cc.pos += @intCast(toks.len);
        return .{ .ctx = out.logits.ctx };
    }
};

const Step = struct { mode: abi.Mode, ids: []const u32, capture: bool = false };

/// Prefill below the QSA budget, decodes across it, a verify block, a later chunk past it.
const steps = [_]Step{
    .{ .mode = .prefill, .ids = &.{ 3, 17, 42, 9, 7, 25, 1 }, .capture = true },
    .{ .mode = .decode, .ids = &.{8} },
    .{ .mode = .decode, .ids = &.{55} },
    .{ .mode = .verify, .ids = &.{ 5, 61, 20 } },
    .{ .mode = .decode, .ids = &.{12} },
    .{ .mode = .prefill, .ids = &.{ 4, 33, 7, 40, 90, 101, 2, 64, 77 }, .capture = true },
    .{ .mode = .decode, .ids = &.{2} },
    .{ .mode = .verify, .ids = &.{ 6, 70 } },
};

fn expectSteps(precision: fixture.Precision, own: bool, oracle: *Oracle) !void {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.files(arena.allocator(), 5, precision));
    defer t.close();
    const layers = t.cfg.num_hidden_layers;
    var lc = try Caches.init(layers);
    defer lc.deinit(&t.xfm);
    var pc = try Caches.init(layers);
    defer pc.deinit(t.inner());
    for (steps, 0..) |st, k| {
        errdefer std.debug.print("qwen4_exp proof: step {d} ({s})\n", .{ k, @tagName(st.mode) });
        var stream = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(stream);
        var layer2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(layer2);
        const pos = lc.pos;
        const want = try t.legacy(&lc, st.mode, st.ids, if (st.capture) &stream else null, if (st.capture) &layer2 else null);
        defer _ = mlx.mlx_array_free(want);
        var captured = [_]abi.Array{.{}};
        var out: abi.ForwardOut = .{ .captured = &captured };
        const got = try t.plugin(if (own) null else &pc, pos, st.mode, st.ids, &out, st.capture);
        defer _ = mlx.mlx_array_free(got);
        try oracle.check(got, want, false);
        if (st.capture) {
            const hs: Array = .{ .ctx = out.hidden.ctx };
            defer _ = mlx.mlx_array_free(hs);
            const l2: Array = .{ .ctx = captured[0].ctx };
            defer _ = mlx.mlx_array_free(l2);
            try oracle.check(hs, stream, false);
            try oracle.check(l2, layer2, false);
        }
    }
    try oracle.close();
}

// Bar: dense Qwen4 (no PLE table, a dense MLP) loads and serves every step bit-equal to the bare trunk, finite.
test "qwen4_exp plugin: dense Qwen4 loads with no n-gram table and every step equals the bare trunk bit for bit" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    for ([_]fixture.Precision{ .bf16, .q4 }) |precision| {
        const t = try Twin.open(try fixture.filesWith(arena.allocator(), 7, precision, .{ .dense = true }));
        defer t.close();
        try testing.expect(t.inner().qwen4.?.table == null and t.cfg.ple_layer_idx == -1);
        for (t.inner().moe_layers) |*lw| try testing.expect(lw.mlp == .dense and lw.ple == null);
        var lc = try Caches.init(t.cfg.num_hidden_layers);
        defer lc.deinit(&t.xfm);
        var pc = try Caches.init(t.cfg.num_hidden_layers);
        defer pc.deinit(t.inner());
        for (steps) |st| {
            const pos = lc.pos;
            const want = try t.legacy(&lc, st.mode, st.ids, null, null);
            defer _ = mlx.mlx_array_free(want);
            var out: abi.ForwardOut = .{};
            const got = try t.plugin(&pc, pos, st.mode, st.ids, &out, false);
            defer _ = mlx.mlx_array_free(got);
            try ops.expectBitEqual(got, want);
            try testing.expect(try relErr(got, want) == 0);
        }
    }
}

// Bar: a config that names no PLE layer beside shards that carry one is refused at load, never served PLE-less.
test "qwen4_exp plugin: PLE weights in a pack whose config names no PLE layer are refused by name" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const fs = try fixture.files(arena.allocator(), 9, .bf16);
    var stripped = fs[0..2].*;
    stripped[0].bytes = try std.mem.replaceOwned(u8, arena.allocator(), fs[0].bytes, "\"ple_layer_ids\":[3],", "");
    try testing.expect(stripped[0].bytes.len < fs[0].bytes.len);
    try testing.expectError(error.Qwen4PleNotInstalled, Twin.open(&stripped));
}

/// Least cosine between `got` and `want` rows of `v` logits.
fn minRowCos(got: Array, want: []const f32, v: usize) !f32 {
    const g = try @import("../../sdk/testing/parity.zig").qwen4ReadF32(testing.allocator, got, mlx.gpuStream());
    defer testing.allocator.free(g);
    try testing.expectEqual(want.len, g.len);
    var worst: f32 = 1;
    var r: usize = 0;
    while (r < want.len) : (r += v) {
        var dot: f64 = 0;
        var gg: f64 = 0;
        var ww: f64 = 0;
        for (g[r..][0..v], want[r..][0..v]) |x, y| {
            dot += x * y;
            gg += x * x;
            ww += y * y;
        }
        worst = @min(worst, @as(f32, @floatCast(dot / @sqrt(gg * ww))));
    }
    return worst;
}

// Bar: an mlx-vlm dense Qwen4 pack (unmarked zero-centered norms, no PLE) served by the table tracks transformers'
// logits at cos 0.995 per row (the family oracle's bar), f32 streams, over a full prefill and a decode past the QSA budget.
test "qwen4 dense fixture: an mlx-vlm dense Qwen4 pack matches transformers (QWEN4_DENSE_MODEL, QWEN4_DENSE_FIXTURE)" {
    const env = @import("../../env.zig");
    const model_dir = env.span(.QWEN4_DENSE_MODEL) orelse return error.SkipZigTest;
    const fixture_path = env.span(.QWEN4_DENSE_FIXTURE) orelse return error.SkipZigTest;
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var dir = try std.Io.Dir.cwd().openDir(io, model_dir, .{});
    defer dir.close(io);
    var files: [2]sdk.fixture.File = undefined;
    for (&files, [_][]const u8{ "config.json", "model.safetensors" }) |*f, name| f.* = .{ .name = name, .bytes = try dir.readFileAlloc(io, name, arena.allocator(), .limited(1 << 30)) };
    const t = try Twin.open(&files);
    defer t.close();
    try testing.expectEqual(model.Qwen4NormConvention.delta, t.cfg.qwen4_norm_convention.?);
    t.inner().qwen4_stream_f32 = true;

    var fx = try model.loadWeightsSingleFile(a, fixture_path);
    defer fx.deinit();
    const read = @import("../../sdk/testing/parity.zig").qwen4ReadF32;
    const s = mlx.gpuStream();
    const ids_arr = fx.get("input_ids") orelse return error.MissingFixtureTensor;
    try mlx.check(mlx.mlx_array_eval(ids_arr));
    const ids_i = mlx.mlx_array_data_int32(ids_arr) orelse return error.Unreadable;
    const T: usize = mlx.mlx_array_size(ids_arr);
    const ids = try arena.allocator().alloc(u32, T);
    for (ids, ids_i[0..T]) |*d, x| d.* = @intCast(x);
    const v: usize = t.cfg.vocab_size;
    const full = try read(a, fx.get("logits_full") orelse return error.MissingFixtureTensor, s);
    defer a.free(full);
    const dec = try read(a, fx.get("logits_decode") orelse return error.MissingFixtureTensor, s);
    defer a.free(dec);
    const t_pre = T - dec.len / v;

    var worst: f32 = 1;
    {
        var c = try Caches.init(t.cfg.num_hidden_layers);
        defer c.deinit(t.inner());
        var out: abi.ForwardOut = .{};
        const got = try t.plugin(&c, 0, .prefill, ids, &out, false);
        defer _ = mlx.mlx_array_free(got);
        worst = @min(worst, try minRowCos(got, full, v));
    }
    {
        var c = try Caches.init(t.cfg.num_hidden_layers);
        defer c.deinit(t.inner());
        var out: abi.ForwardOut = .{};
        const pre = try t.plugin(&c, 0, .prefill, ids[0..t_pre], &out, false);
        _ = mlx.mlx_array_free(pre);
        for (t_pre..T) |k| {
            var o: abi.ForwardOut = .{};
            const got = try t.plugin(&c, @intCast(k), .decode, ids[k..][0..1], &o, false);
            defer _ = mlx.mlx_array_free(got);
            worst = @min(worst, try minRowCos(got, dec[(k - t_pre) * v ..][0..v], v));
        }
    }
    std.debug.print("[qwen4 dense fixture] min row cos {d:.6} over {d} prefill + {d} decode rows\n", .{ worst, T, T - t_pre });
    try testing.expect(worst > 0.995);
}

test "qwen4_exp plugin: bf16 pack, every step on the engine's slot caches equals the legacy forward bit for bit" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var oracle = try Oracle.open("proof-bf16");
    try expectSteps(.bf16, false, &oracle);
}

test "qwen4_exp plugin: 4-bit pack, every step on the engine's slot caches equals the legacy forward bit for bit" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var oracle = try Oracle.open("proof-q4");
    try expectSteps(.q4, false, &oracle);
}

test "qwen4_exp plugin: on the model's own slot state every step equals the legacy forward bit for bit" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var oracle = try Oracle.open("proof-q4-own");
    try expectSteps(.q4, true, &oracle);
}

test "qwen4_exp plugin: batched rows equal the legacy batched GDN tick per slot, and a cold group steps serially" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.files(arena.allocator(), 9, .q4));
    defer t.close();
    var oracle = try Oracle.open("proof-batched");
    const layers = t.cfg.num_hidden_layers;
    var lc: [2]Caches = .{ try Caches.init(layers), try Caches.init(layers) };
    defer for (&lc) |*c| c.deinit(&t.xfm);
    var pc: [2]Caches = .{ try Caches.init(layers), try Caches.init(layers) };
    defer for (&pc) |*c| c.deinit(t.inner());
    const prompts = [_][]const u32{ &.{ 3, 17, 42, 9, 7, 25, 1, 50, 60, 70 }, &.{ 11, 4, 99 } };
    for (prompts, 0..) |p, i| {
        const want = try t.legacy(&lc[i], .prefill, p, null, null);
        _ = mlx.mlx_array_free(want);
        var out: abi.ForwardOut = .{};
        const got = try t.plugin(&pc[i], 0, .prefill, p, &out, false);
        _ = mlx.mlx_array_free(got);
    }
    const ticks = [_][2]u32{ .{ 8, 21 }, .{ 55, 3 }, .{ 13, 88 } };
    for (ticks) |toks| {
        var lctx: [2]ForwardCtx = undefined;
        var lptr: [2]*ForwardCtx = undefined;
        var offs: [2]usize = undefined;
        const pos = [_]u32{ lc[0].pos, lc[1].pos };
        for (0..2) |i| {
            offs[i] = pos[i];
            lctx[i] = .{ .cache = &lc[i].kv, .moe_seq_offset = &offs[i], .ssm_entries = lc[i].ssm, .capture_hidden = null, .vision_embeddings = null };
            lptr[i] = &lctx[i];
        }
        // Both slots' recurrent state is live: the engine's gate takes the batched tick, not the serial fallback.
        try testing.expect(t.xfm.batchedGdnReady(&lptr));
        const want = try t.xfm.forwardMoeBatchedDecode(&toks, &lptr, &pos, null);
        defer {
            for (want) |w| _ = mlx.mlx_array_free(w);
            testing.allocator.free(want);
        }
        const h = [_]abi.Handle{ pc[0].handle(), pc[1].handle() };
        var out: abi.ForwardOut = .{};
        try testing.expect(q4.table.forward(t.m, &.{ .mode = .batched_rows, .rows = 1, .tokens = .of(&toks), .positions = .of(&pos), .caches = .of(&h), .cache_ops = &engine_cache_ops.ops }, &out).isOk());
        const got: Array = .{ .ctx = out.logits.ctx };
        defer _ = mlx.mlx_array_free(got);
        for (want, 0..) |w, i| {
            var row = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(row);
            try mlx.check(mlx.mlx_slice(&row, got, &[_]c_int{ @intCast(i), 0 }, 2, &[_]c_int{ @intCast(i + 1), @intCast(t.cfg.vocab_size) }, 2, &[_]c_int{ 1, 1 }, 2, mlx.gpuStream()));
            var w2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(w2);
            try mlx.check(mlx.mlx_reshape(&w2, w, &[_]c_int{ 1, -1 }, 2, mlx.gpuStream()));
            try oracle.check(row, w2, false);
        }
        for (0..2) |i| {
            lc[i].pos += 1;
            pc[i].pos += 1;
        }
    }
    try oracle.close();
}

test "qwen4_exp plugin: a position that does not follow the slot's state is refused by name" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.files(arena.allocator(), 3, .bf16));
    defer t.close();
    var out: abi.ForwardOut = .{};
    const l = try t.plugin(null, 0, .prefill, &.{ 1, 2, 3 }, &out, false);
    _ = mlx.mlx_array_free(l);
    var bad: abi.ForwardOut = .{};
    const v = q4.table.forward(t.m, &.{ .mode = .decode, .rows = 1, .tokens = .of(&.{4}), .positions = .of(&.{5}) }, &bad);
    try testing.expect(!v.isOk() and bad.logits.ctx == null);
}

/// The routed experts' output of layer 0 on `x` (shared expert skipped), evaluated.
fn routedOut(t: *Trunk, x: Array) !Array {
    const y = try t.moeMLP2WithRouter(x, x, &t.moe_layers[0].mlp.moe, null, true);
    try mlx.check(mlx.mlx_array_eval(y));
    return y;
}

/// `x * k` in `x`'s dtype, evaluated.
fn scaled(x: Array, k: f32) !Array {
    const s = mlx.gpuStream();
    const kk = mlx.mlx_array_new_float(k);
    defer _ = mlx.mlx_array_free(kk);
    var kd = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kd);
    try mlx.check(mlx.mlx_astype(&kd, kk, mlx.mlx_array_dtype(x), s));
    var y = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_multiply(&y, x, kd, s));
    try mlx.check(mlx.mlx_array_eval(y));
    return y;
}

test "qwen4_exp plugin: a per-expert scale of 2 doubles the routed experts exactly, at decode, verify and prefill widths" {
    // ModelOpt packs carry each expert's up x down weight_scale_2 as `mlp.switch_mlp.expert_scale`, on the routing
    // weight; dropping it decodes garbage. Doubling every routing weight doubles the routed sum bit for bit.
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    for ([_]fixture.Precision{ .bf16, .q4 }) |prec| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const t = try Twin.open(try fixture.filesWith(arena.allocator(), 61, prec, .{ .expert_scale = 2.0 }));
        defer t.close();
        // The plugin's own load binds the scale on every layer.
        for (t.inner().moe_layers) |*lw| try testing.expect(lw.mlp.moe.per_expert_scale != null);
        const mw = &t.xfm.moe_layers[0].mlp.moe;
        const bound = mw.*;
        var prng = std.Random.DefaultPrng.init(0x5CA1E);
        for ([_]c_int{ 1, 3, 9 }) |rows| {
            const x = try randRows(prng.random(), rows);
            defer _ = mlx.mlx_array_free(x);
            const with = try routedOut(&t.xfm, x);
            defer _ = mlx.mlx_array_free(with);
            mw.per_expert_scale = null;
            const without = routedOut(&t.xfm, x);
            mw.* = bound;
            const plain = try without;
            defer _ = mlx.mlx_array_free(plain);
            const want = try scaled(plain, 2.0);
            defer _ = mlx.mlx_array_free(want);
            try ops.expectBitEqual(with, want);
        }
        // A grouped verify's joined rows equal each row's own MoE with the scale bound.
        var inputs: [2]Array = undefined;
        for (&inputs) |*in| in.* = try randRows(prng.random(), 3);
        defer for (inputs) |in| {
            _ = mlx.mlx_array_free(in);
        };
        const rows = try t.xfm.moeVerifyRows(&inputs, mw);
        defer {
            for (rows) |r| _ = mlx.mlx_array_free(r);
            testing.allocator.free(rows);
        }
        for (inputs, rows) |in, got| {
            const solo = try t.xfm.moeMLP(in, mw);
            defer _ = mlx.mlx_array_free(solo);
            try mlx.check(mlx.mlx_array_eval(got));
            try mlx.check(mlx.mlx_array_eval(solo));
            try ops.expectBitEqual(got, solo);
        }
    }
}

test "qwen4_exp plugin: a per-expert gate scale equals the gate projection scaled by it" {
    // ModelOpt's gate weight_scale_2 (`gate_proj.expert_scale`) multiplies the gate before the SiLU; on a bf16 bank a
    // scale of 2 is the bank times 2, exactly. Prompt widths: both sides take the sorted path.
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.filesWith(arena.allocator(), 63, .bf16, .{ .gate_expert_scale = 2.0 }));
    defer t.close();
    for (t.inner().moe_layers) |*lw| try testing.expect(lw.mlp.moe.gate_expert_scale.ctx != null);
    const mw = &t.xfm.moe_layers[0].mlp.moe;
    const bound = mw.*;
    const doubled = try scaled(mw.switch_gate_w, 2.0);
    defer _ = mlx.mlx_array_free(doubled);
    var prng = std.Random.DefaultPrng.init(0x6A7E);
    for ([_]c_int{ 1, 3, 9 }) |rows| {
        const x = try randRows(prng.random(), rows);
        defer _ = mlx.mlx_array_free(x);
        const with = try routedOut(&t.xfm, x);
        defer _ = mlx.mlx_array_free(with);
        mw.gate_expert_scale = .{ .ctx = null };
        mw.switch_gate_w = doubled;
        const folded = routedOut(&t.xfm, x);
        mw.* = bound;
        const want = try folded;
        defer _ = mlx.mlx_array_free(want);
        if (rows == 1) try testing.expect(try relErr(with, want) < 1e-2) else try ops.expectBitEqual(with, want);
    }
}

/// `rows` random bf16 hidden rows `[1, rows, 64]`.
fn randRows(r: std.Random, rows: c_int) !Array {
    var buf: [9 * 64]f32 = undefined;
    for (buf[0..@intCast(rows * 64)]) |*v| v.* = r.floatNorm(f32) * 0.5;
    const xf = mlx.mlx_array_new_data(&buf, &[_]c_int{ 1, rows, 64 }, 3, .float32);
    defer _ = mlx.mlx_array_free(xf);
    var x = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&x, xf, .bfloat16, mlx.gpuStream()));
    return x;
}

/// Columns `[lo, lo + n)` of a `[in, out]` weight.
fn cols(w: Array, lo: c_int, n: c_int) !Array {
    const sh = mlx.getShape(w);
    var out = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&out, w, &[_]c_int{ 0, lo }, 2, &[_]c_int{ sh[0], lo + n }, 2, &[_]c_int{ 1, 1 }, 2, mlx.gpuStream()));
    return out;
}

/// A fresh recurrent entry.
fn freshEntry() SSMCacheEntry {
    return .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
}

fn freeEntry(e: *SSMCacheEntry) void {
    _ = mlx.mlx_array_free(e.conv_state);
    _ = mlx.mlx_array_free(e.ssm_state);
    ssmFreeQsaState(e);
}

/// `|got - want|` over `|want|`, in f32.
fn relErr(got: Array, want: Array) !f32 {
    const read = @import("../../sdk/testing/parity.zig").qwen4ReadF32;
    const a = try read(testing.allocator, got, mlx.gpuStream());
    defer testing.allocator.free(a);
    const b = try read(testing.allocator, want, mlx.gpuStream());
    defer testing.allocator.free(b);
    var err: f64 = 0;
    var ref: f64 = 0;
    for (a, b) |x, y| {
        try testing.expect(std.math.isFinite(x));
        err += (x - y) * (x - y);
        ref += y * y;
    }
    return @floatCast(@sqrt(err / @max(ref, 1e-30)));
}

test "qwen4_exp plugin: a GDN layer with the combined in_proj_qkvz/in_proj_ba projections equals the separate ones" {
    // The binder takes `linear_attn.in_proj_qkvz` (qwen3_next's interleaved layout) whenever a pack ships it.
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.files(arena.allocator(), 71, .bf16));
    defer t.close();
    const la = &t.xfm.moe_layers[0].attn.linear;
    try testing.expect(la.qkv_s.ctx == null and la.in.w.ctx == null); // bf16: [in, out], no joined rows
    const cfg = &t.xfm.config;
    const hk: c_int = @intCast(cfg.linear_num_key_heads);
    const dk: c_int = @intCast(cfg.linear_key_head_dim);
    const dv: c_int = @intCast(cfg.linear_value_head_dim);
    const vph: c_int = @divExact(@as(c_int, @intCast(cfg.linear_num_value_heads)), hk);
    const key_dim = hk * dk;
    // Per key head: [q, k, v, z] and [b, a].
    var qkvz_parts: std.ArrayList(Array) = .empty;
    defer {
        for (qkvz_parts.items) |p| _ = mlx.mlx_array_free(p);
        qkvz_parts.deinit(testing.allocator);
    }
    var ba_parts: std.ArrayList(Array) = .empty;
    defer {
        for (ba_parts.items) |p| _ = mlx.mlx_array_free(p);
        ba_parts.deinit(testing.allocator);
    }
    var g: c_int = 0;
    while (g < hk) : (g += 1) {
        try qkvz_parts.append(testing.allocator, try cols(la.qkv_w, g * dk, dk));
        try qkvz_parts.append(testing.allocator, try cols(la.qkv_w, key_dim + g * dk, dk));
        try qkvz_parts.append(testing.allocator, try cols(la.qkv_w, 2 * key_dim + g * vph * dv, vph * dv));
        try qkvz_parts.append(testing.allocator, try cols(la.z_w, g * vph * dv, vph * dv));
        try ba_parts.append(testing.allocator, try cols(la.b_w, g * vph, vph));
        try ba_parts.append(testing.allocator, try cols(la.a_w, g * vph, vph));
    }
    const qkvz = try @import("../../mlx/array.zig").concatAxis1(mlx.gpuStream(), qkvz_parts.items);
    defer _ = mlx.mlx_array_free(qkvz);
    const ba = try @import("../../mlx/array.zig").concatAxis1(mlx.gpuStream(), ba_parts.items);
    defer _ = mlx.mlx_array_free(ba);
    var comb = la.*;
    comb.combined_proj = true;
    comb.qkv_w = qkvz;
    comb.b_w = ba;
    comb.z_w = .{ .ctx = null };
    comb.a_w = .{ .ctx = null };

    var e_sep = freshEntry();
    defer freeEntry(&e_sep);
    var e_comb = freshEntry();
    defer freeEntry(&e_comb);
    var prng = std.Random.DefaultPrng.init(0xC0B);
    for ([_]c_int{ 5, 1, 3 }, [_]bool{ true, false, false }) |rows, prefill| {
        var buf: [5 * 64]f32 = undefined;
        for (buf[0..@intCast(rows * 64)]) |*v| v.* = prng.random().floatNorm(f32) * 0.5;
        const xf = mlx.mlx_array_new_data(&buf, &[_]c_int{ 1, rows, 64 }, 3, .float32);
        defer _ = mlx.mlx_array_free(xf);
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_astype(&x, xf, .bfloat16, mlx.gpuStream()));
        const want = try t.xfm.gatedDeltaNet(x, la, &e_sep, 0, 1, rows, prefill);
        defer _ = mlx.mlx_array_free(want);
        const got = try t.xfm.gatedDeltaNet(x, &comb, &e_comb, 0, 1, rows, prefill);
        defer _ = mlx.mlx_array_free(got);
        try testing.expect(try relErr(got, want) < 1e-2);
        try testing.expect(try relErr(e_comb.ssm_state, e_sep.ssm_state) < 1e-2);
    }
}

test "qwen4_exp plugin: a GDN projection op that fails returns MlxError and frees only the arrays it made" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.files(arena.allocator(), 71, .bf16));
    defer t.close();
    const la = &t.xfm.moe_layers[0].attn.linear;
    var prng = std.Random.DefaultPrng.init(0xFA17);
    const x = try randRows(prng.random(), 3);
    defer _ = mlx.mlx_array_free(x);

    var e = freshEntry();
    defer freeEntry(&e);
    _ = mlx.mlx_array_free(try t.xfm.gatedDeltaNet(x, la, &e, 0, 1, 3, true));

    const before = mlx.op_count.load(.monotonic);
    const proj = try t.xfm.gdnProjGpu(x, la);
    for ([_]Array{ proj.qkv, proj.z, try t.xfm.qmatmul(x, la.a_w, la.a_s, la.a_b), try t.xfm.qmatmul(x, la.b_w, la.b_s, la.b_b) }) |a| _ = mlx.mlx_array_free(a);
    const proj_ops = mlx.op_count.load(.monotonic) - before;
    try testing.expect(proj_ops > 1);

    var k: u64 = 1;
    while (k <= proj_ops) : (k += 1) {
        mlx.fault.arm(k);
        const r = t.xfm.gatedDeltaNet(x, la, &e, 0, 1, 3, true);
        mlx.fault.disarm();
        try testing.expect(mlx.fault.didFire());
        try testing.expectError(error.MlxError, r);
    }
}

test "qwen4_exp plugin: DFlash next_layer_mix capture fills every slot including the last layer" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const files = try fixture.files(arena.allocator(), 73, .bf16);
    var t = try Twin.open(files);
    defer t.close();

    const toks = [_]u32{ 3, 17, 42, 9 };
    const n_layers = t.xfm.config.num_hidden_layers;
    const hidden: c_int = @intCast(t.xfm.config.hidden_size);
    const hc: c_int = @intCast(t.xfm.config.hc_count);
    const cap_ids = [_]u32{ 0, n_layers - 2, n_layers - 1 };

    // Bound DFlash (`row_exact = true`): every requested slot (including the last layer) is filled
    // with single-stream `[1, S, hidden]` (`pre.mixed` of layer `cid + 1`, or `qwen4_mixer` for last).
    var cap_bound: [cap_ids.len]abi.Array = @splat(.{});
    var out_bound: abi.ForwardOut = .{ .captured = &cap_bound };
    var c_bound = try Caches.init(n_layers);
    defer c_bound.deinit(&t.xfm);
    const h_bound = [_]abi.Handle{c_bound.handle()};
    const vb = q4.table.forward(t.m, &.{
        .mode = .prefill,
        .row_exact = true,
        .logits = .none,
        .rows = toks.len,
        .tokens = .of(&toks),
        .positions = .of(&.{0}),
        .caches = .of(&h_bound),
        .cache_ops = &engine_cache_ops.ops,
        .capture_layers = .of(&cap_ids),
    }, &out_bound);
    try testing.expect(vb.isOk());
    defer if (out_bound.hidden.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = out_bound.hidden.ctx });
    };
    defer for (cap_bound) |h| if (h.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = h.ctx });
    };
    for (cap_bound) |h| {
        try testing.expect(h.ctx != null);
        const arr: Array = .{ .ctx = h.ctx };
        try testing.expectEqualSlices(c_int, &.{ 1, toks.len, hidden }, mlx.getShape(arr));
    }
    // Last layer's next_layer_mix capture equals the final `qwen4_mixer` output bit for bit.
    try testing.expect(out_bound.hidden.ctx != null);
    try testing.expectEqual(@as(f32, 0.0), try relErr(.{ .ctx = cap_bound[cap_ids.len - 1].ctx }, .{ .ctx = out_bound.hidden.ctx }));

    // Unbound (`row_exact = false`): preserves the 4-stream `[1, S, hc * hidden]` capture.
    var cap_raw: [1]abi.Array = .{.{}};
    var out_raw: abi.ForwardOut = .{ .captured = &cap_raw };
    var c_raw = try Caches.init(n_layers);
    defer c_raw.deinit(&t.xfm);
    const h_raw = [_]abi.Handle{c_raw.handle()};
    const vr = q4.table.forward(t.m, &.{
        .mode = .prefill,
        .row_exact = false,
        .logits = .last_row,
        .rows = toks.len,
        .tokens = .of(&toks),
        .positions = .of(&.{0}),
        .caches = .of(&h_raw),
        .cache_ops = &engine_cache_ops.ops,
        .capture_layers = .of(&.{2}),
    }, &out_raw);
    try testing.expect(vr.isOk());
    defer if (out_raw.logits.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = out_raw.logits.ctx });
    };
    defer if (cap_raw[0].ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = cap_raw[0].ctx });
    };
    try testing.expect(cap_raw[0].ctx != null);
    try testing.expectEqualSlices(c_int, &.{ 1, toks.len, hc * hidden }, mlx.getShape(.{ .ctx = cap_raw[0].ctx }));

    // Capturing prefill with logits kept (`.all_rows`) vs dropped (`.none`): every captured slot matches bit for bit.
    var cap_with_logits: [cap_ids.len]abi.Array = @splat(.{});
    var out_with_logits: abi.ForwardOut = .{ .captured = &cap_with_logits };
    var c_with = try Caches.init(n_layers);
    defer c_with.deinit(&t.xfm);
    const h_with = [_]abi.Handle{c_with.handle()};
    const vw = q4.table.forward(t.m, &.{
        .mode = .prefill,
        .row_exact = true,
        .logits = .all_rows,
        .rows = toks.len,
        .tokens = .of(&toks),
        .positions = .of(&.{0}),
        .caches = .of(&h_with),
        .cache_ops = &engine_cache_ops.ops,
        .capture_layers = .of(&cap_ids),
    }, &out_with_logits);
    try testing.expect(vw.isOk());
    defer if (out_with_logits.logits.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = out_with_logits.logits.ctx });
    };
    defer for (cap_with_logits) |h| if (h.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = h.ctx });
    };
    for (cap_bound, cap_with_logits) |a_drop, a_keep| {
        try testing.expect(a_keep.ctx != null);
        try testing.expectEqual(@as(f32, 0.0), try relErr(.{ .ctx = a_drop.ctx }, .{ .ctx = a_keep.ctx }));
    }
}

const gqmm_int8 = @import("../../sdk/blocks/moe/gather_qmm_int8.zig");
const verify_qmm_nax = @import("../../sdk/blocks/linear/verify_qmm_nax.zig");
const moe_verify = @import("../../sdk/blocks/moe/verify_kernels.zig");

fn hostF32(a: Array) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, a, .float32, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(f));
    const out = try testing.allocator.alloc(f32, mlx.mlx_array_size(f));
    @memcpy(out, mlx.mlx_array_data_float32(f).?[0..out.len]);
    return out;
}

fn dequantHost(w: Array, sc: Array, bi: Array, bits: c_int, gs: c_int) ![]f32 {
    var dq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dq);
    try mlx.check(mlx.mlx_dequantize(&dq, w, sc, bi, mlx.mlx_optional_int.some(gs), mlx.mlx_optional_int.some(bits), "affine", .{}, mlx.mlx_optional_dtype.none(), mlx.gpuStream()));
    return hostF32(dq);
}

const Bank8 = struct { w: Array, sc: Array, bi: Array };

fn freeBank8(b: Bank8) void {
    for ([_]Array{ b.w, b.sc, b.bi }) |a| _ = mlx.mlx_array_free(a);
}

fn randomBf16(shape: []const c_int, seed: u64, std_dev: f32) !Array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, seed));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_random_normal(&out, shape.ptr, shape.len, .bfloat16, 0, std_dev, key, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

fn bank8(experts: c_int, n: c_int, k: c_int, seed: u64) !Bank8 {
    const s = mlx.gpuStream();
    const wf = try randomBf16(&.{ experts, n, k }, seed, 0.1);
    defer _ = mlx.mlx_array_free(wf);
    var q = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(q);
    try mlx.check(mlx.mlx_quantize(&q, wf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(8), "affine", .{}, s));
    const b: Bank8 = .{ .w = mlx.mlx_array_new(), .sc = mlx.mlx_array_new(), .bi = mlx.mlx_array_new() };
    errdefer freeBank8(b);
    var parts = [_]Array{ b.w, b.sc, b.bi };
    for (&parts, 0..) |*part, i| {
        try mlx.check(mlx.mlx_vector_array_get(part, q, i));
        try mlx.check(mlx.mlx_array_eval(part.*));
    }
    return .{ .w = parts[0], .sc = parts[1], .bi = parts[2] };
}

fn routedReference(a: std.mem.Allocator, x: []const f32, inds: []const f32, scores: []const f32, gw: []const f32, uw: []const f32, dw: []const f32, gate_scale: ?[]const f32, stride: usize, tokens: usize, topk: usize, hidden: usize, inter: usize) ![]f64 {
    const kept = (tokens + stride - 1) / stride;
    const out = try a.alloc(f64, kept * hidden);
    errdefer a.free(out);
    @memset(out, 0);
    const act = try a.alloc(f64, inter);
    defer a.free(act);
    for (0..kept) |row| {
        const t = row * stride;
        for (0..topk) |j| {
            const e: usize = @intFromFloat(inds[t * topk + j]);
            for (0..inter) |n| {
                var g: f64 = 0;
                var u: f64 = 0;
                for (0..hidden) |d| {
                    g += @as(f64, x[t * hidden + d]) * gw[(e * inter + n) * hidden + d];
                    u += @as(f64, x[t * hidden + d]) * uw[(e * inter + n) * hidden + d];
                }
                if (gate_scale) |gs| g *= gs[e];
                act[n] = g / (1 + @exp(-g)) * u;
            }
            for (0..hidden) |h| {
                var y: f64 = 0;
                for (0..inter) |n| y += act[n] * dw[(e * hidden + h) * inter + n];
                out[row * hidden + h] += scores[t * topk + j] * y;
            }
        }
    }
    return out;
}

fn relRmsRows(got: []const f32, want: []const f64, stride: usize, hidden: usize) f64 {
    var num: f64 = 0;
    var den: f64 = 0;
    for (0..want.len / hidden) |row| for (0..hidden) |h| {
        const g = got[row * stride * hidden + h];
        const w = want[row * hidden + h];
        num += (g - w) * (g - w);
        den += w * w;
    };
    return @sqrt(num / den);
}

const MoeControl = enum { supported, four_bit_banks, gate_scale };
const MoeDims = struct { hidden: usize, inter: usize, experts: usize, topk: usize, stride: usize, fused: bool };

fn fusedReduceServes(tokens: usize, topk: usize, hidden: usize) !bool {
    const s = mlx.gpuStream();
    const rows: c_int = @intCast(tokens * topk);
    const zero = mlx.mlx_array_new_float(0);
    defer _ = mlx.mlx_array_free(zero);
    var down = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(down);
    try mlx.check(mlx.mlx_full(&down, &[_]c_int{ rows, @intCast(hidden) }, 2, zero, .bfloat16, s));
    var inverse = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inverse);
    try mlx.check(mlx.mlx_arange(&inverse, 0, @floatFromInt(rows), 1, .uint32, s));
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_full(&scores, &[_]c_int{ 1, @intCast(tokens), @intCast(topk) }, 3, zero, .bfloat16, s));
    const reduced = (try moe_verify.moePrefillExpertReduce(s, down, inverse, scores)) orelse return false;
    _ = mlx.mlx_array_free(reduced);
    return true;
}

fn composedCase(dims: MoeDims, control: MoeControl) !void {
    const nax = verify_qmm_nax.verifyQmmNaxAvailable();
    const tokens = 512;
    const modes = [_]gqmm_int8.Arms{ .{}, .{ .gate_up = true }, .{ .down = true }, .{ .gate_up = true, .down = true } };
    try testing.expectEqual(dims.fused, try fusedReduceServes(tokens, dims.topk, dims.hidden));
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.filesWith(arena.allocator(), 77, .q4, .{ .gate_expert_scale = if (control == .gate_scale) 1.5 else null }));
    defer t.close();
    const mw = &t.xfm.moe_layers[0].mlp.moe;
    const bound = mw.*;
    defer mw.* = bound;
    const cfg_bound = .{ t.xfm.config.num_experts, t.xfm.config.num_experts_per_tok };
    defer {
        t.xfm.config.num_experts = cfg_bound[0];
        t.xfm.config.num_experts_per_tok = cfg_bound[1];
    }
    const e: c_int = @intCast(dims.experts);
    const hidden: c_int = @intCast(dims.hidden);
    const inter: c_int = @intCast(dims.inter);
    var swapped: [3]Bank8 = undefined;
    var have: usize = 0;
    defer for (swapped[0..have]) |b| freeBank8(b);
    var router: ?Array = null;
    defer if (router) |r| {
        _ = mlx.mlx_array_free(r);
    };
    const bits: c_int = if (control == .four_bit_banks) 4 else 8;
    const gs: c_int = if (control == .four_bit_banks) 32 else 64;
    const n_inter: usize = if (control == .four_bit_banks) 32 else dims.inter;
    if (control != .four_bit_banks) {
        for (&swapped, 0..) |*b, i| {
            b.* = try bank8(e, if (i == 2) hidden else inter, if (i == 2) inter else hidden, 0x7001 + i);
            have += 1;
        }
        mw.switch_gate_w = swapped[0].w;
        mw.switch_gate_s = swapped[0].sc;
        mw.switch_gate_b = swapped[0].bi;
        mw.switch_up_w = swapped[1].w;
        mw.switch_up_s = swapped[1].sc;
        mw.switch_up_b = swapped[1].bi;
        mw.switch_down_w = swapped[2].w;
        mw.switch_down_s = swapped[2].sc;
        mw.switch_down_b = swapped[2].bi;
        if (dims.hidden != 64) {
            router = try randomBf16(&.{ hidden, e }, 0x7010, 0.05);
            mw.router_w = router.?;
            mw.router_s = mlx.mlx_array_new();
            mw.router_b = mlx.mlx_array_new();
        }
        t.xfm.config.num_experts = @intCast(dims.experts);
        t.xfm.config.num_experts_per_tok = @intCast(dims.topk);
    }
    try testing.expectEqual(control == .gate_scale, mw.gate_expert_scale.ctx != null);

    var prng = std.Random.DefaultPrng.init(0xA11CE);
    const xf = try testing.allocator.alloc(f32, tokens * dims.hidden);
    defer testing.allocator.free(xf);
    for (xf) |*v| v.* = prng.random().floatNorm(f32) * 0.5;
    const x32 = mlx.mlx_array_new_data(xf.ptr, &[_]c_int{ 1, tokens, hidden }, 3, .float32);
    defer _ = mlx.mlx_array_free(x32);
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, x32, .bfloat16, mlx.gpuStream()));
    try mlx.check(mlx.mlx_array_eval(x));
    const xh = try hostF32(x);
    defer testing.allocator.free(xh);

    const logits = try t.xfm.moeRouterLogits(x, mw);
    defer _ = mlx.mlx_array_free(logits);
    const routed = try t.xfm.computeMoeRouting(logits, null);
    defer _ = mlx.mlx_array_free(routed.inds);
    defer _ = mlx.mlx_array_free(routed.norm_scores);
    const inds = try hostF32(routed.inds);
    defer testing.allocator.free(inds);
    const scores = try hostF32(routed.norm_scores);
    defer testing.allocator.free(scores);
    try testing.expectEqual(dims.topk, inds.len / tokens);

    const gw = try dequantHost(mw.switch_gate_w, mw.switch_gate_s, mw.switch_gate_b, bits, gs);
    defer testing.allocator.free(gw);
    const uw = try dequantHost(mw.switch_up_w, mw.switch_up_s, mw.switch_up_b, bits, gs);
    defer testing.allocator.free(uw);
    const dw = try dequantHost(mw.switch_down_w, mw.switch_down_s, mw.switch_down_b, bits, gs);
    defer testing.allocator.free(dw);
    const gscale: ?[]f32 = if (control == .gate_scale) try hostF32(mw.gate_expert_scale) else null;
    defer if (gscale) |g| testing.allocator.free(g);
    const want = try routedReference(testing.allocator, xh, inds, scores, gw, uw, dw, gscale, dims.stride, tokens, dims.topk, dims.hidden, n_inter);
    defer testing.allocator.free(want);

    var off_out: ?[]f32 = null;
    defer if (off_out) |o| testing.allocator.free(o);
    for (modes) |arms| {
        gqmm_int8.setArms(arms);
        defer gqmm_int8.setArms(.{});
        gqmm_int8.resetCounters();
        const y = try t.xfm.moeMLP2WithRouter(x, x, mw, null, true);
        defer _ = mlx.mlx_array_free(y);
        const got = try hostF32(y);
        defer testing.allocator.free(got);
        const lossy = control != .four_bit_banks and nax and arms.any();
        try testing.expect(relRmsRows(got, want, dims.stride, dims.hidden) < @as(f64, if (lossy) 0.05 else 0.03));
        if (!arms.any()) {
            off_out = try testing.allocator.dupe(f32, got);
            try testing.expectEqual(@as(u64, 0), gqmm_int8.servedCalls(.gate_up) + gqmm_int8.servedCalls(.down));
            continue;
        }
        const gate_up_runs = nax and control == .supported and arms.gate_up;
        const down_runs = nax and control != .four_bit_banks and arms.down;
        try testing.expectEqual(@as(u64, @intFromBool(gate_up_runs)), gqmm_int8.servedCalls(.gate_up));
        try testing.expectEqual(@as(u64, @intFromBool(down_runs)), gqmm_int8.servedCalls(.down));
        if (!gate_up_runs and !down_runs) try testing.expectEqualSlices(f32, off_out.?, got);
    }
}

test "qwen4_exp int8 moe: every arm mode, bank layout and per-expert scale returns the independent weighted top-k sum" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    for ([_]MoeControl{ .supported, .four_bit_banks, .gate_scale }) |control| {
        try composedCase(.{ .hidden = 64, .inter = 128, .experts = 4, .topk = 2, .stride = 1, .fused = false }, control);
    }
}

test "qwen4_exp int8 moe: eight routed contributions through the fused reducer at hidden 2048 and the explicit one at 2112" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    try composedCase(.{ .hidden = 2048, .inter = 64, .experts = 16, .topk = 8, .stride = 8, .fused = true }, .supported);
    try composedCase(.{ .hidden = 2112, .inter = 64, .experts = 16, .topk = 8, .stride = 8, .fused = false }, .supported);
}

const declined_line = "[moe-int8] prefill chunks={d} | 0+1024 x{d} gate_up=[] down=[] gate_up_declined=[0-3] down_declined=[0-3]";

fn expectDeclinedSpan(trace: *gqmm_int8.Trace, chunks: u32) !void {
    var buf: [512]u8 = undefined;
    var want: [160]u8 = undefined;
    const taken = trace.take() orelse return error.NothingCommitted;
    try testing.expectEqualStrings(try std.fmt.bufPrint(&want, declined_line, .{ chunks, chunks }), taken.line(&buf).text);
}

test "qwen4_exp int8 moe: three grouped 1024-token slots each stage their own span, and only the engine's commit publishes it" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.files(arena.allocator(), 3, .q4));
    defer t.close();
    gqmm_int8.setArms(.{ .gate_up = true, .down = true });
    defer gqmm_int8.setArms(.{});
    const n_layers = t.xfm.config.num_hidden_layers;
    var slots: [3]*fwd.Qwen4TestSlot = undefined;
    var made: usize = 0;
    defer for (slots[0..made]) |sl| sl.deinit(testing.allocator);
    var ids: [3][1024]i32 = undefined;
    var rows: [3]Array = undefined;
    var ctxs: [3]*ForwardCtx = undefined;
    for (&slots, 0..) |*sl, r| {
        sl.* = try fwd.Qwen4TestSlot.init(testing.allocator, n_layers);
        made += 1;
        for (&ids[r], 0..) |*v, i| v.* = @intCast(1 + (i * 7 + r * 13) % 127);
        rows[r] = mlx.mlx_array_new_data(@ptrCast(&ids[r]), &[_]c_int{ 1, 1024 }, 2, .int32);
        ctxs[r] = &sl.*.ctx;
    }
    defer for (rows) |a| {
        _ = mlx.mlx_array_free(a);
    };
    var out: [3]Array = undefined;
    try t.xfm.forwardQwen4PrefillRows(&rows, &ctxs, &out);
    for (out) |a| _ = mlx.mlx_array_free(a);
    for (ctxs) |c| {
        try testing.expectEqual(@as(u8, 1), c.int8_moe.n_staged);
        try testing.expectEqual(@as(u8, 0), c.int8_moe.n);
    }
    for (ctxs) |c| {
        c.int8_moe.commit();
        try expectDeclinedSpan(&c.int8_moe, 1);
    }
}

test "qwen4_exp int8 moe: a solo prefill hands its span to the engine's context, and a second chunk extends it" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const t = try Twin.open(try fixture.files(arena.allocator(), 3, .q4));
    defer t.close();
    gqmm_int8.setArms(.{ .gate_up = true, .down = true });
    defer gqmm_int8.setArms(.{});
    var cache: KVCache = undefined;
    var off: usize = 0;
    var engine: ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &off, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
    q4.engineCtx().* = &engine;
    defer q4.engineCtx().* = null;
    var c = try Caches.init(t.cfg.num_hidden_layers);
    defer c.deinit(&t.xfm);
    var toks: [1024]u32 = undefined;
    for (&toks, 0..) |*v, i| v.* = @intCast(1 + (i * 11) % 127);
    for (0..2) |chunk| {
        var o: abi.ForwardOut = .{};
        const l = try t.plugin(&c, @intCast(chunk * 1024), .prefill, &toks, &o, false);
        _ = mlx.mlx_array_free(l);
        try testing.expectEqual(@as(u8, 1), engine.int8_moe.n_staged);
        engine.int8_moe.commit();
    }
    var buf: [512]u8 = undefined;
    const taken = engine.int8_moe.take().?;
    try testing.expectEqualStrings("[moe-int8] prefill chunks=2 | 0+1024 x2 gate_up=[] down=[] gate_up_declined=[0-3] down_declined=[0-3]", taken.line(&buf).text);
}
