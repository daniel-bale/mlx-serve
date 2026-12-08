//! Same-round DMTP on the tiny trunk, a sidecar MTP head and the checkpoint-shaped draft: serial greedy and the head's next step.
const std = @import("std");
const env = @import("../../../env.zig");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const model_mod = @import("../../../sdk/config/model.zig");
const mtp_mod = @import("../../../sdk/spec/mtp/mtp.zig");
const dflash_mod = @import("dflash/dflash.zig");
const fixture = @import("dflash/dmtp_fixture.zig");
const dmtp_round = @import("dmtp_round.zig");
const dflash_round = @import("dflash.zig");
const plugin_driver = @import("../plugin/driver.zig");
const Generator = @import("../generate/generator.zig").Generator;
const Tokenizer = @import("../../../sdk/tokenizer/tokenizer.zig").Tokenizer;
const Transformer = @import("../transformer.zig").Transformer;
const DrafterStepResult = @import("drafter.zig").DrafterStepResult;
const SamplingParams = @import("../sampling/params.zig").SamplingParams;
const ThinkBound = @import("../../../sdk/request/forced.zig").ThinkBound;
const spec_sampling = @import("../sampling/spec_sampling.zig");

const testing = std.testing;
const Fx = dflash_mod.TinyFix;

const prompt = [_]u32{ 3, 7, 1, 12, 30, 5, 9, 22, 4, 17, 2, 28 };
const STREAM: usize = 24;

fn writeHead(path: []const u8, s: mlx.mlx_stream) !void {
    const map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    const h = Fx.HIDDEN;
    try Fx.putW(map, "mtp.fc.weight", h, 2 * h, 201, s);
    for ([_][]const u8{ "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.norm.weight", "mtp.layers.0.input_layernorm.weight", "mtp.layers.0.post_attention_layernorm.weight" }) |k|
        try Fx.putNorm(map, k, h, s);
    try Fx.putNorm(map, "mtp.layers.0.self_attn.q_norm.weight", Fx.HEAD_DIM, s);
    try Fx.putNorm(map, "mtp.layers.0.self_attn.k_norm.weight", Fx.HEAD_DIM, s);
    try Fx.putW(map, "mtp.layers.0.self_attn.q_proj.weight", 2 * Fx.N_HEADS * Fx.HEAD_DIM, h, 202, s);
    try Fx.putW(map, "mtp.layers.0.self_attn.k_proj.weight", Fx.N_KV * Fx.HEAD_DIM, h, 203, s);
    try Fx.putW(map, "mtp.layers.0.self_attn.v_proj.weight", Fx.N_KV * Fx.HEAD_DIM, h, 204, s);
    try Fx.putW(map, "mtp.layers.0.self_attn.o_proj.weight", h, Fx.N_HEADS * Fx.HEAD_DIM, 205, s);
    try Fx.putW(map, "mtp.layers.0.mlp.gate_proj.weight", Fx.INTER, h, 206, s);
    try Fx.putW(map, "mtp.layers.0.mlp.up_proj.weight", Fx.INTER, h, 207, s);
    try Fx.putW(map, "mtp.layers.0.mlp.down_proj.weight", h, Fx.INTER, 208, s);
    const file = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/model-mtp.safetensors", .{path}, 0);
    defer testing.allocator.free(file);
    try mlx.check(mlx.mlx_save_safetensors(file.ptr, map, meta));
}

const Rig = struct {
    io: std.Io,
    trunk: testing.TmpDir,
    draft: testing.TmpDir,
    head: testing.TmpDir,
    config: model_mod.ModelConfig,
    xfm: Transformer,
    dm: dflash_mod.DflashModel,
    mtp: mtp_mod.MtpModel,
    flag: env.Override(.MLX_SERVE_DMTP),

    fn open(self: *Rig) !void {
        const a = testing.allocator;
        const s = mlx.gpuStream();
        self.io = std.Io.Threaded.global_single_threaded.io();
        self.flag = env.override(.MLX_SERVE_DMTP, "1");
        self.trunk = testing.tmpDir(.{});
        self.draft = testing.tmpDir(.{});
        self.head = testing.tmpDir(.{});
        var buf: [3][512]u8 = undefined;
        const trunk_path = buf[0][0..try self.trunk.dir.realPath(self.io, &buf[0])];
        const draft_path = buf[1][0..try self.draft.dir.realPath(self.io, &buf[1])];
        const head_path = buf[2][0..try self.head.dir.realPath(self.io, &buf[2])];
        try Fx.writeTrunk(self.io, self.trunk.dir, trunk_path, s);
        try fixture.write(self.io, self.draft.dir, draft_path, s);
        try writeHead(head_path, s);
        self.config = try model_mod.parseConfig(self.io, a, trunk_path);
        self.xfm = try plugin_driver.load(self.io, a, &self.config, trunk_path, s);
        self.dm = try dflash_mod.loadDflashQuant(self.io, a, s, draft_path, 0);
        try self.dm.bind(&self.xfm);
        self.xfm.config.attn_output_gate = true;
        self.mtp = try mtp_mod.loadMtp(self.io, a, s, head_path);
        try self.mtp.bind(&self.xfm);
    }

    fn close(self: *Rig) void {
        self.mtp.deinit();
        self.dm.deinit();
        self.xfm.deinit();
        self.config.deinit(testing.allocator);
        self.head.cleanup();
        self.draft.cleanup();
        self.trunk.cleanup();
        self.flag.restore();
    }

    fn gen(self: *Rig, tokens: []const u32, max: u32, dmtp: bool) !Generator {
        return self.genSampled(tokens, max, dmtp, .{ .temperature = 0.0 });
    }

    fn genSampled(self: *Rig, tokens: []const u32, max: u32, dmtp: bool, sampling: SamplingParams) !Generator {
        try self.xfm.resetCache();
        var tok: Tokenizer = undefined;
        return Generator.initWithOptions(self.io, testing.allocator, &self.xfm, &tok, tokens, max, sampling, &.{}, if (dmtp) .{
            .dflash_enabled = true,
            .dflash = &self.dm,
            .dflash_min_accepted_per_round = 0,
            .mtp_enabled = true,
            .mtp = .{ .qwen = &self.mtp },
            .model_has_mtp = true,
        } else .{ .skip_lazy_preforward = true });
    }

    fn serial(self: *Rig, out: []u32) !void {
        var g = try self.gen(&prompt, @intCast(out.len), false);
        defer g.deinit(testing.allocator);
        for (out) |*t| t.* = (try g.next(testing.allocator)).?;
    }
};

fn expectBookkeeping(g: *const Generator) !void {
    try testing.expectEqual(prompt.len + g.generated_ids.items.len - g.unforwarded_tail, g.ctx.cache.step);
    try testing.expectEqual(g.ctx.cache.step, g.dflash_ctx.?.absLen());
}

fn verifyOn(g: *Generator, draft_ids: mlx.mlx_array, off0: usize, stochastic: bool) !DrafterStepResult {
    const slots = g.dflash.?.dmtp.?.config.scored_slots;
    var ph = io_util.Stopwatch.init(g.timer.io);
    return dflash_round.dflashVerify(g, testing.allocator, .{
        .t1 = g.next_token_id,
        .m = slots + 1,
        .m_draft = slots + 1,
        .anchor_pos = g.ctx.cache.step,
        .kv_step_snap = g.ctx.cache.step,
        .serial = false,
        .stochastic = stochastic,
        .tracing = false,
        .ph = &ph,
        .watch = ph,
        .draft_ids = draft_ids,
        .sel_path = null,
        .draft_q = .{ .ctx = null },
        .mtp_off0 = off0,
    });
}

const HeadStep = struct {
    t1: i32,
    x: []f32,
};

fn headStep(g: *Generator) !HeadStep {
    const a = testing.allocator;
    var chain = try g.mtpChainInit(a, .{ .m_lo = 1, .m_hi = 1, .tau_ln = 0 }, g.next_token_id);
    defer chain.deinit(a);
    chain.keep_head_x = true;
    try g.mtpChainBuild(&chain, 0, 1);
    var gr = ops.Graph.init(a, g.xfm.s);
    defer gr.deinit();
    try ops.eval(chain.draft_arrs[0]);
    const x = try gr.contiguous(try gr.astype(chain.head_x.?, .float32));
    try ops.eval(x);
    const data = mlx.mlx_array_data_float32(x).?[0..mlx.mlx_array_size(x)];
    return .{ .t1 = mlx.mlx_array_data_int32(chain.draft_arrs[0]).?[0], .x = try a.dupe(f32, data) };
}

test "dmtp round: a round of every accepted count commits the serial greedy stream and leaves the head where a cold start would" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var rig: Rig = undefined;
    try rig.open();
    defer rig.close();
    var want: [STREAM]u32 = undefined;
    try rig.serial(&want);

    const slots = rig.dm.dmtp.?.config.scored_slots;
    for (0..slots + 2) |k| {
        var g = try rig.gen(&prompt, STREAM, true);
        defer g.deinit(a);
        try testing.expect(g.dmtp_round and g.mtp != null);
        try testing.expectEqual(want[0], g.next_token_id);

        const p = try dmtp_round.propose(&g, a, g.next_token_id, g.ctx.cache.step, null);
        defer _ = mlx.mlx_array_free(p.draft_ids);
        try testing.expectEqualSlices(c_int, &.{ 1, @intCast(slots + 1) }, ops.shape(p.draft_ids));

        var crafted: [8]i32 = undefined;
        for (crafted[0 .. slots + 1], 1..) |*c, i| c.* = @intCast(want[i]);
        const accept = @min(k, slots + 1);
        if (accept <= slots) crafted[accept] = @intCast((want[1 + accept] + 1) % Fx.VOCAB);
        const draft_ids = mlx.mlx_array_new_data(&crafted, &[_]c_int{ 1, @intCast(slots + 1) }, 2, .int32);
        defer _ = mlx.mlx_array_free(draft_ids);
        const res = try verifyOn(&g, draft_ids, p.off0, false);
        defer a.free(res.tokens);

        try testing.expectEqual(@as(u32, @intCast(accept)), res.accepted_tokens);
        try testing.expectEqualSlices(u32, want[0 .. 1 + accept], res.tokens);
        try testing.expectEqual(want[1 + accept], g.next_token_id);
        try expectBookkeeping(&g);
        try testing.expectEqual(1 + accept, g.mtp_hist_stash.?.n);

        const live = try headStep(&g);
        defer a.free(live.x);
        var cold_prompt: [prompt.len + STREAM]u32 = undefined;
        @memcpy(cold_prompt[0..prompt.len], &prompt);
        @memcpy(cold_prompt[prompt.len..][0 .. 1 + accept], want[0 .. 1 + accept]);
        var cold = try rig.gen(cold_prompt[0 .. prompt.len + 1 + accept], STREAM, true);
        defer cold.deinit(a);
        try testing.expectEqual(g.next_token_id, cold.next_token_id);
        const ref = try headStep(&cold);
        defer a.free(ref.x);
        try testing.expectEqual(ref.t1, live.t1);
        var peak: f32 = 0;
        for (ref.x) |v| peak = @max(peak, @abs(v));
        for (ref.x, live.x) |r, l| try testing.expectApproxEqAbs(r, l, 0.05 * peak + 0.01);
    }
}

test "dmtp round: nextDflash on the dual-anchor draft emits the serial greedy stream with the head's history in step" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var rig: Rig = undefined;
    try rig.open();
    defer rig.close();
    var want: [STREAM]u32 = undefined;
    try rig.serial(&want);

    var g = try rig.gen(&prompt, STREAM, true);
    defer g.deinit(a);
    var got = std.ArrayList(u32).empty;
    defer got.deinit(a);
    while (true) {
        const before = g.dflash_attempted;
        const last = g.max_tokens -| g.completion_tokens == 1;
        const res = (try g.nextDflash(a)) orelse break;
        defer a.free(res.tokens);
        try got.appendSlice(a, res.tokens);
        try testing.expect(last or g.dflash_attempted != before);
        try expectBookkeeping(&g);
        if (!last) try testing.expect(g.mtp_hist_stash != null);
    }
    try testing.expectEqualSlices(u32, &want, got.items);
}

test "dmtp round: the block is the checkpoint's width whatever the machine cap" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var rig: Rig = undefined;
    try rig.open();
    defer rig.close();
    var g = try rig.gen(&prompt, 4, true);
    defer g.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 8), g.dflash_block_size);
}

const ANCHOR: u32 = 9;
const DRAWS: usize = 600;
const BUCKETS: usize = 8;

const Target = struct { buckets: [BUCKETS]f64, top: i32, top_not_anchor: i32 };

fn targetBuckets(rig: *Rig, sampling: SamplingParams) !Target {
    const a = testing.allocator;
    var g = try rig.genSampled(&prompt, 8, true, sampling);
    defer g.deinit(a);
    var gr = ops.Graph.init(a, rig.xfm.s);
    defer gr.deinit();
    const ids = try gr.fromSlice(i32, &[_]i32{@intCast(ANCHOR)}, &.{ 1, 1 });
    const logits = try gr.adopt(try rig.xfm.forwardWith(&g.ctx, ids));
    const probs = try gr.adopt(try spec_sampling.probsAllPositions(logits, sampling, rig.xfm.s));
    const flat = try gr.contiguous(try gr.astype(try gr.reshape(probs, &.{Fx.VOCAB}), .float32));
    try ops.eval(flat);
    const data = mlx.mlx_array_data_float32(flat).?[0..Fx.VOCAB];
    var out: [BUCKETS]f64 = @splat(0);
    var top: usize = 0;
    var other: usize = if (ANCHOR == 0) 1 else 0;
    for (data, 0..) |p, tok| {
        out[tok % BUCKETS] += p;
        if (p > data[top]) top = tok;
        if (tok != ANCHOR and p > data[other]) other = tok;
    }
    return .{ .buckets = out, .top = @intCast(top), .top_not_anchor = @intCast(other) };
}

fn draftedBuckets(rig: *Rig, sampling: SamplingParams, first: i32) !struct { buckets: [BUCKETS]u32, accepted: u32 } {
    const a = testing.allocator;
    var out: [BUCKETS]u32 = @splat(0);
    var accepted: u32 = 0;
    for (0..DRAWS) |i| {
        var sp = sampling;
        sp.seed = 1000 + i;
        var g = try rig.genSampled(&prompt, 8, true, sp);
        defer g.deinit(a);
        g.next_token_id = ANCHOR;
        const p = try dmtp_round.propose(&g, a, ANCHOR, g.ctx.cache.step, null);
        defer _ = mlx.mlx_array_free(p.draft_ids);
        try ops.eval(p.draft_ids);
        var crafted: [8]i32 = undefined;
        const proposed = mlx.mlx_array_data_int32(p.draft_ids).?;
        const width: usize = @intCast(mlx.getShape(p.draft_ids)[1]);
        @memcpy(crafted[0..width], proposed[0..width]);
        crafted[0] = first;
        const draft_ids = mlx.mlx_array_new_data(&crafted, &[_]c_int{ 1, @intCast(width) }, 2, .int32);
        defer _ = mlx.mlx_array_free(draft_ids);
        const res = try verifyOn(&g, draft_ids, p.off0, true);
        defer a.free(res.tokens);
        if (res.accepted_tokens > 0) accepted += 1;
        const tok = if (res.accepted_tokens > 0) res.tokens[1] else g.next_token_id;
        out[tok % BUCKETS] += 1;
    }
    return .{ .buckets = out, .accepted = accepted };
}

test "dmtp round: a sampled request's token after the anchor follows the target's own law, accepted or corrected" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var rig: Rig = undefined;
    try rig.open();
    defer rig.close();
    for ([_]SamplingParams{
        .{ .temperature = 0.8, .top_p = 0.95 },
        .{ .temperature = 0.1, .top_p = 0.95 },
    }) |sampling| {
        const want = try targetBuckets(&rig, sampling);
        const got = try draftedBuckets(&rig, sampling, want.top);
        for (want.buckets, got.buckets) |p, n| {
            const mean = p * DRAWS;
            const sigma = @sqrt(@max(mean * (1 - p), 0.25));
            try testing.expect(@abs(@as(f64, @floatFromInt(n)) - mean) <= 4.5 * sigma);
        }
        try testing.expect(got.accepted > 0);
    }
}

test "dmtp round: a sampled stream ends at its token budget with the head history in step and every round counted" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var rig: Rig = undefined;
    try rig.open();
    defer rig.close();
    var g = try rig.genSampled(&prompt, STREAM, true, .{ .temperature = 0.8, .top_p = 0.95, .seed = 5 });
    defer g.deinit(a);
    var emitted: usize = 0;
    var rounds: u64 = 0;
    while (try g.nextDflash(a)) |res| {
        defer a.free(res.tokens);
        emitted += res.tokens.len;
        rounds += 1;
        try expectBookkeeping(&g);
        try testing.expect(emitted <= STREAM);
    }
    try testing.expectEqual(@as(usize, STREAM), emitted);
    try testing.expectEqual(rounds - 1, g.dmtp_stats.rounds);
    try testing.expectEqual(@as(u64, 1), g.dmtp_stats.standalone);
    try testing.expectEqual(@as(u64, STREAM), g.dmtp_stats.emitted);
    try testing.expectEqual(g.dmtp_stats.rounds * 6, g.dmtp_stats.suffix_proposed);
}

test "dmtp round: an accepted draft that closes the thought ends the round there and stays pending, as native MTP does" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var rig: Rig = undefined;
    try rig.open();
    defer rig.close();
    const think: SamplingParams = .{ .temperature = 0.8, .top_p = 0.95 };
    const closer: u32 = @intCast((try targetBuckets(&rig, think)).top_not_anchor);
    var closed: u32 = 0;
    for (0..DRAWS) |i| {
        var tb = ThinkBound{ .budget = 1000, .opener_id = null, .closer_id = closer, .forced = &.{closer}, .in_think = true };
        var g = try rig.genSampled(&prompt, 8, true, .{ .temperature = 0, .thinking_temperature = 0.8, .top_p = 0.95, .think_bound = &tb, .seed = 1000 + i });
        defer g.deinit(a);
        g.next_token_id = ANCHOR;
        const p = try dmtp_round.propose(&g, a, ANCHOR, g.ctx.cache.step, null);
        defer _ = mlx.mlx_array_free(p.draft_ids);
        try ops.eval(p.draft_ids);
        var crafted: [8]i32 = undefined;
        const width: usize = @intCast(mlx.getShape(p.draft_ids)[1]);
        @memcpy(crafted[0..width], mlx.mlx_array_data_int32(p.draft_ids).?[0..width]);
        crafted[0] = @intCast(closer);
        const draft_ids = mlx.mlx_array_new_data(&crafted, &[_]c_int{ 1, @intCast(width) }, 2, .int32);
        defer _ = mlx.mlx_array_free(draft_ids);
        const res = try verifyOn(&g, draft_ids, p.off0, true);
        defer a.free(res.tokens);
        if (g.dmtp_stats.t1_raw == 0) continue;
        closed += 1;
        try testing.expectEqual(@as(u32, 0), res.accepted_tokens);
        try testing.expectEqual(@as(usize, 1), res.tokens.len);
        try testing.expectEqual(closer, g.next_token_id);
        try testing.expectEqual(@as(u64, 1), g.dmtp_stats.emitted);
    }
    try testing.expect(closed > 0 and closed < DRAWS);
}

test "dmtp round: counters follow the published tokens when a stop token or the budget cuts a fully accepted round" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var rig: Rig = undefined;
    try rig.open();
    defer rig.close();
    var want: [STREAM]u32 = undefined;
    try rig.serial(&want);
    if (want[1] == want[2]) return error.SkipZigTest;
    const slots = rig.dm.dmtp.?.config.scored_slots;
    for ([_]struct { max: u32, stop: bool }{ .{ .max = STREAM, .stop = true }, .{ .max = 2, .stop = false } }) |c| {
        var g = try rig.gen(&prompt, c.max, true);
        defer g.deinit(a);
        const eos = [_]u32{want[2]};
        if (c.stop) g.eos_token_ids = &eos;
        const p = try dmtp_round.propose(&g, a, g.next_token_id, g.ctx.cache.step, null);
        defer _ = mlx.mlx_array_free(p.draft_ids);
        var crafted: [8]i32 = undefined;
        for (crafted[0 .. slots + 1], 1..) |*d, i| d.* = @intCast(want[i]);
        const draft_ids = mlx.mlx_array_new_data(&crafted, &[_]c_int{ 1, @intCast(slots + 1) }, 2, .int32);
        defer _ = mlx.mlx_array_free(draft_ids);
        const res = try verifyOn(&g, draft_ids, p.off0, false);
        defer a.free(res.tokens);
        const st = g.dmtp_stats;
        try testing.expectEqual(@as(u64, 1), st.rounds);
        try testing.expectEqual(@as(u64, 1), st.t1_raw);
        try testing.expectEqual(@as(u64, slots), st.suffix_accepted_raw);
        try testing.expectEqual(@as(u64, 2), st.emitted);
        try testing.expectEqual(@as(u64, 1), st.t1_emitted);
        try testing.expectEqual(@as(u64, 0), st.suffix_emitted);
    }
}

test "dmtp round: a forced boundary leaves the draft off for the rest of the request" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var rig: Rig = undefined;
    try rig.open();
    defer rig.close();
    var g = try rig.gen(&prompt, STREAM, true);
    defer g.deinit(a);
    const res = (try g.nextDflash(a)).?;
    a.free(res.tokens);
    const forced = try g.commitForcedTokens(a, &.{ 11, 12 });
    defer a.free(forced.emitted);
    try testing.expect(forced.dflash_synced);
    try testing.expect(!try g.specResumesAfterForced(a, forced));
}

test "dmtp round: the yield gate reads the request's own acceptance, never another arm's cost cells" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    var rig: Rig = undefined;
    try rig.open();
    defer rig.close();
    for ([_]bool{ false, true }) |cells| {
        rig.xfm.round_cost = .{};
        var g = try rig.gen(&prompt, STREAM, true);
        defer g.deinit(a);
        if (cells) for (0..4) |_| {
            _ = rig.xfm.round_cost.observe(g.dflash_block_size - 1, g.mtpKvLen(), 1.0, 6.0, true, false);
            _ = rig.xfm.round_cost.observe(0, g.mtpKvLen(), 10.0, 1.0, true, false);
        };
        g.dflash_attempted = 8;
        g.dflash_accepted_tokens = 0;
        g.dflash_min_accepted_per_round = 2.0;
        g.checkDflashRuntimeGate();
        try testing.expect(g.spec_disabled_runtime);
    }
}
