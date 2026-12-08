//! A checkpoint-shaped tiny DMTP draft (every released tensor name, fixture dims) for the loader and forward tests.
const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const dflash_mod = @import("dflash.zig");
const dmtp_mod = @import("dmtp.zig");
const ops = @import("../../../../mlx/ops.zig");
const env = @import("../../../../env.zig");

const TinyFix = dflash_mod.TinyFix;
const testing = std.testing;

pub const HIDDEN: usize = 64;
pub const HC: usize = 4;
pub const HC_RANK: usize = 8;
pub const HEADS: usize = 4;
pub const KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 16;
pub const INTER: usize = 32;
pub const VOCAB: usize = 128;
pub const LAYERS: usize = 2;
pub const TARGETS: usize = 3;
pub const BLOCK: usize = 8;
pub const CONV_K: usize = 2;
pub const CONV_GROUP: usize = 8;
pub const SEL_RANK: usize = 16;
pub const SEL_TOPK: usize = 4;
pub const COND_RANK: usize = 8;
pub const MASK_ID: usize = 120;

/// The released checkpoint's `config.json` fields at fixture size.
pub const CONFIG =
    \\{
    \\  "architectures": ["DFlash2DraftModel"],
    \\  "model_type": "qwen3",
    \\  "hidden_size": 64,
    \\  "intermediate_size": 32,
    \\  "num_hidden_layers": 2,
    \\  "num_attention_heads": 4,
    \\  "num_key_value_heads": 2,
    \\  "head_dim": 16,
    \\  "rms_norm_eps": 1e-06,
    \\  "vocab_size": 128,
    \\  "rope_theta": 10000000.0,
    \\  "partial_rotary_factor": 0.25,
    \\  "rotary_percent": 0.25,
    \\  "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2], "mrope_interleaved": true},
    \\  "layer_types": ["sliding_attention", "full_attention"],
    \\  "sliding_window": 9,
    \\  "is_causal": false,
    \\  "block_size": 8,
    \\  "num_target_layers": 4,
    \\  "dflash_config": {
    \\    "block_size": 8,
    \\    "mask_token_id": 120,
    \\    "mask_mode": "consecutive",
    \\    "is_causal": false,
    \\    "swa_window_size": 8,
    \\    "target_layer_ids": [0, 2, 3],
    \\    "num_target_layers": 4,
    \\    "feature_type": "fuse_hidden",
    \\    "feature_source": "post_next_hc_mix",
    \\    "target_hidden_size": 64,
    \\    "fc_in_features": 192,
    \\    "kv_inject_method": "fc",
    \\    "qk_layernorm": true,
    \\    "zero_centered_gamma": {"block_norms": true, "hidden_norm": true, "pre_fc_norm": true, "hc_norm": true},
    \\    "use_attn_output_gate": true,
    \\    "rotary_percent": 0.25,
    \\    "partial_rotary_factor": 0.25,
    \\    "rope_is_neox_style": true,
    \\    "use_mrope": true,
    \\    "mrope_section": [1, 1, 2],
    \\    "mrope_interleaved": true,
    \\    "use_hc": true,
    \\    "hc_count": 4,
    \\    "hc_lowrank": 8,
    \\    "hc_method": "gated_residual_simple",
    \\    "hc_per_branch_norm": true,
    \\    "clip_mlp_output": 1000.0,
    \\    "use_final_hc_mixer": true,
    \\    "has_final_layernorm": false,
    \\    "conv_type": "dflash2",
    \\    "conv_kernel_size": 2,
    \\    "conv_group_size": 8,
    \\    "selector_rank": 16,
    \\    "selector_top_k": 4,
    \\    "mtp_prefix": true,
    \\    "mtp_t1_residual": true,
    \\    "mtp_t1_residual_type": "frozen_t1_lowrank_rmsnorm",
    \\    "mtp_t1_residual_rank": 8,
    \\    "mtp_t1_residual_eps": 1e-06,
    \\    "known_prefix_tokens": 2,
    \\    "mtp_t1_input_slot": 1,
    \\    "scored_query_slots": [1, 2, 3, 4, 5, 6],
    \\    "mtp_proposal_token_count": 1,
    \\    "dflash_proposal_token_count": 6,
    \\    "total_proposal_token_count": 8
    \\  }
    \\}
;

fn put(map: mlx.mlx_map_string_to_array, comptime fmt: []const u8, args: anytype, rows: usize, cols: usize, seed: usize, s: mlx.mlx_stream) !void {
    var buf: [128]u8 = undefined;
    try TinyFix.putW(map, try std.fmt.bufPrint(&buf, fmt, args), rows, cols, seed, s);
}

fn putVec(map: mlx.mlx_map_string_to_array, comptime fmt: []const u8, args: anytype, n: usize, seed: usize, s: mlx.mlx_stream) !void {
    var buf: [128]u8 = undefined;
    try TinyFix.putW(map, try std.fmt.bufPrint(&buf, fmt, args), n, 0, seed, s);
}

/// Every tensor name and shape of `Piggy12/Qwen4-35B-A3B-dmtp` (pinned dfa64aae), scaled to the fixture's dims.
pub fn writeWeights(map: mlx.mlx_map_string_to_array, s: mlx.mlx_stream) !void {
    const hc_h = HC * HIDDEN;
    const q_dim = HEADS * HEAD_DIM;
    const kv_dim = KV_HEADS * HEAD_DIM;
    try put(map, "candidate_selector.hidden_projection.weight", .{}, SEL_RANK, HIDDEN, 300, s);
    try put(map, "candidate_selector.predecessor_codebook", .{}, VOCAB, SEL_RANK, 301, s);
    try put(map, "candidate_selector.successor_codebook", .{}, VOCAB, SEL_RANK, 302, s);
    try put(map, "fc.weight", .{}, HIDDEN, TARGETS * HIDDEN, 303, s);
    try putVec(map, "hc_mixer.hc_norm.weight", .{}, hc_h, 304, s);
    try put(map, "hc_mixer.input_mix_weight_down.weight", .{}, HC_RANK, hc_h, 305, s);
    try put(map, "hc_mixer.input_mix_weight_up.weight", .{}, hc_h, HC_RANK, 306, s);
    try putVec(map, "hidden_norm.weight", .{}, HIDDEN, 307, s);
    try put(map, "mtp_prefix_conditioner.down_proj.weight", .{}, COND_RANK, HIDDEN, 308, s);
    try putVec(map, "mtp_prefix_conditioner.norm.weight", .{}, HIDDEN, 309, s);
    try put(map, "mtp_prefix_conditioner.proj.weight", .{}, HIDDEN, COND_RANK, 310, s);
    var li: usize = 0;
    while (li < LAYERS) : (li += 1) {
        const sd = 400 + li * 40;
        inline for (.{ "attention_conv", "mlp_conv" }) |which| {
            var buf: [96]u8 = undefined;
            const base_shape = [_]c_int{ 2, CONV_K, HIDDEN };
            const base = try TinyFix.bf16ArrShaped(&base_shape, sd + which.len, s);
            defer _ = mlx.mlx_array_free(base);
            try TinyFix.put(map, try std.fmt.bufPrint(&buf, "layers.{d}." ++ which ++ ".base_kernel", .{li}), base);
            try put(map, "layers.{d}." ++ which ++ ".kernel_projection.weight", .{li}, 2 * CONV_K * (HIDDEN / CONV_GROUP), HIDDEN, sd + 1 + which.len, s);
        }
        inline for (.{ "attn_hc", "mlp_hc" }) |which| {
            try put(map, "layers.{d}." ++ which ++ ".block_inject_weight.weight", .{li}, HC, hc_h, sd + 2 + which.len, s);
            try putVec(map, "layers.{d}." ++ which ++ ".hc_norm.weight", .{li}, hc_h, sd + 3 + which.len, s);
            try put(map, "layers.{d}." ++ which ++ ".input_mix_weight_down.weight", .{li}, HC_RANK, hc_h, sd + 4 + which.len, s);
            try put(map, "layers.{d}." ++ which ++ ".input_mix_weight_up.weight", .{li}, hc_h, HC_RANK, sd + 5 + which.len, s);
        }
        try put(map, "layers.{d}.mlp.down_proj.weight", .{li}, HIDDEN, INTER, sd + 6, s);
        try put(map, "layers.{d}.mlp.gate_proj.weight", .{li}, INTER, HIDDEN, sd + 7, s);
        try put(map, "layers.{d}.mlp.up_proj.weight", .{li}, INTER, HIDDEN, sd + 8, s);
        try putVec(map, "layers.{d}.self_attn.k_norm.weight", .{li}, HEAD_DIM, sd + 9, s);
        try put(map, "layers.{d}.self_attn.k_proj.weight", .{li}, kv_dim, HIDDEN, sd + 10, s);
        try put(map, "layers.{d}.self_attn.o_proj.weight", .{li}, HIDDEN, q_dim, sd + 11, s);
        try put(map, "layers.{d}.self_attn.output_gate_proj.weight", .{li}, q_dim, HIDDEN, sd + 12, s);
        try putVec(map, "layers.{d}.self_attn.q_norm.weight", .{li}, HEAD_DIM, sd + 13, s);
        try put(map, "layers.{d}.self_attn.q_proj.weight", .{li}, q_dim, HIDDEN, sd + 14, s);
        try put(map, "layers.{d}.self_attn.v_proj.weight", .{li}, kv_dim, HIDDEN, sd + 15, s);
    }
}

pub fn write(io: std.Io, dir: std.Io.Dir, dir_path: []const u8, s: mlx.mlx_stream) !void {
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = CONFIG });
    const st_path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/model.safetensors", .{dir_path}, 0);
    defer testing.allocator.free(st_path);
    const map = mlx.mlx_map_string_to_array_new();
    defer _ = mlx.mlx_map_string_to_array_free(map);
    const meta = mlx.mlx_map_string_to_string_new();
    defer _ = mlx.mlx_map_string_to_string_free(meta);
    try writeWeights(map, s);
    try mlx.check(mlx.mlx_save_safetensors(st_path.ptr, map, meta));
}

fn writeDir(io: std.Io, tmp: *testing.TmpDir, s: mlx.mlx_stream, path_buf: []u8) ![]const u8 {
    const dir_path = path_buf[0..try tmp.dir.realPath(io, path_buf)];
    try write(io, tmp.dir, dir_path, s);
    return dir_path;
}

pub fn host(g: *ops.Graph, x: mlx.mlx_array) ![]const f32 {
    const f = try g.contiguous(try g.astype(x, .float32));
    try ops.eval(f);
    return (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..mlx.mlx_array_size(f)];
}

fn loaded(io: std.Io, tmp: *testing.TmpDir, s: mlx.mlx_stream, path_buf: []u8) !dflash_mod.DflashModel {
    const dir_path = try writeDir(io, tmp, s, path_buf);
    return dflash_mod.loadDflashQuant(io, testing.allocator, s, dir_path, 0);
}

fn appendRows(m: *const dflash_mod.DflashModel, ctx: *dflash_mod.DflashCtx, n: usize, seed: usize, first_pos: usize, s: mlx.mlx_stream) !void {
    var caps: [TARGETS]mlx.mlx_array = undefined;
    for (&caps, 0..) |*c, i| c.* = try TinyFix.capArr(n, seed + i, s);
    defer for (caps) |c| {
        _ = mlx.mlx_array_free(c);
    };
    try dflash_mod.appendContext(m, ctx, &caps, first_pos);
}

fn appendSpan(m: *const dflash_mod.DflashModel, ctx: *dflash_mod.DflashCtx, rows: usize, lo: usize, hi: usize, s: mlx.mlx_stream) !void {
    var g = ops.Graph.init(testing.allocator, s);
    defer g.deinit();
    var caps: [TARGETS]mlx.mlx_array = undefined;
    for (&caps, 0..) |*c, i| c.* = try g.sliceAxis(try g.adopt(try TinyFix.capArr(rows, 200 + i, s)), 1, @intCast(lo), @intCast(hi));
    try dflash_mod.appendContext(m, ctx, &caps, lo);
}

test "dmtp fixture: the released-shaped pack loads with its HC, gate and conditioner tensors" {
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    const flag = env.override(.MLX_SERVE_DMTP, "1");
    defer flag.restore();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    var m = try loaded(io, &tmp, s, &path_buf);
    defer m.deinit();
    const d = m.dmtp.?;
    try testing.expectEqual(@as(usize, LAYERS), m.layers.len);
    try testing.expectEqual(@as(usize, LAYERS), d.layers.len);
    try testing.expectEqual(@as(u32, HC), d.config.hc_count);
    try testing.expectEqual(@as(u32, 4), d.config.rotary_dims);
    try testing.expectEqual(@as(u32, COND_RANK), d.config.t1_rank);
    try testing.expect(d.layers[0].out_gate != null);
}

test "dmtp fixture: the conditioner adds its low-rank residual to the T1 slot and nothing else" {
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    const flag = env.override(.MLX_SERVE_DMTP, "1");
    defer flag.restore();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    var m = try loaded(io, &tmp, s, &path_buf);
    defer m.deinit();
    const d = &m.dmtp.?;

    var g = ops.Graph.init(testing.allocator, s);
    defer g.deinit();
    const noise = try TinyFix.capArr(BLOCK, 300, s);
    defer _ = mlx.mlx_array_free(noise);
    const hidden = try TinyFix.capArr(1, 310, s);
    defer _ = mlx.mlx_array_free(hidden);
    const out = try dmtp_mod.conditionNoise(&g, d, noise, hidden, d.config.t1_eps);

    const before = try host(&g, noise);
    const after = try host(&g, out);
    try testing.expectEqual(before.len, after.len);
    for (0..BLOCK) |row| {
        const same = std.mem.eql(f32, before[row * HIDDEN ..][0..HIDDEN], after[row * HIDDEN ..][0..HIDDEN]);
        try testing.expectEqual(row != dmtp_mod.Config.T1_SLOT, same);
    }

    const w = try host(&g, d.conditioner.norm);
    const h = try host(&g, hidden);
    const down = try host(&g, d.conditioner.down.w);
    const proj = try host(&g, d.conditioner.proj.w);
    var ms: f32 = 0;
    for (h) |v| ms += v * v;
    const inv = 1.0 / @sqrt(ms / HIDDEN + d.config.t1_eps);
    var low: [COND_RANK]f32 = undefined;
    for (&low, 0..) |*o, r| {
        var acc: f32 = 0;
        for (0..HIDDEN) |c| acc += h[c] * inv * w[c] * down[c * COND_RANK + r];
        o.* = acc;
    }
    for (0..HIDDEN) |c| {
        var want: f32 = before[HIDDEN + c];
        for (0..COND_RANK) |r| want += low[r] * proj[r * HIDDEN + c];
        try testing.expectApproxEqAbs(want, after[HIDDEN + c], 0.05);
    }
}

test "dmtp fixture: a block forward is finite, keeps the context cache and ignores how the context arrived" {
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    const flag = env.override(.MLX_SERVE_DMTP, "1");
    defer flag.restore();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    var m = try loaded(io, &tmp, s, &path_buf);
    defer m.deinit();

    var whole = try dflash_mod.DflashCtx.init(testing.allocator, &m, 0);
    defer whole.deinit();
    try appendSpan(&m, &whole, 6, 0, 6, s);
    var parts = try dflash_mod.DflashCtx.init(testing.allocator, &m, 0);
    defer parts.deinit();
    try appendSpan(&m, &parts, 6, 0, 4, s);
    try appendSpan(&m, &parts, 6, 4, 6, s);

    const noise = try TinyFix.capArr(BLOCK, 300, s);
    defer _ = mlx.mlx_array_free(noise);
    const a = try dflash_mod.forwardBlock(&m, &whole, noise, 6);
    defer _ = mlx.mlx_array_free(a);
    const b = try dflash_mod.forwardBlock(&m, &parts, noise, 6);
    defer _ = mlx.mlx_array_free(b);
    try testing.expectEqualSlices(c_int, &.{ 1, BLOCK, HIDDEN }, mlx.getShape(a));
    try testing.expectEqual(@as(usize, 6), whole.cache.step);

    var g = ops.Graph.init(testing.allocator, s);
    defer g.deinit();
    const ha = try host(&g, a);
    const hb = try host(&g, b);
    for (ha) |v| try testing.expect(std.math.isFinite(v));
    try testing.expectEqual(ha.len, hb.len);
    for (ha, hb) |x, y| try testing.expectApproxEqAbs(x, y, 0.05);
}

test "dmtp fixture: the T1 residual changes the draft block it conditions" {
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    const flag = env.override(.MLX_SERVE_DMTP, "1");
    defer flag.restore();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    var m = try loaded(io, &tmp, s, &path_buf);
    defer m.deinit();
    const d = &m.dmtp.?;

    var ctx = try dflash_mod.DflashCtx.init(testing.allocator, &m, 0);
    defer ctx.deinit();
    try appendRows(&m, &ctx, 6, 200, 0, s);

    var g = ops.Graph.init(testing.allocator, s);
    defer g.deinit();
    const noise = try TinyFix.capArr(BLOCK, 300, s);
    defer _ = mlx.mlx_array_free(noise);
    const hidden = try TinyFix.capArr(1, 310, s);
    defer _ = mlx.mlx_array_free(hidden);
    const conditioned = try dmtp_mod.conditionNoise(&g, d, noise, hidden, d.config.t1_eps);

    const plain = try dflash_mod.forwardBlock(&m, &ctx, noise, 6);
    defer _ = mlx.mlx_array_free(plain);
    const with = try dflash_mod.forwardBlock(&m, &ctx, conditioned, 6);
    defer _ = mlx.mlx_array_free(with);
    const p = try host(&g, plain);
    const w = try host(&g, with);
    var moved: f32 = 0;
    for (p, w) |x, y| moved = @max(moved, @abs(x - y));
    try testing.expect(moved > 0);
}

test "dmtp fixture: without the lever the dual-anchor pack is refused as before" {
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    const flag = env.override(.MLX_SERVE_DMTP, null);
    defer flag.restore();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const dir_path = try writeDir(io, &tmp, s, &path_buf);
    try testing.expectError(error.UnsupportedDflashAttention, dflash_mod.loadDflashQuant(io, testing.allocator, s, dir_path, 0));
}
