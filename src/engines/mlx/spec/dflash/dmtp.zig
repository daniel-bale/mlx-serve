//! Released-checkpoint DMTP draft: hyper-connection block forward and the T1 residual conditioner.
const std = @import("std");
const mlx = @import("../../../../mlx/ffi.zig");
const ops = @import("../../../../mlx/ops.zig");
const model_mod = @import("../../../../sdk/config/model.zig");
const dflash = @import("dflash.zig");
const dmtp_config = @import("dmtp_config.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const DflashLinear = dflash.DflashLinear;
const Weights = model_mod.Weights;

pub const Config = dmtp_config.Config;

pub const Gate = struct {
    norm: Array,
    down: DflashLinear,
    up: DflashLinear,
    inject: ?DflashLinear,

    fn deinit(self: *Gate) void {
        _ = mlx.mlx_array_free(self.norm);
        self.down.deinit();
        self.up.deinit();
        if (self.inject) |*i| i.deinit();
    }
};

pub const Layer = struct {
    attn: Gate,
    mlp: Gate,
    out_gate: ?DflashLinear,

    fn deinit(self: *Layer) void {
        self.attn.deinit();
        self.mlp.deinit();
        if (self.out_gate) |*g| g.deinit();
    }
};

pub const Conditioner = struct {
    norm: Array,
    down: DflashLinear,
    proj: DflashLinear,

    fn deinit(self: *Conditioner) void {
        _ = mlx.mlx_array_free(self.norm);
        self.down.deinit();
        self.proj.deinit();
    }
};

pub const Draft = struct {
    config: Config,
    layers: []Layer,
    final: Gate,
    conditioner: Conditioner,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *Draft) void {
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        self.final.deinit();
        self.conditioner.deinit();
    }
};

pub fn foldZeroCentered(w: Array, s: mlx.mlx_stream) !Array {
    var g = Graph.init(std.heap.page_allocator, s);
    defer g.deinit();
    const f = try g.astype(w, .float32);
    return g.escape(try g.astype(try g.addScalar(f, 1.0), ops.dtype(w)));
}

fn loadGate(w: *Weights, comptime prefix_fmt: []const u8, args: anytype, cfg: Config, hidden: u32, with_inject: bool, s: mlx.mlx_stream) !Gate {
    var buf: [128]u8 = undefined;
    const hc_h: u32 = cfg.hc_count * hidden;
    const norm_raw = try dflash.ownWeight(w, try std.fmt.bufPrint(&buf, prefix_fmt ++ ".hc_norm.weight", args));
    defer _ = mlx.mlx_array_free(norm_raw);
    const norm = try foldZeroCentered(norm_raw, s);
    errdefer _ = mlx.mlx_array_free(norm);
    var down = try dflash.loadLinear(w, try std.fmt.bufPrint(&buf, prefix_fmt ++ ".input_mix_weight_down", args), hc_h, 0, s);
    errdefer down.deinit();
    var up = try dflash.loadLinear(w, try std.fmt.bufPrint(&buf, prefix_fmt ++ ".input_mix_weight_up", args), cfg.hc_lowrank, 0, s);
    errdefer up.deinit();
    var inject: ?DflashLinear = null;
    if (with_inject) inject = try dflash.loadLinear(w, try std.fmt.bufPrint(&buf, prefix_fmt ++ ".block_inject_weight", args), hc_h, 0, s);
    return .{ .norm = norm, .down = down, .up = up, .inject = inject };
}

pub fn load(allocator: std.mem.Allocator, w: *Weights, cfg: Config, hidden: u32, num_layers: u32, bits: u32, s: mlx.mlx_stream) !Draft {
    const layers = try allocator.alloc(Layer, num_layers);
    var done: usize = 0;
    errdefer {
        for (layers[0..done]) |*l| l.deinit();
        allocator.free(layers);
    }
    var buf: [128]u8 = undefined;
    while (done < num_layers) : (done += 1) {
        const li = done;
        var attn = try loadGate(w, "layers.{d}.attn_hc", .{li}, cfg, hidden, true, s);
        errdefer attn.deinit();
        var mlp = try loadGate(w, "layers.{d}.mlp_hc", .{li}, cfg, hidden, true, s);
        errdefer mlp.deinit();
        const out_gate: ?DflashLinear = if (cfg.output_gate)
            try dflash.loadLinear(w, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.output_gate_proj", .{li}), hidden, bits, s)
        else
            null;
        layers[li] = .{ .attn = attn, .mlp = mlp, .out_gate = out_gate };
    }
    var final = try loadGate(w, "hc_mixer", .{}, cfg, hidden, false, s);
    errdefer final.deinit();
    const norm = try dflash.ownWeight(w, "mtp_prefix_conditioner.norm.weight");
    errdefer _ = mlx.mlx_array_free(norm);
    var down = try dflash.loadLinear(w, "mtp_prefix_conditioner.down_proj", hidden, 0, s);
    errdefer down.deinit();
    const proj = try dflash.loadLinear(w, "mtp_prefix_conditioner.proj", cfg.t1_rank, 0, s);
    return .{
        .config = cfg,
        .layers = layers,
        .final = final,
        .conditioner = .{ .norm = norm, .down = down, .proj = proj },
        .allocator = allocator,
    };
}

pub fn appendEval(self: *const Draft, vec: mlx.mlx_vector_array) void {
    for (self.layers) |*l| {
        inline for (.{ &l.attn, &l.mlp }) |gate| appendGate(gate, vec);
        if (l.out_gate) |*g| g.appendEval(vec);
    }
    appendGate(&self.final, vec);
    _ = mlx.mlx_vector_array_append_value(vec, self.conditioner.norm);
    self.conditioner.down.appendEval(vec);
    self.conditioner.proj.appendEval(vec);
}

fn appendGate(gate: *const Gate, vec: mlx.mlx_vector_array) void {
    _ = mlx.mlx_vector_array_append_value(vec, gate.norm);
    gate.down.appendEval(vec);
    gate.up.appendEval(vec);
    if (gate.inject) |*i| i.appendEval(vec);
}

fn lin(g: *Graph, l: *const DflashLinear, x: Array) !Array {
    return g.adopt(try l.apply(x, g.s));
}

const Mixed = struct { mixed: Array, normed: Array };

fn mix(g: *Graph, gate: *const Gate, x: Array, hc: c_int, hidden: c_int, eps: f32) !Mixed {
    const len = ops.shape(x)[1];
    const xf = try g.astype(x, .float32);
    const x4 = try g.reshape(xf, &.{ 1, len, hc, hidden });
    const unit = try g.ones(&.{hidden}, .float32);
    const unit_norm = try g.rmsNorm(x4, unit, eps);
    const w4 = try g.reshape(try g.astype(gate.norm, .float32), &.{ hc, hidden });
    const scaled = try g.mul(unit_norm, w4);
    const normed = try g.astype(try g.reshape(scaled, &.{ 1, len, hc * hidden }), ops.dtype(x));

    const down = try g.silu(try g.mulScalar(try lin(g, &gate.down, normed), 1.0 / @as(f32, @floatFromInt(hc))));
    const weight = try g.sigmoid(try lin(g, &gate.up, down));
    const weighted = try g.mul(try g.reshape(weight, &.{ 1, len, hc, hidden }), try g.reshape(normed, &.{ 1, len, hc, hidden }));
    return .{ .mixed = try g.mean(weighted, 2, false), .normed = normed };
}

fn combine(g: *Graph, gate: *const Gate, x: Array, normed: Array, block_out: Array, hc: c_int, hidden: c_int) !Array {
    const len = ops.shape(x)[1];
    const inject = try g.mulScalar(try g.sigmoid(try g.mulScalar(try lin(g, &gate.inject.?, normed), 1.0 / @as(f32, @floatFromInt(hc)))), 2.0);
    const injected = try g.mul(try g.expandDims(block_out, 2), try g.expandDims(inject, 3));
    const sum = try g.add(try g.reshape(x, &.{ 1, len, hc, hidden }), injected);
    return g.reshape(sum, &.{ 1, len, hc * hidden });
}

fn clip(g: *Graph, x: Array, bound: f32) !Array {
    if (bound == 0) return x;
    return g.minimum(try g.maximum(x, try g.scalarLike(x, -bound)), try g.scalarLike(x, bound));
}

fn heads(g: *Graph, proj: Array, n_heads: u32, head_dim: u32, norm_w: ?Array, eps: f32, rope_dims: u32, theta: f32, offset: usize) !Array {
    const len = ops.shape(proj)[1];
    var h = try g.reshape(proj, &.{ 1, len, @intCast(n_heads), @intCast(head_dim) });
    if (norm_w) |w| h = try g.rmsNorm(h, w, eps);
    h = try g.transpose(h, &.{ 0, 2, 1, 3 });
    if (norm_w == null) return h;
    return g.rope(h, @intCast(rope_dims), theta, @intCast(offset));
}

pub fn conditionNoise(g: *Graph, d: *const Draft, noise: Array, mtp_hidden: Array, eps: f32) !Array {
    const len = ops.shape(noise)[1];
    const h = try g.astype(mtp_hidden, ops.dtype(noise));
    const x = try g.rmsNorm(h, d.conditioner.norm, eps);
    const delta = try lin(g, &d.conditioner.proj, try lin(g, &d.conditioner.down, x));
    const t1 = try g.add(try g.sliceAxis(noise, 1, Config.T1_SLOT, Config.T1_SLOT + 1), delta);
    return g.concat(&.{ try g.sliceAxis(noise, 1, 0, Config.T1_SLOT), t1, try g.sliceAxis(noise, 1, Config.T1_SLOT + 1, len) }, 1);
}

pub fn maskIds(out: []i32, mask_id: u32) void {
    for (out, 1..) |*v, i| v.* = @intCast(mask_id + i);
}

pub fn forwardBlock(
    model: *const dflash.DflashModel,
    d: *const Draft,
    ctx: *dflash.DflashCtx,
    noise: Array,
    anchor_pos: usize,
) !Array {
    const s = model.s;
    const cfg = &model.config;
    const dm = d.config;
    var g = Graph.init(model.allocator, s);
    defer g.deinit();
    const hc: c_int = @intCast(dm.hc_count);
    const hidden: c_int = @intCast(cfg.hidden_size);
    const q_len: u32 = @intCast(ops.shape(noise)[1]);
    const ctx_len = ctx.cache.step;
    std.debug.assert(anchor_pos == ctx.absLen());
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));

    const streams: [Config.MAX_HC]Array = @splat(noise);
    var x = try g.concat(streams[0..dm.hc_count], 2);

    const swa_skip: usize = @min(ctx_len, (anchor_pos -| (cfg.sliding_window - 1)) -| ctx.base_pos);
    var swa_mask: ?Array = null;
    for (model.layers) |*lw| {
        if (lw.layer_type == .sliding_attention) {
            swa_mask = try dflash.buildBlockMask(.sliding_attention, ctx.base_pos + swa_skip, ctx_len - swa_skip, anchor_pos, q_len, cfg.sliding_window, cfg.is_causal, s);
            break;
        }
    }
    defer if (swa_mask) |m| {
        _ = mlx.mlx_array_free(m);
    };

    for (model.layers, d.layers, 0..) |*lw, *dl, li| {
        const a = try mix(&g, &dl.attn, x, hc, hidden, cfg.rms_norm_eps);
        var attn_in = a.mixed;
        var finish_dyn: ?Array = null;
        if (lw.attention_conv) |*cv| {
            const prep = try dflash.convPrepare(cv, a.mixed, cfg.conv_kernel_size, cfg.conv_group_size, s);
            attn_in = try g.adopt(prep.hidden);
            finish_dyn = try g.adopt(prep.finish_dyn);
        }
        const q_dim: c_int = @intCast(cfg.num_attention_heads * cfg.head_dim);
        const kv_dim: c_int = @intCast(cfg.num_key_value_heads * cfg.head_dim);
        var q_raw: Array = undefined;
        var k_raw: Array = undefined;
        var v_raw: Array = undefined;
        if (lw.qkv) |*fused| {
            const all = try lin(&g, fused, attn_in);
            q_raw = try g.sliceAxis(all, 2, 0, q_dim);
            k_raw = try g.sliceAxis(all, 2, q_dim, q_dim + kv_dim);
            v_raw = try g.sliceAxis(all, 2, q_dim + kv_dim, q_dim + 2 * kv_dim);
        } else {
            q_raw = try lin(&g, &lw.q, attn_in);
            k_raw = try lin(&g, &lw.k, attn_in);
            v_raw = try lin(&g, &lw.v, attn_in);
        }
        const q = try heads(&g, q_raw, cfg.num_attention_heads, cfg.head_dim, lw.q_norm, cfg.rms_norm_eps, dm.rotary_dims, cfg.rope_theta, anchor_pos);
        const bk = try heads(&g, k_raw, cfg.num_key_value_heads, cfg.head_dim, lw.k_norm, cfg.rms_norm_eps, dm.rotary_dims, cfg.rope_theta, anchor_pos);
        const bv = try heads(&g, v_raw, cfg.num_key_value_heads, cfg.head_dim, null, cfg.rms_norm_eps, dm.rotary_dims, cfg.rope_theta, anchor_pos);

        const view = try ctx.cache.update(@intCast(li), bk, bv, s, 0);
        const skip: usize = if (lw.layer_type == .sliding_attention) swa_skip else 0;
        var kv_k = view.k;
        var kv_v = view.v;
        if (skip > 0) {
            kv_k = try g.sliceAxis(view.k, 2, @intCast(skip), ops.shape(view.k)[2]);
            kv_v = try g.sliceAxis(view.v, 2, @intCast(skip), ops.shape(view.v)[2]);
        }
        const mask: ops.Mask = if (lw.layer_type == .sliding_attention and swa_mask != null) .{ .array = swa_mask.? } else .none;
        var attn = try g.mergeHeads(try g.sdpa(q, kv_k, kv_v, scale, mask));
        if (dl.out_gate) |*og| attn = try g.mul(attn, try g.sigmoid(try lin(&g, og, attn_in)));
        var attn_out = try lin(&g, &lw.o, attn);
        if (lw.attention_conv) |*cv| attn_out = try g.adopt(try dflash.convFinish(cv, attn_out, finish_dyn.?, cfg.conv_group_size, s));
        x = try combine(&g, &dl.attn, x, a.normed, try clip(&g, attn_out, dm.clip_attn), hc, hidden);

        const m = try mix(&g, &dl.mlp, x, hc, hidden, cfg.rms_norm_eps);
        var mlp_in = m.mixed;
        var mlp_dyn: ?Array = null;
        if (lw.mlp_conv) |*cv| {
            const prep = try dflash.convPrepare(cv, m.mixed, cfg.conv_kernel_size, cfg.conv_group_size, s);
            mlp_in = try g.adopt(prep.hidden);
            mlp_dyn = try g.adopt(prep.finish_dyn);
        }
        var gate_raw: Array = undefined;
        var up_raw: Array = undefined;
        if (lw.gate_up) |*fused| {
            const inter: c_int = @intCast(cfg.intermediate_size);
            const all = try lin(&g, fused, mlp_in);
            gate_raw = try g.sliceAxis(all, 2, 0, inter);
            up_raw = try g.sliceAxis(all, 2, inter, 2 * inter);
        } else {
            gate_raw = try lin(&g, &lw.gate, mlp_in);
            up_raw = try lin(&g, &lw.up, mlp_in);
        }
        const act = try g.adopt(try dflash.swiglu(gate_raw, up_raw, s));
        var mlp_out = try lin(&g, &lw.down, act);
        if (lw.mlp_conv) |*cv| mlp_out = try g.adopt(try dflash.convFinish(cv, mlp_out, mlp_dyn.?, cfg.conv_group_size, s));
        x = try combine(&g, &dl.mlp, x, m.normed, try clip(&g, mlp_out, dm.clip_mlp), hc, hidden);
    }

    try ctx.cache.truncate(ctx_len, s);
    const last = try mix(&g, &d.final, x, hc, hidden, cfg.rms_norm_eps);
    return g.escape(last.mixed);
}

test "dmtp: the suffix slots carry consecutive mask ids after the released base" {
    var ids: [6]i32 = undefined;
    maskIds(&ids, 248280);
    try std.testing.expectEqualSlices(i32, &.{ 248281, 248282, 248283, 248284, 248285, 248286 }, &ids);
}
