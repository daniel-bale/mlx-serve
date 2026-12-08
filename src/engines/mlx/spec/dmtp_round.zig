//! A DMTP round: the MTP head drafts T1, the dual-anchor draft conditions on [A, T1] and drafts the suffix, one verify.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const io_util = @import("../../../sdk/util/io_util.zig");
const dflash_mod = @import("dflash/dflash.zig");
const dmtp_mod = @import("dflash/dmtp.zig");
const dflash_round = @import("dflash.zig");
const Generator = @import("../generate/generator.zig").Generator;
const DrafterStepResult = @import("drafter.zig").DrafterStepResult;
const MAX_ROUND_DRAFTS = @import("mtp_head_ref.zig").MAX_ROUND_DRAFTS;

pub const Round = struct {
    stochastic: bool,
    anchor: u32,
    anchor_pos: usize,
    kv_step_snap: usize,
    tracing: bool,
    ph: *io_util.Stopwatch,
    watch: io_util.Stopwatch,
};

pub const Proposal = struct {
    /// `[1, 1 + scored slots]` int32: T1 from the head, then the draft's suffix.
    draft_ids: mlx.mlx_array,
    off0: usize,
};

pub fn propose(self: *Generator, allocator: std.mem.Allocator, anchor: u32, anchor_pos: usize, ph: ?*io_util.Stopwatch) !Proposal {
    const xfm = self.xfm;
    const model = self.dflash.?;
    const d = &model.dmtp.?;
    const cfg = d.config;
    const hidden: c_int = @intCast(model.config.hidden_size);
    const slots: u32 = cfg.scored_slots;

    var chain = try self.mtpChainInit(allocator, .{ .m_lo = 1, .m_hi = 1, .tau_ln = 0 }, anchor);
    defer chain.deinit(allocator);
    chain.keep_head_x = true;
    const head_cache = &self.mtp_cache.?;
    errdefer head_cache.truncate(chain.off0, xfm.s) catch {};
    try self.mtpChainBuild(&chain, 0, 1);
    const head_x = chain.head_x orelse return error.DmtpHeadInput;
    if (ph) |w| {
        try ops.eval(chain.draft_arrs[0]);
        const ns = w.read();
        self.dmtp_stats.head_ns += ns;
        self.dflash_trace.add(.head, ns);
        w.reset();
    }
    if (ops.shape(head_x)[ops.shape(head_x).len - 1] != hidden) return error.DmtpHeadInput;

    var g = ops.Graph.init(allocator, xfm.s);
    defer g.deinit();
    const mask_ids = try allocator.alloc(i32, slots);
    defer allocator.free(mask_ids);
    dmtp_mod.maskIds(mask_ids, model.config.mask_token_id);
    const masks = try g.fromSlice(i32, mask_ids, &.{@intCast(slots)});
    const t1_row = try g.reshape(try g.astype(chain.draft_arrs[0], .int32), &.{1});
    const ids = try g.reshape(try g.concat(&.{ chain.t1_arr, t1_row, masks }, 0), &.{ 1, @intCast(slots + 2) });
    const embeds = try g.adopt(try xfm.rawEmbedding(ids));
    const noise = try dmtp_mod.conditionNoise(&g, d, embeds, try g.reshape(head_x, &.{ 1, 1, hidden }), cfg.t1_eps);
    const dctx = &self.dflash_ctx.?;
    const ctx_rows = dctx.cache.step;
    errdefer dctx.cache.truncate(ctx_rows, xfm.s) catch {};
    const block = try g.adopt(try dflash_mod.forwardBlock(model, dctx, noise, anchor_pos));
    const logits = try g.adopt(try model.draftLogits(xfm, try g.sliceAxis(block, 1, @intCast(dmtp_mod.Config.T1_SLOT), @as(c_int, @intCast(dmtp_mod.Config.T1_SLOT + slots)))));
    const suffix = try g.astype(try g.argmax(logits, 2, false), .int32);
    const draft_ids = g.escape(try g.concat(&.{ try g.reshape(t1_row, &.{ 1, 1 }), suffix }, 1));
    errdefer _ = mlx.mlx_array_free(draft_ids);
    if (ph) |w| {
        try ops.eval(draft_ids);
        const ns = w.read();
        self.dmtp_stats.draft_ns += ns;
        self.dflash_trace.add(.assist, ns);
        w.reset();
    }
    return .{ .draft_ids = draft_ids, .off0 = chain.off0 };
}

pub fn run(self: *Generator, allocator: std.mem.Allocator, r: Round) !DrafterStepResult {
    const p = try propose(self, allocator, r.anchor, r.anchor_pos, if (r.tracing) r.ph else null);
    defer _ = mlx.mlx_array_free(p.draft_ids);
    const slots = self.dflash.?.dmtp.?.config.scored_slots;
    return dflash_round.dflashVerify(self, allocator, .{
        .t1 = r.anchor,
        .m = slots + 1,
        .m_draft = slots + 1,
        .anchor_pos = r.anchor_pos,
        .kv_step_snap = r.kv_step_snap,
        .serial = false,
        .stochastic = r.stochastic,
        .tracing = r.tracing,
        .ph = r.ph,
        .watch = r.watch,
        .draft_ids = p.draft_ids,
        .sel_path = null,
        .draft_q = .{ .ctx = null },
        .mtp_off0 = p.off0,
    });
}

pub fn commitHead(
    self: *Generator,
    allocator: std.mem.Allocator,
    anchor: u32,
    drafts: []const u32,
    accepted: u32,
    verify_hidden_all: mlx.mlx_array,
    off0: usize,
) !void {
    const s = self.xfm.s;
    std.debug.assert(self.mtp_hist_stash == null);
    const n: usize = 1 + @as(usize, accepted);
    var ids: [MAX_ROUND_DRAFTS + 1]i32 = undefined;
    ids[0] = @intCast(anchor);
    for (drafts[0..accepted], ids[1..n]) |dt, *v| v.* = @intCast(dt);
    const stash_ids = mlx.mlx_array_new_data(&ids, &[_]c_int{@intCast(n)}, 1, .int32);
    errdefer _ = mlx.mlx_array_free(stash_ids);
    const pad = if (self.mtpPaddedHistory()) try self.mtpPaddedStash(allocator, anchor, drafts, verify_hidden_all) else null;
    errdefer if (pad) |p| {
        _ = mlx.mlx_array_free(p.ids);
        _ = mlx.mlx_array_free(p.hidden);
    };

    var hist_hidden = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(hist_hidden);
    if (accepted == 0) {
        try mlx.check(mlx.mlx_array_set(&hist_hidden, self.last_hidden));
    } else {
        var g = ops.Graph.init(allocator, s);
        defer g.deinit();
        const kept = try g.sliceAxis(verify_hidden_all, 1, 0, @intCast(accepted));
        try mlx.check(mlx.mlx_array_set(&hist_hidden, try g.concat(&.{ self.last_hidden, kept }, 1)));
    }

    var g = ops.Graph.init(allocator, s);
    defer g.deinit();
    const row = g.escape(try g.sliceAxis(verify_hidden_all, 1, @intCast(accepted), @as(c_int, @intCast(accepted)) + 1));

    self.mtp_hist_stash = .{ .ids = stash_ids, .hidden = hist_hidden, .n = n, .off0 = off0, .pad = pad };
    for (ids[0..n], self.mtp_hist_stash.?.host_ids[0..n]) |v, *dst| dst.* = @intCast(v);
    if (self.has_last_hidden) _ = mlx.mlx_array_free(self.last_hidden);
    self.last_hidden = row;
    self.has_last_hidden = true;
}
