//! The DMTP contract of a DFlash2 draft's `dflash_config`, refused by name when it leaves the released one.
const std = @import("std");
const Contract = @import("../../../../sdk/spec/dflash_contract.zig").Contract;

pub const Config = struct {
    hc_count: u32,
    hc_lowrank: u32,
    rotary_dims: u32,
    output_gate: bool,
    clip_mlp: f32,
    clip_attn: f32,
    t1_rank: u32,
    t1_eps: f32,
    scored_slots: u32,

    pub const T1_SLOT: u32 = 1;
    pub const KNOWN_PREFIX: u32 = 2;
    pub const MAX_HC: u32 = 8;
};

fn uint(v: ?std.json.Value) ?u32 {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn float(v: ?std.json.Value) ?f32 {
    const x = v orelse return null;
    return switch (x) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        .null => 0,
        else => null,
    };
}

fn flag(c: Contract, key: []const u8) bool {
    const v = c.get(key) orelse return false;
    return v == .bool and v.bool;
}

fn text(c: Contract, key: []const u8) ?[]const u8 {
    const v = c.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

pub fn parse(c: Contract, head_dim: u32, block_size: u32) !?Config {
    const hc = flag(c, "use_hc");
    const prefix = flag(c, "mtp_prefix");
    if (!hc and !prefix) return null;
    if (!hc or !prefix) return error.UnsupportedDmtpContract;

    if (!std.mem.eql(u8, text(c, "hc_method") orelse "", "gated_residual_simple")) return error.UnsupportedDmtpContract;
    if (!flag(c, "hc_per_branch_norm") or !flag(c, "use_final_hc_mixer")) return error.UnsupportedDmtpContract;
    if (c.get("has_final_layernorm")) |v| if (v != .bool or v.bool) return error.UnsupportedDmtpContract;
    if (flag(c, "use_pre_fc_norm") or flag(c, "mtp_drop_anchor") or flag(c, "mtp_t1_fusion")) return error.UnsupportedDmtpContract;
    if (!std.mem.eql(u8, text(c, "mask_mode") orelse "", "consecutive")) return error.UnsupportedDmtpContract;
    if (c.get("rope_is_neox_style")) |v| if (v != .bool or !v.bool) return error.UnsupportedDmtpContract;

    const zcg = c.get("zero_centered_gamma") orelse return error.UnsupportedDmtpContract;
    if (zcg != .object) return error.UnsupportedDmtpContract;
    inline for (.{ "block_norms", "hidden_norm", "hc_norm" }) |k| {
        const v = zcg.object.get(k) orelse return error.UnsupportedDmtpContract;
        if (v != .bool or !v.bool) return error.UnsupportedDmtpContract;
    }

    if (!std.mem.eql(u8, text(c, "mtp_t1_residual_type") orelse "", "frozen_t1_lowrank_rmsnorm")) return error.UnsupportedDmtpContract;
    if (!flag(c, "mtp_t1_residual") or flag(c, "mtp_t1_residual_norm_zero_centered_gamma")) return error.UnsupportedDmtpContract;
    if ((uint(c.get("mtp_t1_input_slot")) orelse Config.T1_SLOT) != Config.T1_SLOT) return error.UnsupportedDmtpContract;
    if ((uint(c.get("known_prefix_tokens")) orelse Config.KNOWN_PREFIX) != Config.KNOWN_PREFIX) return error.UnsupportedDmtpContract;

    const scored = c.get("scored_query_slots") orelse return error.UnsupportedDmtpContract;
    if (scored != .array or scored.array.items.len + 2 != block_size) return error.UnsupportedDmtpContract;
    for (scored.array.items, 0..) |item, i| {
        if (uint(item) != @as(u32, @intCast(i + 1))) return error.UnsupportedDmtpContract;
    }

    const partial = float(c.get("partial_rotary_factor")) orelse 1.0;
    const rotary: u32 = @intFromFloat(@round(@as(f32, @floatFromInt(head_dim)) * partial));
    if (rotary == 0 or rotary > head_dim or rotary % 2 != 0) return error.UnsupportedDmtpContract;

    const rank = uint(c.get("mtp_t1_residual_rank")) orelse return error.UnsupportedDmtpContract;
    const lowrank = uint(c.get("hc_lowrank")) orelse return error.UnsupportedDmtpContract;
    const count = uint(c.get("hc_count")) orelse return error.UnsupportedDmtpContract;
    if (rank == 0 or lowrank == 0 or count < 2 or count > Config.MAX_HC) return error.UnsupportedDmtpContract;

    return .{
        .hc_count = count,
        .hc_lowrank = lowrank,
        .rotary_dims = rotary,
        .output_gate = flag(c, "use_attn_output_gate"),
        .clip_mlp = float(c.get("clip_mlp_output")) orelse 0,
        .clip_attn = float(c.get("clip_attn_output")) orelse 0,
        .t1_rank = rank,
        .t1_eps = float(c.get("mtp_t1_residual_eps")) orelse 1e-6,
        .scored_slots = @intCast(scored.array.items.len),
    };
}

pub fn verifyWidth(cfg: Config) u32 {
    return Config.KNOWN_PREFIX + cfg.scored_slots;
}

const testing = std.testing;

const PINNED =
    \\{"hidden_size":2048,"head_dim":256,"partial_rotary_factor":0.25,"block_size":8,"dflash_config":{
    \\"block_size":8,"mask_token_id":248280,"target_layer_ids":[0,10,20,30,39],"partial_rotary_factor":0.25,
    \\"rope_is_neox_style":true,"use_hc":true,"hc_count":4,"hc_lowrank":256,"hc_method":"gated_residual_simple",
    \\"hc_per_branch_norm":true,"use_final_hc_mixer":true,"has_final_layernorm":false,"use_pre_fc_norm":false,
    \\"zero_centered_gamma":{"block_norms":true,"hidden_norm":true,"pre_fc_norm":true,"hc_norm":true},
    \\"use_attn_output_gate":true,"clip_attn_output":null,"clip_mlp_output":1000.0,
    \\"mask_mode":"consecutive","mtp_prefix":true,"mtp_t1_residual":true,"mtp_t1_residual_type":"frozen_t1_lowrank_rmsnorm",
    \\"mtp_t1_residual_rank":256,"mtp_t1_residual_eps":1e-06,"mtp_t1_residual_norm_zero_centered_gamma":false,
    \\"mtp_drop_anchor":false,"mtp_t1_fusion":false,"known_prefix_tokens":2,"mtp_t1_input_slot":1,
    \\"scored_query_slots":[1,2,3,4,5,6]}}
;

fn parsePinned(edits: []const [2][]const u8) !?Config {
    var json = try testing.allocator.dupe(u8, PINNED);
    defer testing.allocator.free(json);
    for (edits) |e| {
        const next = try std.mem.replaceOwned(u8, testing.allocator, json, e[0], e[1]);
        testing.allocator.free(json);
        json = next;
    }
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, json, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    return parse(.{ .nested = root.get("dflash_config").?.object, .root = root }, 256, 8);
}

test "dmtp config: the released draft contract parses to its rank, rotary width and scored slots" {
    const cfg = (try parsePinned(&.{})).?;
    try testing.expectEqual(@as(u32, 4), cfg.hc_count);
    try testing.expectEqual(@as(u32, 256), cfg.hc_lowrank);
    try testing.expectEqual(@as(u32, 64), cfg.rotary_dims);
    try testing.expectEqual(@as(u32, 256), cfg.t1_rank);
    try testing.expectEqual(@as(f32, 1000), cfg.clip_mlp);
    try testing.expectEqual(@as(f32, 0), cfg.clip_attn);
    try testing.expectEqual(@as(u32, 8), verifyWidth(cfg));
}

test "dmtp config: a plain DFlash2 contract declares no dual-anchor draft" {
    try testing.expectEqual(@as(?Config, null), try parsePinned(&.{ .{ "\"use_hc\":true,", "" }, .{ "\"mtp_prefix\":true,", "" } }));
}

test "dmtp config: a contract outside the released checkpoint's is refused by name" {
    for ([_][2][]const u8{
        .{ "\"gated_residual_simple\"", "\"gated_residual\"" },
        .{ "\"has_final_layernorm\":false", "\"has_final_layernorm\":true" },
        .{ "\"mtp_t1_residual_type\":\"frozen_t1_lowrank_rmsnorm\"", "\"mtp_t1_residual_type\":\"linear\"" },
        .{ "\"mtp_t1_input_slot\":1", "\"mtp_t1_input_slot\":2" },
        .{ "\"scored_query_slots\":[1,2,3,4,5,6]", "\"scored_query_slots\":[1,2,3,4,5]" },
        .{ "\"block_norms\":true", "\"block_norms\":false" },
        .{ "\"mtp_drop_anchor\":false", "\"mtp_drop_anchor\":true" },
        .{ "\"mask_mode\":\"consecutive\"", "\"mask_mode\":\"fixed\"" },
    }) |edit| {
        try testing.expectError(error.UnsupportedDmtpContract, parsePinned(&.{edit}));
    }
}
