//! Test-time MoE top-k norm calibration (Ebing & Glavas, "Watch Your Norms", arXiv:2612.13386, Eq. 4).
//!
//! Serving an MoE with `r` routed experts per token instead of the trained `k_train` and renormalizing the selected
//! weights to sum to 1 shifts the norm the block adds to the residual stream. `token_alpha` rescales the renormalized
//! routed top-r weights of every token by
//!
//!     alpha = sum(p_i, i in top-r) / sum(p_j, j in top-k_train),   p = softmax(router_logits)
//!
//! so they sum to alpha instead of 1. A shared expert's weight is not a routed weight and is left alone. With
//! `r == k_train`, or with calibration off, nothing runs and the routing is the uncalibrated one, bit for bit.
//!
//! Host CLI: `--moe-top-k N` (the override of the config's `num_experts_per_tok`) and
//! `--moe-topk-norm-calibration {none,token_alpha}`, carried to the plugin's MLX-free `config.zig` as registered
//! variables; `--moe-topk-norm-check N` logs N evaluated spot checks (each a GPU sync). The graph ops are
//! `routing.zig`'s `tokenAlpha` / `calibrateTokenAlpha`.

const std = @import("std");
const testing = std.testing;
const env = @import("../../../env.zig");

pub const Calibration = enum(u8) {
    none,
    token_alpha,

    pub fn parse(s: []const u8) ?Calibration {
        return std.meta.stringToEnum(Calibration, s);
    }
};

/// What the launch asked for (`--moe-top-k` / `--moe-topk-norm-calibration` set the variables).
pub const Settings = struct {
    /// Routed experts per token (0 = the model config's `num_experts_per_tok`).
    top_k: u32 = 0,
    calibration: Calibration = .none,

    pub fn fromEnv() Settings {
        const cal = if (env.span(.MLX_SERVE_MOE_TOPK_NORM_CALIBRATION)) |v| Calibration.parse(v) orelse .none else .none;
        return .{ .top_k = env.int(.MLX_SERVE_MOE_TOP_K, u32, 0), .calibration = cal };
    }
};

pub const OverrideError = error{InvalidMoeTopK};

/// Routed experts per token: the CLI override when set, else the config's count as merged; on an MoE (`num_experts`
/// > 0) it must name 1..num_experts experts, whichever layer chose it.
pub fn servedTopK(merged: u32, num_experts: u32, override: u32) OverrideError!u32 {
    if (num_experts == 0) return merged;
    const r = if (override != 0) override else merged;
    if (r == 0 or r > num_experts) return error.InvalidMoeTopK;
    return r;
}

/// The plugin settings key carrying the checkpoint's own `num_experts_per_tok` when a `config_overrides` layer changed
/// it: the engine reads it off its unmerged config (`checkpointTopKOf`), the plugin takes it as k_train.
pub const settings_key = "checkpoint_num_experts_per_tok";

/// `num_experts_per_tok` of a config.json document (root or `text_config`); null when it names none.
pub fn checkpointTopKOf(a: std.mem.Allocator, config_json: []const u8) ?u32 {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), config_json, .{}) catch return null;
    return topKField(doc, "num_experts_per_tok");
}

/// `settings_key` in a plugin settings document; null when absent.
pub fn checkpointTopKFromSettings(a: std.mem.Allocator, settings_json: []const u8) ?u32 {
    if (settings_json.len == 0) return null;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const doc = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), settings_json, .{}) catch return null;
    return topKField(doc, settings_key);
}

fn topKField(doc: std.json.Value, key: []const u8) ?u32 {
    if (doc != .object) return null;
    const obj = if (doc.object.get("text_config")) |tc| (if (tc == .object) tc.object else doc.object) else doc.object;
    const v = obj.get(key) orelse doc.object.get(key) orelse return null;
    return if (v == .integer and v.integer > 0 and v.integer <= std.math.maxInt(u32)) @intCast(v.integer) else null;
}

/// True when `token_alpha` changes anything: calibration on and the served top-k differs from the trained one.
pub fn applies(cal: Calibration, r: u32, k_train: u32) bool {
    return cal == .token_alpha and k_train > 0 and r > 0 and r != k_train;
}

// ── tests ──

test "token_alpha servedTopK: no override keeps the config's value; an override replaces it within num_experts" {
    try testing.expectEqual(@as(u32, 8), try servedTopK(8, 256, 0));
    try testing.expectEqual(@as(u32, 16), try servedTopK(8, 256, 16));
    try testing.expectEqual(@as(u32, 4), try servedTopK(8, 256, 4));
    try testing.expectError(error.InvalidMoeTopK, servedTopK(8, 256, 257));
    try testing.expectEqual(@as(u32, 0), try servedTopK(0, 0, 16)); // a dense model ignores it
    // A merged config count is bounded like the flag.
    try testing.expectError(error.InvalidMoeTopK, servedTopK(257, 256, 0));
    try testing.expectError(error.InvalidMoeTopK, servedTopK(0, 256, 0));
    try testing.expectEqual(@as(u32, 16), try servedTopK(16, 256, 0));
}

test "token_alpha applies: only token_alpha with r != k_train calibrates" {
    try testing.expect(!applies(.none, 16, 8));
    try testing.expect(!applies(.token_alpha, 8, 8));
    try testing.expect(applies(.token_alpha, 16, 8));
    try testing.expect(applies(.token_alpha, 4, 8));
    try testing.expectEqual(Calibration.token_alpha, Calibration.parse("token_alpha").?);
    try testing.expectEqual(Calibration.none, Calibration.parse("none").?);
    try testing.expect(Calibration.parse("global_alpha") == null);
}

test "token_alpha checkpointTopKOf: reads the count at the root or under text_config, and the settings key" {
    const a = testing.allocator;
    try testing.expectEqual(@as(?u32, 8), checkpointTopKOf(a, "{\"text_config\":{\"num_experts_per_tok\":8}}"));
    try testing.expectEqual(@as(?u32, 2), checkpointTopKOf(a, "{\"num_experts_per_tok\":2}"));
    try testing.expectEqual(@as(?u32, null), checkpointTopKOf(a, "{\"hidden_size\":64}"));
    try testing.expectEqual(@as(?u32, 8), checkpointTopKFromSettings(a, "{\"checkpoint_num_experts_per_tok\":8}"));
    try testing.expectEqual(@as(?u32, null), checkpointTopKFromSettings(a, ""));
}

