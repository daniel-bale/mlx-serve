const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const dflash_mod = @import("dflash/dflash.zig");
const fixture = @import("dflash/dmtp_fixture.zig");

const Fx = dflash_mod.TinyFix;

fn writeStr(io: std.Io, dir: std.Io.Dir, name: []const u8, data: []const u8) !void {
    try dir.writeFile(io, .{ .sub_path = name, .data = data });
}

test "scratch: write a servable tiny DMTP pack" {
    const out_c = std.c.getenv("DMTP_SERVE_PACK_OUT") orelse return error.SkipZigTest;
    const out = std.mem.span(out_c);
    const io = std.Io.Threaded.global_single_threaded.io();
    const s = mlx.gpuStream();
    var root = try std.Io.Dir.openDirAbsolute(io, out, .{});
    defer root.close(io);
    try root.createDirPath(io, "trunk");
    try root.createDirPath(io, "draft");
    var trunk = try root.openDir(io, "trunk", .{});
    defer trunk.close(io);
    var draft = try root.openDir(io, "draft", .{});
    defer draft.close(io);
    var tp: [512]u8 = undefined;
    const trunk_path = tp[0..try trunk.realPath(io, &tp)];
    var dp: [512]u8 = undefined;
    const draft_path = dp[0..try draft.realPath(io, &dp)];

    try writeStr(io, trunk, "config.json",
        \\{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5","hidden_size":64,"intermediate_size":128,
        \\ "num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"vocab_size":128,
        \\ "rms_norm_eps":1e-6,"full_attention_interval":4,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],
        \\ "linear_num_key_heads":2,"linear_num_value_heads":8,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,
        \\ "max_position_embeddings":2048,"rope_parameters":{"rope_theta":10000.0,"partial_rotary_factor":0.25},
        \\ "attn_output_gate":true,"eos_token_id":2,"tie_word_embeddings":false},
        \\ "eos_token_id":2,"tie_word_embeddings":false}
    );
    {
        const map = mlx.mlx_map_string_to_array_new();
        defer _ = mlx.mlx_map_string_to_array_free(map);
        const meta = mlx.mlx_map_string_to_string_new();
        defer _ = mlx.mlx_map_string_to_string_free(meta);
        const q_out = Fx.N_HEADS * Fx.HEAD_DIM;
        const kv_out = Fx.N_KV * Fx.HEAD_DIM;
        const p = "language_model.model.";
        try Fx.putW(map, p ++ "embed_tokens.weight", Fx.VOCAB, Fx.HIDDEN, 1, s);
        try Fx.putW(map, "language_model.lm_head.weight", Fx.VOCAB, Fx.HIDDEN, 2, s);
        try Fx.putNorm(map, p ++ "norm.weight", Fx.HIDDEN, s);
        var kb: [128]u8 = undefined;
        for (0..Fx.TRUNK_LAYERS) |li| {
            try Fx.putNorm(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.input_layernorm.weight", .{li}), Fx.HIDDEN, s);
            try Fx.putNorm(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.post_attention_layernorm.weight", .{li}), Fx.HIDDEN, s);
            if (li < 3) {
                const qkv = 2 * 2 * 128 + 8 * 128;
                try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.linear_attn.in_proj_qkv.weight", .{li}), qkv, Fx.HIDDEN, 80, s);
                try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.linear_attn.in_proj_z.weight", .{li}), 8 * 128, Fx.HIDDEN, 81, s);
                try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.linear_attn.in_proj_a.weight", .{li}), 8, Fx.HIDDEN, 82, s);
                try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.linear_attn.in_proj_b.weight", .{li}), 8, Fx.HIDDEN, 83, s);
                const conv = try Fx.bf16ArrShaped(&[_]c_int{ qkv, 4, 1 }, 84, s);
                defer _ = mlx.mlx_array_free(conv);
                try Fx.put(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.linear_attn.conv1d.weight", .{li}), conv);
                try Fx.putNorm(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.linear_attn.A_log", .{li}), 8, s);
                try Fx.putNorm(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.linear_attn.dt_bias", .{li}), 8, s);
                try Fx.putNorm(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.linear_attn.norm.weight", .{li}), 128, s);
                try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.linear_attn.out_proj.weight", .{li}), Fx.HIDDEN, 8 * 128, 85, s);
                try Fx.putNorm(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.input_layernorm.weight", .{li}), Fx.HIDDEN, s);
                try Fx.putNorm(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.post_attention_layernorm.weight", .{li}), Fx.HIDDEN, s);
                try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.mlp.gate_proj.weight", .{li}), Fx.INTER, Fx.HIDDEN, 50 + li, s);
                try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.mlp.up_proj.weight", .{li}), Fx.INTER, Fx.HIDDEN, 60 + li, s);
                try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.mlp.down_proj.weight", .{li}), Fx.HIDDEN, Fx.INTER, 70 + li, s);
                continue;
            }
            try Fx.putNorm(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.self_attn.q_norm.weight", .{li}), Fx.HEAD_DIM, s);
            try Fx.putNorm(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.self_attn.k_norm.weight", .{li}), Fx.HEAD_DIM, s);
            try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.self_attn.q_proj.weight", .{li}), 2 * q_out, Fx.HIDDEN, 10 + li, s);
            try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.self_attn.k_proj.weight", .{li}), kv_out, Fx.HIDDEN, 20 + li, s);
            try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.self_attn.v_proj.weight", .{li}), kv_out, Fx.HIDDEN, 30 + li, s);
            try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.self_attn.o_proj.weight", .{li}), Fx.HIDDEN, q_out, 40 + li, s);
            try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.mlp.gate_proj.weight", .{li}), Fx.INTER, Fx.HIDDEN, 50 + li, s);
            try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.mlp.up_proj.weight", .{li}), Fx.INTER, Fx.HIDDEN, 60 + li, s);
            try Fx.putW(map, try std.fmt.bufPrint(&kb, p ++ "layers.{d}.mlp.down_proj.weight", .{li}), Fx.HIDDEN, Fx.INTER, 70 + li, s);
        }
        const f = try std.fmt.allocPrintSentinel(std.testing.allocator, "{s}/model.safetensors", .{trunk_path}, 0);
        defer std.testing.allocator.free(f);
        try mlx.check(mlx.mlx_save_safetensors(f.ptr, map, meta));
    }
    {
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
        const f = try std.fmt.allocPrintSentinel(std.testing.allocator, "{s}/model-mtp.safetensors", .{trunk_path}, 0);
        defer std.testing.allocator.free(f);
        try mlx.check(mlx.mlx_save_safetensors(f.ptr, map, meta));
    }
    try fixture.write(io, draft, draft_path, s);
}
