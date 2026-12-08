//! The released DMTP draft pack loaded and run on synthetic target inputs.
const std = @import("std");
const env = @import("../../../../env.zig");
const mlx = @import("../../../../mlx/ffi.zig");
const ops = @import("../../../../mlx/ops.zig");
const dflash_mod = @import("dflash.zig");
const dmtp_mod = @import("dmtp.zig");
const fixture = @import("dmtp_fixture.zig");

const testing = std.testing;

fn randn(g: *ops.Graph, rows: usize, width: usize, seed: u64) !mlx.mlx_array {
    var prng = std.Random.DefaultPrng.init(seed);
    const buf = try testing.allocator.alloc(f32, rows * width);
    defer testing.allocator.free(buf);
    for (buf) |*x| x.* = prng.random().floatNorm(f32) * 0.5;
    const f = try g.fromSlice(f32, buf, &.{ 1, @intCast(rows), @intCast(width) });
    return g.astype(f, .bfloat16);
}

test "released DMTP pack: the loader reads every tensor and the conditioned draft block is finite" {
    const path = env.get(.DMTP_TEST_PACK) orelse return error.SkipZigTest;
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const flag = env.override(.MLX_SERVE_DMTP, "1");
    defer flag.restore();
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();
    var m = try dflash_mod.loadDflashQuant(io, testing.allocator, s, std.mem.span(path), 0);
    defer m.deinit();
    const d = &m.dmtp.?;
    try testing.expectEqual(@as(u32, 4), d.config.hc_count);
    try testing.expectEqual(@as(u32, 64), d.config.rotary_dims);
    try testing.expectEqual(@as(u32, 256), d.config.t1_rank);
    try testing.expectEqual(@as(u32, 248280), m.config.mask_token_id);
    try testing.expectEqual(@as(usize, 5), m.layers.len);

    var g = ops.Graph.init(testing.allocator, s);
    defer g.deinit();
    const hidden: usize = m.config.hidden_size;
    var ctx = try dflash_mod.DflashCtx.init(testing.allocator, &m, 0);
    defer ctx.deinit();
    const ctx_rows: usize = 12;
    var caps: [5]mlx.mlx_array = undefined;
    for (&caps, 0..) |*c, i| c.* = try randn(&g, ctx_rows, hidden, 100 + i);
    try dflash_mod.appendContext(&m, &ctx, &caps, 0);

    const noise = try randn(&g, 8, hidden, 7);
    const h_mtp = try randn(&g, 1, hidden, 8);
    const conditioned = try dmtp_mod.conditionNoise(&g, d, noise, h_mtp, d.config.t1_eps);
    const base = try g.adopt(try dflash_mod.forwardBlock(&m, &ctx, noise, ctx_rows));
    const with = try g.adopt(try dflash_mod.forwardBlock(&m, &ctx, conditioned, ctx_rows));
    try testing.expectEqualSlices(c_int, &.{ 1, 8, @intCast(hidden) }, ops.shape(with));
    try testing.expectEqual(ctx_rows, ctx.cache.step);

    const a = try fixture.host(&g, base);
    const b = try fixture.host(&g, with);
    var moved: f32 = 0;
    for (a, b) |x, y| {
        try testing.expect(std.math.isFinite(x) and std.math.isFinite(y));
        moved = @max(moved, @abs(x - y));
    }
    try testing.expect(moved > 0);
}
