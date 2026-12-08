const std = @import("std");
const builtin = @import("builtin");
const env = @import("../../../env.zig");
const kernelSource = @import("../../../mlx/kernels.zig").source;
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");
const QuantMode = @import("../../quant/params.zig").QuantMode;
const moe_affine4 = @import("moe_affine4.zig");
const testing = std.testing;
const swigluSigTable = @import("../mlp/fused_activations.zig").swigluSigTable;
const groupedExpertReduce = @import("verify_kernels.zig").groupedExpertReduce;
const gatherQmvGateUpRows = @import("gather_qmv_rows.zig").gatherQmvGateUpRows;
const gatherQmvDownReduceRows = @import("down_reduce.zig").gatherQmvDownReduceRows;
const moeRowsFusedEnabled = @import("gather_qmv_rows.zig").moeRowsFusedEnabled;
const parity = @import("../../testing/parity.zig");
const testRandUniformBf16 = parity.testRandUniformBf16;

pub const MAX_TILE: c_int = 4;
pub const MAX_SLOTS: c_int = 64;
pub const MAX_INDICES: c_int = 512;

pub const GROUPED_ROUTE_SOURCE = kernelSource("kernels/moe/grouped_route.metal");
pub const GROUPED_GATEUP_SOURCE = kernelSource("kernels/moe/grouped_gateup.metal");
pub const GROUPED_DOWN_SOURCE = kernelSource("kernels/moe/grouped_down.metal");

var route_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gateup_kernel: ?mlx.mlx_fast_metal_kernel = null;
var down_kernel: ?mlx.mlx_fast_metal_kernel = null;

const RouteCfgKey = struct { m: c_int, topk: c_int, e_max: c_int };
var route_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var route_cfg_key: RouteCfgKey = undefined;

const ProjCfgKey = struct { m: c_int, k: c_int, n: c_int, bits: u32, gs: u32, rows_per_sg: c_int, sgs_per_tg: c_int };
var gateup_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var gateup_cfg_key: ProjCfgKey = undefined;
var down_cfg: ?mlx.mlx_fast_metal_kernel_config = null;
var down_cfg_key: ProjCfgKey = undefined;

var grouped_engaged_logged: bool = false;
var grouped_override: ?bool = null;

pub fn setGroupedOverride(v: ?bool) void {
    if (builtin.is_test) grouped_override = v;
}

pub fn groupedEnabled() bool {
    if (builtin.is_test) {
        if (grouped_override) |v| return v;
    }
    return moeRowsFusedEnabled();
}

pub fn servesQuant(mode: QuantMode, bits: u32, group_size: u32) bool {
    return mode == .affine and
        moe_affine4.servesBits(@intCast(bits)) and
        (group_size == 32 or group_size == 64 or group_size == 128);
}

fn quantServed(gate_qp: anytype, up_qp: anytype, down_qp: anytype, has_expert_scale: bool) bool {
    if (!groupedEnabled() or has_expert_scale) return false;
    if (gate_qp.mode != up_qp.mode or gate_qp.bits != up_qp.bits or gate_qp.group_size != up_qp.group_size) return false;
    return servesQuant(gate_qp.mode, gate_qp.bits, gate_qp.group_size) and
        servesQuant(down_qp.mode, down_qp.bits, down_qp.group_size);
}

pub const VERIFY_MAX_ROWS: c_int = 8;

var verify_arm_cache: ?bool = null;
var verify_arm_override: ?bool = null;

pub fn setVerifyArmOverride(v: ?bool) void {
    if (builtin.is_test) verify_arm_override = v;
}

pub fn eligibleVerify(batch: c_int, seq: c_int, gate_qp: anytype, up_qp: anytype, down_qp: anytype, has_expert_scale: bool) bool {
    const armed = if (builtin.is_test and verify_arm_override != null) verify_arm_override.? else env.onCached(&verify_arm_cache, .MLX_SERVE_MOE_GROUPED_VERIFY);
    if (!armed or batch != 1 or seq < 2 or seq > VERIFY_MAX_ROWS) return false;
    return quantServed(gate_qp, up_qp, down_qp, has_expert_scale);
}

pub const gateup_rows_per_sg: c_int = 2;
pub const gateup_sgs_per_tg: c_int = 4;
pub const down_rows_per_sg: c_int = 2;
pub const down_sgs_per_tg: c_int = 8;

fn getKernel(cache: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, src: [*:0]const u8, header: [*:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (cache.*) |k| return k;
    const iv = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(iv);
    const ov = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(ov);
    const k = mlx.mlx_fast_metal_kernel_new(name, iv, ov, src, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    cache.* = k;
    return k;
}

fn getOut(ov: mlx.mlx_vector_array, idx: usize) !mlx.mlx_array {
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, idx));
    return a;
}

pub fn moeGrouped(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    inds: mlx.mlx_array,
    scores: mlx.mlx_array,
    gw: mlx.mlx_array,
    gs: mlx.mlx_array,
    gb: mlx.mlx_array,
    uw: mlx.mlx_array,
    us: mlx.mlx_array,
    ub: mlx.mlx_array,
    dw: mlx.mlx_array,
    ds: mlx.mlx_array,
    db: mlx.mlx_array,
    gu_bits: u32,
    gu_gs: u32,
    gu_mode: QuantMode,
    dn_bits: u32,
    dn_gs: u32,
    dn_mode: QuantMode,
) !?mlx.mlx_array {
    if (!groupedEnabled() or !mlx.streamIsGpu(s)) return null;
    if (!servesQuant(gu_mode, gu_bits, gu_gs) or !servesQuant(dn_mode, dn_bits, dn_gs)) return null;
    if (x.ctx == null or inds.ctx == null or scores.ctx == null) return null;
    if (gw.ctx == null or gs.ctx == null or gb.ctx == null or uw.ctx == null or us.ctx == null or ub.ctx == null or dw.ctx == null or ds.ctx == null or db.ctx == null) return null;
    if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(scores) != .bfloat16 or mlx.mlx_array_dtype(inds) != .uint32) return null;
    inline for (.{ gw, uw, dw }) |w| if (mlx.mlx_array_dtype(w) != .uint32) return null;
    inline for (.{ gs, gb, us, ub, ds, db }) |sb| if (mlx.mlx_array_dtype(sb) != .bfloat16) return null;

    const xsh = mlx.getShape(x);
    if (!(xsh.len == 2 or (xsh.len == 3 and xsh[1] == 1))) return null;
    const B: c_int = xsh[0];
    const H: c_int = if (xsh.len == 2) xsh[1] else xsh[2];
    const ish = mlx.getShape(inds);
    if (ish.len != 2 or ish[0] != B) return null;
    const topk: c_int = ish[1];
    if (B < 2 or B > MAX_SLOTS or topk != 8) return null;
    const M: c_int = B * topk;
    if (M > MAX_INDICES) return null;

    const gwsh = mlx.getShape(gw);
    const uwsh = mlx.getShape(uw);
    const dwsh = mlx.getShape(dw);
    if (gwsh.len != 3 or uwsh.len != 3 or dwsh.len != 3) return null;
    for (gwsh, uwsh) |a, b| if (a != b) return null;
    const E: c_int = gwsh[0];
    const I: c_int = gwsh[1];
    if (E < 1 or E > 512 or I < 512) return null;
    if (dwsh[0] != E or dwsh[1] != H) return null;
    if (@rem(H, 512) != 0 or @rem(I, 512) != 0) return null;
    const gw_words: c_int = @intCast(@divExact(@as(u32, @intCast(H)) * gu_bits, 32));
    const dw_words: c_int = @intCast(@divExact(@as(u32, @intCast(I)) * dn_bits, 32));
    if (gwsh[2] != gw_words or dwsh[2] != dw_words) return null;
    if (H != 2048 and H != 4096) return null;
    const gu_grps: c_int = @divExact(H, @as(c_int, @intCast(gu_gs)));
    const dn_grps: c_int = @divExact(I, @as(c_int, @intCast(dn_gs)));
    const gssh = mlx.getShape(gs);
    const gbsh = mlx.getShape(gb);
    const ussh = mlx.getShape(us);
    const ubsh = mlx.getShape(ub);
    const dssh = mlx.getShape(ds);
    const dbsh = mlx.getShape(db);
    inline for (.{ gssh, gbsh, ussh, ubsh }) |sh| {
        if (sh.len != 3 or sh[0] != E or sh[1] != I or sh[2] != gu_grps) return null;
    }
    inline for (.{ dssh, dbsh }) |sh| {
        if (sh.len != 3 or sh[0] != E or sh[1] != H or sh[2] != dn_grps) return null;
    }

    var x_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_c);
    try mlx.check(mlx.mlx_contiguous(&x_c, x, false, s));

    var inds_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_flat);
    try mlx.check(mlx.mlx_reshape(&inds_flat, inds, &[_]c_int{M}, 1, s));
    var inds_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inds_c);
    try mlx.check(mlx.mlx_contiguous(&inds_c, inds_flat, false, s));

    const ssh = mlx.getShape(scores);
    var scores_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores_c);
    var scores_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores_3d);
    if (ssh.len == 2) {
        if (ssh[0] != B or ssh[1] != topk) return null;
        try mlx.check(mlx.mlx_contiguous(&scores_c, scores, false, s));
        try mlx.check(mlx.mlx_reshape(&scores_3d, scores_c, &[_]c_int{ B, 1, topk }, 3, s));
    } else if (ssh.len == 3) {
        if (ssh[0] != B or ssh[1] != 1 or ssh[2] != topk) return null;
        try mlx.check(mlx.mlx_contiguous(&scores_3d, scores, false, s));
    } else return null;

    const e_max: c_int = E;
    const rkey = RouteCfgKey{ .m = M, .topk = topk, .e_max = e_max };
    if (route_cfg == null or !std.meta.eql(route_cfg_key, rkey)) {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{M}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{M}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{M * 3}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{1}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E_MAX", e_max));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAX_TILE", MAX_TILE));
        if (route_cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        route_cfg = cfg;
        route_cfg_key = rkey;
    }
    const rk = try getKernel(&route_kernel, "grouped_route", &.{"inds"}, &.{ "inverse", "sorted_rows", "tiles", "tile_count" }, GROUPED_ROUTE_SOURCE, "");
    const r_in = mlx.mlx_vector_array_new_data(&.{inds_c}, 1);
    defer _ = mlx.mlx_vector_array_free(r_in);
    var r_out = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(r_out);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&r_out, rk, r_in, route_cfg.?, s));
    const inverse = try getOut(r_out, 0);
    defer _ = mlx.mlx_array_free(inverse);
    const sorted_rows = try getOut(r_out, 1);
    defer _ = mlx.mlx_array_free(sorted_rows);
    const tiles = try getOut(r_out, 2);
    defer _ = mlx.mlx_array_free(tiles);
    const tile_count = try getOut(r_out, 3);
    defer _ = mlx.mlx_array_free(tile_count);

    const gu_rps = gateup_rows_per_sg;
    const gu_spt = gateup_sgs_per_tg;
    const gu_key = ProjCfgKey{ .m = M, .k = H, .n = I, .bits = gu_bits, .gs = gu_gs, .rows_per_sg = gu_rps, .sgs_per_tg = gu_spt };
    if (gateup_cfg == null or !std.meta.eql(gateup_cfg_key, gu_key)) {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const rows_per_tg = gu_rps * gu_spt;
        const grid_y = @divTrunc(I + rows_per_tg - 1, rows_per_tg) * gu_spt;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ M, I }, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, grid_y, M));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, gu_spt, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", H));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", I));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(gu_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(gu_gs)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROWS_PER_SG", gu_rps));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS_PER_TG", gu_spt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAX_TILE", MAX_TILE));
        if (gateup_cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        gateup_cfg = cfg;
        gateup_cfg_key = gu_key;
    }
    const sigtab = try swigluSigTable(s, .bfloat16, std.heap.c_allocator);
    const gk = try getKernel(
        &gateup_kernel,
        "grouped_gateup",
        &.{ "x", "wg_q", "g_scales", "g_biases", "wu_q", "u_scales", "u_biases", "tiles", "tile_count", "sorted_rows", "sigtab" },
        &.{"y"},
        GROUPED_GATEUP_SOURCE,
        moe_affine4.DOT16,
    );
    const gu_ins = [_]mlx.mlx_array{ x_c, gw, gs, gb, uw, us, ub, tiles, tile_count, sorted_rows, sigtab };
    const gu_iv = mlx.mlx_vector_array_new_data(&gu_ins, gu_ins.len);
    defer _ = mlx.mlx_vector_array_free(gu_iv);
    var gu_ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(gu_ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&gu_ov, gk, gu_iv, gateup_cfg.?, s));
    const act_grouped = try getOut(gu_ov, 0);
    defer _ = mlx.mlx_array_free(act_grouped);

    const dn_rps = down_rows_per_sg;
    const dn_spt = down_sgs_per_tg;
    const dn_key = ProjCfgKey{ .m = M, .k = I, .n = H, .bits = dn_bits, .gs = dn_gs, .rows_per_sg = dn_rps, .sgs_per_tg = dn_spt };
    if (down_cfg == null or !std.meta.eql(down_cfg_key, dn_key)) {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const rows_per_tg = dn_rps * dn_spt;
        const grid_y = @divTrunc(H + rows_per_tg - 1, rows_per_tg) * dn_spt;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ M, H }, 2, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32, grid_y, M));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32, dn_spt, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", I));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "N", H));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "BITS", @intCast(dn_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GS", @intCast(dn_gs)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ROWS_PER_SG", dn_rps));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "SGS_PER_TG", dn_spt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "MAX_TILE", MAX_TILE));
        if (down_cfg) |c| _ = mlx.mlx_fast_metal_kernel_config_free(c);
        down_cfg = cfg;
        down_cfg_key = dn_key;
    }
    const dk = try getKernel(
        &down_kernel,
        "grouped_down",
        &.{ "x", "w_q", "scales", "biases", "tiles", "tile_count" },
        &.{"y"},
        GROUPED_DOWN_SOURCE,
        moe_affine4.DOT16,
    );
    const dn_ins = [_]mlx.mlx_array{ act_grouped, dw, ds, db, tiles, tile_count };
    const dn_iv = mlx.mlx_vector_array_new_data(&dn_ins, dn_ins.len);
    defer _ = mlx.mlx_vector_array_free(dn_iv);
    var dn_ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(dn_ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&dn_ov, dk, dn_iv, down_cfg.?, s));
    const down_grouped = try getOut(dn_ov, 0);
    defer _ = mlx.mlx_array_free(down_grouped);

    const out = (try groupedExpertReduce(s, down_grouped, inverse, scores_3d)) orelse return null;
    if (!grouped_engaged_logged) {
        grouped_engaged_logged = true;
        log.info("[moe] expert-grouped kernel engaged: rows={d} E={d} topk={d} hidden={d} inter={d} gu={d}b/g{d} dn={d}b/g{d}\n", .{ B, E, topk, H, I, gu_bits, gu_gs, dn_bits, dn_gs });
    }
    return out;
}

pub const Bank = struct {
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
    bi: mlx.mlx_array,

    pub fn deinit(self: Bank) void {
        _ = mlx.mlx_array_free(self.w);
        _ = mlx.mlx_array_free(self.sc);
        _ = mlx.mlx_array_free(self.bi);
    }
};

pub fn randBank(rnd: std.Random, e: c_int, n: c_int, k: c_int, bits: u32, gs: u32, s: mlx.mlx_stream) !Bank {
    const words: c_int = @intCast(@divExact(@as(u32, @intCast(k)) * bits, 32));
    const groups: c_int = @divExact(k, @as(c_int, @intCast(gs)));
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    var w = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_random_bits(&w, &[_]c_int{ e, n, words }, 3, 4, key, s));
    const mid: f32 = @as(f32, @floatFromInt((@as(u32, 1) << @intCast(bits)) - 1)) * 0.5;
    const sc = try testRandUniformBf16(rnd, &[_]c_int{ e, n, groups }, 0.001, 0.004, s);
    errdefer _ = mlx.mlx_array_free(sc);
    const bi = try testRandUniformBf16(rnd, &[_]c_int{ e, n, groups }, -0.003 * mid - 0.02, -0.001 * mid + 0.01, s);
    return .{ .w = w, .sc = sc, .bi = bi };
}

fn hostCode(words: []const u32, row_words: usize, row: usize, j: usize, bits: u32) f32 {
    const bit_pos = j * bits;
    const base = row * row_words + bit_pos / 32;
    const shift: u6 = @intCast(bit_pos % 32);
    const hi: u64 = if (shift + bits > 32) words[base + 1] else 0;
    const joined = (@as(u64, words[base]) | (hi << 32)) >> shift;
    return @floatFromInt(joined & ((@as(u64, 1) << @intCast(bits)) - 1));
}

fn hostProject(words: []const u32, scales: []const f32, biases: []const f32, e: usize, n_rows: usize, k: usize, bits: u32, gs: usize, x: []const f32, out: []f32) void {
    const row_words = k * bits / 32;
    const groups = k / gs;
    for (0..n_rows) |r| {
        const row = e * n_rows + r;
        var acc: f64 = 0;
        for (0..k) |j| {
            const grp = row * groups + j / gs;
            acc += @as(f64, hostCode(words, row_words, row, j, bits) * scales[grp] + biases[grp]) * x[j];
        }
        out[r] = @floatCast(acc);
    }
}

pub const HostScales = struct { gate: ?[]const f32 = null, up: ?[]const f32 = null, down_bits: ?u32 = null };

pub fn hostRoutedMoe(a: std.mem.Allocator, s: mlx.mlx_stream, x: []const f32, inds: []const u32, scores: []const f32, g: Bank, u: Bank, d: Bank, bits: u32, gs: u32, rows: usize, hidden: usize, inter: usize, scales: HostScales) ![]f32 {
    if (bits < 2 or bits > 8) return error.OracleBits;
    const down_bits = scales.down_bits orelse bits;
    const topk: usize = 8;
    inline for (.{ g.w, u.w, d.w }) |w| try mlx.check(mlx.mlx_array_eval(w));
    const gw = mlx.mlx_array_data_uint32(g.w).?[0..mlx.mlx_array_size(g.w)];
    const uw = mlx.mlx_array_data_uint32(u.w).?[0..mlx.mlx_array_size(u.w)];
    const dw = mlx.mlx_array_data_uint32(d.w).?[0..mlx.mlx_array_size(d.w)];
    const gsc = try parity.qwen4ReadF32(a, g.sc, s);
    defer a.free(gsc);
    const gbi = try parity.qwen4ReadF32(a, g.bi, s);
    defer a.free(gbi);
    const usc = try parity.qwen4ReadF32(a, u.sc, s);
    defer a.free(usc);
    const ubi = try parity.qwen4ReadF32(a, u.bi, s);
    defer a.free(ubi);
    const dsc = try parity.qwen4ReadF32(a, d.sc, s);
    defer a.free(dsc);
    const dbi = try parity.qwen4ReadF32(a, d.bi, s);
    defer a.free(dbi);
    const out = try a.alloc(f32, rows * hidden);
    errdefer a.free(out);
    const gate = try a.alloc(f32, inter);
    defer a.free(gate);
    const up = try a.alloc(f32, inter);
    defer a.free(up);
    const down = try a.alloc(f32, hidden);
    defer a.free(down);
    for (0..rows) |r| {
        const xr = x[r * hidden ..][0..hidden];
        const acc = try a.alloc(f64, hidden);
        defer a.free(acc);
        @memset(acc, 0);
        for (0..topk) |k| {
            const e: usize = inds[r * topk + k];
            hostProject(gw, gsc, gbi, e, inter, hidden, bits, gs, xr, gate);
            hostProject(uw, usc, ubi, e, inter, hidden, bits, gs, xr, up);
            if (scales.gate) |sg| for (gate) |*gv| {
                gv.* *= sg[e];
            };
            if (scales.up) |su| for (up) |*uv| {
                uv.* *= su[e];
            };
            for (gate, up) |*gv, uv| gv.* = gv.* / (1.0 + @exp(-gv.*)) * uv;
            hostProject(dw, dsc, dbi, e, hidden, inter, down_bits, gs, gate, down);
            for (acc, down) |*av, dv| av.* += @as(f64, scores[r * topk + k]) * dv;
        }
        for (out[r * hidden ..][0..hidden], acc) |*o, av| o.* = @floatCast(av);
    }
    return out;
}

fn runPattern(rnd: std.Random, inds: []u32, rows: usize, experts: u32, pattern: enum { shared, disjoint, random }) void {
    for (0..rows) |row| {
        for (0..8) |k| {
            inds[row * 8 + k] = switch (pattern) {
                .shared => @intCast(k * 7),
                .disjoint => @intCast((row * 8 + k) % experts),
                .random => rnd.uintLessThan(u32, experts),
            };
        }
    }
}

const Parity = struct { s: mlx.mlx_stream, rnd: std.Random, g: Bank, u: Bank, d: Bank, bits: u32, gs: u32, experts: u32 = 256 };

fn verifyCase(p: Parity, rows: usize, pattern: anytype, oracle: bool) !void {
    const a = testing.allocator;
    const b: c_int = @intCast(rows);
    const x = try testRandUniformBf16(p.rnd, &[_]c_int{ b, 2048 }, -1.0, 1.0, p.s);
    defer _ = mlx.mlx_array_free(x);
    const scores = try testRandUniformBf16(p.rnd, &[_]c_int{ b, 8 }, 0.05, 0.3, p.s);
    defer _ = mlx.mlx_array_free(scores);
    const host_inds = try a.alloc(u32, rows * 8);
    defer a.free(host_inds);
    runPattern(p.rnd, host_inds, rows, p.experts, pattern);
    const inds = mlx.mlx_array_new_data(host_inds.ptr, &[_]c_int{ b, 8 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(inds);

    const got3 = (try moeGrouped(p.s, x, inds, scores, p.g.w, p.g.sc, p.g.bi, p.u.w, p.u.sc, p.u.bi, p.d.w, p.d.sc, p.d.bi, p.bits, p.gs, .affine, p.bits, p.gs, .affine)) orelse return error.GroupedDeclined;
    defer _ = mlx.mlx_array_free(got3);
    const gu = (try gatherQmvGateUpRows(p.s, x, p.g.w, p.g.sc, p.g.bi, p.u.w, p.u.sc, p.u.bi, inds, p.bits, p.gs, .affine, null)) orelse return error.RowsGuDeclined;
    defer _ = mlx.mlx_array_free(gu);
    const ref = (try gatherQmvDownReduceRows(p.s, gu, p.d.w, p.d.sc, p.d.bi, inds, scores, p.bits, p.gs, .affine)) orelse return error.RowsDnDeclined;
    defer _ = mlx.mlx_array_free(ref);

    try testing.expectEqual(@as(usize, rows * 2048), mlx.mlx_array_size(got3));
    try testing.expectEqual(@as(usize, rows * 2048), mlx.mlx_array_size(ref));
    const got = try parity.qwen4ReadF32(a, got3, p.s);
    defer a.free(got);
    const want = try parity.qwen4ReadF32(a, ref, p.s);
    defer a.free(want);
    if (parity.rowsWithin(got, want, rows, 2e-3, 2e-2)) |m| {
        std.debug.print("PARITY FAIL vs rows bits={d} gs={d} rows={d} pat={s} at row {d} col {d}\n", .{ p.bits, p.gs, rows, @tagName(pattern), m.row, m.col });
        return error.ParityMismatch;
    }
    if (oracle) {
        const xs = try parity.qwen4ReadF32(a, x, p.s);
        defer a.free(xs);
        const sc = try parity.qwen4ReadF32(a, scores, p.s);
        defer a.free(sc);
        const truth = try hostRoutedMoe(a, p.s, xs, host_inds, sc, p.g, p.u, p.d, p.bits, p.gs, rows, 2048, 512, .{});
        defer a.free(truth);
        for ([_][]const f32{ got, want }, [_][]const u8{ "grouped", "rows" }) |cand, name| {
            if (parity.rowsWithin(cand, truth, rows, 2e-2, 4e-2)) |m| {
                std.debug.print("ORACLE FAIL {s} bits={d} gs={d} rows={d} pat={s} at row {d} col {d}\n", .{ name, p.bits, p.gs, rows, @tagName(pattern), m.row, m.col });
                return error.OracleMismatch;
            }
        }
    }
}

test "grouped_qmv: eligibleVerify takes single-slot 2..8 rows of a served quant only when armed" {
    const qp = struct { mode: QuantMode, bits: u32, group_size: u32 };
    const q8 = qp{ .mode = .affine, .bits = 8, .group_size = 64 };
    const q3 = qp{ .mode = .affine, .bits = 3, .group_size = 64 };
    defer setVerifyArmOverride(null);
    setVerifyArmOverride(false);
    try testing.expect(!eligibleVerify(1, 3, q8, q8, q8, false));
    setVerifyArmOverride(true);
    for (2..9) |seq| try testing.expect(eligibleVerify(1, @intCast(seq), q8, q8, q8, false));
    try testing.expect(eligibleVerify(1, 3, q8, q8, q3, false));
    try testing.expect(!eligibleVerify(1, 1, q8, q8, q8, false));
    try testing.expect(!eligibleVerify(1, 9, q8, q8, q8, false));
    try testing.expect(!eligibleVerify(2, 3, q8, q8, q8, false));
    try testing.expect(!eligibleVerify(1, 3, q8, q8, q8, true));
    try testing.expect(!eligibleVerify(1, 3, qp{ .mode = .nvfp4, .bits = 4, .group_size = 16 }, q8, q8, false));
    try testing.expect(!eligibleVerify(1, 3, q8, qp{ .mode = .affine, .bits = 8, .group_size = 128 }, q8, false));
    try testing.expect(!servesQuant(.affine, 7, 64));
}

test "grouped_qmv: a non-power-of-two expert bank routes by its own size" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    setGroupedOverride(true);
    defer setGroupedOverride(null);
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x00C8);
    const rnd = prng.random();
    const g = try randBank(rnd, 200, 512, 2048, 4, 64, s);
    defer g.deinit();
    const u = try randBank(rnd, 200, 512, 2048, 4, 64, s);
    defer u.deinit();
    const d = try randBank(rnd, 200, 2048, 512, 4, 64, s);
    defer d.deinit();
    const p = Parity{ .s = s, .rnd = rnd, .g = g, .u = u, .d = d, .bits = 4, .gs = 64, .experts = 200 };
    try verifyCase(p, 3, .disjoint, true);
    try verifyCase(p, 8, .random, false);
}

test "grouped_qmv: verify rows match the rows arm and a host oracle across affine widths" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    setGroupedOverride(true);
    defer setGroupedOverride(null);
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x6808ED8);
    const rnd = prng.random();
    for ([_]struct { u32, u32 }{ .{ 4, 64 }, .{ 8, 64 }, .{ 3, 64 }, .{ 5, 32 }, .{ 6, 64 }, .{ 2, 128 } }) |bg| {
        const g = try randBank(rnd, 256, 512, 2048, bg[0], bg[1], s);
        defer g.deinit();
        const u = try randBank(rnd, 256, 512, 2048, bg[0], bg[1], s);
        defer u.deinit();
        const d = try randBank(rnd, 256, 2048, 512, bg[0], bg[1], s);
        defer d.deinit();
        const p = Parity{ .s = s, .rnd = rnd, .g = g, .u = u, .d = d, .bits = bg[0], .gs = bg[1] };
        for ([_]usize{ 2, 3, 5, 8 }) |rows| {
            const oracle = (bg[0] == 8 or bg[0] == 4) and (rows == 3 or rows == 8);
            try verifyCase(p, rows, .shared, false);
            try verifyCase(p, rows, .disjoint, false);
            try verifyCase(p, rows, .random, oracle);
        }
    }
}

test "grouped_qmv: a one-element activation offset and a one-word bank offset match the aligned originals" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    setGroupedOverride(true);
    defer setGroupedOverride(null);
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x0FF5E7);
    const rnd = prng.random();
    for ([_]u32{ 8, 4 }) |bits| {
        const g = try randBank(rnd, 256, 512, 2048, bits, 64, s);
        defer g.deinit();
        const u = try randBank(rnd, 256, 512, 2048, bits, 64, s);
        defer u.deinit();
        const d = try randBank(rnd, 256, 2048, 512, bits, 64, s);
        defer d.deinit();
        const rows: c_int = 4;
        const flat = try testRandUniformBf16(rnd, &[_]c_int{rows * 2048 + 1}, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(flat);
        var x_off = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_off);
        {
            var sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl);
            try mlx.check(mlx.mlx_slice(&sl, flat, &[_]c_int{1}, 1, &[_]c_int{rows * 2048 + 1}, 1, &[_]c_int{1}, 1, s));
            try mlx.check(mlx.mlx_reshape(&x_off, sl, &[_]c_int{ rows, 2048 }, 2, s));
        }
        try mlx.check(mlx.mlx_array_eval(x_off));
        const x_view = mlx.mlx_array_data_uint16(x_off).?[0..@intCast(rows * 2048)];
        try testing.expect(@intFromPtr(x_view.ptr) % 16 != 0);
        const x_host = try testing.allocator.alloc(f32, x_view.len);
        defer testing.allocator.free(x_host);
        for (x_view, x_host) |h, *f| f.* = @bitCast(@as(u32, h) << 16);
        const x_wide = mlx.mlx_array_new_data(x_host.ptr, &[_]c_int{ rows, 2048 }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_wide);
        var x_copy = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_copy);
        try mlx.check(mlx.mlx_astype(&x_copy, x_wide, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(x_copy));
        try testing.expect(@intFromPtr(mlx.mlx_array_data_uint16(x_copy).?) % 16 == 0);

        const words: c_int = @intCast(@divExact(@as(u32, 2048) * bits, 32));
        var big = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(big);
        try mlx.check(mlx.mlx_reshape(&big, g.w, &[_]c_int{-1}, 1, s));
        var padded = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(padded);
        {
            const one = mlx.mlx_array_new_int(0);
            defer _ = mlx.mlx_array_free(one);
            var pad_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(pad_arr);
            try mlx.check(mlx.mlx_full(&pad_arr, &[_]c_int{1}, 1, one, .uint32, s));
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            _ = mlx.mlx_vector_array_append_value(vec, pad_arr);
            _ = mlx.mlx_vector_array_append_value(vec, big);
            try mlx.check(mlx.mlx_concatenate_axis(&padded, vec, 0, s));
        }
        var w_off = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w_off);
        {
            var sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sl);
            const total: c_int = 256 * 512 * words;
            try mlx.check(mlx.mlx_slice(&sl, padded, &[_]c_int{1}, 1, &[_]c_int{total + 1}, 1, &[_]c_int{1}, 1, s));
            try mlx.check(mlx.mlx_reshape(&w_off, sl, &[_]c_int{ 256, 512, words }, 3, s));
        }
        try mlx.check(mlx.mlx_array_eval(w_off));
        try mlx.check(mlx.mlx_array_eval(g.w));
        try testing.expect(@intFromPtr(mlx.mlx_array_data_uint32(w_off).?) % 16 != 0);
        try testing.expect(@intFromPtr(mlx.mlx_array_data_uint32(g.w).?) % 16 == 0);
        try testing.expectEqualSlices(u32, mlx.mlx_array_data_uint32(g.w).?[0..@intCast(256 * 512 * words)], mlx.mlx_array_data_uint32(w_off).?[0..@intCast(256 * 512 * words)]);

        const scores = try testRandUniformBf16(rnd, &[_]c_int{ rows, 8 }, 0.05, 0.3, s);
        defer _ = mlx.mlx_array_free(scores);
        var host_inds: [32]u32 = undefined;
        runPattern(rnd, &host_inds, 4, 256, .random);
        const inds = mlx.mlx_array_new_data(&host_inds, &[_]c_int{ rows, 8 }, 2, .uint32);
        defer _ = mlx.mlx_array_free(inds);

        const control = (try moeGrouped(s, x_copy, inds, scores, g.w, g.sc, g.bi, u.w, u.sc, u.bi, d.w, d.sc, d.bi, bits, 64, .affine, bits, 64, .affine)) orelse return error.GroupedDeclined;
        defer _ = mlx.mlx_array_free(control);
        const want = try parity.qwen4ReadF32(a, control, s);
        defer a.free(want);
        for ([_]struct { x: mlx.mlx_array, w: mlx.mlx_array }{
            .{ .x = x_off, .w = g.w },
            .{ .x = x_copy, .w = w_off },
            .{ .x = x_off, .w = w_off },
        }) |c| {
            const out = (try moeGrouped(s, c.x, inds, scores, c.w, g.sc, g.bi, u.w, u.sc, u.bi, d.w, d.sc, d.bi, bits, 64, .affine, bits, 64, .affine)) orelse return error.GroupedDeclined;
            defer _ = mlx.mlx_array_free(out);
            const got = try parity.qwen4ReadF32(a, out, s);
            defer a.free(got);
            try testing.expectEqual(@as(?parity.RowMismatch, null), parity.rowsWithin(got, want, 4, 0, 0));
        }
    }
}
