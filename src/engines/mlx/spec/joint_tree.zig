const std = @import("std");

pub const MAX_ROWS = 16;

pub const Rows = struct {
    parents: [MAX_ROWS]i32 = undefined,
    depth: [MAX_ROWS]i32 = undefined,
    toks: [MAX_ROWS]i32 = undefined,
    len: usize = 0,

    pub fn push(self: *Rows, parent: i32, tok: u32) usize {
        const row = self.len;
        self.parents[row] = parent;
        self.depth[row] = if (parent < 0) 0 else self.depth[@intCast(parent)] + 1;
        self.toks[row] = @intCast(tok);
        self.len += 1;
        return row;
    }
};

pub fn unshared(rows: *const Rows, copy: []const u32) struct { parent: i32, tail: []const u32 } {
    var cur: i32 = 0;
    next: for (copy, 0..) |tok, i| {
        for (1..rows.len) |r| {
            if (rows.parents[r] == cur and rows.toks[r] == @as(i32, @intCast(tok))) {
                cur = @intCast(r);
                continue :next;
            }
        }
        return .{ .parent = cur, .tail = copy[i..] };
    }
    return .{ .parent = cur, .tail = copy[copy.len..] };
}

pub fn appendCopy(rows: *Rows, copy: []const u32, max_rows: usize) usize {
    const u = unshared(rows, copy);
    const room = @min(max_rows, MAX_ROWS - rows.len, u.tail.len);
    var parent = u.parent;
    for (u.tail[0..room]) |tok| parent = @intCast(rows.push(parent, tok));
    return room;
}

test "a copy that leaves the neural nodes at the first divergence adds a chain under the node it shared" {
    var rows: Rows = .{};
    _ = rows.push(-1, 10);
    const a = rows.push(0, 20);
    const lower = rows.push(@intCast(a), 30);
    _ = rows.push(@intCast(lower), 99);
    const added = appendCopy(&rows, &.{ 20, 31, 99, 7 }, 3);
    try std.testing.expectEqual(@as(usize, 3), added);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 1, 2, 1, 4, 5 }, rows.parents[0..rows.len]);
    try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30, 99, 31, 99, 7 }, rows.toks[0..rows.len]);
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, 2, 3, 2, 3, 4 }, rows.depth[0..rows.len]);
}

test "the same token under two parents is two rows, one under one parent is shared" {
    var rows: Rows = .{};
    _ = rows.push(-1, 10);
    const a = rows.push(0, 20);
    _ = rows.push(@intCast(a), 30);
    try std.testing.expectEqual(@as(usize, 0), appendCopy(&rows, &.{ 20, 30 }, 4));
    try std.testing.expectEqual(@as(usize, 3), rows.len);
    try std.testing.expectEqual(@as(usize, 1), appendCopy(&rows, &.{30}, 4));
    try std.testing.expectEqual(@as(i32, 0), rows.parents[3]);
    try std.testing.expectEqual(@as(i32, 1), rows.depth[3]);
}

test "a copy stays inside the row budget and never past its own rows" {
    var rows: Rows = .{};
    _ = rows.push(-1, 10);
    for (0..13) |i| _ = rows.push(0, @intCast(100 + i));
    try std.testing.expectEqual(@as(usize, 2), appendCopy(&rows, &.{ 1, 2, 3, 4 }, 4));
    try std.testing.expectEqual(@as(usize, MAX_ROWS), rows.len);
    var empty: Rows = .{};
    _ = empty.push(-1, 10);
    try std.testing.expectEqual(@as(usize, 0), appendCopy(&empty, &.{}, 4));
    try std.testing.expectEqual(@as(usize, 1), appendCopy(&empty, &.{5}, 1));
}
