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

pub fn appendDivergence(rows: *Rows, copy: []const u32) bool {
    const u = unshared(rows, copy);
    if (u.tail.len == 0 or rows.len == MAX_ROWS) return false;
    _ = rows.push(u.parent, u.tail[0]);
    return true;
}

test "the copy's first unshared token is one row under the node it shared, and nothing else of it" {
    var rows: Rows = .{};
    _ = rows.push(-1, 10);
    const a = rows.push(0, 20);
    const lower = rows.push(@intCast(a), 30);
    _ = rows.push(@intCast(lower), 99);
    try std.testing.expect(appendDivergence(&rows, &.{ 20, 31, 99, 7 }));
    try std.testing.expectEqual(@as(usize, 5), rows.len);
    try std.testing.expectEqual(@as(i32, 1), rows.parents[4]);
    try std.testing.expectEqual(@as(i32, 31), rows.toks[4]);
    try std.testing.expectEqual(@as(i32, 2), rows.depth[4]);
}

test "the same token under two parents is two rows, one under one parent is shared" {
    var rows: Rows = .{};
    _ = rows.push(-1, 10);
    const a = rows.push(0, 20);
    _ = rows.push(@intCast(a), 30);
    try std.testing.expect(!appendDivergence(&rows, &.{ 20, 30 }));
    try std.testing.expectEqual(@as(usize, 3), rows.len);
    try std.testing.expect(appendDivergence(&rows, &.{30}));
    try std.testing.expectEqual(@as(i32, 0), rows.parents[3]);
    try std.testing.expectEqual(@as(i32, 1), rows.depth[3]);
}

test "a full row budget and an empty copy add nothing" {
    var rows: Rows = .{};
    _ = rows.push(-1, 10);
    for (1..MAX_ROWS) |i| _ = rows.push(0, @intCast(100 + i));
    try std.testing.expect(!appendDivergence(&rows, &.{ 1, 2 }));
    var empty: Rows = .{};
    _ = empty.push(-1, 10);
    try std.testing.expect(!appendDivergence(&empty, &.{}));
}
