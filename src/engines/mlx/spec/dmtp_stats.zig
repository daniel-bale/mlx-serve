const std = @import("std");

pub const DmtpStats = struct {
    rounds: u64 = 0,
    t1_raw: u64 = 0,
    suffix_proposed: u64 = 0,
    suffix_reached_raw: u64 = 0,
    suffix_accepted_raw: u64 = 0,
    t1_emitted: u64 = 0,
    suffix_emitted: u64 = 0,
    emitted: u64 = 0,
    standalone: u64 = 0,
    head_ns: u64 = 0,
    draft_ns: u64 = 0,

    pub fn record(self: *DmtpStats, drafts: u32, raw: u32, emitted_drafts: u32) void {
        self.rounds += 1;
        self.emitted += 1 + emitted_drafts;
        self.suffix_proposed += drafts - 1;
        self.t1_emitted += @intFromBool(emitted_drafts >= 1);
        self.suffix_emitted += emitted_drafts -| 1;
        if (raw == 0) return;
        self.t1_raw += 1;
        self.suffix_reached_raw += @min(raw, drafts - 1);
        self.suffix_accepted_raw += raw - 1;
    }

    pub fn recordStandalone(self: *DmtpStats) void {
        self.standalone += 1;
        self.emitted += 1;
    }
};

test "DmtpStats: raw acceptance and emitted tokens are counted apart" {
    var st = DmtpStats{};
    st.record(7, 0, 0);
    st.record(7, 1, 1);
    st.record(7, 4, 4);
    st.record(7, 7, 1);
    st.record(7, 3, 1);
    st.recordStandalone();
    try std.testing.expectEqual(@as(u64, 5), st.rounds);
    try std.testing.expectEqual(@as(u64, 4), st.t1_raw);
    try std.testing.expectEqual(@as(u64, 30), st.suffix_proposed);
    try std.testing.expectEqual(@as(u64, 14), st.suffix_reached_raw);
    try std.testing.expectEqual(@as(u64, 11), st.suffix_accepted_raw);
    try std.testing.expectEqual(@as(u64, 4), st.t1_emitted);
    try std.testing.expectEqual(@as(u64, 3), st.suffix_emitted);
    try std.testing.expectEqual(@as(u64, 13), st.emitted);
    try std.testing.expectEqual(@as(u64, 1), st.standalone);
}
