//! Per-request DMTP engagement: the head's first token and the draft's suffix, counted before any budget or stop cut.
const std = @import("std");

pub const DmtpStats = struct {
    rounds: u64 = 0,
    t1_accepted: u64 = 0,
    suffix_proposed: u64 = 0,
    suffix_reached: u64 = 0,
    suffix_accepted: u64 = 0,
    committed: u64 = 0,
    head_ns: u64 = 0,
    draft_ns: u64 = 0,

    /// A round that verified `drafts` drafts (T1 first), of which the verifier accepted `raw` before the budget and stop cuts, and committed `committed` tokens.
    pub fn record(self: *DmtpStats, drafts: u32, raw: u32, committed: u32) void {
        self.rounds += 1;
        self.committed += committed;
        self.suffix_proposed += drafts - 1;
        if (raw == 0) return;
        self.t1_accepted += 1;
        self.suffix_reached += @min(raw, drafts - 1);
        self.suffix_accepted += raw - 1;
    }
};

test "DmtpStats: the suffix counts only the positions a round reached" {
    var st = DmtpStats{};
    st.record(7, 0, 1);
    st.record(7, 1, 2);
    st.record(7, 4, 5);
    st.record(7, 7, 8);
    try std.testing.expectEqual(@as(u64, 4), st.rounds);
    try std.testing.expectEqual(@as(u64, 3), st.t1_accepted);
    try std.testing.expectEqual(@as(u64, 24), st.suffix_proposed);
    try std.testing.expectEqual(@as(u64, 1 + 4 + 6), st.suffix_reached);
    try std.testing.expectEqual(@as(u64, 0 + 3 + 6), st.suffix_accepted);
    try std.testing.expectEqual(@as(u64, 16), st.committed);
}
