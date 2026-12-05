//! Publish completed CPU preparation as a fence-owned flight.
use super::*;

/// Called only while holding submitted and LINE. The flight is visible
/// before its following guest writes, including for retained present lists.
pub(super) fn publish(
    line: &mut Line,
    fence: u64,
    sent: Sent,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    count: usize,
) {
    // The footprint was compacted outside LINE. Keep the union exact,
    // including the flight currently in the relay's hands.
    debug_assert_eq!(count, order.len().max(1));
    crate::intervals::extend_coalesced(&mut line.written, sent.written_ranges.iter().copied());
    line.lists = line.lists.checked_add(count).expect("flight list count");
    line.target = fence;
    line.transient_bytes = line.transient_bytes.saturating_add(sent.transient_bytes);
    observe_flight_bytes(line.transient_bytes);
    line.line.push_back(Late::Run(Flight {
        transient_bytes: sent.transient_bytes,
        number: sent.number,
        audit: sent.audit,
        _texture_preludes: sent._texture_preludes,
        fence,
        submitted_at: std::time::Instant::now(),
        lists,
        order,
        card: sent.card,
        back: sent.back,
        own: sent.own,
        written_ranges: sent.written_ranges,
    }));
    line.line.extend(
        sent.writes
            .into_iter()
            .map(|(at, what, bytes)| Late::Write(at, what, bytes)),
    );
}
