//! flight state.
use super::*;
mod footprint;
mod retire;
pub(super) use footprint::FlightUsage;
pub(super) use retire::RetiredBatch;

/// The most host lists in the air before the flights are settled
/// (`SCARLETT_LATE_WAIT_LISTS`, 256; `=128` is the value before: with the
/// relay it stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, runs 158, 159 and 162;
/// 32 settled the flights three times a
/// frame in run 92 and 64 still 1.3-1.7 times in run 99, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before (run 45).
pub(super) fn late_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("SCARLETT_LATE_WAIT_LISTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(256)
            .max(1)
    })
}

/// Whether a submission with bottom-of-pipe writes may fly
/// (`SCARLETT_LATE_WAIT_WRITES=0`: it is settled as soon as it is sent, so
/// the title is told at once, as before; for telling a title that polls
/// such a value from one that does not).
pub(super) fn late_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_LATE_WAIT_WRITES").is_none_or(|v| v != "0"))
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
pub(super) type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
pub(super) struct Sent {
    /// Tracked scratch and list-owned upload bytes at native submission.
    pub(super) transient_bytes: u64,
    pub(super) audit: crate::fence_ownership::Audit,
    pub(super) _texture_preludes: texture_prelude::Uploads,
    /// Its number among the submissions started.
    pub(super) number: u64,
    pub(super) card: Option<CardPlan>,
    pub(super) back: Vec<Declared>,
    /// What was taken off it to be done on the card.
    pub(super) own: Option<card_steps::Taken>,
    /// Exact, coalesced union of GPU writes and texture readback ranges.
    pub(super) written_ranges: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes.
    pub(super) writes: Vec<(usize, crate::queue::Written, usize)>,
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
pub(super) struct Flight {
    pub(super) transient_bytes: u64,
    pub(super) audit: crate::fence_ownership::Audit,
    pub(super) _texture_preludes: texture_prelude::Uploads,
    pub(super) number: u64,
    /// The value signalled on the host's fence behind it.
    pub(super) fence: u64,
    /// Host-side publication time; used to detect a GPU queue that is not
    /// retiring work as quickly as the CPU is producing it.
    pub(super) submitted_at: std::time::Instant,
    pub(super) lists: Vec<crate::list::Detached>,
    pub(super) order: Vec<usize>,
    pub(super) card: Option<CardPlan>,
    pub(super) back: Vec<Declared>,
    /// The list of ours that ran ahead of them ([`card_steps`]).
    pub(super) own: Option<card_steps::Taken>,
    /// Keep a compact union, so landing does not re-read every declaration.
    pub(super) written_ranges: Vec<(usize, usize)>,
}

impl Flight {
    pub(super) fn usage(&self) -> FlightUsage {
        FlightUsage::new(
            self.order.len().max(1),
            self.transient_bytes,
            !self.written_ranges.is_empty(),
        )
    }
}

/// Prepare a flight's immutable coverage before taking LINE.
pub(super) fn flight_written(
    back: &[Declared],
    mut ranges: Vec<(usize, usize)>,
) -> Vec<(usize, usize)> {
    ranges.extend(back.iter().flat_map(|(_, ranges)| ranges.iter().copied()));
    footprint::compact(&mut ranges);
    ranges
}

/// One thing in the line of what waits for the card, in order.
pub(super) enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what, bytes.
    Write(usize, crate::queue::Written, usize),
    /// A fence (its address) signalled behind the flights before it.
    Signal(usize, u64),
}

pub(super) struct Line {
    pub(super) line: std::collections::VecDeque<Late>,
    /// The title memory the flights' shaders and texture readbacks may write
    /// (address, end), in order and joined.
    pub(super) written: Vec<(usize, usize)>,
    /// Host lists in the flights.
    pub(super) lists: usize,
    /// Includes flights being landed until landing completes.
    pub(super) transient_bytes: u64,
    /// The value signalled on the host's fence behind the last flight.
    pub(super) target: u64,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    pub(super) settling: bool,
    /// Oldest flight currently in the relay/settle worker's hands.
    pub(super) settling_since: Option<std::time::Instant>,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    pub(super) poke: bool,
    /// Host lists of settled flights, reset and given back outside the
    /// submission lock ([`land`]: a settle may run under a caller's own
    /// locks).
    pub(super) landed: std::collections::VecDeque<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`relay`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    pub(super) in_hand: Vec<(usize, crate::queue::Written, usize)>,
    /// With [`card_steps`]: what the flights being landed write.
    pub(super) landing: Vec<card_steps::Writer>,
}

impl Line {
    pub(super) fn retire_relay_usage(&mut self, completed: FlightUsage) {
        let total = FlightUsage::new(self.lists, self.transient_bytes, false);
        let tail = self.line.iter().filter_map(|item| match item {
            Late::Run(flight) => Some((flight.usage(), flight.written_ranges.as_slice())),
            _ => None,
        });
        let remaining = footprint::retire(total, completed, &mut self.written, tail);
        self.lists = remaining.lists;
        self.transient_bytes = remaining.bytes;
    }

    pub(super) fn observe_gpu_pressure(&self) {
        self.observe_gpu_pressure_with(0);
    }

    pub(super) fn observe_gpu_pressure_with(&self, incoming_lists: usize) {
        let queued = self.line.iter().find_map(|item| match item {
            Late::Run(flight) => Some(flight.submitted_at),
            Late::Write(..) | Late::Signal(..) => None,
        });
        let oldest = match (queued, self.settling_since) {
            (Some(queued), Some(landing)) => Some(queued.min(landing)),
            (Some(queued), None) => Some(queued),
            (None, Some(landing)) => Some(landing),
            (None, None) => None,
        };
        let oldest_age_ms = oldest
            .map(|at| at.elapsed().as_millis() as u64)
            .unwrap_or(0);
        crate::residency::observe_gpu_flight_queue(
            self.lists.saturating_add(incoming_lists),
            oldest_age_ms,
        );
    }
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

pub(super) static LINE: Mutex<Line> = Mutex::new(Line {
    line: std::collections::VecDeque::new(),
    written: Vec::new(),
    lists: 0,
    transient_bytes: 0,
    target: 0,
    settling: false,
    settling_since: None,
    poke: false,
    landed: std::collections::VecDeque::new(),
    in_hand: Vec::new(),
    landing: Vec::new(),
});
/// Told when a flight joins [`LINE`] or it is poked.
pub(super) static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

pub(super) fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
pub(super) const WHY_SYNC: usize = 2;
pub(super) const WHY_CARD_DONE: usize = 3;
pub(super) const WHY_VALUE: usize = 4;
pub(super) const WHY_STALE: usize = 5;
pub(super) const WHY_READ: usize = 6;
pub(super) const WHY_RUN: usize = 7;
pub(super) const WHY_MOST: usize = 8;
pub(super) const WHY_WRITES: usize = 9;
pub(super) const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..); flights settled;
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, a texture).
pub(super) static LATE_STATS: [std::sync::atomic::AtomicU64; 18] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
pub(super) static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
pub(super) fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
pub(super) fn join_ranges(
    ranges: &mut Vec<(usize, usize)>,
    more: impl IntoIterator<Item = (usize, usize)>,
) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    merge_ranges(ranges);
}

/// Join valid ranges in place so the next flight can reuse their storage.
pub(super) fn merge_ranges(ranges: &mut Vec<(usize, usize)>) {
    crate::intervals::coalesce(ranges);
}

/// Whether anything is in the air.
pub(super) fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.lists != 0
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures) and
/// runs steps of ours that may read or write it anywhere; what the
/// flights' shaders write is not there yet.
pub(super) fn late_blocked(runs: &[&HostList], trace: &mut DependencyWait) -> Option<usize> {
    let (written, copies) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        (line.written.clone(), card_steps::copies(&line))
    };
    let blocked = if trace.on {
        blocked_by_observed(&written, runs, trace)
    } else {
        blocked_by(&written, runs, true)
    };
    blocked.or_else(|| {
        let copied = card_steps::copied_read(&copies, runs);
        if copied {
            trace.copied_read();
        }
        copied.then_some(WHY_READ)
    })
}
