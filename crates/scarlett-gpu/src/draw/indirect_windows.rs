//! indirect windows.
use super::*;

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
pub(super) struct Window {
    pub(super) copy: u64,
    pub(super) kind: u32,
    pub(super) stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    pub(super) step: u32,
    pub(super) base: u64,
    pub(super) records: u32,
    pub(super) scratch: ID3D12Resource,
    /// The list's shader write mark when it was clamped
    /// (`HostList::shader_write_mark`, [`in_order`]).
    pub(super) opened: u64,
}

/// Whether an indirect execution whose arguments shaders of its list were
/// declared to write after the open batch or window was clamped, or whose
/// arguments or count the card reads in place, is clamped alone, right
/// before it runs (`SCARLETT_INDIRECT_ORDER`, on by default; `=0`: from the
/// batch or window as any other). The idea is avatarmanz's
/// (`VIctory-7900XTX`, 631400f5 and 15c3d0ea), for his renderer's memory
/// read in place; here the writes are the ones declared on host copies too.
///
/// A batch or a window clamps records ahead: in the pass recorded where it
/// was opened, before the commands between it and the execution that reads
/// them. A window is not ended by dispatches, and a batch only by what is
/// known to store to buffers, so records the title's culling writes in
/// between were read before they were written: the execution drew an
/// earlier frame's records, or none, and trees and far objects went for a
/// moment and came back (issue 96). Memory read in place is not declared
/// written at all, so its executions are always clamped alone.
pub(super) fn in_order() -> bool {
    crate::toggled!("SCARLETT_INDIRECT_ORDER")
}

/// Indirect executions clamped alone for [`in_order`] since the start.
pub(crate) static IN_ORDER_ALONE: AtomicU64 = AtomicU64::new(0);

/// Indirect executions since the start, and of them those whose arguments
/// shaders of their list were declared to write ([`in_order_note`]).
pub(super) static IN_ORDER_SEEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Counts an indirect execution for [`in_order`], and every 16,384th logs
/// how many there were, how many read arguments their list's shaders wrote,
/// and how many were clamped alone.
pub(super) fn in_order_note(alone: bool, written: impl FnOnce() -> bool) {
    let all = IN_ORDER_SEEN[0].fetch_add(1, Ordering::Relaxed) + 1;
    if alone || written() {
        IN_ORDER_SEEN[1].fetch_add(1, Ordering::Relaxed);
    }
    if all % 16_384 == 0 {
        tracing::info!(
            target: "scarlett_gpu::ab",
            "indirect executions so far: {all}, {} reading arguments shaders of their list wrote, {} clamped              alone as written after their batch or window (SCARLETT_INDIRECT_ORDER {})",
            IN_ORDER_SEEN[1].load(Ordering::Relaxed),
            IN_ORDER_ALONE.load(Ordering::Relaxed),
            if in_order() { "on" } else { "off" }
        );
    }
}

/// The most records clamped in one pass ([`windows`]).
pub(super) const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`SCARLETT_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
pub(super) fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `SCARLETT_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `SCARLETT_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
pub(super) fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(
        || match std::env::var("SCARLETT_INDIRECT_BATCH").as_deref() {
            Ok("0") => 0,
            Ok("2") => 2,
            _ => 1,
        },
    )
}

/// The records clamped by the pass opened last ([`batches`]).
pub(super) fn hazard_reuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_INDIRECT_HAZARD_REUSE").is_some_and(|v| v == "1"))
}

pub(super) struct Batch {
    pub(super) recording: u64,
    pub(super) table: crate::indirect::batch::Table,
    pub(super) scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`SCARLETT_INDIRECT_BATCH=2`).
    pub(super) wrote: bool,
    /// The list's shader write mark when it was opened ([`in_order`]).
    pub(super) opened: u64,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
type RecentCopy = Option<std::sync::Weak<crate::shadow::Shadow>>;
const SOURCE_COUNT: usize = crate::indirect::batch::SOURCES;
static ARGUMENT_COPIES: std::sync::Mutex<[RecentCopy; SOURCE_COUNT]> =
    std::sync::Mutex::new([const { None }; SOURCE_COUNT]);

/// A local hot-source history includes successful placements, not just
/// openings. Weak references never extend guest resource lifetimes.
thread_local! {
    static LOCAL_ARGUMENTS: std::cell::RefCell<[RecentCopy;SOURCE_COUNT]> =
        const { std::cell::RefCell::new([const { None };SOURCE_COUNT]) };
}
fn local_sources() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_INDIRECT_LOCAL_SOURCES").is_some_and(|v| v == "1")
    })
}
pub(super) fn remember_argument_copy(first: &std::sync::Arc<crate::shadow::Shadow>) {
    if !local_sources() {
        return;
    }
    let _ = LOCAL_ARGUMENTS.try_with(|history| {
        let mut h = history.borrow_mut();
        let ptr = std::sync::Arc::as_ptr(first);
        if h[0].as_ref().is_some_and(|w| w.as_ptr() == ptr) {
            return;
        }
        let i = h
            .iter()
            .position(|w| w.as_ref().is_some_and(|w| w.as_ptr() == ptr))
            .unwrap_or(SOURCE_COUNT - 1);
        h[..=i].rotate_right(1);
        h[0] = Some(std::sync::Arc::downgrade(first));
    });
}

/// Fixed-capacity recency snapshot. Keep the existing global ordering, but
/// do not allocate or clone COM buffers inside its critical section.
pub(super) fn argument_copies(
    first: &std::sync::Arc<crate::shadow::Shadow>,
) -> [Option<(u64, ID3D12Resource)>; SOURCE_COUNT - 1] {
    let _phase = crate::prep_profile::span(PrepScope::IndirectBatchSources);
    let mut live: [Option<std::sync::Arc<crate::shadow::Shadow>>; SOURCE_COUNT - 1] =
        [const { None }; SOURCE_COUNT - 1];
    {
        let mut copies = {
            let _lock = crate::prep_profile::span(PrepScope::IndirectBatchSourcesLock);
            ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner())
        };
        let mut n = 0;
        for weak in copies.iter().flatten() {
            if n == live.len() {
                break;
            }
            if let Some(copy) = weak.upgrade().filter(|s| s.id() != first.id()) {
                live[n] = Some(copy);
                n += 1;
            }
        }
        copies[0] = Some(std::sync::Arc::downgrade(first));
        for (slot, copy) in copies[1..].iter_mut().zip(&live) {
            *slot = copy.as_ref().map(std::sync::Arc::downgrade);
        }
    }
    if local_sources() {
        let _ = LOCAL_ARGUMENTS.try_with(|history| {
            let mut selected: [Option<std::sync::Arc<crate::shadow::Shadow>>; SOURCE_COUNT - 1] =
                [const { None }; SOURCE_COUNT - 1];
            let mut n = 0;
            for copy in history
                .borrow()
                .iter()
                .flatten()
                .filter_map(std::sync::Weak::upgrade)
                .chain(live.iter().flatten().cloned())
            {
                if n == selected.len() {
                    break;
                }
                if copy.id() == first.id()
                    || selected[..n].iter().flatten().any(|s| s.id() == copy.id())
                {
                    continue;
                }
                selected[n] = Some(copy);
                n += 1;
            }
            live = selected;
        });
    }
    live.map(|copy| copy.map(|s| (s.id(), s.buffer.clone())))
}
