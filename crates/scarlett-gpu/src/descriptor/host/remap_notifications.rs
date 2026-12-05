//! remap notifications.
use super::*;

/// Title memory written behind the guards' back whose bytes are there
/// (DirectStorage's reads into physical pages, at the addresses the title
/// has them mapped; `crate::watch::title_memory_written`), since a texture
/// pass last took the ranges ([`page_written`]). Kept apart from
/// [`REMAPPED`] so that what such writes do is counted by itself.
pub(super) static PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// Physical-page writes retained specifically for one-shot decoration/ped
/// texture bakes when `SCARLETT_PAGE_WRITES` bit 2 is off (the default): normal
/// frames stay free of queue flooding while every bake still sees freshly
/// DirectStorage-streamed texture bytes immediately instead of waiting on
/// `RECHECK_FRAMES`.
pub(super) static BAKE_PAGE_WRITTEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Since the start: such ranges kept for a pass; ranges dropped because no
/// pass took them; slots of placed textures that held bytes of them when a
/// pass took them; of those, the slots whose texture had been uploaded
/// before the write (out of the queue, or in it after an upload): they are
/// the ones that kept the bytes from before, and the ones made due when
/// `SCARLETT_PAGE_WRITES` asks for it.
pub(crate) static PAGE_WRITES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Frames from the pass that takes a written range to the look at its
/// slots: the levels of one texture arrive in a few requests, and a look
/// two frames on takes those of the next frame with it.
pub(super) const PAGE_WRITE_AFTER: u64 = 2;

/// The bytes of a write the guards do not see are in title memory `[at,
/// at + len)`: the placed textures there changed with no descriptor
/// written and nothing mapped. Kept for the next texture pass
/// ([`HostHeap::texture_slots_page_written`]), as [`remapped`] keeps its
/// ranges; locks one mutex and calls nothing.
pub(crate) fn page_written(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut ranges = PAGE_WRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    PAGE_WRITES[0].fetch_add(1, Relaxed);
    if let Some(last) = ranges.last_mut()
        && last.1 == start
    {
        last.1 = end;
        return;
    }
    if ranges.len() >= MOST {
        PAGE_WRITES[1].fetch_add(ranges.len() as u64, Relaxed);
        ranges.clear();
    }
    ranges.push((start, end));
}

/// Title memory the runtime mapped, unmapped or is about to write since a
/// texture pass last took the ranges ([`remapped`]).
pub(super) static REMAPPED: Mutex<RemapHistory> = Mutex::new(RemapHistory::new());

/// The lowest start and the highest end of any span of [`Spans`] so far
/// (the start is `u64::MAX` until there is one): what the runtime does to
/// memory outside is none of the texture pass's business.
pub(super) static SPANNED: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(u64::MAX),
    std::sync::atomic::AtomicU64::new(0),
];

/// Since the start: slots whose view a newer view of other memory there
/// made stale; ranges of memory noted as mapped, unmapped or written;
/// ranges dropped because no pass took them; slots made due by such
/// ranges; and made slots whose memory was found unmapped (made null).
pub(crate) static STALE: [std::sync::atomic::AtomicU64; 5] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// When a view the title writes makes older views of other memory stale
/// ([`Rule`]): where it starts in the block of their smallest levels, by
/// default; `SCARLETT_STALE_TEXTURES=0`: never, as before;
/// `SCARLETT_STALE_TEXTURES=overlap`: wherever their spans overlap, the rule
/// until run 188.
pub(super) fn stale_rule() -> Rule {
    static RULE: std::sync::OnceLock<Rule> = std::sync::OnceLock::new();
    *RULE.get_or_init(
        || match std::env::var("SCARLETT_STALE_TEXTURES").as_deref() {
            Ok("0") => Rule::Never,
            Ok("overlap") => Rule::Overlap,
            _ => Rule::Start,
        },
    )
}

/// The runtime mapped or unmapped title memory `[at, at + len)`, or is
/// about to write it through the kernel (`crate::watch`): the placed
/// textures there may have arrived, gone, or changed with no descriptor
/// written. The range is kept for the next texture pass
/// ([`HostHeap::texture_slots_remapped`]). Called with the runtime's own
/// locks held: this locks one mutex of its own and calls nothing.
pub(crate) fn remapped(at: usize, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    /// Ranges kept until a pass takes them.
    const MOST: usize = 1 << 15;
    let (start, end) = (at as u64, at.saturating_add(len) as u64);
    if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
        return;
    }
    let mut history = {
        scarlett_core::profile_scope!("remap_history_lock_wait", len);
        REMAPPED.lock().unwrap_or_else(|e| e.into_inner())
    };
    STALE[1].fetch_add(1, Relaxed);
    let evicted = history.record(start, end, MOST);
    STALE[2].fetch_add(evicted, Relaxed);
}

/// Publish the original ranges in order, never their enclosing hull.
/// Callers keep batches small and do not hold GUARDS during this step.
pub(crate) fn remapped_many(ranges: &[(usize, usize)]) {
    use std::sync::atomic::Ordering::Relaxed;
    const MOST: usize = 1 << 15;
    scarlett_core::profile_scope!("remapped_many", ranges.len());
    let mut history = None;
    let (mut recorded, mut evicted) = (0u64, 0u64);
    for &(at, len) in ranges {
        let (start, end) = (at as u64, at.saturating_add(len) as u64);
        if end <= SPANNED[0].load(Relaxed) || start >= SPANNED[1].load(Relaxed) {
            continue;
        }
        let history = history.get_or_insert_with(|| {
            scarlett_core::profile_scope!("remap_history_batch_wait", ranges.len());
            REMAPPED.lock().unwrap_or_else(|e| e.into_inner())
        });
        recorded += 1;
        evicted += history.record(start, end, MOST);
    }
    drop(history);
    STALE[1].fetch_add(recorded, Relaxed);
    STALE[2].fetch_add(evicted, Relaxed);
}

/// Ranges of memory, those that touch made one (DexNom/ScarlettPort 921d8d3b:
/// several threads map and write, some 5,000 ranges a frame, the same
/// textures' over and over, and each was looked up).
pub(super) fn join(ranges: &mut Vec<(u64, u64)>) {
    crate::intervals::coalesce(ranges);
}
