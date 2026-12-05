//! parallel copy.
use super::*;
mod batch;
mod copying;
mod scanning;
pub(super) use copying::run_copies;
#[cfg(test)]
pub(super) use copying::{copy_plan, run_copy_plan};

/// About this many bytes to a piece of work for [`wide`].
pub(super) const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
pub(super) static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    run_copies(snaps);
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow
                .before
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
            {
                Some(before) => (
                    shadow.data as usize,
                    before.as_ptr() as usize,
                    shadow.start as usize,
                    from,
                    to,
                ),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
pub(super) fn find_pieces(
    scans: Vec<(usize, usize, usize, usize, usize)>,
) -> Vec<Vec<(usize, usize)>> {
    static ORDERED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let ordered = *ORDERED
        .get_or_init(|| std::env::var_os("SCARLETT_BACK_ORDERED_SCAN").is_some_and(|v| v == "1"));
    find_pieces_with(scans, ordered)
}

pub(super) fn find_pieces_with(
    scans: Vec<(usize, usize, usize, usize, usize)>,
    ordered: bool,
) -> Vec<Vec<(usize, usize)>> {
    use crate::prep_profile::{self, Counter, Scope};
    let profile = prep_profile::counters();
    let _scan = profile.span(Scope::BackScan);
    if prep_profile::enabled() {
        profile.add(
            Counter::BackScanBytes,
            scans.iter().map(|s| s.4.saturating_sub(s.3) as u64).sum(),
        );
    }
    let count = scans.len();
    let plan = scanning::plan(scans);
    profile.add(Counter::BackScanJobs, plan.len() as u64);
    if ordered {
        profile.add(Counter::BackScanOrderedJobs, plan.len() as u64);
    }
    let found = scanning::execute(plan, ordered);
    let _collect = profile.span(Scope::BackScanCollect);
    let mut out = vec![Vec::new(); count];
    for job in found {
        for (which, at, n) in job {
            out[which].push((at, n));
        }
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
pub(super) static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`SCARLETT_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    report_phases();
    let c = crate::atomic_stats::take_per_frame(&BACK_CLASS, 1.0, frames);
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (SCARLETT_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}
