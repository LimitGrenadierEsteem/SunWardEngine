//! Fence-delayed resource retirement and queue diagnostics.
use super::{FINISHED, STARTED};
use std::sync::atomic::Ordering;
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;
mod buckets;
use buckets::RetirementBuckets;

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
static RETIRED: Mutex<std::collections::VecDeque<(u64, Retired)>> =
    Mutex::new(std::collections::VecDeque::new());
static RETIRED_ORDERED: Mutex<RetirementBuckets<Retired>> = Mutex::new(RetirementBuckets::new());

pub(super) fn ordered_retirement() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_ORDERED_RETIREMENT").is_some_and(|v| v == "1"))
}
pub(super) fn retirement_dedup() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    ordered_retirement()
        && *ON
            .get_or_init(|| std::env::var_os("SCARLETT_RETIREMENT_DEDUP").is_some_and(|v| v == "1"))
}
pub(super) static LIST_KEEP_STATS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
pub(super) static RETIRE_RESOURCE_REQUESTS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(super) static RETIRE_GENERIC_REQUESTS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(super) static RETIRE_DUPLICATES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(super) static RETIRE_DROP_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];
fn note_retirement_drop(count: usize, started: std::time::Instant) {
    if count == 0 {
        return;
    }
    let us = started.elapsed().as_micros() as u64;
    RETIRE_DROP_STATS[0].fetch_add(count as u64, Ordering::Relaxed);
    RETIRE_DROP_STATS[1].fetch_add(us, Ordering::Relaxed);
    RETIRE_DROP_STATS[2].fetch_max(us, Ordering::Relaxed);
}
fn enqueue_retired(submission: u64, value: Retired) {
    if ordered_retirement() {
        let key = if retirement_dedup() {
            match &value {
                Retired::Resource(resource) => Some(resource.as_raw() as usize),
                Retired::Any(_) => None,
            }
        } else {
            None
        };
        let duplicate = {
            let mut retired = RETIRED_ORDERED.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(key) = key {
                retired.push_unique(submission, key, value)
            } else {
                retired.push(submission, value);
                None
            }
        };
        if duplicate.is_some() {
            RETIRE_DUPLICATES.fetch_add(1, Ordering::Relaxed);
        }
        // COM Release outside the retirement mutex.
        drop(duplicate);
    } else {
        RETIRED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back((submission, value));
    }
}

/// A retired object, dropped on whatever thread finishes the submission.
#[allow(dead_code)]
enum Retired {
    Any(Box<dyn std::any::Any>),
    /// What a descriptor slot showed: 20,000 a frame, without a box each.
    Resource(ID3D12Resource),
}
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// The number of the newest submission begun, and of the newest of which all
/// before it have finished too.
pub(crate) fn submissions() -> (u64, u64) {
    (
        STARTED.load(Ordering::Acquire),
        FINISHED.load(Ordering::Acquire),
    )
}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    RETIRE_GENERIC_REQUESTS.fetch_add(1, Ordering::Relaxed);
    // (Those the title made and the host has not begun get the next numbers.)
    let Some(started) = retirement_deadline() else {
        return;
    };
    enqueue_retired(started, Retired::Any(Box::new(object)));
}

/// [`retire`] for a resource.
pub(crate) fn retire_resource(object: ID3D12Resource) {
    RETIRE_RESOURCE_REQUESTS.fetch_add(1, Ordering::Relaxed);
    let Some(started) = retirement_deadline() else {
        return;
    };
    enqueue_retired(started, Retired::Resource(object));
}

/// How many submissions later than it could (the last one that may use it
/// has finished) an object let go is dropped, and a host list that has run
/// is reset, about two frames: the device losses of the night of 2026-11-25
/// were page faults in memory nothing of ours named any more, at no command
/// in particular. Objects let go while nothing runs wait as well: lists
/// recorded and not yet sent may name them. `SCARLETT_BURY_LAG=0`: not.
pub(super) fn bury_lag() -> u64 {
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| {
        let default = if crate::residency::limited_host_ram() {
            16
        } else {
            64
        };
        std::env::var("SCARLETT_BURY_LAG")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    })
}

/// Drops what waited for submissions up to `finished` ([`bury_lag`]). The
/// numbers come in order, but for threads that overtake each other: one of
/// those is dropped a little later than it could be.
pub(super) fn bury(finished: u64) {
    let finished = finished.saturating_sub(bury_lag());
    if ordered_retirement() {
        // Same safety threshold as FIFO. Destructors run outside the mutex.
        let done = RETIRED_ORDERED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_through(finished);
        if done.count() != 0 {
            let count = done.count();
            let began = std::time::Instant::now();
            // The per-deadline identity sets travel with their owners,
            // so even their heap deallocation is outside the mutex.
            drop(done);
            note_retirement_drop(count, began);
        }
        return;
    }
    let done: Vec<(u64, Retired)> = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        let n = retired.iter().take_while(|(at, _)| *at <= finished).count();
        if n == 0 {
            return;
        }
        retired.drain(..n).collect()
    };
    let count = done.len();
    let began = std::time::Instant::now();
    drop(done);
    note_retirement_drop(count, began);
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
pub(super) static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Determine the safety deadline without allocating a boxed owner on the immediate path.
fn retirement_deadline() -> Option<u64> {
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    let immediate = bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire);
    RETIREMENTS[usize::from(!immediate)].fetch_add(1, Ordering::Relaxed);
    (!immediate).then_some(started)
}

/// Queue diagnostics: inspect FIFO entries once rather than walking them three times.
fn fifo_snapshot<T>(
    entries: &std::collections::VecDeque<(u64, T)>,
    threshold: u64,
) -> (usize, usize, usize, u64, usize) {
    let mut eligible = 0;
    let mut blocked = 0;
    let mut head_blocked = false;
    let mut oldest = u64::MAX;
    for (at, _) in entries {
        oldest = oldest.min(*at);
        if *at <= threshold {
            eligible += 1;
            blocked += usize::from(head_blocked);
        } else {
            head_blocked = true;
        }
    }
    (
        entries.len(),
        eligible,
        blocked,
        if entries.is_empty() { 0 } else { oldest },
        0,
    )
}

pub(super) fn snapshot() -> (usize, usize, usize, u64, usize) {
    let threshold = FINISHED.load(Ordering::Acquire).saturating_sub(bury_lag());
    if ordered_retirement() {
        let retired = RETIRED_ORDERED.lock().unwrap_or_else(|e| e.into_inner());
        retired.snapshot(threshold)
    } else {
        let retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        fifo_snapshot(&retired, threshold)
    }
}

#[test]
fn fifo_snapshot_counts_blocked_entries_and_handles_empty() {
    use std::collections::VecDeque;
    assert_eq!(
        fifo_snapshot(&VecDeque::<(u64, ())>::new(), 20),
        (0, 0, 0, 0, 0)
    );
    let q = VecDeque::from([(10, ()), (30, ()), (20, ()), (40, ()), (5, ())]);
    assert_eq!(fifo_snapshot(&q, 20), (5, 3, 2, 5, 0));
    assert_eq!(fifo_snapshot(&q, 40), (5, 5, 0, 5, 0));
    assert_eq!(fifo_snapshot(&q, 0), (5, 0, 0, 5, 0));
}
