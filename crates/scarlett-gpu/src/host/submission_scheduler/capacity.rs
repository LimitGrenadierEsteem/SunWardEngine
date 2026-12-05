//! Flight capacity, backpressure and transient-byte accounting.
use super::*;
mod policy;
use policy::Capacity;
pub(super) use policy::{admission_limit, byte_capacity_ready};

// Only capacity waits may leave the submission critical section. The
// original dependency, synchronous and guest-write waits stay serialized.
pub(super) fn unlocked_backpressure() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_UNLOCKED_BACKPRESSURE").is_some_and(|v| v == "1"))
        && relay_exact()
}
static UNLOCKED_WAIT: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];
pub(in crate::host) fn unlocked_wait_stats() -> [u64; 6] {
    UNLOCKED_WAIT
        .each_ref()
        .map(|n| n.swap(0, Ordering::Relaxed))
}
#[cfg(test)]
fn capacity_ready(lists: usize, limit: usize, finished: u64, own: Option<u64>) -> bool {
    lists < limit || own.is_some_and(|n| finished >= n)
}
// Must be called without submitted. Do not touch the single-owner
// WORKING/FRAMETL card-clock state from concurrent waiting threads.
// Account only scratch chunks and explicit list-owned upload allocations.
// This is neither WDDM residency nor a complete descriptor/bindless census.
static FLIGHT_BYTES_PEAK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FLIGHT_BYTE_WAIT: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
pub(in crate::host) fn flight_byte_stats() -> Option<[u64; 4]> {
    let limit = flight_byte_limit();
    if limit == 0 {
        return None;
    }
    let current = LINE.try_lock().ok()?.transient_bytes;
    Some([
        current,
        limit,
        FLIGHT_BYTES_PEAK.swap(0, Ordering::Relaxed),
        FLIGHT_BYTE_WAIT[0].swap(0, Ordering::Relaxed),
    ])
}
pub(super) fn flight_byte_limit() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    let base = *LIMIT.get_or_init(|| {
        std::env::var("SCARLETT_FLIGHT_TRANSIENT_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0)
            .saturating_mul(1 << 20)
    });
    if base == 0 || !unlocked_backpressure() {
        return 0;
    }
    match crate::residency::physical_submit_pressure_level() {
        2 => base.min(64 << 20),
        1 => base.min(128 << 20),
        _ => base,
    }
}
pub(super) fn transient_bytes(runs: &[&HostList]) -> u64 {
    sum_unique(runs, |list| {
        list.scratch_kept()
            .saturating_add(list.deferred().upload_bytes)
    })
}

/// Small submissions avoid allocating a hash table; large batches retain
/// linear expected complexity. Deduplicate by identity, not by value.
fn sum_unique<T>(runs: &[&T], mut bytes: impl FnMut(&T) -> u64) -> u64 {
    if runs.len() <= 8 {
        return runs.iter().enumerate().fold(0u64, |sum, (i, &item)| {
            if runs[..i].iter().any(|&prior| std::ptr::eq(prior, item)) {
                sum
            } else {
                sum.saturating_add(bytes(item))
            }
        });
    }
    let mut seen = std::collections::HashSet::with_capacity(runs.len());
    runs.iter()
        .filter(|&&item| seen.insert(std::ptr::from_ref(item)))
        .fold(0u64, |sum, &item| sum.saturating_add(bytes(item)))
}

pub(super) fn observe_flight_bytes(bytes: u64) {
    FLIGHT_BYTES_PEAK.fetch_max(bytes, Ordering::Relaxed);
}

#[test]
fn unique_submission_bytes_preserve_identity_and_saturation() {
    let a = 7u64;
    let b = 7u64;
    let c = u64::MAX;
    assert_eq!(sum_unique::<u64>(&[], |v| *v), 0);
    assert_eq!(sum_unique(&[&a], |v| *v), 7);
    assert_eq!(sum_unique(&[&a, &b, &a], |v| *v), 14);
    assert_eq!(sum_unique(&[&a, &b, &c], |v| *v), u64::MAX);
    let many = [&a, &b, &a, &b, &a, &b, &a, &b, &a];
    assert_eq!(sum_unique(&many, |v| *v), 14);
}
pub(super) fn flight_capacity_ready(
    state: &Line,
    limit: usize,
    byte_limit: u64,
    incoming: u64,
    own: Option<u64>,
) -> bool {
    Capacity::new(limit, byte_limit, incoming).ready(
        state.lists,
        state.transient_bytes,
        own,
        || FINISHED.load(Ordering::Acquire),
    )
}

#[test]
fn flight_admission_reserves_room_for_the_incoming_list_batch() {
    assert_eq!(admission_limit(64, 1), 64);
    assert_eq!(admission_limit(64, 16), 49);
    assert_eq!(admission_limit(64, 45), 20);
    assert_eq!(admission_limit(64, 64), 1);
    assert_eq!(admission_limit(64, 256), 1);
}
pub(super) fn wait_capacity(
    limit: usize,
    byte_limit: u64,
    incoming: u64,
    own: Option<u64>,
    post: bool,
) {
    let capacity = Capacity::new(limit, byte_limit, incoming);
    let ready = |state: &Line| {
        capacity.ready(state.lists, state.transient_bytes, own, || {
            FINISHED.load(Ordering::Acquire)
        })
    };
    let mut state = line();
    if ready(&state) {
        return;
    }
    if !byte_capacity_ready(state.transient_bytes, incoming, byte_limit) {
        FLIGHT_BYTE_WAIT[0].fetch_add(1, Ordering::Relaxed);
    }
    let began = std::time::Instant::now();
    loop {
        state = LINE_LANDED.wait(state).unwrap_or_else(|e| e.into_inner());
        if ready(&state) {
            break;
        }
    }
    drop(state);
    let us = began.elapsed().as_micros() as u64;
    let i = if post { 3 } else { 0 };
    UNLOCKED_WAIT[i].fetch_add(1, Ordering::Relaxed);
    UNLOCKED_WAIT[i + 1].fetch_add(us, Ordering::Relaxed);
    UNLOCKED_WAIT[i + 2].fetch_max(us, Ordering::Relaxed);
}
#[test]
fn flight_byte_capacity_allows_oversized_progress_without_overflow() {
    assert!(byte_capacity_ready(u64::MAX, u64::MAX, 0));
    assert!(byte_capacity_ready(0, 200, 100));
    assert!(!byte_capacity_ready(1, 200, 100));
    assert!(byte_capacity_ready(60, 40, 100));
    assert!(!byte_capacity_ready(60, 41, 100));
    assert!(!byte_capacity_ready(100, 0, 100));
    assert!(!byte_capacity_ready(u64::MAX - 1, 2, u64::MAX));
}
#[test]
fn unlocked_capacity_wait_requires_room_or_own_landing() {
    assert!(!capacity_ready(16, 16, 5, None));
    assert!(capacity_ready(15, 16, 5, None));
    assert!(!capacity_ready(16, 16, 5, Some(6)));
    assert!(capacity_ready(16, 16, 6, Some(6)));
    assert!(!capacity_ready(32, 16, 99, None));
}
#[test]
fn unlocked_capacity_model_rechecks_after_competing_producers() {
    use std::collections::VecDeque;
    use std::sync::{Condvar, Mutex};
    // Model the two production locks and FIFO landing, not a GPU fence.
    const LIMIT: usize = 4;
    const TOTAL: usize = 128;
    let submit = Mutex::new(0u64);
    let line = Mutex::new((VecDeque::<u64>::new(), 0u64, 0usize));
    let moved = Condvar::new();
    let landed = Condvar::new();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for expected in 1..=TOTAL as u64 {
                let mut state = line.lock().unwrap();
                while state.0.is_empty() {
                    state = moved.wait(state).unwrap();
                }
                assert_eq!(state.0.pop_front(), Some(expected));
                state.1 = expected;
                landed.notify_all();
            }
        });
        for _ in 0..4 {
            scope.spawn(|| {
                for _ in 0..TOTAL / 4 {
                    let mut ticket = submit.lock().unwrap();
                    loop {
                        let mut state = line.lock().unwrap();
                        if capacity_ready(state.0.len(), LIMIT, state.1, None) {
                            *ticket += 1;
                            let own = *ticket;
                            state.0.push_back(own);
                            state.2 = state.2.max(state.0.len());
                            moved.notify_one();
                            // Publication precedes release; post-wait does
                            // not own the submission mutex.
                            drop(ticket);
                            while !capacity_ready(state.0.len(), LIMIT, state.1, Some(own)) {
                                state = landed.wait(state).unwrap();
                            }
                            break;
                        }
                        drop(ticket);
                        while !capacity_ready(state.0.len(), LIMIT, state.1, None) {
                            state = landed.wait(state).unwrap();
                        }
                        drop(state);
                        ticket = submit.lock().unwrap();
                    }
                }
            });
        }
    });
    let state = line.into_inner().unwrap();
    assert!(state.0.is_empty());
    assert_eq!(state.1, TOTAL as u64);
    assert!(state.2 <= LIMIT);
}
