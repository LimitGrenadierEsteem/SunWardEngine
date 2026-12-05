//! Opt-in observation of folded submissions waiting for thin recordings.
//!
//! This measures first observed not-ready to observed ready, including polling
//! and scheduling delay. It is not the producer's exact completion time, GPU
//! execution time, or proof that this job blocked a particular present.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows_sys::Win32::System::Threading::GetCurrentThreadId;

const TARGET: &str = "scarlett_gpu::queue::behind::folded_profile";
const MIN_WAIT: Duration = Duration::from_millis(5);
const IDENTITY_LIMIT: usize = 64;

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SCARLETT_FOLDED_READY_PROFILE").is_ok_and(|value| value == "1")
    }) && tracing::enabled!(target: TARGET, tracing::Level::INFO)
}

fn qpc_hz() -> i64 {
    static HZ: OnceLock<i64> = OnceLock::new();
    *HZ.get_or_init(|| {
        let mut hz = 0;
        // SAFETY: the output is a valid, writable i64.
        if unsafe { QueryPerformanceFrequency(&mut hz) } == 0 {
            0
        } else {
            hz
        }
    })
}

struct Stamp {
    at: Instant,
    qpc: i64,
    unix_us: u64,
    tid: u32,
    frame: u64,
}

impl Stamp {
    fn now() -> Self {
        let at = Instant::now();
        let mut qpc = 0;
        // SAFETY: the output is valid; the thread ID query takes no pointers.
        let tid = unsafe {
            if QueryPerformanceCounter(&mut qpc) == 0 {
                qpc = 0;
            }
            GetCurrentThreadId()
        };
        Self {
            at,
            qpc,
            unix_us: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_micros() as u64,
            tid,
            frame: crate::frame::current() as u64,
        }
    }
}

struct Waiting {
    start: Stamp,
    initial_prefix: usize,
    // Excludes the final all-ready observation, which would always equal N.
    max_prefix: usize,
    observations: u64,
    duplicate_identity: Option<bool>,
    first_observer: &'static str,
}

struct Completed {
    wait: Waiting,
    end: Stamp,
    last_observer: &'static str,
}

impl Completed {
    fn elapsed(&self) -> Duration {
        self.end.at.saturating_duration_since(self.wait.start.at)
    }

    fn reportable(&self) -> bool {
        self.elapsed() >= MIN_WAIT
    }
}

#[derive(Default)]
enum State {
    #[default]
    Fresh,
    Waiting(Waiting),
    Finished,
}

impl State {
    fn observe(
        &mut self,
        total: usize,
        prefix: usize,
        observer: &'static str,
        stamp: impl FnOnce() -> Stamp,
        duplicates: impl FnOnce() -> Option<bool>,
    ) -> Option<Completed> {
        match self {
            Self::Fresh if prefix < total => {
                *self = Self::Waiting(Waiting {
                    start: stamp(),
                    initial_prefix: prefix,
                    max_prefix: prefix,
                    observations: 1,
                    duplicate_identity: duplicates(),
                    first_observer: observer,
                });
                None
            }
            Self::Fresh => {
                *self = Self::Finished;
                None
            }
            Self::Waiting(wait) if prefix < total => {
                wait.max_prefix = wait.max_prefix.max(prefix);
                wait.observations = wait.observations.saturating_add(1);
                None
            }
            Self::Waiting(_) => {
                let end = stamp();
                let Self::Waiting(wait) = std::mem::replace(self, Self::Finished) else {
                    unreachable!()
                };
                Some(Completed {
                    wait,
                    end,
                    last_observer: observer,
                })
            }
            Self::Finished => None,
        }
    }
}

/// No Recording owners are stored here. Ask clones share only diagnostic state.
pub(super) struct Probe {
    job_id: u64,
    lane_id: usize,
    guest_queue: usize,
    total: usize,
    submitted_frame: u64,
    submitted_tid: u32,
    state: Mutex<State>,
}

impl Probe {
    pub(super) fn new(lane_id: usize, guest_queue: usize, total: usize) -> Option<Arc<Self>> {
        if !enabled() {
            return None;
        }
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Some(Arc::new(Self {
            job_id: NEXT.fetch_add(1, Relaxed),
            lane_id,
            guest_queue,
            total,
            submitted_frame: crate::frame::current() as u64,
            // SAFETY: no arguments or lifetime obligations.
            submitted_tid: unsafe { GetCurrentThreadId() },
            state: Mutex::new(State::Fresh),
        }))
    }

    pub(super) fn observe(
        &self,
        prefix: usize,
        observer: &'static str,
        duplicates: impl FnOnce() -> Option<bool>,
    ) {
        let complete = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.observe(self.total, prefix, observer, Stamp::now, duplicates)
        };
        let Some(done) = complete.filter(Completed::reportable) else {
            return;
        };
        // Both the probe mutex and the Lane mutex are absent at this point.
        // Frame IDs are the guest frame token domain, not capture CSV row IDs.
        tracing::info!(
            target: TARGET,
            event = "folded_recording_ready",
            job_id = self.job_id,
            lane_id = self.lane_id,
            guest_queue = self.guest_queue,
            total_recordings = self.total,
            initial_ready_prefix = done.wait.initial_prefix,
            max_ready_prefix = done.wait.max_prefix,
            final_ready_prefix = self.total,
            duplicate_identity_known = done.wait.duplicate_identity.is_some(),
            duplicate_identity = done.wait.duplicate_identity.unwrap_or(false),
            blocked_observations = done.wait.observations,
            submitted_frame = self.submitted_frame,
            submitted_tid = self.submitted_tid,
            frame_start = done.wait.start.frame,
            frame_end = done.end.frame,
            first_tid = done.wait.start.tid,
            tid = done.end.tid,
            first_observer = done.wait.first_observer,
            last_observer = done.last_observer,
            start_qpc = done.wait.start.qpc,
            end_qpc = done.end.qpc,
            qpc_hz = qpc_hz(),
            start_unix_us = done.wait.start.unix_us,
            end_unix_us = done.end.unix_us,
            elapsed_us = done.elapsed().as_micros() as u64,
        );
    }
}

/// Bounded, allocation-free identity check. None means too many to inspect.
pub(super) fn duplicate_identity(ids: impl ExactSizeIterator<Item = usize>) -> Option<bool> {
    if ids.len() > IDENTITY_LIMIT {
        return None;
    }
    let mut seen = [0; IDENTITY_LIMIT];
    for (count, id) in ids.enumerate() {
        if seen[..count].contains(&id) {
            return Some(true);
        }
        seen[count] = id;
    }
    Some(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stamp(base: Instant, millis: u64) -> Stamp {
        Stamp {
            at: base + Duration::from_millis(millis),
            qpc: millis as i64,
            unix_us: millis * 1000,
            tid: 7,
            frame: 11,
        }
    }

    #[test]
    fn one_completion_keeps_blocked_prefix_and_bounds() {
        let base = Instant::now();
        let mut state = State::default();
        assert!(state.observe(4, 1, "met", || stamp(base, 0), || Some(true)).is_none());
        assert!(state.observe(4, 3, "met", || panic!("poll clock"), || panic!("duplicate scan")).is_none());
        assert!(state.observe(4, 2, "met", || panic!("poll clock"), || panic!("duplicate scan")).is_none());
        let done = state.observe(4, 4, "settle_after", || stamp(base, 8), || panic!("duplicate scan")).unwrap();
        assert!(done.reportable());
        assert_eq!(done.elapsed(), Duration::from_millis(8));
        assert_eq!(done.wait.initial_prefix, 1);
        assert_eq!(done.wait.max_prefix, 3);
        assert_eq!(done.wait.observations, 3);
        assert_eq!(done.wait.duplicate_identity, Some(true));
        assert_eq!((done.wait.start.qpc, done.end.qpc), (0, 8));
        assert_eq!((done.wait.first_observer, done.last_observer), ("met", "settle_after"));
        assert!(state.observe(4, 4, "met", || panic!("finished clock"), || panic!("duplicate scan")).is_none());
        // A concurrent observer may arrive with an earlier, stale prefix.
        assert!(state.observe(4, 0, "met", || panic!("finished clock"), || panic!("duplicate scan")).is_none());
    }

    #[test]
    fn already_ready_has_no_clock_or_identity_work() {
        let mut state = State::default();
        assert!(state.observe(1, 1, "met", || panic!("ready clock"), || panic!("duplicate scan")).is_none());
        assert!(state.observe(1, 1, "settle_after", || panic!("finished clock"), || panic!("duplicate scan")).is_none());
    }

    #[test]
    fn threshold_is_five_milliseconds_and_single_recording_is_visible() {
        let base = Instant::now();
        for millis in [4, 5] {
            let mut state = State::default();
            assert!(state.observe(1, 0, "settle_before", || stamp(base, 0), || Some(false)).is_none());
            let done = state.observe(1, 1, "settle_after", || stamp(base, millis), || panic!("duplicate scan")).unwrap();
            assert_eq!(done.reportable(), millis >= 5);
            assert_eq!(done.wait.initial_prefix, 0);
            assert_eq!(done.wait.max_prefix, 0);
        }
    }

    #[test]
    fn identity_check_is_bounded_and_distinguishes_duplicates() {
        assert_eq!(duplicate_identity([7, 9, 7].into_iter()), Some(true));
        assert_eq!(duplicate_identity([7, 9, 11].into_iter()), Some(false));
        assert_eq!(duplicate_identity((0..IDENTITY_LIMIT).map(|i| i + 1)), Some(false));
        assert_eq!(duplicate_identity((0..IDENTITY_LIMIT + 1).map(|i| i + 1)), None);
    }
}
