//! First uploads of textures picked by index on a copy queue of their own
//! (`SCARLETT_UPLOAD_AHEAD`): read, detiled and copied by threads of ours as
//! soon as the texture pass has made them, and the slots that wait for them
//! shown when the copy has run. Recorded into the pass's list, as every other
//! upload is, the copy ran with the frame that needs it, so a slot that shows
//! its texture only after its upload ([`crate::descriptor::host::show_after`])
//! was black or grey in that frame, and in the next.
//!
//! Only a texture that no list has used is taken: made in the last second,
//! in the common state, and never asked for an upload before
//! ([`crate::resource::HostTexture::ahead`]). It stays in the common state
//! (a copy queue's copies leave it there), from which the card's shaders read
//! it as any texture.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{
    AtomicU8, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::Staging;
use crate::object::This;
use crate::resource::HostTexture;

/// [`HostTexture::ahead`]: no upload was asked for yet; one is on its way
/// here; it has run; one was recorded into a list.
pub(crate) const NONE: u8 = 0;
const PENDING: u8 = 1;
const DONE: u8 = 2;
pub(crate) const LISTED: u8 = 3;

/// Bytes of title memory on their way at most: past it uploads go into the
/// lists, as before.
const MOST: u64 = 96 << 20;
// Also bound job objects, even for many tiny mip uploads. Reservation
// starts before staging and lasts through completion callbacks.
const MOST_JOBS: u64 = 256;
static JOB_CREDIT: crate::memory_reservation::Budget = crate::memory_reservation::Budget::new();
fn job_limit(limited: bool, pressured: bool) -> u64 {
    if pressured {
        32
    } else if limited {
        128
    } else {
        MOST_JOBS
    }
}
pub(crate) fn job_credit_stats() -> [u64; 3] {
    JOB_CREDIT.snapshot()
}
/// Bytes and textures of one submission at most.
const BATCH: (u64, usize) = (16 << 20, 64);
const AHEAD_WAIT_LIMIT: std::time::Duration = std::time::Duration::from_secs(30);

fn pipeline() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_ASYNC_COPY_PIPELINE").is_some_and(|v| v == "1"))
}

use crate::fence_completion::reached as completed;

// Cumulative counters: submitted batches, overlapping submissions, ready
// fences, blocking waits, wait microseconds, targeted waits, drain waits.
static PIPE_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub(crate) fn take_pipeline_stats() -> [u64; 7] {
    crate::atomic_stats::take(&PIPE_STATS)
}

/// Whether it is on (`SCARLETT_UPLOAD_AHEAD`; off).
pub(crate) fn on() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("SCARLETT_UPLOAD_AHEAD") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_UPLOAD_AHEAD").is_some_and(|v| v != "0"))
}

/// An upload on its way.
pub(crate) struct Job {
    staging: Arc<Staging>,
    copy: Arc<HostTexture>,
    asked: std::time::Instant,
    credit: crate::memory_reservation::Lease<'static>,
    _job_credit: crate::memory_reservation::Lease<'static>,
    /// What to do when it has run; `None`: it has.
    then: Mutex<Option<Vec<Box<dyn FnOnce() + Send>>>>,
}

impl Job {
    /// Calls `f` when the copy has run: now if it has.
    pub(crate) fn then(&self, f: impl FnOnce() + Send + 'static) {
        let mut then = self.then.lock().unwrap_or_else(|e| e.into_inner());
        match then.as_mut() {
            Some(then) => then.push(Box::new(f)),
            None => {
                drop(then);
                f();
            }
        }
    }
}

/// What a texture asked for here gets.
pub(crate) enum Taken {
    /// A job of its own, to be [`send`] once what follows it is added.
    New(Arc<Job>),
    /// One already on its way, or that has run.
    Known(Arc<Job>),
}

static QUEUE: (Mutex<VecDeque<Arc<Job>>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());
/// Those on their way, by host copy ([`HostTexture::serial`]).
static ON_THEIR_WAY: std::sync::LazyLock<Mutex<HashMap<u64, Arc<Job>>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));
static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static LANDED: Condvar = Condvar::new();
static CREDIT: crate::memory_reservation::Budget = crate::memory_reservation::Budget::new();
pub(crate) fn credit_stats() -> [u64; 3] {
    CREDIT.snapshot()
}
/// Since the start: uploads, bytes, microseconds from the asking until the
/// copy had run, the longest; askings turned down; waits of lists.
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Takes the first upload of `resource`'s levels from `first` on, `there` of
/// whose bytes are mapped (`u64::MAX`: not known). `None`: the list's.
pub(crate) fn take(resource: This, first: u32, there: u64) -> Option<Taken> {
    if on() {
        claim(resource, first, there)
    } else {
        None
    }
}

fn claim(resource: This, first: u32, there: u64) -> Option<Taken> {
    workers()?;
    let turned_down = || {
        STATS[4].fetch_add(1, Relaxed);
        None
    };
    let copy = crate::resource::host_copy(resource)?;
    if copy.ahead.load(Acquire) == PENDING {
        let way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        return way.get(&copy.serial).cloned().map(Taken::Known);
    }
    let most = if crate::residency::limited_host_ram() {
        32 << 20
    } else {
        MOST
    };
    if !crate::residency::allow_staging_growth(false)
        || CREDIT.snapshot()[0] >= most
        || copy.flags() & 0x7 != 0
        || copy.state.load(Relaxed) != 0
        || copy.grown.load(Relaxed)
        || copy.tiled.is_some()
        || copy
            .holds
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
        || !crate::pool::fresh(&copy.texture)
        || super::host_wrote(resource as usize)
        || crate::resource::alias_of(resource).is_some()
    {
        return turned_down();
    }
    let Some(job_credit) = JOB_CREDIT.reserve(
        1,
        job_limit(
            crate::residency::limited_host_ram(),
            crate::residency::pressured(),
        ),
    ) else {
        return turned_down();
    };
    if copy
        .ahead
        .compare_exchange(NONE, PENDING, AcqRel, Acquire)
        .is_err()
    {
        return turned_down();
    }
    let mut credit = None;
    let staging = super::with_picking(there, || {
        super::staging_with_credit(resource, &copy, first, |bytes| {
            credit = CREDIT.reserve(bytes, most);
            credit.is_some()
        })
    });
    let Some(staging) = staging.filter(|s| {
        !s.on_demand && s.first == s.level0 && !s.uploaded.load(Relaxed) && s.once.load(Relaxed)
    }) else {
        copy.ahead.store(LISTED, Release);
        LANDED.notify_all();
        return turned_down();
    };
    if super::no_wait() && super::fill_unlocked() {
        staging.expected.store(
            if there == u64::MAX {
                super::mapped_bytes(staging.memory, staging.read)
            } else {
                there
            },
            Relaxed,
        );
    }
    let credit = credit.expect("staging admitted with ahead credit");
    let job = Arc::new(Job {
        staging,
        copy,
        credit,
        _job_credit: job_credit,
        asked: std::time::Instant::now(),
        then: Mutex::new(Some(Vec::new())),
    });

    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        let previous = way.insert(job.copy.serial, job.clone());
        debug_assert!(previous.is_none());
        IN_FLIGHT.store(way.len(), std::sync::atomic::Ordering::Release);
    }
    Some(Taken::New(job))
}

/// Sends a job of [`take`] on its way.
pub(crate) fn send(job: &Arc<Job>) {
    QUEUE
        .0
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back(job.clone());
    QUEUE.1.notify_one();
}

/// Waits until every upload currently on its way here has finished copying
/// and run its completion callbacks (queuing slot flips into heap-local mailboxes).
/// Returns how many jobs were waited for.
pub(crate) fn drain() -> usize {
    if IN_FLIGHT.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return 0;
    }
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let waiting = way.len();
    let _span = super::tex_span(22, 0);
    let started = std::time::Instant::now();
    PIPE_STATS[6].fetch_add(1, Relaxed);
    while !way.is_empty() {
        if started.elapsed() >= AHEAD_WAIT_LIMIT {
            crate::host::fail(format_args!(
                "ahead drain timed out with {} unfinished uploads",
                way.len()
            ));
        }
        way = LANDED
            .wait_timeout(way, std::time::Duration::from_millis(50))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    waiting
}

/// A list is about to record an upload into `copy`: one on its way here runs
/// first, and no other is taken after it.
pub(crate) fn listed(copy: &HostTexture) {
    if copy.ahead.compare_exchange(NONE, LISTED, AcqRel, Acquire) != Err(PENDING) {
        return;
    }
    let _span = super::tex_span(23, 0);
    STATS[5].fetch_add(1, Relaxed);
    let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
    let started = std::time::Instant::now();
    PIPE_STATS[5].fetch_add(1, Relaxed);
    // PENDING is published before its job enters ON_THEIR_WAY. Observe the
    // state, not registry membership, including that reservation window.
    while copy.ahead.load(Acquire) == PENDING {
        if started.elapsed() >= AHEAD_WAIT_LIMIT {
            crate::host::fail(format_args!(
                "ahead upload dependency timed out for texture {}",
                copy.serial
            ));
        }
        way = LANDED
            .wait_timeout(way, std::time::Duration::from_millis(50))
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
}

mod batch;
mod worker;
use worker::workers;

/// The jobs' copies have run.
fn finish(jobs: &[Arc<Job>]) {
    let completion = crate::slow_profile::scope(
        "ahead_stage",
        "publish_completed",
        jobs.len() as u64,
        "jobs",
    );
    for job in jobs {
        // Worker::copy returned only after its own fence completed.
        if let Some(piece) = &job.staging._piece {
            piece.note_completed_ahead();
        }
        job.staging.uploaded.store(true, Relaxed);
        job.staging.dirty.store(false, Relaxed);
        job.staging.note_held();
        job.copy.ahead.store(DONE, Release);
        LANDED.notify_all();
        job.credit.release();
    }
    drop(completion);
    for job in jobs {
        let elapsed = job.asked.elapsed();
        super::texture_sample(24, job.staging.read as u64, elapsed);
        let us = elapsed.as_micros() as u64;
        let n = STATS[0].fetch_add(1, Relaxed) + 1;
        let bytes = STATS[1].fetch_add(job.staging.read as u64, Relaxed) + job.staging.read as u64;
        let all = STATS[2].fetch_add(us, Relaxed) + us;
        let most = STATS[3].fetch_max(us, Relaxed).max(us);
        if n == 1 || n.is_multiple_of(5000) {
            tracing::info!(
                "textures uploaded ahead of the lists (SCARLETT_UPLOAD_AHEAD=1), since the start: {n}, {} MB, {:.1} ms from the asking until they were there, the longest {:.0}; {} turned down, {} waited for by lists",
                bytes >> 20,
                all as f64 / n as f64 / 1e3,
                most as f64 / 1e3,
                STATS[4].load(Relaxed),
                STATS[5].load(Relaxed)
            );
        }
        let _phase = crate::slow_profile::scope(
            "ahead_stage",
            "callbacks",
            job.staging.read as u64,
            "bytes",
        );
        let then = job.then.lock().unwrap_or_else(|e| e.into_inner()).take();
        for f in then.into_iter().flatten() {
            f();
        }
    }
    // Remove from `ON_THEIR_WAY` only after `job.then` callbacks have queued
    // their heap-local flip entries so `drain()` observes every flip ready to apply.
    {
        let mut way = ON_THEIR_WAY.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let _ = way.remove(&job.copy.serial);
        }
        // Completion callbacks have run and the registry no longer names
        // these jobs. A caller retaining an Arc does not retain admission.
        for job in jobs {
            job._job_credit.release();
        }
        IN_FLIGHT.store(way.len(), std::sync::atomic::Ordering::Release);
        LANDED.notify_all();
    }
    let _phase =
        crate::slow_profile::scope("ahead_stage", "descriptor_flip", jobs.len() as u64, "jobs");
    crate::descriptor::host::flip_now();
}

/// Whether `resource`'s host copy was filled here: no list still brings what
/// it shows.
pub(crate) fn there(resource: This) -> bool {
    crate::resource::made_copy(resource).is_some_and(|copy| copy.ahead.load(Acquire) == DONE)
}

/// The state of [`HostTexture::ahead`] of a new host copy.
pub(crate) fn fresh() -> AtomicU8 {
    AtomicU8::new(NONE)
}

#[cfg(test)]
mod tests;
