//! parallel workers.
use super::*;

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
pub(super) unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe {
                    std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n)
                };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`SCARLETT_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `SCARLETT_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("SCARLETT_WIDE_BACK").is_none_or(|v| v != "0"))
}

mod batch;
pub(super) use batch::Job;
use batch::{Batch, IndexedWork, Workers};
fn isolated_batches() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_WIDE_ISOLATED_BATCHES").is_some_and(|v| v == "1"))
}

/// Waits awake until `there` says so, `SCARLETT_WIDE_SPIN` microseconds at
/// most (0, the default: not at all): asleep, a thread is woken in 50 us and
/// more, 95 times a frame.
pub(super) fn spin(there: impl Fn() -> bool) {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("SCARLETT_WIDE_SPIN")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    });
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// How many threads are kept for [`wide`].
pub(super) fn wide_threads() -> usize {
    // The pool is fixed after its first start, so its admission limit
    // must use the same processor snapshot instead of querying the OS
    // on every refresh batch.
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        std::thread::available_parallelism()
            .map_or(4, |n| n.get() / 4)
            .clamp(2, 6)
    })
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(Workers::new);
    STARTED.call_once(|| {
        for i in 0..wide_threads() {
            let _ = std::thread::Builder::new()
                .name(format!("scarlett-wide-{i}"))
                .spawn(move || {
                    crate::cores::keep_helper_on_fast_cores("scarlett-wide");
                    let mut priority = crate::cores::Priority::new();
                    let workers = WORKERS.get().expect("made above");
                    loop {
                        priority.keep();
                        let job = {
                            // A little while awake first: the next work comes
                            // within microseconds more often than not.
                            spin(|| workers.there.load(Ordering::Acquire) > 0);
                            let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if let Some(job) = workers.take(&mut jobs, None) {
                                    break job;
                                }
                                jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        let _working = crate::timeline::span("a job for another thread");
                        job.run();
                    }
                });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
pub(super) fn wide(jobs: Vec<Job>) {
    wide_with_policy(jobs, isolated_batches());
}

fn wide_with_policy(jobs: Vec<Job>, isolated: bool) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    let left = Arc::new(Batch::new(jobs.len()));
    let owner = Arc::as_ptr(&left) as usize;
    workers.enqueue(jobs, &left);
    workers.more.notify_all();
    help_pending_batch(workers, &left.remaining, isolated.then_some(owner));
    let _wait = crate::slow_profile::scope("refresh", "wide_batch_join", 0, "none");
    spin(|| left.remaining.try_lock().is_ok_and(|n| *n == 0));
    let mut n = left.remaining.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = left.done.wait(n).unwrap_or_else(|e| e.into_inner());
    }
}

/// Help while this batch is pending, or until no selectable job remains.
fn help_pending_batch(workers: &Workers, left: &Mutex<usize>, owner: Option<usize>) {
    loop {
        // A job decrements this count only after its work returns. Do not
        // keep draining unrelated batches once our own work is complete.
        // Release this guard before taking the queue lock or running a job.
        let complete = {
            let n = left.lock().unwrap_or_else(|e| e.into_inner());
            *n == 0
        };
        if complete {
            break;
        }
        let job = workers.take(
            &mut workers.jobs.lock().unwrap_or_else(|e| e.into_inner()),
            owner,
        );
        match job {
            Some(job) => job.run(),
            None => break,
        }
    }
}

mod indexed;
#[cfg(test)]
use indexed::wide_each_limited;
pub(crate) use indexed::{wide_each, wide_each_chunked, wide_map, wide_visit};

#[cfg(test)]
mod tests;
