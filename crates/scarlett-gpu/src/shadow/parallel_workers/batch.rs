//! Common worker batch ownership, queue admission and completion.
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

pub(in crate::shadow) type Job = Box<dyn FnOnce() + Send>;

pub(super) struct Batch {
    pub(super) remaining: Mutex<usize>,
    pub(super) done: Condvar,
}
impl Batch {
    pub(super) fn new(n: usize) -> Self {
        Self {
            remaining: Mutex::new(n),
            done: Condvar::new(),
        }
    }
    fn finish(&self) {
        let mut n = self.remaining.lock().unwrap_or_else(|e| e.into_inner());
        *n -= 1;
        if *n == 0 {
            self.done.notify_all();
        }
    }
}

pub(super) struct QueuedJob {
    pub(super) owner: usize,
    job: Job,
    completion: Option<Arc<Batch>>,
}
impl QueuedJob {
    pub(super) fn run(self) {
        (self.job)();
        if let Some(batch) = self.completion {
            batch.finish();
        }
    }
    #[cfg(test)]
    pub(super) fn untracked(owner: usize, job: Job) -> Self {
        Self {
            owner,
            job,
            completion: None,
        }
    }
}

/// Helpers may consume any batch, or select only their own work.
#[cfg(test)]
pub(super) fn take_job_for_test(
    queue: &mut VecDeque<QueuedJob>,
    owner: Option<usize>,
) -> Option<QueuedJob> {
    take_job(queue, owner)
}
fn take_job(queue: &mut VecDeque<QueuedJob>, owner: Option<usize>) -> Option<QueuedJob> {
    match owner {
        None => queue.pop_front(),
        Some(owner) => queue
            .iter()
            .position(|job| job.owner == owner)
            .and_then(|at| queue.remove(at)),
    }
}

pub(super) struct Workers {
    pub(super) jobs: Mutex<VecDeque<QueuedJob>>,
    pub(super) more: Condvar,
    pub(super) there: AtomicUsize,
}
impl Workers {
    pub(super) const fn new() -> Self {
        Self {
            jobs: Mutex::new(VecDeque::new()),
            more: Condvar::new(),
            there: AtomicUsize::new(0),
        }
    }

    /// Keep the original boxed work directly; completion metadata is
    /// part of its queue entry, not a second allocated closure.
    pub(super) fn enqueue(&self, jobs: Vec<Job>, batch: &Arc<Batch>) {
        let owner = Arc::as_ptr(batch) as usize;
        let count = jobs.len();
        let mut queue = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        queue.reserve(count);
        queue.extend(jobs.into_iter().map(|job| QueuedJob {
            owner,
            job,
            completion: Some(batch.clone()),
        }));
        // One publication for the entire batch, while the queue is locked.
        self.there.fetch_add(count, Ordering::AcqRel);
    }

    pub(super) fn take(
        &self,
        queue: &mut VecDeque<QueuedJob>,
        owner: Option<usize>,
    ) -> Option<QueuedJob> {
        let job = take_job(queue, owner)?;
        self.there.fetch_sub(1, Ordering::AcqRel);
        Some(job)
    }
}

/// Indexed work shares one allocation for the cursor and callback.
pub(super) struct IndexedWork<T, F> {
    next: AtomicUsize,
    n: usize,
    grain: usize,
    state: T,
    work: F,
}
impl<T, F: Fn(&T, usize)> IndexedWork<T, F> {
    pub(super) fn new(n: usize, grain: usize, state: T, work: F) -> Self {
        Self {
            next: AtomicUsize::new(0),
            n,
            grain,
            state,
            work,
        }
    }
    pub(super) fn into_state(self) -> T {
        self.state
    }
    pub(super) fn run(&self) {
        loop {
            let i = self.next.fetch_add(self.grain, Ordering::Relaxed);
            if i >= self.n {
                break;
            }
            for j in i..i.saturating_add(self.grain).min(self.n) {
                (self.work)(&self.state, j);
            }
        }
    }
}
