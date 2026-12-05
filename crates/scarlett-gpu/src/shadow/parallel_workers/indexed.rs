//! Shared indexed dispatch, owned scratch buffers and ordered worker results.
use super::*;

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    wide_each_chunked(n, 1, work);
}

/// Dispatch bounded chunks on the existing pool.
pub(crate) fn wide_each_chunked(
    n: usize,
    grain: usize,
    work: impl Fn(usize) + Send + Sync + 'static,
) {
    wide_each_state(n, grain, (), move |_, i| work(i));
}

/// Run a shared immutable state on the existing worker pool and recover
/// its ownership after the last callback has finished.
fn wide_each_state<T: Send + Sync + 'static>(
    n: usize,
    grain: usize,
    state: T,
    work: impl Fn(&T, usize) + Send + Sync + 'static,
) -> T {
    if n <= 1 {
        if n == 1 {
            work(&state, 0);
        }
        return state;
    }
    static PRESSURE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let limit = *PRESSURE.get_or_init(|| {
        std::env::var("SCARLETT_WIDE_PRESSURE_WORKERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0)
            .min(7)
    });
    let normal = wide_threads() + 1;
    let threads = if limit != 0 && crate::residency::pressured() {
        normal.min(limit)
    } else {
        normal
    };
    wide_each_limited_state(n, grain, threads, state, work)
}

#[cfg(test)]
pub(super) fn wide_each_limited(
    n: usize,
    grain: usize,
    threads: usize,
    work: impl Fn(usize) + Send + Sync + 'static,
) {
    wide_each_limited_state(n, grain, threads, (), move |_, i| work(i));
}

fn wide_each_limited_state<T: Send + Sync + 'static>(
    n: usize,
    grain: usize,
    threads: usize,
    state: T,
    work: impl Fn(&T, usize) + Send + Sync + 'static,
) -> T {
    let grain = grain.max(1);
    let threads = threads.max(1).min(n.div_ceil(grain));
    if threads <= 1 {
        for i in 0..n {
            work(&state, i);
        }
        return state;
    }
    let _phase = crate::slow_profile::scope(
        "refresh",
        "wide_indexed_batch",
        threads as u64,
        "participants",
    );
    let indexed = Arc::new(IndexedWork::new(n, grain, state, work));
    let jobs = (0..threads)
        .map(|_| {
            let indexed = indexed.clone();
            Box::new(move || indexed.run()) as Job
        })
        .collect();
    wide(jobs);
    // QueuedJob::run consumes its callback before publishing completion.
    // Once every callback is complete, this is the sole remaining owner.
    match Arc::try_unwrap(indexed) {
        Ok(indexed) => indexed.into_state(),
        Err(_) => panic!("completed indexed work retained a callback"),
    }
}

/// Keep the caller's allocation across batches without a second Arc or a
/// per-item allocation. The visitor is complete before the Vec is returned.
pub(crate) fn wide_visit<T: Send + Sync + 'static>(
    items: Vec<T>,
    grain: usize,
    visit: impl Fn(&T) + Send + Sync + 'static,
) -> Vec<T> {
    wide_each_state(items.len(), grain, items, move |items, i| visit(&items[i]))
}

/// One output per index, in input order. Each slot is written exactly once;
/// a missing output is an invariant failure, not an empty work plan.
pub(crate) fn wide_map<T: Send + Sync + 'static>(
    n: usize,
    work: impl Fn(usize) -> T + Send + Sync + 'static,
) -> Vec<T> {
    let slots: Vec<std::sync::OnceLock<T>> = (0..n).map(|_| std::sync::OnceLock::new()).collect();
    wide_each_state(n, 1, slots, move |slots, i| {
        assert!(slots[i].set(work(i)).is_ok(), "duplicate indexed output");
    })
    .into_iter()
    .map(|slot| slot.into_inner().expect("missing indexed output"))
    .collect()
}
