//! Worker pool for host page-mapping operations.
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::{MapOutcome, Op, side_by_side};

struct Batch {
    ops: Vec<(Op, AtomicU8)>,
    next: AtomicUsize,
    /// Ops not done yet.
    left: AtomicUsize,
    /// Whether this batch may wake mapping workers.
    parallel: bool,
    over: (Mutex<bool>, Condvar),
}

impl Batch {
    /// Does ops until none is left to begin.
    fn work(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            let Some((op, done)) = self.ops.get(i) else {
                return;
            };
            done.store(op.run() as u8, Ordering::Release);
            if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
                *self.over.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                self.over.1.notify_all();
            }
        }
    }
}

struct Pool {
    batches: Mutex<VecDeque<Arc<Batch>>>,
    more: Condvar,
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let pool = POOL.get_or_init(|| Pool {
        batches: Mutex::default(),
        more: Condvar::new(),
    });
    STARTED.call_once(|| {
        let started = (1..super::asked_threads()
            .unwrap_or_else(super::adaptive_map_threads)
            .max(side_by_side()))
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("mapping {i}"))
                    .spawn(|| serve(pool))
                    .is_ok()
            })
            .count();
        tracing::info!(
            started,
            "threads that map pages side by side (SCARLETT_MAP_THREADS=1: none)"
        );
    });
    pool
}

fn serve(pool: &Pool) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    // SAFETY: a plain call on our own thread.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
    let mut batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let Some(batch) = batches.front().cloned() else {
            batches = pool.more.wait(batches).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        if !batch.parallel {
            batches = pool.more.wait(batches).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        if batch.next.load(Ordering::Relaxed) >= batch.ops.len() {
            // All begun: nobody needs to see it any more.
            if batches.front().is_some_and(|b| Arc::ptr_eq(b, &batch)) {
                batches.pop_front();
            }
            continue;
        }
        drop(batches);
        batch.work();
        batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
    }
}

/// Runs `ops`; each with whether the host did it.
pub(super) fn all(ops: Vec<Op>) -> Vec<(Op, MapOutcome)> {
    all_with_threads(ops, side_by_side())
}

fn all_with_threads(ops: Vec<Op>, active: usize) -> Vec<(Op, MapOutcome)> {
    // Waking the others takes longer than a few quick calls.
    // A caller-only batch needs no queue, completion mutex or worker wakeup,
    // regardless of its size. Auto mode creates workers when first needed.
    if ops.len() < 3 || active == 1 {
        return ops
            .into_iter()
            .map(|op| {
                let done = op.run();
                (op, done)
            })
            .collect();
    }
    let n = ops.len();
    let batch = Arc::new(Batch {
        ops: ops
            .into_iter()
            .map(|op| (op, AtomicU8::new(MapOutcome::Failed as u8)))
            .collect(),
        next: AtomicUsize::new(0),
        left: AtomicUsize::new(n),
        parallel: active > 1,
        over: Default::default(),
    });
    let pool = pool();
    pool.batches
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back(batch.clone());
    // Auto mode keeps its pre-created workers asleep while mapping is light.
    // Batch size never wakes workers by itself.
    if active > 1 {
        if n > active {
            pool.more.notify_all();
        } else {
            (1..n).for_each(|_| pool.more.notify_one());
        }
    }
    batch.work();
    let mut over = batch.over.0.lock().unwrap_or_else(|e| e.into_inner());
    while !*over {
        over = batch.over.1.wait(over).unwrap_or_else(|e| e.into_inner());
    }
    drop(over);
    {
        let mut batches = pool.batches.lock().unwrap_or_else(|e| e.into_inner());
        if batches.front().is_some_and(|b| Arc::ptr_eq(b, &batch)) {
            batches.pop_front();
        }
    }
    pool.more.notify_all();
    // No worker changes it any more (one may still hold it for a moment).
    batch
        .ops
        .iter()
        .map(|(op, done)| {
            let op = Op {
                at: op.at,
                slice: op.slice.clone(),
                had: op.had,
                previous: op.previous.clone(),
                own: op.own,
            };
            (op, MapOutcome::from_u8(done.load(Ordering::Acquire)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caller_only_batches_complete_without_waiting_for_the_worker_queue() {
        // Occupy the real shared queue. A caller-only batch must still
        // finish, including batches large enough for the parallel path.
        let queue = pool().batches.lock().unwrap_or_else(|e| e.into_inner());
        let (send, receive) = std::sync::mpsc::channel();
        let caller = std::thread::spawn(move || {
            // An absent mapping with no replacement needs no host call.
            let ops = (1..=8)
                .map(|i| Op::new(i * super::super::PAGE, None))
                .collect();
            let result = all_with_threads(ops, 1)
                .into_iter()
                .map(|(op, done)| (op.at, done))
                .collect::<Vec<_>>();
            send.send(result).unwrap();
        });
        let result = receive.recv_timeout(std::time::Duration::from_secs(5));
        // Release before join/assert even on regression, so no worker
        // remains blocked and other memory tests can finish.
        drop(queue);
        caller.join().unwrap();
        let expected = (1..=8)
            .map(|i| (i * super::super::PAGE, MapOutcome::Done))
            .collect::<Vec<_>>();
        assert_eq!(
            result.expect("caller-only batch waited for the worker queue"),
            expected
        );
    }
}
