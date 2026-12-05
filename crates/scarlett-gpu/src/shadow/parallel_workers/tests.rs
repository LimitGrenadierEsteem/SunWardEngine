use super::batch::{QueuedJob, take_job_for_test};
use super::*;

#[test]
fn completed_batch_leaves_unrelated_jobs_queued() {
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;

    let foreign_runs = Arc::new(AtomicUsize::new(0));
    let ran = foreign_runs.clone();
    let foreign: Job = Box::new(move || {
        ran.fetch_add(1, Ordering::Relaxed);
    });
    let workers = Workers {
        jobs: Mutex::new(VecDeque::from([QueuedJob::untracked(2, foreign)])),
        more: std::sync::Condvar::new(),
        there: AtomicUsize::new(1),
    };
    let left = Mutex::new(0);

    help_pending_batch(&workers, &left, None);

    assert_eq!(foreign_runs.load(Ordering::Relaxed), 0);
    assert_eq!(workers.there.load(Ordering::Acquire), 1);
    let queue = workers.jobs.lock().unwrap();
    assert_eq!(queue.len(), 1);
    assert_eq!(queue.front().map(|job| job.owner), Some(2));
}

#[test]
fn caller_stops_when_its_job_completes_the_batch() {
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;

    let left = Arc::new(Mutex::new(1usize));
    let own_runs = Arc::new(AtomicUsize::new(0));
    let foreign_runs = Arc::new(AtomicUsize::new(0));
    let own: Job = {
        let left = left.clone();
        let ran = own_runs.clone();
        Box::new(move || {
            ran.fetch_add(1, Ordering::Relaxed);
            *left.lock().unwrap() -= 1;
        })
    };
    let foreign: Job = {
        let ran = foreign_runs.clone();
        Box::new(move || {
            ran.fetch_add(1, Ordering::Relaxed);
        })
    };
    let workers = Workers {
        jobs: Mutex::new(VecDeque::from([
            QueuedJob::untracked(1, own),
            QueuedJob::untracked(2, foreign),
        ])),
        more: std::sync::Condvar::new(),
        there: AtomicUsize::new(2),
    };

    help_pending_batch(&workers, &left, None);

    assert_eq!(own_runs.load(Ordering::Relaxed), 1);
    assert_eq!(*left.lock().unwrap(), 0);
    assert_eq!(foreign_runs.load(Ordering::Relaxed), 0);
    assert_eq!(workers.there.load(Ordering::Acquire), 1);
    let queue = workers.jobs.lock().unwrap();
    assert_eq!(queue.len(), 1);
    assert_eq!(queue.front().map(|job| job.owner), Some(2));
}

#[test]
fn isolated_batch_selection_keeps_unrelated_jobs_queued() {
    use std::collections::VecDeque;
    let job = || Box::new(|| {}) as Job;
    let mut q = VecDeque::from([1, 2, 1, 3].map(|owner| QueuedJob::untracked(owner, job())));
    assert_eq!(take_job_for_test(&mut q, Some(2)).map(|j| j.owner), Some(2));
    assert!(take_job_for_test(&mut q, Some(2)).is_none());
    assert_eq!(q.iter().map(|j| j.owner).collect::<Vec<_>>(), [1, 1, 3]);
    assert_eq!(take_job_for_test(&mut q, None).map(|j| j.owner), Some(1));
    assert_eq!(take_job_for_test(&mut q, Some(3)).map(|j| j.owner), Some(3));
    assert_eq!(q.len(), 1);
}
#[test]
fn isolated_batches_complete_nested_work_once() {
    let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let jobs = (0..4)
        .map(|_| {
            let count = count.clone();
            Box::new(move || {
                let nested = (0..3)
                    .map(|_| {
                        let count = count.clone();
                        Box::new(move || {
                            count.fetch_add(1, Ordering::Relaxed);
                        }) as Job
                    })
                    .collect();
                wide_with_policy(nested, true);
                count.fetch_add(1, Ordering::Relaxed);
            }) as Job
        })
        .collect();
    wide_with_policy(jobs, true);
    assert_eq!(count.load(Ordering::Relaxed), 16);
}
#[test]
fn chunked_refresh_visits_each_index_once() {
    for (n, grain) in [(0, 4), (1, 4), (3, 8), (257, 4), (1025, 7)] {
        let visits = Arc::new(
            (0..n)
                .map(|_| std::sync::atomic::AtomicUsize::new(0))
                .collect::<Vec<_>>(),
        );
        let counts = visits.clone();
        wide_each_chunked(n, grain, move |i| {
            counts[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(visits.iter().all(|v| v.load(Ordering::Relaxed) == 1));
    }
}

#[test]
fn bounded_worker_admission_preserves_exact_once_execution() {
    for limit in [1, 2, 3, 7] {
        let visits = Arc::new(
            (0..513)
                .map(|_| std::sync::atomic::AtomicUsize::new(0))
                .collect::<Vec<_>>(),
        );
        let counts = visits.clone();
        wide_each_limited(513, 4, limit, move |i| {
            counts[i].fetch_add(1, Ordering::Relaxed);
        });
        assert!(visits.iter().all(|v| v.load(Ordering::Relaxed) == 1));
    }
}

#[test]
fn batch_admission_publishes_all_entries_and_completes_once() {
    use std::sync::atomic::AtomicUsize;
    let workers = Workers::new();
    let seen = Arc::new(AtomicUsize::new(0));
    let make = |n| {
        (0..n)
            .map(|_| {
                let seen = seen.clone();
                Box::new(move || {
                    seen.fetch_add(1, Ordering::Relaxed);
                }) as Job
            })
            .collect::<Vec<_>>()
    };
    let a = Arc::new(Batch::new(5));
    let b = Arc::new(Batch::new(7));
    workers.enqueue(make(5), &a);
    workers.enqueue(make(7), &b);
    assert_eq!(workers.there.load(Ordering::Acquire), 12);
    help_pending_batch(&workers, &b.remaining, Some(Arc::as_ptr(&b) as usize));
    assert_eq!(*b.remaining.lock().unwrap(), 0);
    assert_eq!(*a.remaining.lock().unwrap(), 5);
    assert_eq!(workers.there.load(Ordering::Acquire), 5);
    assert_eq!(seen.load(Ordering::Relaxed), 7);
    help_pending_batch(&workers, &a.remaining, None);
    assert_eq!(*a.remaining.lock().unwrap(), 0);
    assert_eq!(workers.there.load(Ordering::Acquire), 0);
    assert_eq!(seen.load(Ordering::Relaxed), 12);
}

#[test]
fn owned_batches_return_the_original_allocation_and_order() {
    for n in [0, 1, 3, 257, 4096] {
        let mut items = Vec::with_capacity(n + 16);
        items.extend((0..n).map(std::sync::atomic::AtomicUsize::new));
        let ptr = items.as_ptr();
        let capacity = items.capacity();
        let items = wide_visit(items, 4, |v| {
            v.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(items.as_ptr(), ptr);
        assert_eq!(items.capacity(), capacity);
        assert!(
            items
                .iter()
                .enumerate()
                .all(|(i, v)| v.load(Ordering::Relaxed) == i + 1)
        );
        assert_eq!(
            wide_map(n, |i| i * 7),
            (0..n).map(|i| i * 7).collect::<Vec<_>>()
        );
    }
}

#[test]
fn nested_owned_batches_recover_state_after_all_callbacks() {
    let outputs = wide_map(12, |i| {
        let values = wide_map(17, move |j| i * 17 + j);
        values.into_iter().sum::<usize>()
    });
    assert_eq!(
        outputs,
        (0..12)
            .map(|i| (0..17).map(|j| i * 17 + j).sum::<usize>())
            .collect::<Vec<_>>()
    );
}
