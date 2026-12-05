//! Heap-local publication mailbox. A callback owns the mailbox, not the heap.
//! Closing it and enqueueing are serialized by the same lock.
use super::Flip;
use std::collections::BTreeSet;
use std::sync::Mutex;

// A pass with no completed uploads should not touch every queued record.
// Keep only a modest warm allocation after a whole large queue drains.
const KEEP_EMPTY: usize = 16384;

struct Pending {
    items: Vec<Flip>,
    earliest: u64,
    latest: u64,
}
impl Default for Pending {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            earliest: u64::MAX,
            latest: 0,
        }
    }
}
impl Pending {
    fn push(&mut self, flip: Flip) {
        self.earliest = self.earliest.min(flip.after);
        self.latest = self.latest.max(flip.after);
        self.items.push(flip);
    }
    fn take_ready(&mut self, finished: u64) -> Vec<Flip> {
        if self.items.is_empty() || self.earliest > finished {
            return Vec::new();
        }
        let mut earliest = u64::MAX;
        let mut latest = 0;
        let ready = self
            .items
            .extract_if(.., |f| {
                if f.after <= finished {
                    true
                } else {
                    earliest = earliest.min(f.after);
                    latest = latest.max(f.after);
                    false
                }
            })
            .collect();
        self.earliest = earliest;
        self.latest = latest;
        if self.items.is_empty() && self.items.capacity() > KEEP_EMPTY {
            self.items = Vec::new();
        }
        ready
    }
}
pub(super) struct DeferredFlips {
    // None is retired, not an empty but live heap.
    entries: Mutex<Option<Pending>>,
}
impl Default for DeferredFlips {
    fn default() -> Self {
        Self {
            entries: Mutex::new(Some(Pending::default())),
        }
    }
}
impl DeferredFlips {
    pub(super) fn push(&self, flip: Flip) {
        if let Some(q) = self
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
        {
            q.push(flip);
        }
    }

    pub(super) fn take_ready(&self, finished: u64) -> Vec<Flip> {
        let mut held = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let Some(q) = held.as_mut() else {
            return Vec::new();
        };
        // Preserve the order of both ready entries and survivors; the
        // survivors keep their allocation even when no entry is ready.
        q.take_ready(finished)
    }

    pub(super) fn retry(&self, entries: Vec<Flip>) {
        if entries.is_empty() {
            return;
        }
        if let Some(q) = self
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
        {
            q.items.reserve(entries.len());
            for flip in entries {
                q.push(flip);
            }
        }
    }

    pub(super) fn needs_settle(&self, finished: u64) -> bool {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|q| q.latest > finished)
    }

    pub(super) fn keys_into(&self, keys: &mut BTreeSet<(u32, u64)>) {
        let held = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(q) = held.as_ref() {
            keys.extend(q.items.iter().map(|f| (f.index, f.key)));
        }
    }

    pub(super) fn retire(&self) {
        // Drop the buffer outside the lock. A surviving Arc held by a
        // deferred callback can no longer publish anything.
        let old = self
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        drop(old);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn item(heap: u64, index: u32, after: u64) -> Flip {
        Flip {
            heap,
            index,
            after,
            handle: u64::from(index),
            key: 1,
            late: None,
        }
    }

    #[test]
    fn heap_local_drains_match_previous_global_partition_order() {
        let queues: Vec<_> = (0..7).map(|_| DeferredFlips::default()).collect();
        let mut reference = Vec::<(u64, u32, u64)>::new();
        let mut seed = 17u64;
        for i in 0..12000u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let heap = (seed >> 32) % 7;
            let after = (seed >> 16) % 300;
            queues[heap as usize].push(item(heap, i, after));
            reference.push((heap, i, after));
            if i % 31 == 0 {
                let fence = after / 2;
                let (ready, waiting): (Vec<_>, Vec<_>) = reference
                    .into_iter()
                    .partition(|&(h, _, a)| h == heap && a <= fence);
                reference = waiting;
                let q = &queues[heap as usize];
                assert_eq!(
                    q.needs_settle(fence),
                    reference.iter().any(|&(h, _, a)| h == heap && a > fence)
                );
                let actual = q.take_ready(fence);
                assert!(
                    actual
                        .iter()
                        .map(|f| (f.heap, f.index, f.after))
                        .eq(ready.iter().copied())
                );
                // Unsuccessful publications are appended, not reordered.
                let retry: Vec<_> = actual.into_iter().filter(|f| f.index % 3 == 0).collect();
                reference.extend(retry.iter().map(|f| (f.heap, f.index, f.after)));
                q.retry(retry);
            }
        }
        for (h, q) in queues.iter().enumerate() {
            let mut keys = BTreeSet::new();
            q.keys_into(&mut keys);
            assert_eq!(
                keys,
                reference
                    .iter()
                    .filter(|&&(heap, _, _)| heap == h as u64)
                    .map(|&(_, i, _)| (i, 1))
                    .collect()
            );
            assert!(
                q.take_ready(u64::MAX)
                    .iter()
                    .map(|f| (f.heap, f.index, f.after))
                    .eq(reference
                        .iter()
                        .filter(|&&(heap, _, _)| heap == h as u64)
                        .copied())
            );
            assert!(q.take_ready(u64::MAX).is_empty());
        }
    }

    #[test]
    fn idle_and_partial_drains_reuse_survivor_allocation() {
        let q = DeferredFlips::default();
        for i in 0..4096 {
            q.push(item(1, i, u64::from(i) + 1));
        }
        let buffer = || {
            let held = q.entries.lock().unwrap();
            let entries = &held.as_ref().unwrap().items;
            (entries.as_ptr() as usize, entries.capacity())
        };
        let original = buffer();
        assert!(q.take_ready(0).is_empty());
        assert_eq!(buffer(), original);
        assert_eq!(q.take_ready(5).len(), 5);
        assert_eq!(buffer(), original);
        assert_eq!(q.take_ready(u64::MAX).len(), 4091);
        assert_eq!(buffer(), original);
    }

    #[test]
    fn fence_bounds_are_exact_after_out_of_order_pushes_and_retries() {
        let q = DeferredFlips::default();
        for (i, fence) in [5, 99, 0, 14, 2, u64::MAX].into_iter().enumerate() {
            q.push(item(1, i as u32, fence));
        }
        assert!(q.needs_settle(99));
        let ready = q.take_ready(5);
        assert!(ready.iter().map(|f| f.after).eq([5, 0, 2]));
        assert!(q.take_ready(13).is_empty());
        q.retry(ready);
        let ready = q.take_ready(14);
        assert!(ready.iter().map(|f| f.after).eq([14, 5, 0, 2]));
        assert_eq!(q.take_ready(99).len(), 1);
        assert!(q.needs_settle(99));
        assert_eq!(q.take_ready(u64::MAX).len(), 1);
        assert!(!q.needs_settle(0));
        for i in 0..=KEEP_EMPTY {
            q.push(item(1, i as u32, 7));
        }
        assert_eq!(q.take_ready(7).len(), KEEP_EMPTY + 1);
        assert_eq!(
            q.entries.lock().unwrap().as_ref().unwrap().items.capacity(),
            0
        );
    }

    #[test]
    fn retired_heap_rejects_late_callbacks_and_retry() {
        let queue = Arc::new(DeferredFlips::default());
        let callback = queue.clone();
        let (start, wait) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            wait.recv().unwrap();
            callback.push(item(1, 2, 0));
            callback.retry(vec![item(1, 3, 0)]);
        });
        queue.push(item(1, 1, 1));
        queue.retire();
        start.send(()).unwrap();
        worker.join().unwrap();
        assert!(queue.take_ready(u64::MAX).is_empty());
        assert!(!queue.needs_settle(0));
        let mut keys = BTreeSet::new();
        queue.keys_into(&mut keys);
        assert!(keys.is_empty());
        assert!(queue.entries.lock().unwrap().is_none());
    }
}
