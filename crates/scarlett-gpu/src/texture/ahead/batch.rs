//! Worker-local batch storage. It owns queued items until the fence and
//! completion callbacks release them; it never consults the driver.
use std::collections::VecDeque;

pub(super) struct Batch<T> {
    pub(super) jobs: Vec<T>,
    pub(super) bytes: u64,
}

impl<T> Default for Batch<T> {
    fn default() -> Self {
        Self {
            jobs: Vec::new(),
            bytes: 0,
        }
    }
}

impl<T> Batch<T> {
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            jobs: Vec::with_capacity(capacity),
            bytes: 0,
        }
    }

    /// Keep the previous FIFO selection: an oversized first item is
    /// accepted, and the next item is considered only below both limits.
    pub(super) fn fill(
        &mut self,
        queue: &mut VecDeque<T>,
        max_bytes: u64,
        max_jobs: usize,
        mut size: impl FnMut(&T) -> u64,
    ) {
        debug_assert!(self.jobs.is_empty() && self.bytes == 0);
        while self.bytes < max_bytes
            && self.jobs.len() < max_jobs
            && let Some(job) = queue.pop_front()
        {
            self.bytes += size(&job);
            self.jobs.push(job);
        }
    }

    pub(super) fn clear(&mut self) {
        self.jobs.clear();
        self.bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fifo_limits_and_reuse_match_original_batching() {
        let mut seed = 17u64;
        for (limit, count) in [
            (0, 64),
            (1, 64),
            (16, 3),
            (128, 64),
            (u64::MAX, 0),
            (u64::MAX, 64),
        ] {
            let items: Vec<_> = (0..257usize)
                .map(|i| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (i, (seed >> 32) % 128)
                })
                .collect();
            let mut queue = VecDeque::from(items.clone());
            let mut old = VecDeque::from(items);
            let mut batch = Batch::with_capacity(64);
            let capacity = batch.jobs.capacity();
            let allocation = batch.jobs.as_ptr();
            for _ in 0..300 {
                let mut expected = Vec::new();
                let mut bytes = 0;
                while bytes < limit
                    && expected.len() < count
                    && let Some(item) = old.pop_front()
                {
                    bytes += item.1;
                    expected.push(item);
                }
                batch.fill(&mut queue, limit, count, |item| item.1);
                assert_eq!(batch.jobs, expected);
                assert_eq!(batch.bytes, bytes);
                assert_eq!(queue, old);
                batch.clear();
                assert_eq!(batch.jobs.capacity(), capacity);
                assert_eq!(batch.jobs.as_ptr(), allocation);
                assert_eq!(batch.bytes, 0);
                if expected.is_empty() {
                    break;
                }
            }
        }
    }

    #[test]
    fn pending_batches_retain_owners_until_completion() {
        use std::sync::Arc;
        let item = Arc::new(1u64);
        let mut queue = VecDeque::from([item.clone(), item.clone()]);
        let mut free = [Batch::with_capacity(1), Batch::with_capacity(1)];
        free[0].fill(&mut queue, 10, 1, |_| 1);
        let mut pending = std::mem::take(&mut free[0]);
        free[1].fill(&mut queue, 10, 1, |_| 1);
        assert!(queue.is_empty());
        assert_eq!(Arc::strong_count(&item), 3);
        pending.clear();
        free[0] = pending;
        assert_eq!(Arc::strong_count(&item), 2);
        free[1].clear();
        assert_eq!(Arc::strong_count(&item), 1);
    }
}
