//! Completed-list storage: newest-first reuse, oldest-first trim, exact
//! scratch byte accounting. No driver operations under the pool lock.
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

pub(super) struct Entry<T> {
    pub(super) owner: T,
    pub(super) bytes: u64,
    inserted: Instant,
}
pub(super) struct IdlePool<T> {
    entries: VecDeque<Entry<T>>,
    bytes: u64,
}
impl<T> IdlePool<T> {
    pub(super) const fn new() -> Self {
        Self {
            entries: VecDeque::new(),
            bytes: 0,
        }
    }
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }
    pub(super) fn take(&mut self) -> Option<T> {
        let entry = self.entries.pop_back()?;
        self.bytes -= entry.bytes;
        Some(entry.owner)
    }
    /// Consume only accepted owners, leaving rejected ones for the
    /// caller to release after unlocking. Keep the original LIFO order.
    pub(super) fn admit(
        &mut self,
        ready: &mut [(Option<T>, u64)],
        most: usize,
        budget: u64,
        now: Instant,
    ) {
        for (owner, bytes) in ready {
            if self.entries.len() >= most {
                break;
            }
            if self.bytes <= budget && *bytes <= budget - self.bytes {
                if let Some(owner) = owner.take() {
                    self.bytes += *bytes;
                    self.entries.push_back(Entry {
                        owner,
                        bytes: *bytes,
                        inserted: now,
                    });
                }
            }
        }
    }
    fn trim(&mut self, n: usize) -> Vec<Entry<T>> {
        let mut gone = Vec::with_capacity(n);
        for _ in 0..n {
            let entry = self.entries.pop_front().expect("idle prefix");
            self.bytes -= entry.bytes;
            gone.push(entry);
        }
        gone
    }
    pub(super) fn trim_to(&mut self, keep: usize) -> Vec<Entry<T>> {
        self.trim(self.entries.len().saturating_sub(keep))
    }
    pub(super) fn trim_expired(
        &mut self,
        now: Instant,
        age: Duration,
        keep: usize,
    ) -> Vec<Entry<T>> {
        let n = self
            .entries
            .iter()
            .take(self.entries.len().saturating_sub(keep))
            .take_while(|e| now.saturating_duration_since(e.inserted) >= age)
            .count();
        self.trim(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn idle_age_keeps_warm_reserve_and_recent_lists() {
        let now = Instant::now();
        let age = Duration::from_secs(30);
        let mut pool = IdlePool::new();
        for (id, seconds) in [(0, 90), (1, 40), (2, 30), (3, 1)] {
            pool.admit(
                &mut [(Some(id), 8)],
                4,
                64,
                now - Duration::from_secs(seconds),
            );
        }
        assert!(pool.trim_expired(now, age, 5).is_empty());
        assert_eq!(
            pool.trim_expired(now, age, 2)
                .into_iter()
                .map(|x| x.owner)
                .collect::<Vec<_>>(),
            [0, 1]
        );
        assert_eq!(pool.bytes, 16);
        assert_eq!(
            pool.trim_expired(now, age, 0)
                .into_iter()
                .map(|x| x.owner)
                .collect::<Vec<_>>(),
            [2]
        );
        assert_eq!(pool.take(), Some(3));
        assert_eq!(pool.bytes, 0);
    }

    #[test]
    fn bounded_batch_admission_matches_sequential_reference() {
        let mut pool = IdlePool::new();
        let mut reference = Vec::<(usize, u64)>::new();
        let mut seed = 17u64;
        let mut serial = 0usize;
        for i in 0..20000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let most = 1 + (seed >> 32) as usize % 128;
            let budget = 1 + (seed >> 40) % 1024;
            if i % 4 == 0 {
                assert_eq!(pool.take(), reference.pop().map(|(id, _)| id));
            } else if i % 7 == 0 {
                let n = reference.len().saturating_sub(most);
                let old = reference.drain(..n).collect::<Vec<_>>();
                let got = pool
                    .trim_to(most)
                    .into_iter()
                    .map(|e| (e.owner, e.bytes))
                    .collect::<Vec<_>>();
                assert_eq!(got, old);
            } else {
                let mut candidates = (0..1 + (i % 8))
                    .map(|k| {
                        serial += 1;
                        (Some(serial), 1 + ((seed >> k) % 128))
                    })
                    .collect::<Vec<_>>();
                let mut expected = candidates.clone();
                let mut bytes = reference.iter().map(|e| e.1).sum::<u64>();
                for (owner, n) in &mut expected {
                    if reference.len() < most && bytes + *n <= budget {
                        reference.push((owner.take().unwrap(), *n));
                        bytes += *n;
                    }
                }
                pool.admit(&mut candidates, most, budget, Instant::now());
                assert_eq!(candidates, expected);
            }
            assert_eq!(pool.len(), reference.len());
            assert_eq!(pool.bytes, reference.iter().map(|e| e.1).sum());
            assert!(
                pool.entries
                    .iter()
                    .map(|e| (e.owner, e.bytes))
                    .eq(reference.iter().copied())
            );
        }
    }

    #[test]
    fn oversized_owners_stay_with_caller_and_counters_never_wrap() {
        let mut pool = IdlePool::new();
        let mut ready = [(Some(1), u64::MAX), (Some(2), 1)];
        pool.admit(&mut ready, 4, u64::MAX, Instant::now());
        assert_eq!(ready, [(None, u64::MAX), (Some(2), 1)]);
        assert_eq!(pool.take(), Some(1));
        pool.admit(&mut ready, 4, 0, Instant::now());
        assert_eq!(ready[1].0, Some(2));
        pool.admit(&mut ready, 4, 1, Instant::now());
        assert_eq!(pool.take(), Some(2));
        assert_eq!(pool.bytes, 0);
    }
}
