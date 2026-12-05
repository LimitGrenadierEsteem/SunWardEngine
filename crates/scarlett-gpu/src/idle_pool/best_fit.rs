//! Size-ordered completed allocations with cached byte accounting.
pub(crate) struct BestFit<T> {
    idle: Vec<(u64, T)>,
    bytes: u64,
}

impl<T> BestFit<T> {
    pub(crate) const fn new() -> Self {
        Self {
            idle: Vec::new(),
            bytes: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn take(&mut self, needed: u64) -> Option<T> {
        if self.idle.last().is_none_or(|(size, _)| *size < needed) {
            return None;
        }
        let i = if self.idle.len() <= 8 {
            self.idle
                .iter()
                .position(|(size, _)| *size >= needed)
                .expect("suitable last buffer")
        } else {
            self.idle.partition_point(|(size, _)| *size < needed)
        };
        let (size, item) = self.idle.remove(i);
        self.bytes -= size;
        Some(item)
    }

    /// Only completed idle owners enter this cache. Transfer their
    /// ownership to the caller for release outside the pool lock.
    pub(crate) fn drain(&mut self) -> Vec<T> {
        self.bytes = 0;
        std::mem::take(&mut self.idle).into_iter().map(|(_, item)| item).collect()
    }

    fn insert(&mut self, item: T, size: u64) {
        if self.idle.last().is_none_or(|(n, _)| *n <= size) {
            self.idle.push((size, item));
        } else {
            let at = self.idle.partition_point(|(n, _)| *n < size);
            self.idle.insert(at, (size, item));
        }
    }

    /// Keep ascending capacity order and evict the largest first, as the
    /// previous upload pool did. Return owners to drop outside the lock.
    pub(crate) fn give(&mut self, item: T, size: u64, limit: u64) -> Vec<T> {
        if self.bytes <= limit && size <= limit - self.bytes {
            self.insert(item, size);
            self.bytes += size;
            return Vec::new();
        }
        let mut released = Vec::new();
        // Only the exceptional budget/overflow path needs wider arithmetic.
        let mut total = u128::from(self.bytes);
        if size > limit {
            released.push(item);
        } else {
            self.insert(item, size);
            total += u128::from(size);
        }
        while total > u128::from(limit) {
            let (n, item) = self.idle.pop().expect("idle capacity accounting");
            total -= u128::from(n);
            released.push(item);
        }
        self.bytes = total as u64;
        released
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn smallest_fit_and_largest_eviction_match_reference() {
        let mut pool = BestFit::new();
        let mut reference = Vec::<u64>::new();
        let mut seed = 31u64;
        for i in 0..40000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let n = 1 << ((seed >> 32) % 10);
            if i % 3 != 0 {
                let limit = 256 + ((seed >> 40) % 2048);
                reference.push(n);
                reference.sort_unstable();
                let mut expected = Vec::new();
                while reference.iter().sum::<u64>() > limit {
                    expected.push(reference.pop().unwrap());
                }
                let actual = pool.give(n, n, limit);
                assert_eq!(actual, expected);
            } else {
                let index = reference.iter().position(|&s| s >= n);
                assert_eq!(pool.take(n), index.map(|i| reference.remove(i)));
            }
            assert_eq!(pool.bytes(), reference.iter().sum());
            assert!(
                pool.idle
                    .iter()
                    .map(|(n, _)| *n)
                    .eq(reference.iter().copied())
            );
        }
    }

    #[test]
    fn drain_releases_only_cached_owners_and_resets_accounting() {
        let mut pool = BestFit::new();
        assert!(pool.give(8, 8, 32).is_empty());
        assert!(pool.give(16, 16, 32).is_empty());
        let busy = pool.take(8).unwrap();
        assert_eq!(busy, 8);
        assert_eq!(pool.drain(), [16]);
        assert_eq!(pool.bytes(), 0);
        assert!(pool.drain().is_empty());
        assert!(pool.give(busy, 8, 32).is_empty());
        assert_eq!(pool.take(8), Some(8));
    }

    #[test]
    fn oversized_owners_and_overflow_never_evict_a_smaller_fit_unnecessarily() {
        let mut pool = BestFit::new();
        assert!(pool.give(8, 8, 16).is_empty());
        assert_eq!(pool.give(32, 32, 16), [32]);
        assert_eq!(pool.take(1), Some(8));
        assert!(pool.give(u64::MAX, u64::MAX, u64::MAX).is_empty());
        assert_eq!(pool.give(1, 1, u64::MAX), [u64::MAX]);
        assert_eq!(pool.bytes(), 1);
        assert_eq!(pool.give(8, 8, 0), [8, 1]);
        assert_eq!(pool.bytes(), 0);
    }
}
