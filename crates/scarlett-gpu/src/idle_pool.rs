//! Exact-size idle-resource cache; no driver calls or ownership assumptions.
use std::collections::BTreeMap;
mod best_fit;
pub(crate) use best_fit::BestFit;

const RETAIN_CLASSES: usize = 16;

pub(crate) struct Spare<T> {
    classes: BTreeMap<u64, Vec<T>>,
    bytes: u64,
}

impl<T> Spare<T> {
    pub(crate) const fn new() -> Self {
        Self {
            classes: BTreeMap::new(),
            bytes: 0,
        }
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn count(&self, size: u64) -> usize {
        self.classes.get(&size).map_or(0, Vec::len)
    }

    #[cfg(all(test, feature = "diagnostics"))]
    pub(crate) fn peek(&self, size: u64) -> Option<&T> {
        self.classes.get(&size)?.last()
    }

    /// Take the last returned resource of exactly this size.
    pub(crate) fn take(&mut self, size: u64) -> Option<T> {
        let bucket = self.classes.get_mut(&size)?;
        let item = bucket.pop()?;
        let empty = bucket.is_empty();
        self.bytes -= size;
        // Bound metadata for arbitrary sizes, but keep capacity for the
        // small set of recurring scratch classes. No idle resource is retained.
        if empty && self.classes.len() > RETAIN_CLASSES {
            self.classes.remove(&size);
        }
        Some(item)
    }

    /// Return rejected ownership to the caller, which can drop it outside
    /// its lock. An overflow is also a budget refusal.
    pub(crate) fn give(&mut self, item: T, size: u64, limit: u64) -> Option<T> {
        let Some(bytes) = self.bytes.checked_add(size).filter(|&n| n <= limit) else {
            return Some(item);
        };
        self.classes.entry(size).or_default().push(item);
        self.bytes = bytes;
        None
    }

    /// Transfer all idle resources out; allocation/drop policy belongs
    /// to the owner. Reset empty class metadata as well.
    pub(crate) fn drain(&mut self) -> Vec<(T, u64)> {
        self.bytes = 0;
        std::mem::take(&mut self.classes)
            .into_iter()
            .flat_map(|(size, items)| items.into_iter().map(move |item| (item, size)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_classes_preserve_lifo_and_budget() {
        let mut pool = Spare::new();
        assert_eq!(pool.give(1, 8, 24), None);
        assert_eq!(pool.give(2, 4, 24), None);
        assert_eq!(pool.give(3, 8, 24), None);
        assert_eq!(pool.give(4, 8, 24), Some(4));
        assert_eq!(pool.bytes(), 20);
        assert_eq!(pool.take(8), Some(3));
        assert_eq!(pool.take(8), Some(1));
        assert_eq!(pool.take(8), None);
        assert_eq!(pool.count(4), 1);
        assert_eq!(pool.drain(), [(2, 4)]);
        assert_eq!(pool.bytes(), 0);
        assert!(pool.classes.is_empty());
    }
    #[test]
    fn empty_classes_are_bounded_and_overflow_is_refused() {
        let mut pool = Spare::new();
        for size in 1..=4096 {
            assert_eq!(pool.give(size, size, u64::MAX), None);
            assert_eq!(pool.take(size), Some(size));
            assert_eq!(pool.bytes(), 0);
            assert!(pool.classes.len() <= RETAIN_CLASSES);
        }
        assert_eq!(pool.give(1, u64::MAX, u64::MAX), None);
        assert_eq!(pool.give(2, 1, u64::MAX), Some(2));
        assert_eq!(pool.drain(), [(1, u64::MAX)]);
    }

    #[test]
    fn exact_cache_matches_reference_for_mixed_ownership() {
        let mut pool = Spare::new();
        let mut reference = Vec::<(usize, u64)>::new();
        let mut bytes = 0u64;
        let mut seed = 17u64;
        for i in 0..40000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let size = 1 + (seed >> 32) % 64;
            let limit = (seed >> 40) % 2048;
            if seed & 3 != 0 {
                let expected = if bytes + size <= limit {
                    bytes += size;
                    reference.push((i, size));
                    None
                } else {
                    Some(i)
                };
                assert_eq!(pool.give(i, size, limit), expected);
            } else {
                let expected = reference.iter().rposition(|(_, n)| *n == size).map(|at| {
                    bytes -= size;
                    reference.remove(at).0
                });
                assert_eq!(pool.take(size), expected);
            }
            assert_eq!(pool.bytes(), bytes);
        }
        reference.sort_by_key(|r| r.1);
        assert_eq!(pool.drain(), reference);
        assert_eq!(pool.bytes(), 0);
    }
}
