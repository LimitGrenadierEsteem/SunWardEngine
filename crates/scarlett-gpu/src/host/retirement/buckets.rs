//! Ordered fence retirement. Each deadline has one tree entry; the
//! optional identity set lives with the owners it protects.
use crate::host::AddressHash;
use std::collections::{BTreeMap, HashSet};
use std::hash::BuildHasherDefault;

type Keys = HashSet<usize, BuildHasherDefault<AddressHash>>;
struct Bucket<T> {
    values: Vec<T>,
    keys: Keys,
}
impl<T> Bucket<T> {
    fn new() -> Self {
        Self {
            values: Vec::new(),
            keys: Keys::default(),
        }
    }
}

pub(super) struct RetirementBuckets<T> {
    entries: BTreeMap<u64, Bucket<T>>,
    unique_count: usize,
    count: usize,
}
/// Removed entries and their identity sets own all resources until
/// the caller drops them outside the retirement lock.
pub(super) struct Completed<T> {
    buckets: Vec<Bucket<T>>,
    count: usize,
}
impl<T> Completed<T> {
    pub(super) fn count(&self) -> usize {
        self.count
    }
    #[cfg(test)]
    fn values(self) -> Vec<Vec<T>> {
        self.buckets.into_iter().map(|b| b.values).collect()
    }
}
impl<T> RetirementBuckets<T> {
    pub(super) const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            unique_count: 0,
            count: 0,
        }
    }

    /// The caller holds a live owner, so a matching resource pointer
    /// cannot be recycled into an unrelated resource within this bucket.
    /// Different deadlines and unkeyed owners remain independent.
    pub(super) fn push_unique(&mut self, submission: u64, key: usize, value: T) -> Option<T> {
        let bucket = self.entries.entry(submission).or_insert_with(Bucket::new);
        if !bucket.keys.insert(key) {
            return Some(value);
        }
        self.unique_count += 1;
        bucket.values.push(value);
        self.count += 1;
        None
    }
    pub(super) fn push(&mut self, submission: u64, value: T) {
        self.entries
            .entry(submission)
            .or_insert_with(Bucket::new)
            .values
            .push(value);
        self.count += 1;
    }
    pub(super) fn take_through(&mut self, threshold: u64) -> Completed<T> {
        let mut done = Completed {
            buckets: Vec::new(),
            count: 0,
        };
        while self
            .entries
            .first_key_value()
            .is_some_and(|(at, _)| *at <= threshold)
        {
            let (_, bucket) = self.entries.pop_first().expect("checked first");
            self.unique_count -= bucket.keys.len();
            self.count -= bucket.values.len();
            done.count += bucket.values.len();
            done.buckets.push(bucket);
        }
        done
    }
    pub(super) fn snapshot(&self, threshold: u64) -> (usize, usize, usize, u64, usize) {
        (
            self.count,
            self.entries
                .range(..=threshold)
                .map(|(_, b)| b.values.len())
                .sum(),
            0,
            self.entries.first_key_value().map_or(0, |(at, _)| *at),
            self.unique_count,
        )
    }
}
#[cfg(test)]
mod retirement_bucket_tests {
    use super::RetirementBuckets;
    #[test]
    fn out_of_order_submissions_do_not_block_safe_entries() {
        let mut q = RetirementBuckets::new();
        for (at, v) in [(100, 1), (20, 2), (20, 3), (70, 4), (10, 5)] {
            q.push(at, v);
        }
        assert_eq!(q.take_through(9).values(), Vec::<Vec<i32>>::new());
        assert_eq!(q.take_through(20).values(), vec![vec![5], vec![2, 3]]);
        assert_eq!(q.count, 2);
        assert_eq!(q.take_through(69).values(), Vec::<Vec<i32>>::new());
        assert_eq!(q.take_through(70).values(), vec![vec![4]]);
        assert_eq!(q.take_through(100).values(), vec![vec![1]]);
        assert_eq!(q.count, 0);
    }

    #[test]
    fn dedup_keeps_distinct_deadlines_and_generic_owners() {
        let mut q = RetirementBuckets::new();
        assert_eq!(q.push_unique(20, 7, 1), None);
        assert_eq!(q.push_unique(20, 7, 2), Some(2));
        assert_eq!(q.push_unique(40, 7, 3), None);
        assert_eq!(q.push_unique(20, 8, 4), None);
        q.push(20, 5);
        q.push(20, 6);
        assert_eq!(q.count, 5);
        assert_eq!(q.unique_count, 3);
        assert!(q.take_through(19).values().is_empty());
        assert_eq!(q.take_through(20).values(), vec![vec![1, 4, 5, 6]]);
        assert_eq!(q.unique_count, 1);
        assert_eq!(q.push_unique(20, 7, 9), None);
        assert_eq!(q.take_through(39).values(), vec![vec![9]]);
        assert_eq!(q.take_through(40).values(), vec![vec![3]]);
        assert_eq!(q.count, 0);
        assert_eq!(q.unique_count, 0);
        assert!(q.entries.is_empty());
    }

    #[test]
    fn shuffled_queue_never_releases_a_future_submission() {
        let mut q = RetirementBuckets::new();
        for i in 0..10000u64 {
            q.push((i * 7919) % 997, i);
        }
        let mut seen = std::collections::BTreeSet::new();
        for threshold in 0..997 {
            for v in q.take_through(threshold).values().into_iter().flatten() {
                assert!((v * 7919) % 997 <= threshold);
                assert!(seen.insert(v));
            }
        }
        assert_eq!(seen.len(), 10000);
        assert_eq!(q.count, 0);
    }
}

#[cfg(test)]
#[test]
fn bucket_accounting_matches_reference_under_interleaved_retirement() {
    use std::collections::{BTreeMap, HashSet};
    let mut q = RetirementBuckets::new();
    let mut reference = BTreeMap::<u64, Vec<(Option<usize>, usize)>>::new();
    let mut seed = 17u64;
    let mut dropped = HashSet::new();
    for serial in 0..20000 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let at = (seed >> 32) % 197;
        let key = (seed as usize) % 41;
        let record = if serial % 3 == 0 { None } else { Some(key) };
        let items = reference.entry(at).or_default();
        let duplicate = record.is_some() && items.iter().any(|(k, _)| *k == record);
        if let Some(key) = record {
            assert_eq!(q.push_unique(at, key, serial), duplicate.then_some(serial));
        } else {
            q.push(at, serial);
        }
        if !duplicate {
            items.push((record, serial));
        }
        if serial % 13 == 0 {
            let threshold = (seed >> 40) % 197;
            let expected: Vec<Vec<_>> = reference
                .extract_if(..=threshold, |_, _| true)
                .map(|(_, v)| v.into_iter().map(|(_, id)| id).collect())
                .collect();
            let count = expected.iter().map(Vec::len).sum::<usize>();
            let got = q.take_through(threshold);
            assert_eq!(got.count(), count);
            assert_eq!(got.values(), expected);
            for id in expected.into_iter().flatten() {
                assert!(dropped.insert(id));
            }
        }
        let count = reference.values().map(Vec::len).sum::<usize>();
        let eligible = reference.range(..=at).map(|(_, v)| v.len()).sum::<usize>();
        let unique = reference
            .values()
            .flatten()
            .filter(|(k, _)| k.is_some())
            .count();
        assert_eq!(
            q.snapshot(at),
            (
                count,
                eligible,
                0,
                reference.first_key_value().map_or(0, |(at, _)| *at),
                unique
            )
        );
    }
}
