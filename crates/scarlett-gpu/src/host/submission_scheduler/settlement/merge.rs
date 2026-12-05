//! Ordered readback declaration aggregation across completed GPU flights.
use crate::host::{AddressHash, ByCopy};
use std::collections::{HashSet, hash_map::Entry};
use std::hash::BuildHasherDefault;
use std::sync::Arc;

type Range = (usize, usize);
type Back<T> = Vec<(Arc<T>, Vec<Range>)>;
type Seen = HashSet<(usize, usize, usize), BuildHasherDefault<AddressHash>>;

const LINEAR_COPIES: usize = 16;
const LINEAR_RANGES: usize = 128;

#[derive(Default)]
struct Index {
    places: ByCopy<usize>,
    seen: Seen,
}

pub(super) struct BackMerge<T> {
    back: Back<T>,
    index: Option<Index>,
    ranges: usize,
}

impl<T> BackMerge<T> {
    pub(super) fn new() -> Self {
        Self {
            back: Vec::new(),
            index: None,
            ranges: 0,
        }
    }

    /// Keep the first occurrence of every copy and the original range
    /// order. The first declaration's ranges are copied verbatim; later
    /// declarations add only ranges not present before, like the old merge.
    pub(super) fn add(&mut self, shadow: &Arc<T>, ranges: &[Range]) {
        if self.index.is_none()
            && (self.back.len() >= LINEAR_COPIES || self.ranges >= LINEAR_RANGES)
        {
            let mut index = Index::default();
            index.places.reserve(self.back.len());
            index.seen.reserve(self.ranges);
            for (i, (copy, all)) in self.back.iter().enumerate() {
                let key = Arc::as_ptr(copy) as usize;
                index.places.insert(key, i);
                index
                    .seen
                    .extend(all.iter().map(|&(from, to)| (key, from, to)));
            }
            self.index = Some(index);
        }
        if let Some(index) = &mut self.index {
            let key = Arc::as_ptr(shadow) as usize;
            match index.places.entry(key) {
                Entry::Occupied(entry) => {
                    let all = &mut self.back[*entry.get()].1;
                    all.extend(
                        ranges
                            .iter()
                            .copied()
                            .filter(|&(from, to)| index.seen.insert((key, from, to))),
                    );
                }
                Entry::Vacant(entry) => {
                    entry.insert(self.back.len());
                    index
                        .seen
                        .extend(ranges.iter().map(|&(from, to)| (key, from, to)));
                    self.back.push((shadow.clone(), ranges.to_vec()));
                }
            }
        } else {
            // Small submissions do not need a hash table.
            if let Some((_, all)) = self
                .back
                .iter_mut()
                .find(|(copy, _)| Arc::ptr_eq(copy, shadow))
            {
                let before = all.len();
                for range in ranges {
                    if !all.contains(range) {
                        all.push(*range);
                    }
                }
                self.ranges += all.len() - before;
            } else {
                self.ranges += ranges.len();
                self.back.push((shadow.clone(), ranges.to_vec()));
            }
        }
    }

    pub(super) fn finish(self) -> Back<T> {
        self.back
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reference<T>(inputs: &[(Arc<T>, Vec<Range>)]) -> Back<T> {
        let mut back: Back<T> = Vec::new();
        for (shadow, ranges) in inputs {
            match back.iter_mut().find(|(copy, _)| Arc::ptr_eq(copy, shadow)) {
                Some((_, all)) => {
                    for range in ranges {
                        if !all.contains(range) {
                            all.push(*range);
                        }
                    }
                }
                None => back.push((shadow.clone(), ranges.clone())),
            }
        }
        back
    }
    fn check(inputs: &[(Arc<u64>, Vec<Range>)]) {
        let expected = reference(inputs);
        let mut merge = BackMerge::new();
        for (copy, ranges) in inputs {
            merge.add(copy, ranges);
        }
        let actual = merge.finish();
        assert_eq!(expected.len(), actual.len());
        for ((a, x), (b, y)) in expected.iter().zip(&actual) {
            assert!(Arc::ptr_eq(a, b));
            assert_eq!(x, y);
        }
    }
    #[test]
    fn small_and_indexed_merge_preserve_identity_duplicates_and_order() {
        let copies: Vec<_> = (0..257).map(|i| Arc::new(i % 5)).collect();
        let mut seed = 17u64;
        for n in [0, 1, 3, 16, 17, 129, 257] {
            let mut inputs = Vec::new();
            for i in 0..n * 9 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let idx = (seed >> 32) as usize % n;
                let range = (i % 64 * 16, i % 64 * 16 + 32);
                inputs.push((copies[idx].clone(), vec![range, range, (0, 16)]));
            }
            check(&inputs);
        }
        // Promotion to the index can be triggered by many ranges of one copy.
        let ranges = (0..512).map(|i| (i * 8, i * 8 + 8)).collect::<Vec<_>>();
        check(&[
            (copies[0].clone(), ranges.clone()),
            (copies[0].clone(), ranges),
            (copies[1].clone(), vec![(0, 8), (0, 8)]),
        ]);
    }
}
