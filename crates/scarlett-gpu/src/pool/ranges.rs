//! Free interval ownership and placement. No GPU lifetime decisions here.
use std::collections::{BTreeMap, BTreeSet};

// A short linear scan is cheaper than constructing and maintaining a tree.
// Separate thresholds avoid index churn around the promotion boundary.
const INDEX_PROMOTE: usize = 8;
const INDEX_DEMOTE: usize = 4;

/// A split or coalescence changes at most two old and two new intervals.
#[derive(Default)]
pub(super) struct RangeDelta {
    pub(super) removed: [Option<(u64, u64)>; 2],
    pub(super) added: [Option<(u64, u64)>; 2],
}

pub(super) struct Ranges {
    by_start: BTreeMap<u64, u64>,
    by_size: Option<BTreeSet<(u64, u64)>>,
    free_bytes: u64,
}

impl Ranges {
    pub(super) fn new(size: u64) -> Self {
        Self {
            by_start: BTreeMap::from([(0, size)]),
            by_size: None,
            free_bytes: size,
        }
    }
    #[cfg(test)]
    pub(super) fn from_ranges(by_start: BTreeMap<u64, u64>) -> Self {
        let free_bytes = by_start.values().sum();
        Self {
            by_start,
            by_size: None,
            free_bytes,
        }
    }
    #[cfg(test)]
    pub(super) fn entries(&self) -> &BTreeMap<u64, u64> {
        &self.by_start
    }
    pub(super) fn iter(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.by_start.iter().map(|(&s, &z)| (s, z))
    }
    pub(super) fn bytes(&self) -> u64 {
        self.free_bytes
    }
    pub(super) fn count(&self) -> usize {
        self.by_start.len()
    }
    pub(super) fn largest(&self) -> u64 {
        match &self.by_size {
            Some(index) => index.last().map_or(0, |(size, _)| *size),
            None => self.by_start.values().copied().max().unwrap_or(0),
        }
    }
    pub(super) fn enable_index(&mut self) {
        if self.by_size.is_none() {
            self.by_size = Some(
                self.by_start
                    .iter()
                    .map(|(&start, &size)| (size, start))
                    .collect(),
            );
        }
    }
    fn insert(&mut self, start: u64, size: u64) {
        assert!(self.by_start.insert(start, size).is_none());
        if let Some(index) = &mut self.by_size {
            assert!(index.insert((size, start)));
        }
        self.free_bytes += size;
    }
    fn remove(&mut self, start: u64) -> Option<u64> {
        let size = self.by_start.remove(&start)?;
        if let Some(index) = &mut self.by_size {
            assert!(index.remove(&(size, start)));
        }
        self.free_bytes -= size;
        Some(size)
    }
    pub(super) fn aligned(start: u64, size: u64, len: u64, align: u64) -> Option<(u64, u64, u64)> {
        // Reject undersized fragments before division or rounding.
        if size < len || align == 0 {
            return None;
        }
        let at = start.checked_next_multiple_of(align)?;
        let end = start.checked_add(size)?;
        (at.checked_add(len)? <= end).then_some((start, size, at))
    }
    pub(super) fn fit(&self, len: u64, align: u64) -> Option<(u64, u64, u64)> {
        if self.free_bytes < len {
            return None;
        }
        self.by_start
            .iter()
            .find_map(|(&start, &size)| Self::aligned(start, size, len, align))
    }
    pub(super) fn best_fit(&mut self, len: u64, align: u64) -> Option<(u64, u64, u64)> {
        if self.free_bytes < len {
            return None;
        }
        // For short free lists, retain the exact (size,offset) ordering
        // without paying for a second tree. Large lists keep indexed lookup.
        if self.by_size.is_none() && self.by_start.len() <= INDEX_PROMOTE {
            let mut best = None;
            for (&start, &size) in &self.by_start {
                if best.is_some_and(|(_, z, _)| z <= size) {
                    continue;
                }
                if let Some(fit) = Self::aligned(start, size, len, align) {
                    if size == len {
                        return Some(fit);
                    }
                    best = Some(fit);
                }
            }
            return best;
        }
        self.enable_index();
        self.by_size
            .as_ref()?
            .range((len, 0)..)
            .find_map(|&(size, start)| Self::aligned(start, size, len, align))
    }
    pub(super) fn take(&mut self, len: u64, align: u64) -> Option<u64> {
        let (start, size, at) = self.fit(len, align)?;
        Some(self.cut(start, size, at, len))
    }
    pub(super) fn cut(&mut self, start: u64, size: u64, at: u64, len: u64) -> u64 {
        self.cut_delta(start, size, at, len);
        at
    }
    pub(super) fn cut_delta(&mut self, start: u64, size: u64, at: u64, len: u64) -> RangeDelta {
        assert_eq!(self.remove(start), Some(size));
        let mut delta = RangeDelta::default();
        delta.removed[0] = Some((start, size));
        if at > start {
            self.insert(start, at - start);
            delta.added[0] = Some((start, at - start));
        }
        if at + len < start + size {
            self.insert(at + len, start + size - at - len);
            delta.added[1] = Some((at + len, start + size - at - len));
        }
        self.shrink_index();
        delta
    }
    /// A returned interval must be wholly outside every existing free range.
    /// Check before mutating either index, so a duplicate/overlap cannot
    /// corrupt the allocator even when its block generation still matches.
    pub(super) fn can_give(&self, start: u64, len: u64, capacity: u64) -> bool {
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        if len == 0 || end > capacity || self.free_bytes > capacity - len {
            return false;
        }
        if let Some((&before, &size)) = self.by_start.range(..=start).next_back()
            && before.checked_add(size).is_none_or(|last| last > start)
        {
            return false;
        }
        if let Some((&after, _)) = self.by_start.range(start..).next()
            && after < end
        {
            return false;
        }
        true
    }

    pub(super) fn give(&mut self, start: u64, len: u64) {
        self.give_delta(start, len);
    }
    pub(super) fn give_delta(&mut self, mut start: u64, mut len: u64) -> RangeDelta {
        let mut delta = RangeDelta::default();
        if let Some((&before, &size)) = self.by_start.range(..start).next_back()
            && before + size == start
        {
            self.remove(before);
            delta.removed[0] = Some((before, size));
            (start, len) = (before, len + size);
        }
        if let Some(size) = self.remove(start + len) {
            delta.removed[1] = Some((start + len, size));
            len += size;
        }
        self.insert(start, len);
        delta.added[0] = Some((start, len));
        self.shrink_index();
        delta
    }
    fn shrink_index(&mut self) {
        if self.by_start.len() <= INDEX_DEMOTE {
            self.by_size = None;
        }
    }
    pub(super) fn whole(&self, size: u64) -> bool {
        self.by_start.get(&0) == Some(&size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn small_lists_stay_unindexed_and_large_lists_shrink() {
        let mut r = Ranges::new(65536);
        for _ in 0..64 {
            let (s, z, at) = r.best_fit(512, 512).unwrap();
            r.cut(s, z, at, 512);
            r.give(at, 512);
            assert!(r.by_size.is_none());
        }
        let mut live = Vec::new();
        for _ in 0..32 {
            live.push(r.take(1024, 512).unwrap());
        }
        for &at in live.iter().step_by(2) {
            r.give(at, 1024);
        }
        assert!(r.count() > 8);
        assert!(r.best_fit(512, 512).is_some());
        assert!(r.by_size.is_some());
        for &at in live.iter().skip(1).step_by(2) {
            r.give(at, 1024);
        }
        assert!(r.whole(65536));
        assert!(r.by_size.is_none());
        assert_eq!(r.bytes(), 65536);
    }

    #[test]
    fn index_hysteresis_preserves_best_fit_and_avoids_small_list_churn() {
        let mut r = Ranges::from_ranges((0..10).map(|i| (i * 2048, 1024)).collect());
        assert_eq!(r.best_fit(512, 512), Some((0, 1024, 0)));
        assert!(r.by_size.is_some());
        for i in 0..6 {
            let (s, z, at) = r.best_fit(1024, 512).unwrap();
            assert_eq!(at, i * 2048);
            r.cut(s, z, at, 1024);
        }
        assert_eq!(r.count(), 4);
        assert!(r.by_size.is_none());
        for _ in 0..64 {
            let (s, z, at) = r.best_fit(512, 512).unwrap();
            assert_eq!((s, z, at), (6 * 2048, 1024, 6 * 2048));
            r.cut(s, z, at, 512);
            assert!(r.by_size.is_none());
            r.give(at, 512);
            assert!(r.by_size.is_none());
        }
        assert_eq!(r.bytes(), 4096);
    }

    #[test]
    fn indexed_best_fit_accounts_for_alignment() {
        let mut r = Ranges::from_ranges(BTreeMap::from([(1, 512), (1024, 1024), (4096, 2048)]));
        assert_eq!(r.best_fit(512, 512), Some((1024, 1024, 1024)));
        assert_eq!(r.bytes(), 3584);
        assert_eq!(r.largest(), 2048);
        r.cut(1024, 1024, 1024, 512);
        assert_eq!(r.best_fit(512, 512), Some((1536, 512, 1536)));
        r.give(1024, 512);
        assert_eq!(r.bytes(), 3584);
        assert_eq!(r.count(), 3);
    }
    #[test]
    fn indexed_ranges_match_reference_under_churn() {
        let mut r = Ranges::new(65536);
        let mut live = Vec::new();
        let mut state = 1u64;
        for i in 0..8192 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            if !live.is_empty() && state % 3 == 0 {
                let (at, len) = live.swap_remove((state as usize) % live.len());
                r.give(at, len);
            } else {
                let len = 1 + (state >> 24) % 2048;
                let align = 1 << ((state >> 40) % 7);
                let expected = r
                    .entries()
                    .iter()
                    .filter_map(|(&s, &z)| SelfFit::fit(s, z, len, align))
                    .min_by_key(|&(s, z, _)| (z, s));
                assert_eq!(r.best_fit(len, align), expected);
                if let Some((s, z, at)) = expected {
                    r.cut(s, z, at, len);
                    live.push((at, len));
                }
            }
            assert_eq!(
                r.bytes(),
                r.entries().values().sum::<u64>(),
                "iteration {i}"
            );
            assert_eq!(
                r.largest(),
                r.entries().values().copied().max().unwrap_or(0)
            );
            if let Some(index) = &r.by_size {
                assert_eq!(index.len(), r.count());
                assert!(index.iter().all(|&(z, s)| r.entries().get(&s) == Some(&z)));
            }
            assert_eq!(
                r.bytes() + live.iter().map(|&(_, len)| len).sum::<u64>(),
                65536
            );
        }
        for (at, len) in live {
            r.give(at, len);
        }
        assert!(r.whole(65536));
    }
    struct SelfFit;
    impl SelfFit {
        fn fit(s: u64, z: u64, len: u64, align: u64) -> Option<(u64, u64, u64)> {
            let at = s.div_ceil(align) * align;
            (at + len <= s + z).then_some((s, z, at))
        }
    }
}

#[cfg(test)]
#[test]
fn aligned_range_rejects_overflow_and_matches_reference() {
    for start in [
        0,
        1,
        7,
        63,
        511,
        65535,
        u64::MAX - 4096,
        u64::MAX - 1,
        u64::MAX,
    ] {
        for size in [0, 1, 512, 4096, 65536] {
            for len in [0, 1, 511, 512, 4096, 65536] {
                for align in [0, 1, 3, 64, 512, 65536, u64::MAX] {
                    let expected = if align == 0 {
                        None
                    } else {
                        let at = u128::from(start).div_ceil(u128::from(align)) * u128::from(align);
                        let end = u128::from(start) + u128::from(size);
                        (end <= u128::from(u64::MAX) && at + u128::from(len) <= end)
                            .then(|| (start, size, at as u64))
                    };
                    assert_eq!(Ranges::aligned(start, size, len, align), expected);
                }
            }
        }
    }
}
