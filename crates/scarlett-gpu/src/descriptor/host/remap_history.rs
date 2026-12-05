//! Bounded multi-consumer history of texture mapping changes.
use std::collections::VecDeque;

pub(super) struct RemapHistory {
    ranges: VecDeque<(u64, (u64, u64))>,
    latest: u64,
    published: u64,
    evicted: u64,
}

impl RemapHistory {
    pub(super) const fn new() -> Self {
        Self {
            ranges: VecDeque::new(),
            latest: 0,
            published: 0,
            evicted: 0,
        }
    }
    pub(super) fn latest(&self) -> u64 {
        self.latest
    }
    pub(super) fn pending(&self, cursor: u64) -> bool {
        cursor != self.latest
    }

    /// Coalesce only events no consumer has observed yet. Return the number
    /// of history entries evicted; a lagging heap must conservatively rescan.
    pub(super) fn record(&mut self, start: u64, end: u64, limit: usize) -> u64 {
        if start >= end {
            return 0;
        }
        self.latest = self
            .latest
            .checked_add(1)
            .expect("remap generation exhausted");
        if let Some((seq, (a, b))) = self.ranges.back_mut()
            && *seq > self.published
            && start <= *b
            && end >= *a
        {
            *seq = self.latest;
            *a = (*a).min(start);
            *b = (*b).max(end);
            return 0;
        }
        self.ranges.push_back((self.latest, (start, end)));
        let mut removed = 0;
        while self.ranges.len() > limit.max(1) {
            let (seq, _) = self.ranges.pop_front().unwrap();
            self.evicted = seq;
            removed += 1;
        }
        removed
    }

    /// Caller advances its cursor only after applying all returned ranges.
    pub(super) fn snapshot(&mut self, cursor: u64) -> (u64, Vec<(u64, u64)>) {
        let latest = self.latest;
        self.published = latest;
        if cursor < self.evicted || cursor > latest {
            return (latest, vec![(0, u64::MAX)]);
        }
        let first = self.ranges.partition_point(|(seq, _)| *seq <= cursor);
        (
            latest,
            self.ranges
                .iter()
                .skip(first)
                .map(|(_, range)| *range)
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_consumers_and_published_ranges() {
        let mut h = RemapHistory::new();
        h.record(10, 20, 8);
        h.record(20, 30, 8);
        let (a, r) = h.snapshot(0);
        assert_eq!(r, vec![(10, 30)]);
        h.record(30, 40, 8);
        assert_eq!(h.snapshot(a).1, vec![(30, 40)]);
        assert_eq!(h.snapshot(0).1, vec![(10, 30), (30, 40)]);
        assert!(!h.pending(h.latest()));
    }
    #[test]
    fn lagging_consumer_gets_full_invalidation_after_eviction() {
        let mut h = RemapHistory::new();
        h.record(1, 2, 2);
        let (a, _) = h.snapshot(0);
        h.record(3, 4, 2);
        assert_eq!(h.record(5, 6, 2), 1);
        assert_eq!(h.snapshot(0).1, vec![(0, u64::MAX)]);
        assert_eq!(h.snapshot(a).1, vec![(3, 4), (5, 6)]);
        assert!(h.snapshot(h.latest()).1.is_empty());
    }
}
