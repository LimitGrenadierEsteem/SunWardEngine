//! Exact per-flight range coverage and incremental completed usage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::host) struct FlightUsage {
    pub(in crate::host) lists: usize,
    pub(in crate::host) bytes: u64,
    pub(in crate::host) writes: bool,
}
impl FlightUsage {
    pub(in crate::host) const fn new(lists: usize, bytes: u64, writes: bool) -> Self {
        Self {
            lists,
            bytes,
            writes,
        }
    }

    pub(in crate::host) fn add(&mut self, other: Self) {
        self.lists = self
            .lists
            .checked_add(other.lists)
            .expect("flight list count");
        self.bytes = self.bytes.saturating_add(other.bytes);
        self.writes |= other.writes;
    }

    /// The published usage includes both queued and in-hand flights.
    /// Saturation loses subtraction information; only that exceptional
    /// case needs a full recount of the unretired tail.
    pub(super) fn subtract(self, completed: Self, recount: impl FnOnce() -> u64) -> Self {
        let lists = self
            .lists
            .checked_sub(completed.lists)
            .expect("retired unpublished flight");
        let bytes = if self.bytes == u64::MAX {
            recount()
        } else {
            self.bytes
                .checked_sub(completed.bytes)
                .expect("retired unpublished bytes")
        };
        Self {
            lists,
            bytes,
            writes: false,
        }
    }
}

/// The range metadata is not the readback itself. It is the exact
/// hazard union, which can discard duplicates and empty declarations.
pub(super) fn compact(ranges: &mut Vec<(usize, usize)>) {
    ranges.retain(|&(a, b)| a < b);
    if !ranges.windows(2).all(|p| p[0].1 < p[1].0) {
        crate::intervals::coalesce(ranges);
    }
}

/// No walk of the remaining queue is needed for a read-only landing.
/// If a writer retired, rebuild from compact footprints of all the
/// remaining owners (including new submissions published during landing).
pub(super) fn retire<'a>(
    total: FlightUsage,
    completed: FlightUsage,
    written: &mut Vec<(usize, usize)>,
    tail: impl Iterator<Item = (FlightUsage, &'a [(usize, usize)])> + Clone,
) -> FlightUsage {
    let remaining = total.subtract(completed, || {
        tail.clone()
            .fold(0u64, |sum, (usage, _)| sum.saturating_add(usage.bytes))
    });
    if remaining.lists == 0 {
        written.clear();
    } else if completed.writes {
        written.clear();
        written.extend(tail.flat_map(|(_, ranges)| ranges.iter().copied()));
        compact(written);
    }
    remaining
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn completion_subtracts_only_its_usage_and_keeps_new_producers() {
        let mut total = FlightUsage::default();
        let completed = FlightUsage::new(8, 150, true);
        total.add(completed);
        total.add(FlightUsage::new(3, 19, false));
        // A producer is allowed to publish while the batch is landing.
        total.add(FlightUsage::new(1, 32, true));
        let next = total.subtract(completed, || panic!("unnecessary scan"));
        assert_eq!((next.lists, next.bytes), (4, 51));
        assert_eq!(
            next.subtract(FlightUsage::new(4, 51, true), || panic!("unnecessary scan")),
            FlightUsage::default()
        );
    }

    #[test]
    fn saturation_recounts_only_remaining_owners() {
        let mut total = FlightUsage::new(3, u64::MAX - 5, true);
        total.add(FlightUsage::new(1, 16, false));
        let got = total.subtract(FlightUsage::new(3, u64::MAX - 5, true), || 16);
        assert_eq!((got.lists, got.bytes), (1, 16));
        assert_eq!(total.subtract(total, || 0), FlightUsage::default());
    }

    #[test]
    fn compact_coverage_matches_raw_union_through_overlapping_flights() {
        let mut seed = 17u64;
        let mut batches = Vec::new();
        for i in 0..192 {
            let mut raw = Vec::new();
            if i % 4 == 0 {
                for _ in 0..96 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let a = (seed >> 32) as usize % 4096;
                    let b = a + (seed as usize % 64);
                    raw.extend([(a, b), (a, b), (b, a)]);
                }
            }
            let mut compacted = raw.clone();
            compact(&mut compacted);
            batches.push((raw, compacted));
        }
        let union = |from: usize, compact_input: bool| {
            let mut ranges: Vec<_> = batches[from..]
                .iter()
                .flat_map(|(raw, compact)| if compact_input { compact } else { raw })
                .copied()
                .filter(|&(a, b)| a < b)
                .collect();
            crate::intervals::coalesce(&mut ranges);
            ranges
        };
        let mut current = union(0, true);
        for i in 0..batches.len() {
            if !batches[i].1.is_empty() {
                current = union(i + 1, true);
            }
            assert_eq!(current, union(i + 1, false));
        }
    }
}

#[cfg(test)]
#[test]
fn incremental_retirement_matches_full_rebuild_with_concurrent_publications() {
    use std::collections::VecDeque;
    type Entry = (FlightUsage, Vec<(usize, usize)>);
    let mut queue = VecDeque::<Entry>::new();
    let mut total = FlightUsage::default();
    let mut written = Vec::new();
    let mut seed = 31u64;
    let mut serial = 0usize;
    fn publish(
        queue: &mut VecDeque<Entry>,
        total: &mut FlightUsage,
        written: &mut Vec<(usize, usize)>,
        seed: &mut u64,
        serial: &mut usize,
        n: usize,
    ) {
        for _ in 0..n {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut ranges = Vec::new();
            if *serial % 3 == 0 {
                for i in 0..16 {
                    let a = (((*seed >> 32) as usize + i * 131) % 4096) * 8;
                    ranges.push((a, a + 64));
                }
            }
            compact(&mut ranges);
            let usage = FlightUsage::new(
                1 + (*seed as usize % 5),
                if *serial % 97 == 0 {
                    u64::MAX - 15
                } else {
                    1 + (*seed >> 32) % 1024
                },
                !ranges.is_empty(),
            );
            total.add(usage);
            crate::intervals::extend_coalesced(written, ranges.iter().copied());
            queue.push_back((usage, ranges));
            *serial += 1;
        }
    }
    for i in 0..2000 {
        publish(
            &mut queue,
            &mut total,
            &mut written,
            &mut seed,
            &mut serial,
            i % 7,
        );
        let mut completed = FlightUsage::default();
        for _ in 0..(i % 9).min(queue.len()) {
            completed.add(queue.pop_front().unwrap().0);
        }
        // Some new producers join the tail while these owners land.
        publish(
            &mut queue,
            &mut total,
            &mut written,
            &mut seed,
            &mut serial,
            i % 3,
        );
        total = retire(
            total,
            completed,
            &mut written,
            queue.iter().map(|(usage, r)| (*usage, r.as_slice())),
        );
        let mut expected = FlightUsage::default();
        let mut coverage = Vec::new();
        for (usage, ranges) in &queue {
            expected.add(*usage);
            coverage.extend_from_slice(ranges);
        }
        compact(&mut coverage);
        assert_eq!((total.lists, total.bytes), (expected.lists, expected.bytes));
        assert_eq!(written, coverage);
    }
}

#[cfg(test)]
#[test]
fn read_only_retirement_does_not_inspect_any_remaining_owners() {
    let mut written = vec![(16, 32)];
    let tail = std::iter::once_with(|| -> (FlightUsage, &'static [(usize, usize)]) {
        panic!("read-only retirement scanned the tail")
    });
    let next = retire(
        FlightUsage::new(7, 300, false),
        FlightUsage::new(1, 20, false),
        &mut written,
        tail,
    );
    assert_eq!((next.lists, next.bytes), (6, 280));
    assert_eq!(written, [(16, 32)]);
}
