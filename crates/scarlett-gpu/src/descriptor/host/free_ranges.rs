//! Free descriptor intervals, protected by the owning heap's allocator lock.
use std::collections::BTreeMap;

pub(super) struct FreeRanges {
    end: u32,
    cursor: u32,
    ranges: BTreeMap<u32, u32>, // [start, end), disjoint and non-adjacent
}

impl FreeRanges {
    pub(super) fn new(end: u32) -> Self {
        Self {
            end,
            cursor: 0,
            ranges: if end == 0 {
                BTreeMap::new()
            } else {
                BTreeMap::from([(0, end)])
            },
        }
    }

    pub(super) fn take(&mut self, n: u32) -> Option<u32> {
        if n == 0 || n > self.end {
            return None;
        }
        // Keep the original next-fit order, including a free interval
        // straddling the cursor on the second pass. Never wrap a range.
        let candidate = self
            .ranges
            .range(..=self.cursor)
            .next_back()
            .and_then(|(&lo, &hi)| {
                (hi.saturating_sub(self.cursor) >= n).then_some((lo, hi, self.cursor))
            })
            .or_else(|| {
                self.ranges
                    .range(self.cursor..)
                    .find_map(|(&lo, &hi)| (hi - lo >= n).then_some((lo, hi, lo)))
            })
            .or_else(|| {
                self.ranges
                    .range(..self.cursor)
                    .find_map(|(&lo, &hi)| (hi - lo >= n).then_some((lo, hi, lo)))
            });
        let (lo, hi, at) = candidate?;
        self.ranges.remove(&lo);
        if lo < at {
            self.ranges.insert(lo, at);
        }
        let stop = at + n;
        if stop < hi {
            self.ranges.insert(stop, hi);
        }
        self.cursor = stop % self.end;
        Some(at)
    }

    // Idempotent for overlapping releases, as with the old occupancy bitmap.
    // Return only newly freed slots; keep generation checks in HostHeap.
    pub(super) fn give(&mut self, at: u32, n: u32) -> u32 {
        let stop = at.saturating_add(n).min(self.end);
        if at >= stop {
            return 0;
        }
        let (mut lo, mut hi) = (at, stop);
        let mut given = stop - at;
        if let Some((&a, &b)) = self.ranges.range(..=at).next_back()
            && b >= at
        {
            given -= b.min(stop).saturating_sub(at);
            lo = a;
            hi = hi.max(b);
            self.ranges.remove(&a);
        }
        while let Some((&a, &b)) = self.ranges.range(lo..).next() {
            if a > hi {
                break;
            }
            given -= b.min(stop).saturating_sub(a.max(at));
            hi = hi.max(b);
            self.ranges.remove(&a);
        }
        self.ranges.insert(lo, hi);
        given
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn taken(&self, at: u32) -> Option<bool> {
        if at >= self.end {
            return None;
        }
        Some(
            !self
                .ranges
                .range(..=at)
                .next_back()
                .is_some_and(|(_, &hi)| at < hi),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn next_fit_matches_bitmap_with_fragmentation_and_overlap() {
        for size in [1u32, 7, 63, 256] {
            let mut r = FreeRanges::new(size);
            let mut used = vec![false; size as usize];
            let mut cursor = 0u32;
            let mut rng = 91u32;
            for _ in 0..20000 {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                let n = 1 + (rng >> 16) % (size + 1);
                if rng & 3 != 0 {
                    let want = (cursor..size).chain(0..cursor).find(|&at| {
                        at.checked_add(n).is_some_and(|end| {
                            end <= size && used[at as usize..end as usize].iter().all(|v| !*v)
                        })
                    });
                    assert_eq!(r.take(n), want);
                    if let Some(at) = want {
                        used[at as usize..(at + n) as usize].fill(true);
                        cursor = (at + n) % size;
                    }
                } else {
                    let at = (rng >> 8) % (size + 2);
                    let end = at.saturating_add(n).min(size);
                    let want = if at < end {
                        let slots = &mut used[at as usize..end as usize];
                        let count = slots.iter().filter(|v| **v).count() as u32;
                        slots.fill(false);
                        count
                    } else {
                        0
                    };
                    assert_eq!(r.give(at, n), want);
                }
                assert_eq!(
                    r.ranges
                        .values()
                        .zip(r.ranges.keys())
                        .map(|(&b, &a)| b - a)
                        .sum::<u32>(),
                    used.iter().filter(|v| !**v).count() as u32
                );
            }
        }
    }

    #[test]
    fn coalesces_and_never_wraps() {
        let mut r = FreeRanges::new(8);
        assert_eq!(r.take(6), Some(0));
        assert_eq!(r.give(0, 2), 2);
        assert_eq!(r.take(3), None);
        assert_eq!(r.give(2, 4), 4);
        assert_eq!(r.give(1, 3), 0);
        assert_eq!(r.take(8), Some(0));
        assert_eq!(r.take(1), None);
    }
}
