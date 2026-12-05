//! Shared half-open interval operations.
pub(crate) fn coalesce<T: Ord + Copy>(ranges: &mut Vec<(T, T)>) {
    ranges.sort_unstable();
    ranges.dedup_by(|next, last| {
        if next.0 <= last.1 {
            last.1 = last.1.max(next.1);
            true
        } else {
            false
        }
    });
}

/// Insert into a sorted, disjoint, coalesced set.
pub(crate) fn insert<T: Ord + Copy>(ranges: &mut Vec<(T, T)>, (from, to): (T, T)) {
    if from >= to {
        return;
    }
    if let Some(last) = ranges.last_mut() {
        if from > last.1 {
            ranges.push((from, to));
            return;
        }
        if from >= last.0 {
            last.1 = last.1.max(to);
            return;
        }
    } else {
        ranges.push((from, to));
        return;
    }
    let first = ranges.partition_point(|r| r.1 < from);
    let last = first + ranges[first..].partition_point(|r| r.0 <= to);
    if first == last {
        ranges.insert(first, (from, to));
    } else {
        ranges[first] = (ranges[first].0.min(from), ranges[last - 1].1.max(to));
        ranges.drain(first + 1..last);
    }
}

/// Extend a previously coalesced set. Do not use this on an unsorted input.
/// Small additions avoid sorting and walking every unrelated interval.
pub(crate) fn extend_coalesced<T: Ord + Copy + Default>(
    ranges: &mut Vec<(T, T)>,
    more: impl IntoIterator<Item = (T, T)>,
) {
    const SMALL: usize = 8;
    let mut more = more.into_iter().filter(|r| r.0 < r.1);
    let mut first = [(T::default(), T::default()); SMALL];
    let mut n = 0;
    while n < SMALL {
        let Some(r) = more.next() else {
            for &r in &first[..n] {
                insert(ranges, r);
            }
            return;
        };
        first[n] = r;
        n += 1;
    }
    if let Some(extra) = more.next() {
        ranges.extend_from_slice(&first);
        ranges.push(extra);
        ranges.extend(more);
        coalesce(ranges);
    } else {
        for r in first {
            insert(ranges, r);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interval_insert_matches_batch_reference() {
        let mut state = 12345u64;
        for pattern in 0..5 {
            let mut reference = Vec::new();
            let mut actual = Vec::new();
            for i in 0..2048u64 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let from = match pattern {
                    0 => i * 8,
                    1 => (2048 - i) * 8,
                    2 => state >> 51,
                    3 => i / 8,
                    _ => state % 32,
                };
                let to = from + (state >> 32) % 23;
                if from < to {
                    reference.push((from, to));
                    coalesce(&mut reference);
                }
                insert(&mut actual, (from, to));
                assert_eq!(actual, reference);
            }
        }
        let mut edge = vec![(0u64, 1), (u64::MAX - 1, u64::MAX)];
        insert(&mut edge, (1, u64::MAX - 1));
        assert_eq!(edge, [(0, u64::MAX)]);
    }

    #[test]
    #[ignore]
    fn benchmark_ordered_inserts() {
        use std::{hint::black_box, time::Instant};
        let input: Vec<_> = (0..4096u64).map(|i| (i * 64, i * 64 + 32)).collect();
        let mut samples = [[0.; 7]; 2];
        for round in 0..7 {
            for j in 0..2 {
                let mode = (round + j) % 2;
                let start = Instant::now();
                for _ in 0..16 {
                    let mut r = Vec::new();
                    for &span in black_box(&input) {
                        if mode == 0 {
                            r.push(span);
                            coalesce(&mut r);
                        } else {
                            insert(&mut r, span);
                        }
                    }
                    assert_eq!(r, input);
                    black_box(r);
                }
                samples[mode][round] = start.elapsed().as_secs_f64() * 1e6 / 16.;
            }
        }
        for r in &mut samples {
            r.sort_by(f64::total_cmp);
        }
        println!(
            "ordered_insert_us old={:.3} new={:.3} ratio={:.3}x",
            samples[0][3],
            samples[1][3],
            samples[0][3] / samples[1][3]
        );
    }
    #[test]
    fn coalesced_extension_matches_sort_and_merge() {
        let mut seed = 17u64;
        for n in [0, 1, 2, 7, 8, 9, 16, 128, 4096] {
            let mut actual = (0..128usize)
                .map(|i| (i * 32, i * 32 + 16))
                .collect::<Vec<_>>();
            let mut expected = actual.clone();
            for _ in 0..16 {
                let more = (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let from = (seed >> 32) as usize % 8192;
                        (from, from + (seed as usize % 64))
                    })
                    .collect::<Vec<_>>();
                expected.extend(more.iter().copied().filter(|r| r.0 < r.1));
                coalesce(&mut expected);
                extend_coalesced(&mut actual, more);
                assert_eq!(actual, expected);
            }
        }
    }
}
