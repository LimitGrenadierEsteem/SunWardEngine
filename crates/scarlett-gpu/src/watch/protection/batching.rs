//! Shared range batching and dirty-word classification. No OS calls or locks.

/// Retain a single result vector across bounded guard acquisitions.
/// Even an empty or reversed range is passed once, as in the original path.
#[inline]
pub(super) fn collect_batches(
    first: usize,
    last: usize,
    batch: usize,
    mut collect: impl FnMut(usize, usize, &mut Vec<usize>),
) -> Vec<usize> {
    debug_assert!(batch > 0);
    let mut out = Vec::new();
    if last.saturating_sub(first) <= batch {
        collect(first, last, &mut out);
        return out;
    }
    let mut at = first;
    while at < last {
        let end = at.saturating_add(batch).min(last);
        collect(at, end, &mut out);
        at = end;
    }
    out
}

/// Dirty classification is identical for shared and exclusive guard paths.
/// Append set bits directly to the shared result.
#[inline]
pub(super) fn collect_dirty(
    first: usize,
    last: usize,
    out: &mut Vec<usize>,
    mut known: impl FnMut(usize) -> u64,
) {
    use super::{BitsOf, in_word};
    for word in first / 64..last.div_ceil(64) {
        let at = word * 64;
        let mask = !known(word) & in_word(at, first, last);
        out.extend(BitsOf(mask).map(|bit| at + bit));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dirty_batches_match_reference_and_preserve_order() {
        let mut seed = 17u64;
        let mut words = [0; 257];
        for w in &mut words {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *w = if seed % 3 == 0 { u64::MAX } else { seed };
        }
        for (first, last) in [
            (0, 0),
            (1, 1),
            (3, 2),
            (0, 1),
            (7, 63),
            (63, 65),
            (5, 16384),
            (128, 1024),
            (8193, 16400),
        ] {
            let expected: Vec<_> = (first..last)
                .filter(|b| words[b / 64] & (1u64 << (b % 64)) == 0)
                .collect();
            for batch in [1, 17, 64, 256, 4096, usize::MAX] {
                let got = collect_batches(first, last, batch, |a, b, out| {
                    collect_dirty(a, b, out, |w| words[w]);
                });
                assert_eq!(got, expected);
            }
        }
        for (first, last, batch) in [
            (0, 0, 1),
            (5, 2, 1),
            (0, 3, 2),
            (usize::MAX - 5, usize::MAX, 2),
        ] {
            let mut calls = Vec::new();
            let out = collect_batches(first, last, batch, |a, b, out| {
                calls.push((a, b));
                out.push(a);
            });
            assert_eq!(out, calls.iter().map(|p| p.0).collect::<Vec<_>>());
            assert_eq!(calls.first().unwrap().0, first);
            assert_eq!(calls.last().unwrap().1, last);
        }
    }
    #[test]
    fn each_batch_observes_changes_made_by_previous_batch() {
        let mut words = [u64::MAX; 4];
        words[0] &= !1;
        let got = collect_batches(0, 256, 64, |a, b, out| {
            collect_dirty(a, b, out, |w| words[w]);
            if b < 256 {
                words[b / 64] &= !1;
            }
        });
        assert_eq!(got, [0, 64, 128, 192]);
    }
}
