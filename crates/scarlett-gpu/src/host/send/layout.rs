//! Exact per-submission upload layout. Long copies precede the scatter
//! pairs of each resource, with the original 16-byte alignment.
use super::{Copy, RUNS_AT_A_TIME, short};

pub(super) struct PairWork<'a> {
    pub(super) which: usize,
    pub(super) ranges: &'a [(usize, usize)],
    pub(super) offset: u64,
}
pub(super) struct Layout<'a> {
    pub(super) copies: Vec<Copy>,
    pub(super) pairs: Vec<PairWork<'a>>,
    pub(super) bytes: u64,
}

pub(super) fn build<'a>(all: impl Iterator<Item = &'a [(usize, usize)]>) -> Option<Layout<'a>> {
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(all.size_hint().0);
    let mut pairs = Vec::<PairWork>::new();
    for (which, ranges) in all.enumerate() {
        let mut runs = Vec::new();
        let mut words = 0u64;
        let first = pairs.len();
        // One classification pass computes both the bulk-copy positions
        // and the per-job scatter counts. No rescan to size those jobs.
        for group in ranges.chunks(RUNS_AT_A_TIME) {
            let previous = words;
            for &(a, b) in group {
                let n = b.checked_sub(a)?;
                if short(a, n) {
                    if n != 0 && u64::try_from(b).ok()? > u64::from(u32::MAX) + 1 {
                        return None;
                    }
                    words = words.checked_add((n / 4) as u64)?;
                } else {
                    runs.push((a, at, n));
                    at = at.checked_add((n as u64).checked_next_multiple_of(16)?)?;
                }
            }
            if words > previous {
                pairs.push(PairWork {
                    which,
                    ranges: group,
                    offset: previous.checked_mul(8)?,
                });
            }
        }
        let count = u32::try_from(words).ok()?;
        let pair_bytes = words.checked_mul(8)?.checked_next_multiple_of(16)?;
        let end = at.checked_add(pair_bytes)?;
        // The shader uses a u32 byte offset to read each [offset,value]
        // pair. An unrepresentable layout uses the existing bulk fallback.
        if words != 0 && end > u64::from(u32::MAX) + 1 {
            return None;
        }
        for task in &mut pairs[first..] {
            task.offset = at.checked_add(task.offset)?;
        }
        copies.push(Copy {
            runs,
            pairs: (at, count),
        });
        at = end;
    }
    Some(Layout {
        copies,
        pairs,
        bytes: at,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn legacy(all: &[Vec<(usize, usize)>]) -> (Vec<Copy>, Vec<(usize, usize, usize, u64)>, u64) {
        let mut at = 0u64;
        let mut copies = Vec::new();
        let mut jobs = Vec::new();
        for (which, ranges) in all.iter().enumerate() {
            let mut runs = Vec::new();
            for &(a, b) in ranges.iter().filter(|&&(a, b)| !short(a, b - a)) {
                runs.push((a, at, b - a));
                at += ((b - a) as u64).next_multiple_of(16);
            }
            let words: usize = ranges
                .iter()
                .filter(|&&(a, b)| short(a, b - a))
                .map(|r| (r.1 - r.0) / 4)
                .sum();
            copies.push(Copy {
                runs,
                pairs: (at, words as u32),
            });
            let mut to = at;
            for (i, group) in ranges.chunks(RUNS_AT_A_TIME).enumerate() {
                let n: usize = group
                    .iter()
                    .filter(|&&(a, b)| short(a, b - a))
                    .map(|r| (r.1 - r.0) / 4)
                    .sum();
                if n > 0 {
                    jobs.push((which, i * RUNS_AT_A_TIME, group.len(), to));
                    to += n as u64 * 8;
                }
            }
            at += (words as u64 * 8).next_multiple_of(16);
        }
        (copies, jobs, at)
    }

    #[test]
    fn upload_layout_matches_previous_offsets_and_scatter_jobs() {
        let mut seed = 31u64;
        let mut all = Vec::new();
        for n in [0, 1, 7, 4095, 4096, 4097, 80000] {
            let mut at = 0usize;
            let mut ranges = Vec::new();
            for _ in 0..n {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let len = match seed % 4 {
                    0 => 4,
                    1 => ((seed >> 32) as usize % 64 + 1) * 4,
                    2 => 3,
                    _ => 4096,
                };
                let start = at.next_multiple_of(4) + usize::from(seed % 7 == 0);
                ranges.push((start, start + len));
                at = start + len + 4;
            }
            all.push(ranges);
        }
        let (old, jobs, bytes) = legacy(&all);
        let got = build(all.iter().map(Vec::as_slice)).unwrap();
        assert_eq!(got.bytes, bytes);
        for (a, b) in got.copies.iter().zip(&old) {
            assert_eq!(a.runs, b.runs);
            assert_eq!(a.pairs, b.pairs);
        }
        assert_eq!(got.copies.len(), old.len());
        let actual: Vec<_> = got
            .pairs
            .iter()
            .map(|p| {
                let first = (p.ranges.as_ptr() as usize - all[p.which].as_ptr() as usize)
                    / std::mem::size_of::<(usize, usize)>();
                (p.which, first, p.ranges.len(), p.offset)
            })
            .collect();
        assert_eq!(actual, jobs);
    }

    #[test]
    fn invalid_or_unrepresentable_pair_layout_is_refused() {
        assert!(build(std::iter::once(&[(9, 3)][..])).is_none());
        let over = (u32::MAX as usize + 1, u32::MAX as usize + 5);
        assert!(build(std::iter::once(&[over][..])).is_none());
        let long = [(0, u32::MAX as usize + 1)];
        let small = [(0, 4)];
        assert!(build([long.as_slice(), small.as_slice()].into_iter()).is_none());
        assert_eq!(build(std::iter::once(&[][..])).unwrap().bytes, 0);
    }
}
