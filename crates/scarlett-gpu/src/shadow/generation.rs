//! Queries over the existing write-watch page generation journal.
use crate::watch::PAGE;

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/scarlett-fork#206: missing geometry
/// with `SCARLETT_LATE_WAIT`/`SCARLETT_RELAY`).
#[cfg(test)]
pub(super) fn stale_pages_in(
    base: usize,
    copied: &[u64],
    a: usize,
    e: usize,
    written: &[(usize, u64)],
) -> Vec<usize> {
    let mut stale = Vec::new();
    stale_pages_into(base, copied, a, e, written, &mut stale);
    stale
}

pub(super) fn stamp_range(
    base: usize,
    copied: &[u64],
    a: usize,
    e: usize,
) -> std::ops::Range<usize> {
    let first = (a / PAGE).max(base);
    let last = e.div_ceil(PAGE).min(base.saturating_add(copied.len()));
    first..last.max(first)
}

/// A zero stamp is stale even when the journal has no record for the page.
pub(super) fn never_copied(base: usize, copied: &[u64], a: usize, e: usize) -> bool {
    let pages = stamp_range(base, copied, a, e);
    !pages.is_empty() && copied[pages.start - base..pages.end - base].contains(&0)
}

/// Only compare journal entries inside the copy and the requested range.
#[inline]
pub(super) fn journal_entry_current(
    base: usize,
    copied: &[u64],
    pages: &std::ops::Range<usize>,
    p: usize,
    w: u64,
) -> bool {
    !pages.contains(&p) || w <= copied[p - base]
}

pub(super) fn stale_pages_into(
    base: usize,
    copied: &[u64],
    a: usize,
    e: usize,
    written: &[(usize, u64)],
    stale: &mut Vec<usize>,
) {
    stale.clear();
    let pages = stamp_range(base, copied, a, e);
    if pages.is_empty() {
        return;
    }
    let first = pages.start;
    let last = pages.end;
    let lo = written.partition_point(|&(page, _)| page < first);
    let hi = lo + written[lo..].partition_point(|&(page, _)| page < last);
    let dirty = &written[lo..hi];
    let stamps = &copied[first - base..last - base];
    // Sparse journals: visit dirty entries once, and inspect only gaps
    // for the never-copied sentinel. The results stay in page order.
    if dirty.len() < stamps.len().div_ceil(4) {
        let mut at = first;
        let zeros = |from: usize, to: usize, out: &mut Vec<usize>| {
            out.extend(
                copied[from - base..to - base]
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &stamp)| (stamp == 0).then_some(from + i)),
            );
        };
        for &(page, write) in dirty {
            zeros(at, page, stale);
            let stamp = copied[page - base];
            if stamp == 0 || write > stamp {
                stale.push(page);
            }
            at = page + 1;
        }
        zeros(at, last, stale);
        return;
    }
    // Dense journals retain a linear, one-pass merge.
    let mut dirty = dirty.iter().peekable();
    for page in pages {
        while dirty.peek().is_some_and(|&&(p, _)| p < page) {
            dirty.next();
        }
        let generation = copied[page - base];
        if generation == 0
            || dirty
                .peek()
                .is_some_and(|&&(p, w)| p == page && w > generation)
        {
            stale.push(page);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn legacy(
        base: usize,
        copied: &[u64],
        a: usize,
        e: usize,
        written: &[(usize, u64)],
    ) -> Vec<usize> {
        (a / PAGE..e.div_ceil(PAGE))
            .filter(|&page| page >= base)
            .filter(|&page| match copied.get(page - base) {
                None => false,
                Some(0) => true,
                Some(&at) => written
                    .binary_search_by_key(&page, |&(p, _)| p)
                    .is_ok_and(|i| written[i].1 > at),
            })
            .collect()
    }
    #[test]
    fn linear_query_matches_legacy_for_sparse_and_dense_journals() {
        let mut seed = 41u64;
        let mut rand = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize
        };
        for stride in [1, 2, 7, 31, 257] {
            for _ in 0..200 {
                let base = 32;
                let copied: Vec<u64> = (0..257).map(|_| (rand() % 17) as u64).collect();
                let written: Vec<_> = (0..400)
                    .step_by(stride)
                    .map(|p| (p, (rand() % 20) as u64))
                    .collect();
                let a = rand() % (400 * PAGE);
                let e = a + 1 + rand() % (400 * PAGE - a);
                assert_eq!(
                    stale_pages_in(base, &copied, a, e, &written),
                    legacy(base, &copied, a, e, &written)
                );
            }
        }
    }
    #[test]
    fn short_circuit_and_reusable_output_match_exact_page_set() {
        let mut seed = 123u64;
        let mut out = Vec::with_capacity(4096);
        let ptr = out.as_ptr();
        for stride in [1, 3, 7, 31, 257, 4097] {
            for zeros in [false, true] {
                let base = 23;
                let copied: Vec<u64> = (0..4096)
                    .map(|_| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (seed >> 32) % 23 + u64::from(!zeros)
                    })
                    .collect();
                let written: Vec<_> = (0..4200)
                    .step_by(stride)
                    .map(|p| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        (p, (seed >> 32) % 27)
                    })
                    .collect();
                for (a, e) in [
                    (0, PAGE),
                    (base * PAGE + 7, (base + 4096) * PAGE - 9),
                    (64 * PAGE, 77 * PAGE),
                    (9999 * PAGE, 10000 * PAGE),
                ] {
                    stale_pages_into(base, &copied, a, e, &written, &mut out);
                    assert_eq!(out, legacy(base, &copied, a, e, &written));
                    let pages = stamp_range(base, &copied, a, e);
                    let any = never_copied(base, &copied, a, e)
                        || written
                            .iter()
                            .any(|&(p, w)| !journal_entry_current(base, &copied, &pages, p, w));
                    assert_eq!(any, !out.is_empty());
                    assert_eq!(out.as_ptr(), ptr);
                }
            }
        }
        assert!(!never_copied(0, &[], PAGE, 2 * PAGE));
    }

    #[test]
    fn empty_and_outside_copy_ranges_are_safe() {
        assert!(stale_pages_in(0, &[], 0, PAGE, &[]).is_empty());
        assert!(stale_pages_in(10, &[0], 0, PAGE, &[]).is_empty());
        assert_eq!(
            stale_pages_in(10, &[0, 1], 10 * PAGE, 12 * PAGE, &[]),
            vec![10]
        );
    }
}
