//! Opt-in submission-wide Write Watch planning, with legacy A/B fallback.
use super::{
    AHEAD_GAP, AHEAD_MAX, Ahead, Asking, PAGE, journal_mut, kernel_written, next_asking, note_hot,
    published, refused_as_view,
};

pub(super) fn single_pass_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_WRITEWATCH_SINGLE_PASS").is_some_and(|v| v == "1")
    })
}

fn query_group(
    pieces: &[(usize, usize)],
    query: &mut impl FnMut(usize, usize, bool) -> Option<Vec<(usize, u16)>>,
    asked: &mut Vec<(usize, usize)>,
    written: &mut Vec<(usize, u16)>,
    retries: &mut usize,
) {
    if pieces.len() < 2 || *retries == 0 {
        return;
    }
    *retries -= 1;
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if let Some(pages) = query(first, last, true) {
        asked.push((first, last));
        written.extend(pages);
    } else {
        let (a, b) = pieces.split_at(pieces.len() / 2);
        query_group(a, query, asked, written, retries);
        query_group(b, query, asked, written, retries);
    }
}

fn collect(
    pieces: &[(usize, usize)],
    mut query: impl FnMut(usize, usize, bool) -> Option<Vec<(usize, u16)>>,
    retry_limit: usize,
) -> (Ahead, Vec<(usize, u16)>) {
    let mut sorted = pieces.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut asked = Vec::new();
    let mut written = Vec::new();
    let mut retries = retry_limit;
    let mut i = 0;
    while i < sorted.len() {
        let first = sorted[i].0;
        let mut last = sorted[i].1;
        let mut k = i + 1;
        while k < sorted.len()
            && sorted[k].0 <= last.saturating_add(AHEAD_GAP)
            && last.max(sorted[k].1).saturating_sub(first) <= AHEAD_MAX
        {
            last = last.max(sorted[k].1);
            k += 1;
        }
        query_group(
            &sorted[i..k],
            &mut query,
            &mut asked,
            &mut written,
            &mut retries,
        );
        i = k;
    }
    let mut ahead = Ahead::from(asked);
    // Always retain individual fallback. Never certify a failed range.
    // `sorted` is the same set of mandatory ranges, already deduplicated.
    // In particular a failed exact range must not be queried N times just
    // because several resources requested it. A failure is never published;
    // consumers still take their individual fallback if it is uncovered.
    for &(first, last) in &sorted {
        if !ahead.holds(first, last)
            && let Some(pages) = query(first, last, false)
        {
            written.extend(pages);
            ahead.push((first, last));
        }
    }
    (ahead, written)
}

/// Combine observations from overlapping successful queries before taking the
/// exclusive journal lock. All are published under the same asking number.
fn coalesce_observations(written: &mut Vec<(usize, u16)>) {
    if written.windows(2).all(|pair| pair[0].0 < pair[1].0) {
        return;
    }
    written.sort_unstable_by_key(|&(page, _)| page);
    let mut out = 0;
    for i in 0..written.len() {
        let (page, mask) = written[i];
        if out != 0 && written[out - 1].0 == page {
            written[out - 1].1 |= mask;
        } else {
            written[out] = (page, mask);
            out += 1;
        }
    }
    written.truncate(out);
}

pub(super) fn ask_submission(ranges: &[(usize, usize)]) {
    // All queries and their publication share one Asking guard. Keep the
    // journal unavailable as an ahead cache while reset queries are pending.
    let _all = Asking::hold_all();
    let mapping = super::mapping_generation();
    {
        let mut j = journal_mut();
        j.kept = false;
        j.ahead.clear();
    }
    let pieces: Vec<_> = ranges
        .iter()
        .copied()
        .filter(|&(a, b)| a < b && !published(a, b) && !refused_as_view(a, b))
        .map(|(a, b)| (a / PAGE, b.div_ceil(PAGE)))
        .collect();
    // Bound speculative grouped queries; individual queries remain mandatory.
    let (mut ahead, mut written) = collect(
        &pieces,
        |first, last, grouped| {
            if grouped {
                super::telemetry::opt(3);
                super::refused_cache::speculative(first, last, || kernel_written(first, last))
            } else {
                super::telemetry::opt(4);
                kernel_written(first, last)
            }
        },
        256,
    );
    note_hot(&written);
    coalesce_observations(&mut written);
    let _ = super::journal::commit_batch(&written, false, |j, now| {
        j.ahead_asked = now;
        ahead.seal(mapping);
        j.kept = !ahead.is_empty();
        j.ahead = ahead;
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grouped_success_avoids_individual_queries() {
        let mut calls = Vec::new();
        let (ahead, written) = collect(
            &[(2, 3), (4, 5), (2, 3)],
            |a, b, _| {
                calls.push((a, b));
                Some(vec![(2, 1)])
            },
            256,
        );
        assert_eq!(calls, vec![(2, 5)]);
        assert!(ahead.holds(2, 5));
        assert_eq!(written, vec![(2, 1)]);
    }
    #[test]
    fn failed_group_falls_back_without_certifying_failed_range() {
        let mut calls = Vec::new();
        let (ahead, written) = collect(
            &[(2, 3), (4, 5), (6, 7)],
            |a, b, _| {
                calls.push((a, b));
                (b - a == 1 && a != 4).then_some(vec![(a, 1)])
            },
            1,
        );
        assert_eq!(calls, vec![(2, 7), (2, 3), (4, 5), (6, 7)]);
        assert!(ahead.holds(2, 3));
        assert!(!ahead.holds(4, 5));
        assert!(ahead.holds(6, 7));
        assert_eq!(written, vec![(2, 1), (6, 1)]);
    }
    #[test]
    fn duplicate_failed_mandatory_ranges_are_not_requeried_in_one_plan() {
        let mut pieces = vec![(2, 3); 4096];
        pieces.extend([(4, 5), (4, 5)]);
        let mut calls = Vec::new();
        let (ahead, written) = collect(
            &pieces,
            |a, b, grouped| {
                calls.push((a, b, grouped));
                if (a, b) == (4, 5) {
                    Some(vec![(4, 1)])
                } else {
                    None
                }
            },
            1,
        );
        assert_eq!(calls, vec![(2, 5, true), (2, 3, false), (4, 5, false)]);
        assert!(!ahead.holds(2, 3));
        assert!(ahead.holds(4, 5));
        assert_eq!(written, vec![(4, 1)]);
    }

    #[test]
    fn no_speculative_budget_still_queries_each_uncovered_range() {
        let mut calls = 0;
        let (ahead, _) = collect(
            &[(3, 4), (3, 4), (6, 7)],
            |_, _, _| {
                calls += 1;
                Some(Vec::new())
            },
            0,
        );
        assert_eq!(calls, 2);
        assert!(ahead.holds(3, 4));
        assert!(ahead.holds(6, 7));
        assert!(!ahead.holds(3, 7));
    }

    #[test]
    fn real_write_watch_submission_publishes_all_dirty_pages() {
        use super::super::{ask_once_end, asked, asked_all, writes};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        struct Allocation(usize);
        impl Drop for Allocation {
            fn drop(&mut self) {
                ask_once_end();
                unsafe {
                    VirtualFree(self.0 as *mut _, 0, MEM_RELEASE);
                }
            }
        }
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                3 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let _allocation = Allocation(p);
        ask_once_end();
        let (baseline, _) = writes(p, p + 3 * PAGE, false).expect("write-watched allocation");
        unsafe {
            (p as *mut u8).write_volatile(1);
            ((p + 2 * PAGE + 4096) as *mut u8).write_volatile(2);
        }
        ask_submission(&[(p, p + PAGE), (p + 2 * PAGE, p + 3 * PAGE)]);
        let (generation, pages) = asked(p, p + 3 * PAGE).expect("grouped coverage");
        assert!(generation > baseline);
        let mut visited = Vec::new();
        assert_eq!(
            asked_all(p, p + 3 * PAGE, |page, stamp| {
                visited.push((page, stamp));
                true
            }),
            Some((generation, true))
        );
        assert_eq!(visited, pages);
        let mut count = 0;
        assert_eq!(
            asked_all(p, p + 3 * PAGE, |_, _| {
                count += 1;
                false
            }),
            Some((generation, false))
        );
        assert_eq!(count, 1);
        for page in [p / PAGE, p / PAGE + 2] {
            assert!(pages.iter().any(|&(n, at)| n == page && at == generation));
        }
        assert!(
            !pages
                .iter()
                .any(|&(n, at)| n == p / PAGE + 1 && at > baseline)
        );
        ask_once_end();
        assert!(asked(p, p + 3 * PAGE).is_none());
        assert!(asked_all(p, p + 3 * PAGE, |_, _| true).is_none());
    }
}
#[cfg(test)]
#[test]
fn overlapping_observations_keep_every_dirty_subpage() {
    let mut entries = vec![(7, 1), (3, 4), (7, 8), (3, 0x8000), (7, u16::MAX), (8, 2)];
    coalesce_observations(&mut entries);
    assert_eq!(entries, [(3, 0x8004), (7, u16::MAX), (8, 2)]);
    coalesce_observations(&mut entries);
    assert_eq!(entries, [(3, 0x8004), (7, u16::MAX), (8, 2)]);
    let mut empty = Vec::new();
    coalesce_observations(&mut empty);
    assert!(empty.is_empty());
}
