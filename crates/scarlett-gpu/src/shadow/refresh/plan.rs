//! Pure page coverage and dirty-run planning.
use crate::watch::PAGE;
fn dense(
    start: usize,
    end: usize,
    copied: &mut [u64],
    from: usize,
    to: usize,
    now: u64,
    ranged: u64,
    written: &[(usize, u64)],
    runs: &mut Vec<(usize, usize, bool)>,
    again_at: &mut Vec<(usize, u64)>,
) {
    let base = start / PAGE;
    let mut writes = written.iter().peekable();
    let mut run = None::<(usize, bool)>;
    let last = (to - 1) / PAGE;
    for page in from / PAGE..=last {
        let write = match writes.peek() {
            Some(&&(p, w)) if p == page => {
                writes.next();
                w
            }
            _ => 0,
        };
        let at = &mut copied[page - base];
        let taken = (*at).max(ranged);
        if taken == 0 || write > taken {
            // A page only partly in the range is copied in part: it
            // stays stale for the rest.

            if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                *at = now;
            }
            // Cut where pages taken before meet pages never taken.
            let again = taken != 0;
            if again {
                again_at.push((page, taken));
            }
            if let Some((first, known)) = run
                && known != again
            {
                runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                run = None;
            }
            run.get_or_insert((page, again));
        } else if let Some((first, known)) = run.take() {
            runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
        }
    }
    // Cut to the range: next to it shaders may be writing the copy.
    if let Some((first, known)) = run {
        runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn refresh(
    start: usize,
    end: usize,
    copied: &mut [u64],
    from: usize,
    to: usize,
    now: u64,
    ranged: u64,
    written: &[(usize, u64)],
    runs: &mut Vec<(usize, usize, bool)>,
    again_at: &mut Vec<(usize, u64)>,
) {
    runs.clear();
    again_at.clear();
    let base = start / PAGE;
    let mut run = None::<(usize, bool)>;
    let last = (to - 1) / PAGE;
    // Dense journals retain the original traversal; sparse is beneficial only
    // when the journal is substantially smaller than the covered range.
    if ranged != 0 && written.len() >= (last - from / PAGE + 1).div_ceil(2) {
        return dense(
            start, end, copied, from, to, now, ranged, written, runs, again_at,
        );
    }
    // A covering range stamp proves that every requested byte was taken.
    // In that case only newer journal entries can make pages stale.
    let mut writes = written.iter().peekable();
    let pages = if ranged == 0 {
        from / PAGE..last + 1
    } else {
        0..0
    };
    let pages = pages
        .map(|page| {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            (page, write)
        })
        .chain(
            written
                .iter()
                .copied()
                .take(if ranged != 0 { written.len() } else { 0 })
                .filter(|&(page, write)| {
                    ranged != 0 && write > ranged && page >= from / PAGE && page <= last
                }),
        );
    let mut previous: Option<usize> = None;
    for (page, write) in pages {
        let at = &mut copied[page - base];
        let taken = (*at).max(ranged);
        if taken != 0 && write <= taken {
            continue;
        }
        // A page only partly in the range stays stale for the rest.
        if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
            *at = now;
        }
        let again = taken != 0;
        if again {
            again_at.push((page, taken));
        }
        // Sparse iteration may skip arbitrarily many clean pages.
        // Never coalesce across a gap or a change in known coverage.
        if let Some((first, known)) = run
            && (known != again || previous.is_some_and(|p| page != p + 1))
        {
            runs.push((
                (first * PAGE).max(from),
                ((previous.unwrap() + 1) * PAGE).min(to),
                known,
            ));
            run = None;
        }
        run.get_or_insert((page, again));
        previous = Some(page);
    }
    if let (Some((first, known)), Some(last_stale)) = (run, previous) {
        runs.push((
            (first * PAGE).max(from),
            ((last_stale + 1) * PAGE).min(to),
            known,
        ));
    }
}

#[cfg(test)]
fn plan_refresh(
    start: usize,
    end: usize,
    copied: &mut [u64],
    from: usize,
    to: usize,
    now: u64,
    ranged: u64,
    written: &[(usize, u64)],
) -> (Vec<(usize, usize, bool)>, Vec<(usize, u64)>) {
    let mut runs = Vec::new();
    let mut again = Vec::new();
    refresh(
        start, end, copied, from, to, now, ranged, written, &mut runs, &mut again,
    );
    (runs, again)
}

#[cfg(test)]
mod refresh_plan_tests {
    use super::*;

    #[test]
    fn refresh_reuses_allocations_across_sparse_and_dense_plans() {
        let mut runs = Vec::with_capacity(256);
        let mut again = Vec::with_capacity(256);
        let ptrs = (runs.as_ptr(), again.as_ptr());
        let mut copied = [0; 128];
        for i in 0..64 {
            let written: Vec<_> = (0..128)
                .filter(|p| p % (1 + i % 7) == 0)
                .map(|p| (p, 100 + i as u64))
                .collect();
            let from = 3;
            let to = 128 * PAGE - 7;
            let baseline = if i % 2 == 0 { 10 } else { 0 };
            let mut reference = copied;
            let expected = plan_refresh(
                0,
                128 * PAGE,
                &mut reference,
                from,
                to,
                200 + i as u64,
                baseline,
                &written,
            );
            refresh(
                0,
                128 * PAGE,
                &mut copied,
                from,
                to,
                200 + i as u64,
                baseline,
                &written,
                &mut runs,
                &mut again,
            );
            assert_eq!(runs, expected.0);
            assert_eq!(again, expected.1);
            assert_eq!(copied, reference);
            assert_eq!((runs.as_ptr(), again.as_ptr()), ptrs);
        }
    }

    #[test]
    fn sparse_plan_never_copies_clean_gaps() {
        let mut copied = [0; 16];
        copied[2] = 12;
        let (runs, again) = plan_refresh(
            0,
            16 * PAGE,
            &mut copied,
            7,
            16 * PAGE - 9,
            20,
            10,
            &[(0, 11), (1, 10), (2, 11), (3, 13), (4, 14), (15, 15)],
        );
        assert_eq!(
            runs,
            [
                (7, PAGE, true),
                (3 * PAGE, 5 * PAGE, true),
                (15 * PAGE, 16 * PAGE - 9, true)
            ]
        );
        assert_eq!(again, [(0, 10), (3, 10), (4, 10), (15, 10)]);
        assert_eq!(copied, [0, 0, 12, 20, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn uncovered_pages_are_copied_even_without_journal_entries() {
        let mut copied = [0, 5, 0, 8, 0];
        let (runs, again) = plan_refresh(0, 5 * PAGE, &mut copied, 0, 5 * PAGE, 20, 0, &[(3, 9)]);
        assert_eq!(
            runs,
            [
                (0, PAGE, false),
                (2 * PAGE, 3 * PAGE, false),
                (3 * PAGE, 4 * PAGE, true),
                (4 * PAGE, 5 * PAGE, false)
            ]
        );
        assert_eq!(again, [(3, 8)]);
        assert_eq!(copied, [20, 5, 20, 20, 20]);
    }

    #[test]
    fn plan_matches_dense_reference_for_partial_and_sparse_ranges() {
        let mut seed = 41u64;
        let mut rand = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize
        };
        for _ in 0..4000 {
            let start = 2 * PAGE + 9;
            let end = 34 * PAGE - 7;
            let from = start + rand() % (end - start);
            let to = from + 1 + rand() % (end - from);
            let ranged = (rand() % 9) as u64;
            let mut copied: Vec<u64> = (0..32).map(|_| (rand() % 17) as u64).collect();
            let written: Vec<_> = (from / PAGE..=(to - 1) / PAGE)
                .filter_map(|p| {
                    let w = rand() % 25;
                    (w % 3 == 0).then_some((p, w as u64))
                })
                .collect();
            let mut expected = copied.clone();
            let mut expected_pages = Vec::new();
            let mut expected_again = Vec::new();
            for p in from / PAGE..=(to - 1) / PAGE {
                let at = &mut expected[p - start / PAGE];
                let taken = (*at).max(ranged);
                let write = written
                    .iter()
                    .find(|&&(q, _)| q == p)
                    .map_or(0, |&(_, w)| w);
                if taken == 0 || write > taken {
                    let a = (p * PAGE).max(from);
                    let b = ((p + 1) * PAGE).min(to);
                    expected_pages.push((a, b, taken != 0));
                    if taken != 0 {
                        expected_again.push((p, taken));
                    }
                    if (p * PAGE).max(start) >= from && ((p + 1) * PAGE).min(end) <= to {
                        *at = 30;
                    }
                }
            }
            let (runs, again) =
                plan_refresh(start, end, &mut copied, from, to, 30, ranged, &written);
            let pages: Vec<_> = runs
                .into_iter()
                .flat_map(|(a, b, known)| {
                    (a / PAGE..=(b - 1) / PAGE)
                        .map(move |p| ((p * PAGE).max(a), ((p + 1) * PAGE).min(b), known))
                })
                .collect();
            assert_eq!(pages, expected_pages);
            assert_eq!(again, expected_again);
            assert_eq!(copied, expected);
        }
    }
}
