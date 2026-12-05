//! Complement of sorted exclusion ranges; offsets are half-open.

#[inline]
fn for_each_outside(
    from: usize,
    to: usize,
    skip: &[(usize, usize)],
    mut emit: impl FnMut(usize, usize),
) {
    let mut at = from;
    for &(a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            emit(at, a);
        }
        at = at.max(b);
    }
    if at < to {
        emit(at, to);
    }
}

/// Complement with absolute offsets. The owned exclusions may be unsorted.
pub(super) fn outside(
    from: usize,
    to: usize,
    mut skip: Vec<(usize, usize)>,
) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    for_each_outside(from, to, &skip, |a, b| out.push((a, b)));
    out
}

/// Complement with offsets relative to the piece. Exclusions must be sorted.
/// Reuses the caller's allocation and does not sort or allocate an intermediate list.
pub(super) fn outside_relative(
    from: usize,
    to: usize,
    skip: &[(usize, usize)],
    out: &mut Vec<(usize, usize)>,
) {
    out.clear();
    for_each_outside(from, to, skip, |a, b| out.push((a - from, b - from)));
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent pre-refactor implementation, retained only as a regression oracle.
    fn legacy(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        skip.sort_unstable();
        let mut out = Vec::new();
        let mut at = from;
        for (a, b) in skip {
            if b <= at {
                continue;
            }
            if a >= to {
                break;
            }
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
        }
        if at < to {
            out.push((at, to));
        }
        out
    }

    #[test]
    fn relative_complement_matches_legacy() {
        let mut seed = 71u64;
        let mut out = Vec::new();
        for _ in 0..1000 {
            let mut next = || {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (seed >> 32) as usize % 4096
            };
            let mut skip: Vec<_> = (0..32)
                .map(|_| {
                    let a = next();
                    (a, a + next())
                })
                .collect();
            let from = next();
            let to = from + 1 + next();
            let expected = legacy(from, to, skip.clone());
            assert_eq!(outside(from, to, skip.clone()), expected);
            skip.sort_unstable();
            outside_relative(from, to, &skip, &mut out);
            let relative: Vec<_> = expected
                .into_iter()
                .map(|(a, b)| (a - from, b - from))
                .collect();
            assert_eq!(out, relative);
        }
    }

    #[test]
    fn overlap_touching_and_clipping() {
        let skip = vec![(16, 20), (3, 7), (7, 12), (18, 30), (40, 50)];
        assert_eq!(outside(5, 25, skip), vec![(12, 16)]);
    }

    #[test]
    fn relative_reuses_storage_and_clears_previous_result() {
        let mut out = Vec::with_capacity(8);
        out.push((99, 100));
        let ptr = out.as_ptr();
        outside_relative(10, 20, &[(12, 14), (16, 18)], &mut out);
        assert_eq!(out, vec![(0, 2), (4, 6), (8, 10)]);
        assert_eq!(out.as_ptr(), ptr);
        outside_relative(10, 20, &[(0, 30)], &mut out);
        assert!(out.is_empty());
        assert_eq!(out.as_ptr(), ptr);
    }
}
