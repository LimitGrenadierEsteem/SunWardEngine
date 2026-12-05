//! Coalesce contiguous 4 KiB dirty parts of a 64 KiB journal page.
use super::PAGE;

struct DirtyRuns(u16);

impl Iterator for DirtyRuns {
    type Item = (usize, usize);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.0 == 0 {
            return None;
        }
        let first = self.0.trailing_zeros();
        let count = (self.0 >> first).trailing_ones();
        let last = first + count;
        self.0 = if last == 16 {
            0
        } else {
            self.0 & (u16::MAX << last)
        };
        Some((first as usize, last as usize))
    }
}

pub(crate) fn by_parts_into(
    runs: &[(usize, usize, bool)],
    pages: &[(usize, u64)],
    parts: &[u16],
    out: &mut Vec<(usize, usize, bool)>,
) -> bool {
    const PART: usize = PAGE / 16;
    out.clear();
    if parts.iter().all(|&p| p == u16::MAX) {
        return false;
    }
    out.reserve(runs.len().saturating_add(pages.len()));
    let mut pages = pages.iter().zip(parts).peekable();
    for &(from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for (first, last) in DirtyRuns(parts) {
                let (a, b) = (
                    (page * PAGE + first * PART).max(from),
                    (page * PAGE + last * PART).min(to),
                );
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    true
}

#[cfg(test)]
pub(crate) fn by_parts(
    runs: Vec<(usize, usize, bool)>,
    pages: &[(usize, u64)],
    parts: &[u16],
) -> Vec<(usize, usize, bool)> {
    let mut out = Vec::new();
    if by_parts_into(&runs, pages, parts, &mut out) {
        out
    } else {
        runs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_masks_have_exact_nonoverlapping_maximal_runs() {
        for mask in 0..=u16::MAX {
            let mut reconstructed = 0u32;
            let mut previous = None;
            for (a, b) in DirtyRuns(mask) {
                assert!(a < b && b <= 16);
                assert!(previous.is_none_or(|end| end < a));
                reconstructed |= ((1u32 << (b - a)) - 1) << a;
                previous = Some(b);
            }
            assert_eq!(reconstructed, mask as u32);
        }
    }

    #[test]
    fn clipping_and_join_across_page_boundary() {
        let p = PAGE / 16;
        let got = by_parts(
            vec![(PAGE - p + 7, PAGE + p + 9, true)],
            &[(0, 1), (1, 1)],
            &[0x8000, 0x0001],
        );
        assert_eq!(got, vec![(PAGE - p + 7, PAGE + p, true)]);
    }
}
