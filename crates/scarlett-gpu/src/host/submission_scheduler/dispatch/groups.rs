//! Exact native ExecuteCommandLists boundaries. Never join separate
//! batches: buffer/texture state decay is tied to Execute boundaries.
use std::ops::Range;

pub(super) fn late_ranges<'a>(
    firsts: &'a [usize],
    parts: &'a [usize],
    len: usize,
) -> impl Iterator<Item = Range<usize>> + Clone + 'a {
    parts
        .iter()
        .filter_map(move |&n| firsts.get(n).copied())
        .chain([len])
        .scan(0usize, |from, to| {
            let r = *from..to;
            *from = to;
            Some(r)
        })
}

pub(super) struct SyncGroups<'a> {
    firsts: Option<&'a [usize]>,
    len: usize,
}
impl<'a> SyncGroups<'a> {
    pub(super) fn new(firsts: &'a [usize], len: usize, timed: bool) -> Self {
        Self {
            firsts: timed.then_some(firsts),
            len,
        }
    }
    pub(super) fn len(&self) -> usize {
        self.firsts.map_or(1, <[usize]>::len)
    }
    pub(super) fn ranges(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        (0..self.len()).map(|i| {
            self.firsts.map_or(0..self.len, |firsts| {
                firsts[i]..firsts.get(i + 1).copied().unwrap_or(self.len)
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_group_boundaries_include_pre_and_post_lists() {
        let firsts = [1, 4, 8];
        assert_eq!(
            late_ranges(&firsts, &[1, 2], 12).collect::<Vec<_>>(),
            [0..4, 4..8, 8..12]
        );
        assert_eq!(late_ranges(&firsts, &[], 12).collect::<Vec<_>>(), [0..12]);
        assert_eq!(
            SyncGroups::new(&firsts, 12, true)
                .ranges()
                .collect::<Vec<_>>(),
            [1..4, 4..8, 8..12]
        );
        assert_eq!(
            SyncGroups::new(&firsts, 12, false)
                .ranges()
                .collect::<Vec<_>>(),
            [0..12]
        );
        assert_eq!(SyncGroups::new(&[], 0, true).len(), 0);
    }

    #[test]
    fn borrowed_group_iterator_matches_old_boundaries() {
        let mut seed = 17u64;
        for n in [0, 1, 7, 128, 4096] {
            let mut firsts = Vec::new();
            let mut parts = Vec::new();
            let mut len = 1;
            for i in 0..n {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                firsts.push(len);
                if i > 0 && seed % 3 == 0 {
                    parts.push(i);
                }
                len += 1 + (seed >> 32) as usize % 4;
            }
            len += 2;
            let mut from = 0;
            let old: Vec<_> = parts
                .iter()
                .filter_map(|&n| firsts.get(n).copied())
                .chain([len])
                .map(|to| {
                    let r = from..to;
                    from = to;
                    r
                })
                .collect();
            assert_eq!(late_ranges(&firsts, &parts, len).collect::<Vec<_>>(), old);
            let sync: Vec<_> = firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&len]))
                .map(|(&a, &b)| a..b)
                .collect();
            assert_eq!(
                SyncGroups::new(&firsts, len, true)
                    .ranges()
                    .collect::<Vec<_>>(),
                sync
            );
        }
    }
}
