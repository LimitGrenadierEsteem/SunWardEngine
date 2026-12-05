//! Index a batch once rather than scan it for every pending wait.
//! Duplicate identities resolve to the first occurrence, as slice::position.
pub(super) enum SubmissionIndex<'a, T> {
    Small(&'a [T]),
    Sorted(Vec<(T, usize)>),
}
impl<'a, T: Ord + Copy> SubmissionIndex<'a, T> {
    pub(super) fn new(items: &'a [T]) -> Self {
        if items.len() <= 16 {
            return Self::Small(items);
        }
        let mut entries: Vec<_> = items
            .iter()
            .copied()
            .enumerate()
            .map(|(i, item)| (item, i))
            .collect();
        entries.sort_unstable();
        entries.dedup_by_key(|e| e.0);
        Self::Sorted(entries)
    }
    pub(super) fn first(&self, item: T) -> Option<usize> {
        match self {
            Self::Small(items) => items.iter().position(|&x| x == item),
            Self::Sorted(entries) => entries
                .binary_search_by_key(&item, |e| e.0)
                .ok()
                .map(|i| entries[i].1),
        }
    }
}

/// Membership in the executed index list. Tiny batches do not allocate.
/// Out-of-range and repeated execution indices do not affect membership.
#[cfg(windows)]
pub(super) enum Executed<'a> {
    Small(&'a [usize]),
    Bitmap(Vec<bool>),
}
#[cfg(windows)]
impl<'a> Executed<'a> {
    pub(super) fn new(count: usize, ran: &'a [usize]) -> Self {
        if count <= 16 || ran.len() <= 8 {
            return Self::Small(ran);
        }
        let mut bitmap = vec![false; count];
        for &i in ran {
            if let Some(bit) = bitmap.get_mut(i) {
                *bit = true;
            }
        }
        Self::Bitmap(bitmap)
    }
    pub(super) fn contains(&self, index: usize) -> bool {
        match self {
            Self::Small(ran) => ran.contains(&index),
            Self::Bitmap(bits) => bits.get(index).copied().unwrap_or(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn first_index_matches_linear_lookup() {
        for n in [0, 1, 16, 17, 64, 1024] {
            let input: Vec<_> = (0..n).map(|i| (i * 37) % 57).collect();
            let index = SubmissionIndex::new(&input);
            for item in 0..100 {
                assert_eq!(index.first(item), input.iter().position(|&x| x == item));
            }
        }
    }
    #[cfg(windows)]
    #[test]
    fn executed_membership_matches_slice() {
        for n in [0, 1, 16, 17, 256, 1024] {
            let ran: Vec<_> = (0..n * 2).map(|i| (i * 37) % (n + 3)).collect();
            let set = Executed::new(n, &ran);
            for i in 0..n {
                assert_eq!(set.contains(i), ran.contains(&i));
            }
        }
    }

    #[test]
    #[ignore]
    fn benchmark_submission_index() {
        use std::{hint::black_box, time::Instant};
        for n in [8, 64, 512] {
            let items: Vec<_> = (0..n).map(|i| (i * 37 + 7) % (n * 2)).collect();
            let queries: Vec<_> = (0..4096).map(|i| (i * 13) % (n * 2)).collect();
            let expected: Vec<_> = queries
                .iter()
                .map(|&q| items.iter().position(|&x| x == q))
                .collect();
            let ix = SubmissionIndex::new(&items);
            assert_eq!(
                queries.iter().map(|&q| ix.first(q)).collect::<Vec<_>>(),
                expected
            );
            let mut samples = [[0.; 9]; 2];
            for round in 0..9 {
                for j in 0..2 {
                    let mode = (round + j) % 2;
                    let start = Instant::now();
                    for _ in 0..128 {
                        if mode == 0 {
                            for &q in black_box(&queries) {
                                black_box(black_box(&items).iter().position(|&x| x == q));
                            }
                        } else {
                            let ix = SubmissionIndex::new(black_box(&items));
                            for &q in black_box(&queries) {
                                black_box(ix.first(q));
                            }
                        }
                    }
                    samples[mode][round] = start.elapsed().as_secs_f64() * 1e6 / 128.;
                }
            }
            for r in &mut samples {
                r.sort_by(f64::total_cmp);
            }
            println!(
                "lists={n} old_us={:.3} new_us={:.3} ratio={:.3}",
                samples[0][4],
                samples[1][4],
                samples[0][4] / samples[1][4]
            );
        }
    }
}
