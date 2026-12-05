//! Sparse set of flagged pieces. A flag under any declaration requests
//! every declared fragment of that same piece, not just the flag's range.
pub(super) struct Wanted(Vec<(usize, u32)>);
impl Wanted {
    pub(super) fn new(flags: impl Iterator<Item = (usize, u32)>) -> Self {
        let mut pieces: Vec<_> = flags.collect();
        pieces.sort_unstable();
        pieces.dedup();
        Self(pieces)
    }
    /// Piece offsets within this declared span, in ascending order.
    /// No binary search for each clean piece of a large buffer.
    pub(super) fn offsets(
        &self,
        copy: usize,
        first: u32,
        count: u32,
    ) -> impl Iterator<Item = u32> + '_ {
        let lo = self.0.partition_point(|&key| key < (copy, first));
        self.0[lo..]
            .iter()
            .take_while(move |&&(id, p)| id == copy && p - first < count)
            .map(move |&(_, p)| p - first)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn union_requests_other_fragments_of_a_flagged_piece() {
        let wanted = Wanted::new([(1, 4), (1, 4), (1, 7), (2, 4), (2, 6)].into_iter());
        assert_eq!(wanted.offsets(1, 3, 3).collect::<Vec<_>>(), [1]);
        assert_eq!(wanted.offsets(1, 4, 4).collect::<Vec<_>>(), [0, 3]);
        assert_eq!(wanted.offsets(2, 3, 4).collect::<Vec<_>>(), [1, 3]);
        assert_eq!(wanted.offsets(1, 8, 1024).count(), 0);
        assert_eq!(wanted.offsets(2, 4, 0).count(), 0);
        assert_eq!(wanted.offsets(3, 0, u32::MAX).count(), 0);
        let max = Wanted::new([(1, u32::MAX)].into_iter());
        assert_eq!(max.offsets(1, u32::MAX, 1).collect::<Vec<_>>(), [0]);
    }

    #[test]
    fn sparse_union_matches_every_old_membership_query() {
        let mut seed = 31u64;
        for stride in [1, 3, 31, 127, 1024, 32768] {
            let mut ranges = Vec::new();
            let mut flags = Vec::new();
            for i in 0..128 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let copy = i % 7;
                let start = (seed >> 32) as u32 % 4096;
                let count = 1 + (seed >> 16) as u32 % 1024;
                ranges.push((copy, start, count));
                for p in start..start + count {
                    flags.push((copy, p, p % stride == 0));
                }
            }
            let mut reference: Vec<_> = flags.iter().filter(|r| r.2).map(|r| (r.0, r.1)).collect();
            reference.sort_unstable();
            reference.dedup();
            let wanted = Wanted::new(flags.iter().filter(|r| r.2).map(|r| (r.0, r.1)));
            for (copy, first, count) in ranges {
                let expected = (0..count)
                    .filter(|p| reference.binary_search(&(copy, first + p)).is_ok())
                    .collect::<Vec<_>>();
                assert_eq!(
                    wanted.offsets(copy, first, count).collect::<Vec<_>>(),
                    expected
                );
            }
        }
    }
}
