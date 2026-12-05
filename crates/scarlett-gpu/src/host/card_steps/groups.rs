//! Stable flat buckets: no repeated scan of every operation for each level.
pub(super) struct Grouped {
    starts: Vec<usize>,
    indices: Vec<usize>,
}
impl Grouped {
    pub(super) fn new(groups: usize, items: impl Iterator<Item = (usize, usize)> + Clone) -> Self {
        let mut starts = vec![0usize; groups + 1];
        for (_, group) in items.clone() {
            starts[group + 1] += 1;
        }
        for i in 1..starts.len() {
            starts[i] += starts[i - 1];
        }
        let mut indices = vec![0; starts[groups]];
        let mut cursor = starts[..groups].to_vec();
        for (index, group) in items {
            indices[cursor[group]] = index;
            cursor[group] += 1;
        }
        Self { starts, indices }
    }
    pub(super) fn at(&self, group: usize) -> &[usize] {
        &self.indices[self.starts[group]..self.starts[group + 1]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stable_buckets_match_repeated_level_and_slot_scans() {
        let mut seed = 31u64;
        for groups in [1, 2, 8, 31, 256, 4096] {
            let items: Vec<_> = (0..12288)
                .filter_map(|i| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (seed & 7 != 0).then_some((i, (seed >> 32) as usize % groups))
                })
                .collect();
            let grouped = Grouped::new(groups, items.iter().copied());
            for group in 0..groups {
                assert!(
                    grouped
                        .at(group)
                        .iter()
                        .copied()
                        .eq(items.iter().filter(|r| r.1 == group).map(|r| r.0))
                );
            }
        }
    }
    #[test]
    fn empty_groups_have_empty_slices() {
        let g = Grouped::new(8, std::iter::empty());
        for i in 0..8 {
            assert!(g.at(i).is_empty());
        }
    }
}
