//! Stable resource identity sets and exact contiguous copy-command merging.
use super::AddressHash;
use std::collections::HashSet;
use std::hash::BuildHasherDefault;

const LINEAR_LIMIT: usize = 64;
pub(super) struct Unique<T> {
    items: Vec<T>,
    seen: Option<HashSet<usize, BuildHasherDefault<AddressHash>>>,
}
impl<T: Copy> Unique<T> {
    // A single phase change, rather than a mode branch for every operand.
    // The usual few-resource command list keeps its original linear scan.
    pub(super) fn collect(
        mut input: impl Iterator<Item = T>,
        key: impl Fn(T) -> usize + Copy,
    ) -> Self {
        let mut items = Vec::new();
        // Compare contiguous integer identities instead of repeatedly
        // dereferencing interface wrappers. No second heap allocation.
        let mut keys = [0usize; LINEAR_LIMIT];
        for item in input.by_ref() {
            let id = key(item);
            if !keys[..items.len()].contains(&id) {
                keys[items.len()] = id;
                items.push(item);
                if items.len() == LINEAR_LIMIT {
                    break;
                }
            }
        }
        let Some(first) = input.next() else {
            return Self { items, seen: None };
        };
        let mut seen = HashSet::with_capacity_and_hasher(2 * LINEAR_LIMIT, Default::default());
        seen.extend(keys);
        for item in std::iter::once(first).chain(input) {
            if seen.insert(key(item)) {
                items.push(item);
            }
        }
        Self {
            items,
            seen: Some(seen),
        }
    }
    #[inline]
    pub(super) fn contains(&self, id: usize, key: impl Fn(T) -> usize) -> bool {
        match &self.seen {
            Some(seen) => seen.contains(&id),
            None => self.items.iter().any(|&item| key(item) == id),
        }
    }
    pub(super) fn items(&self) -> &[T] {
        &self.items
    }
}

/// Merge only consecutive commands with the same resource and contiguous
/// offsets on BOTH sides. No reordering, widening, or cross-level merges.
pub(super) fn adjacent<T: Copy>(
    regions: &[(T, u64, u64, u64)],
    same: impl Fn(T, T) -> bool,
    mut emit: impl FnMut((T, u64, u64, u64)),
) {
    let Some((&first, rest)) = regions.split_first() else {
        return;
    };
    let mut current = first;
    for &next in rest {
        if current.3 != 0
            && next.3 != 0
            && same(current.0, next.0)
            && current.1.checked_add(current.3) == Some(next.1)
            && current.2.checked_add(current.3) == Some(next.2)
            && let Some(total) = current.3.checked_add(next.3)
            && current.1.checked_add(total).is_some()
            && current.2.checked_add(total).is_some()
        {
            current.3 = total;
        } else {
            emit(current);
            current = next;
        }
    }
    emit(current);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stable_identity_set_preserves_first_occurrence() {
        let mut seed = 11u64;
        for unique in [1, 4, 12, 16, 63, 64, 65, 128, 512, 4096] {
            let input: Vec<_> = (0..12288)
                .map(|i| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((seed >> 32) as usize % unique, i)
                })
                .collect();
            let actual = Unique::collect(input.iter().copied(), |v| v.0);
            let mut expected = Vec::new();
            for entry in input {
                if !expected.iter().any(|&(k, _)| k == entry.0) {
                    expected.push(entry);
                }
            }
            assert_eq!(actual.items(), expected);
            for k in 0..=unique {
                assert_eq!(
                    actual.contains(k, |v| v.0),
                    expected.iter().any(|&(i, _)| i == k)
                );
            }
        }
    }

    #[test]
    fn adjacent_only_merges_exact_contiguous_regions() {
        let input = [
            (1, 0, 0, 256),
            (1, 256, 256, 256),
            (1, 512, 512, 128),
            (1, 640, 768, 128),  // gap on the staging side
            (1, 900, 896, 128),  // gap on the resource side
            (2, 1028, 1024, 64), // another resource
            (2, 1092, 1088, 32),
            (2, 1100, 1120, 8), // overlapping destination
            (2, 1108, 1128, 0),
            (2, 1108, 1128, 16),
        ];
        let mut out = Vec::new();
        adjacent(&input, |a, b| a == b, |r| out.push(r));
        assert_eq!(
            out,
            [
                (1, 0, 0, 640),
                (1, 640, 768, 128),
                (1, 900, 896, 128),
                (2, 1028, 1024, 96),
                (2, 1100, 1120, 8),
                (2, 1108, 1128, 0),
                (2, 1108, 1128, 16)
            ]
        );
        let mut overflow = Vec::new();
        adjacent(
            &[(1, u64::MAX - 4, 0, 4), (1, u64::MAX, 4, 1)],
            |a, b| a == b,
            |r| overflow.push(r),
        );
        assert_eq!(overflow.len(), 2);
    }

    #[test]
    fn merging_preserves_every_read_and_write_byte_in_original_order() {
        let mut seed = 31u64;
        for _ in 0..64 {
            let mut input = Vec::new();
            let (mut resource, mut offset, mut staging) = (1usize, 0u64, 0u64);
            for _ in 0..1024 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let len = 1 + (seed >> 32) % 23;
                input.push((resource, offset, staging, len));
                offset += len;
                staging += len;
                match seed % 5 {
                    1 => offset += 3,
                    2 => staging += 7,
                    3 => resource = 3 - resource,
                    _ => {}
                }
            }
            let mut out = Vec::new();
            adjacent(&input, |a, b| a == b, |r| out.push(r));
            let bytes = |regions: Vec<(usize, u64, u64, u64)>| {
                regions
                    .into_iter()
                    .flat_map(|(id, a, b, n)| (0..n).map(move |i| (id, a + i, b + i)))
                    .collect::<Vec<_>>()
            };
            assert_eq!(bytes(out), bytes(input));
        }
    }
}
