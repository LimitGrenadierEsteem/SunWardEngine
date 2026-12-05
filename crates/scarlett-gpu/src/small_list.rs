//! Common inline storage for small resource and command collections.

/// A small inline collection which spills to a vector only when necessary.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few {
            few: [T::default(); N],
            len: 0,
            many: Vec::new(),
        }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    pub(crate) fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                // Reserve for the existing inline elements and the new one
                // together, avoiding an immediate second growth.
                self.many.reserve(N.saturating_add(1));
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() {
            &self.few[..self.len]
        } else {
            &self.many
        }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() {
            &mut self.few[..self.len]
        } else {
            &mut self.many
        }
    }
}

/// Check identity uniqueness without heap allocation for a small batch.
/// Larger batches use a hash set rather than quadratic comparisons.
#[cfg(windows)]
pub(crate) fn distinct_ids(ids: impl IntoIterator<Item = usize>) -> bool {
    let mut small: Few<usize, 16> = Few::default();
    let mut ids = ids.into_iter();
    for id in ids.by_ref() {
        if small.contains(&id) {
            return false;
        }
        if small.len() == 16 {
            let capacity = 17 + ids.size_hint().0.min(4096);
            let mut seen = std::collections::HashSet::with_capacity(capacity);
            seen.extend(small.iter().copied());
            return seen.insert(id) && ids.all(|id| seen.insert(id));
        }
        small.push(id);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn inline_storage_spills_without_changing_order_or_mutation() {
        fn check<const N: usize>() {
            let mut f: Few<u32, N> = Few::default();
            let mut reference = Vec::new();
            for i in 0..96 {
                f.push(i);
                reference.push(i);
                f[0] += 1;
                reference[0] += 1;
                assert_eq!(&*f, reference);
                if reference.len() <= N {
                    assert!(f.many.is_empty());
                }
            }
        }
        check::<0>();
        check::<1>();
        check::<4>();
        check::<16>();
    }
    #[cfg(windows)]
    #[test]
    fn distinct_ids_matches_hash_set() {
        for n in [0, 1, 2, 8, 16, 17, 32, 128, 4096] {
            let ids: Vec<_> = (0..n).collect();
            assert!(distinct_ids(ids.iter().copied()));
            for repeat in [0, n / 2, n.saturating_sub(1)] {
                if n > 0 {
                    assert!(!distinct_ids(ids.iter().copied().chain([repeat])));
                }
            }
        }
    }
}
