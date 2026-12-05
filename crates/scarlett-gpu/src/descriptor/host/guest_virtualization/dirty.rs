//! Compact ordered pending-node set. Peek/commit permits retry on failure.
pub(super) struct DirtyNodes {
    bits: Vec<u64>,
    len: usize,
    first_word: usize,
    pending: usize,
}
impl DirtyNodes {
    pub(super) fn all(len: usize) -> Self {
        let mut bits = vec![u64::MAX; len.div_ceil(64)];
        if len % 64 != 0 {
            *bits.last_mut().unwrap() = (1u64 << (len % 64)) - 1;
        }
        Self {
            bits,
            len,
            first_word: 0,
            pending: len,
        }
    }
    pub(super) fn mark(&mut self, index: usize) {
        assert!(index < self.len);
        let word = index / 64;
        let bit = 1u64 << (index % 64);
        if self.bits[word] & bit == 0 {
            self.bits[word] |= bit;
            self.first_word = if self.pending == 0 {
                word
            } else {
                self.first_word.min(word)
            };
            self.pending += 1;
        }
    }
    pub(super) fn first(&mut self) -> Option<usize> {
        if self.pending == 0 {
            return None;
        }
        while let Some(&bits) = self.bits.get(self.first_word) {
            if bits != 0 {
                return Some(self.first_word * 64 + bits.trailing_zeros() as usize);
            }
            self.first_word += 1;
        }
        None
    }
    pub(super) fn clear(&mut self, index: usize) {
        assert!(index < self.len);
        let bits = &mut self.bits[index / 64];
        let bit = 1u64 << (index % 64);
        if *bits & bit != 0 {
            *bits &= !bit;
            self.pending -= 1;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    #[test]
    fn ordered_dirty_nodes_match_reference_through_retries_and_rewrites() {
        for n in [0, 1, 63, 64, 65, 257, 4865, 15626] {
            let mut d = DirtyNodes::all(n);
            for i in 0..n {
                assert_eq!(d.first(), Some(i));
                assert_eq!(d.first(), Some(i));
                d.clear(i);
            }
            assert_eq!(d.first(), None);
            if n == 0 {
                continue;
            }
            let mut expected = BTreeSet::new();
            let mut seed = 17u64;
            for step in 0..20000 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let index = (seed >> 32) as usize % n;
                if step % 3 != 0 {
                    d.mark(index);
                    d.mark(index);
                    expected.insert(index);
                } else if let Some(i) = d.first() {
                    assert!(expected.remove(&i));
                    d.clear(i);
                    d.clear(i);
                }
                assert_eq!(d.pending, expected.len());
                assert_eq!(d.first(), expected.first().copied());
            }
            while let Some(i) = expected.pop_first() {
                assert_eq!(d.first(), Some(i));
                d.clear(i);
            }
            assert_eq!(d.first(), None);
        }
    }
}
