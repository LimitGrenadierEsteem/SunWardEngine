//! block set.
use super::*;

/// A set of blocks, a bit each: a fault, or a look at a range of thousands of
/// blocks, is a few words of it and no walk through a tree of every guarded
/// block there is. Of atomic words (renderer port #6): a thread holding
/// [`GUARDS`] shared changes the bits of the blocks it holds the claims of
/// ([`BUSY`]), while others read and change other blocks' bits of the same
/// words. Who holds the lock alone sees and changes them as before.
pub(super) struct Blocks(pub(super) Bits);

impl Blocks {
    /// The blocks of 4 GiB (a piece of [`Bits`]).
    #[cfg(test)]
    pub(super) const IN_PIECE: usize = Bits::WORDS * 64;

    pub(super) const fn new() -> Blocks {
        Blocks(Bits::new())
    }

    pub(super) fn word(&self, word: usize) -> u64 {
        self.0.word(word)
    }

    pub(super) fn contains(&self, block: usize) -> bool {
        self.word(block / 64) >> (block % 64) & 1 != 0
    }

    /// Whether it was not there.
    pub(super) fn insert(&self, block: usize) -> bool {
        self.0.set_was(block) == Some(false)
    }

    /// Whether it was there.
    pub(super) fn remove(&self, block: usize) -> bool {
        self.0.clear_was(block)
    }

    pub(super) fn insert_all(&self, blocks: std::ops::Range<usize>) {
        self.0.set_range(blocks.start, blocks.end);
    }

    /// Those of `range`, in order.
    pub(super) fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        // (Exclusive. No block's number is near the top.)
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => usize::MAX,
        }
        .max(first);
        self.0.set_in(first, last)
    }

    pub(super) fn len(&self) -> usize {
        self.0.count()
    }
}

/// Of the 64 blocks from `at` on, those in `[from, to)`, a bit each.
pub(super) fn in_word(at: usize, from: usize, to: usize) -> u64 {
    let low = from.saturating_sub(at).min(64);
    let high = to.saturating_sub(at).min(64);
    if low >= high {
        0
    } else {
        (u64::MAX >> (64 - (high - low))) << low
    }
}

/// The bits of a word that are set, by number.
pub(super) struct BitsOf(pub(super) u64);

impl Iterator for BitsOf {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let bit = (self.0 != 0).then(|| self.0.trailing_zeros() as usize)?;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}
