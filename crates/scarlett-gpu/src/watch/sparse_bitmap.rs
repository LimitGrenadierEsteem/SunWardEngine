//! sparse bitmap.
use super::*;

/// A bit per block of the address space, in pieces made when first needed
/// and never let go.
pub(super) struct Bits(pub(super) [std::sync::atomic::AtomicPtr<BitsPiece>; Bits::PIECES]);

/// The bits of 4 GiB.
pub(super) type BitsPiece = [std::sync::atomic::AtomicU64; Bits::WORDS];

impl Bits {
    pub(super) const WORDS: usize = 1 << 10;
    /// 128 TiB, what a process has.
    pub(super) const PIECES: usize = 1 << 15;

    pub(super) const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES])
    }

    pub(super) fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self
            .0
            .get(word / Bits::WORDS)?
            .load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    pub(super) fn set(&self, block: usize) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let Some(place) = self.0.get(word / Bits::WORDS) else {
            return;
        };
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> =
                Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place
                .compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire)
                .is_err()
            {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        if let Some(piece) = self.piece(word) {
            piece[word % Bits::WORDS].fetch_or(1 << (block % 64), SeqCst);
        }
    }

    /// Publish contiguous bits without one atomic RMW per block.
    pub(super) fn set_range(&self, first: usize, last: usize) {
        use std::sync::atomic::Ordering::SeqCst;
        let last = last.min(Self::PIECES * Self::WORDS * 64);
        if first >= last {
            return;
        }
        for word in first / 64..last.div_ceil(64) {
            let mask = in_word(word * 64, first, last);
            if self.piece(word).is_none() {
                self.set(word * 64 + mask.trailing_zeros() as usize);
            }
            if let Some(piece) = self.piece(word) {
                piece[word % Self::WORDS].fetch_or(mask, SeqCst);
            }
        }
    }

    /// Atomically acquire a mask only if every requested bit is free.
    /// None means the sparse word has never been allocated.
    pub(super) fn try_mask(&self, word: usize, mask: u64) -> Option<bool> {
        use std::sync::atomic::Ordering::SeqCst;
        let slot = &self.piece(word)?[word % Self::WORDS];
        let mut old = slot.load(SeqCst);
        for _ in 0..8 {
            if old & mask != 0 {
                return Some(false);
            }
            match slot.compare_exchange_weak(old, old | mask, SeqCst, SeqCst) {
                Ok(_) => return Some(true),
                Err(actual) => old = actual,
            }
        }
        // Bounded retry; caller can conservatively fall back.
        Some(false)
    }

    /// Sets it if it was not set: whether it was not.
    pub(super) fn try_set(&self, block: usize) -> bool {
        self.set_was(block) == Some(false)
    }

    /// Sets it; whether it was set before (`None`: out of the address space).
    pub(super) fn set_was(&self, block: usize) -> Option<bool> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let place = self.0.get(word / Bits::WORDS)?;
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> =
                Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place
                .compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire)
                .is_err()
            {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        let bit = 1 << (block % 64);
        self.piece(word)
            .map(|piece| piece[word % Bits::WORDS].fetch_or(bit, SeqCst) & bit != 0)
    }

    /// Whether it was set; it is not now.
    pub(super) fn clear_was(&self, block: usize) -> bool {
        let word = block / 64;
        let bit = 1 << (block % 64);
        self.piece(word).is_some_and(|piece| {
            piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit
                != 0
        })
    }

    /// Those set of `[first, last)`, in order (`last` at most the address
    /// space's end).
    pub(super) fn set_in(&self, first: usize, last: usize) -> impl Iterator<Item = usize> + '_ {
        let last = last.min(Bits::PIECES * Bits::WORDS * 64).max(first);
        let mut word = first / 64;
        let end = last.div_ceil(64);
        let mut bits = 0u64;
        std::iter::from_fn(move || {
            loop {
                if bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    return Some((word - 1) * 64 + bit);
                }
                if word >= end {
                    return None;
                }
                match self.piece(word) {
                    Some(piece) => {
                        bits = piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst)
                            & in_word(word * 64, first, last);
                        word += 1;
                    }
                    None => word = (word / Bits::WORDS + 1) * Bits::WORDS,
                }
            }
        })
    }

    /// How many are set.
    pub(super) fn count(&self) -> usize {
        self.0
            .iter()
            .filter_map(|p| {
                // SAFETY: null, or a piece made by `set`, which is never freed.
                unsafe { p.load(std::sync::atomic::Ordering::Acquire).as_ref() }
            })
            .map(|piece| {
                piece
                    .iter()
                    .map(|w| w.load(std::sync::atomic::Ordering::SeqCst).count_ones() as usize)
                    .sum::<usize>()
            })
            .sum()
    }

    /// Sixty-four of them.
    pub(super) fn word(&self, word: usize) -> u64 {
        self.piece(word).map_or(0, |piece| {
            piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst)
        })
    }

    /// Whether it was set, and is no more.
    pub(super) fn take(&self, block: usize) -> bool {
        self.any(block, block + 1) && {
            let (word, bit) = (block / 64, 1 << (block % 64));
            self.piece(word).is_some_and(|piece| {
                piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit
                    != 0
            })
        }
    }

    pub(super) fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            // Ahead of the protection's change, and seen by whoever the
            // writer tells of its write.
            piece[word % Bits::WORDS]
                .fetch_and(!(1 << (block % 64)), std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Caller owns every cleared bit; preserve neighboring claims.
    pub(super) fn clear_range(&self, first: usize, last: usize) {
        use std::sync::atomic::Ordering::SeqCst;
        if first >= last {
            return;
        }
        for word in first / 64..last.div_ceil(64) {
            if let Some(piece) = self.piece(word) {
                piece[word % Self::WORDS].fetch_and(!in_word(word * 64, first, last), SeqCst);
            }
        }
    }

    /// Whether a bit of `[first, last)` is set.
    pub(super) fn any(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst) & mask
                        != 0
                    {
                        return true;
                    }
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
        false
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    pub(super) fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::Acquire) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }
}

#[cfg(test)]
#[test]
fn range_or_preserves_disjoint_concurrent_bits() {
    static TEST: Bits = Bits::new();
    let boundary = Bits::WORDS * 64;
    let first = boundary - 70;
    std::thread::scope(|s| {
        s.spawn(|| TEST.set_range(first, boundary - 1));
        s.spawn(|| TEST.set_range(boundary - 1, boundary + 71));
        s.spawn(|| TEST.set(first - 2));
    });
    assert!(TEST.all(first, boundary + 71));
    assert!(TEST.any(first - 2, first - 1));
    assert!(!TEST.any(first - 1, first));
    assert!(!TEST.any(boundary + 71, boundary + 72));
    assert_eq!(TEST.set_in(first, boundary + 71).count(), 141);
}
