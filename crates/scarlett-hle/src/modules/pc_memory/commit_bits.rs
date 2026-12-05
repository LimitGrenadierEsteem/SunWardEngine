//! Word-at-a-time commitment bookkeeping. Bits only grow after successful
//! host commits; concurrent publications merge via atomic OR.
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

fn masks(pages: Range<usize>) -> impl Iterator<Item = (usize, u64)> {
    let first = pages.start / 64;
    let end_word = if pages.start < pages.end { (pages.end - 1) / 64 + 1 } else { first };
    (first..end_word).map(move |word| {
        let base = word * 64;
        let lo = pages.start.saturating_sub(base);
        let hi = (pages.end - base).min(64);
        (word, (u64::MAX << lo) & (u64::MAX >> (64 - hi)))
    })
}

pub(super) fn contains(bits: &[AtomicU64], pages: Range<usize>) -> bool {
    masks(pages).all(|(word, mask)| bits[word].load(Ordering::Acquire) & mask == mask)
}

/// Returns the number of pages that became committed for the first time.
pub(super) fn mark(bits: &[AtomicU64], pages: Range<usize>) -> usize {
    masks(pages).map(|(word, mask)| {
        let old = bits[word].fetch_or(mask, Ordering::AcqRel);
        (mask & !old).count_ones() as usize
    }).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn word_masks_match_per_page_reference_at_all_boundaries() {
        for start in 0..=192 {
            for end in start..=192 {
                let mut expected = [0u64; 3];
                for page in start..end { expected[page / 64] |= 1 << (page % 64); }
                let mut actual = [0u64; 3];
                for (word, mask) in masks(start..end) { actual[word] |= mask; }
                assert_eq!(actual, expected, "{start}..{end}");
            }
        }
    }
    #[test]
    fn concurrent_publications_merge_without_marking_other_pages() {
        let bits = [const { AtomicU64::new(0) }; 4];
        std::thread::scope(|s| {
            let a = s.spawn(|| mark(&bits, 3..97));
            let b = s.spawn(|| mark(&bits, 64..135));
            let c = s.spawn(|| mark(&bits, 131..192));
            assert_eq!(a.join().unwrap() + b.join().unwrap() + c.join().unwrap(), 189);
        });
        assert!(contains(&bits, 3..192));
        assert!(contains(&bits, 64..64));
        assert!(!contains(&bits, 2..192));
        assert!(!contains(&bits, 3..193));
        assert_eq!(bits[3].load(Ordering::Acquire), 0);
    }
}
