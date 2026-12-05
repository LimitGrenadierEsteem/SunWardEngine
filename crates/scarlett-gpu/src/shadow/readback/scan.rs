//! Exact readback comparison on title-memory piece boundaries.
use super::*;

impl Shadow {
    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    pub(in crate::shadow) fn differing(
        &self,
        from: usize,
        to: usize,
        before: &[u8],
    ) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| {
            // SAFETY: caller holds the snapshot; all worker ranges lie
            // inside the live mapping and the borrowed snapshot slice.
            unsafe { scan_pieces(data, start, a, b, before, from) }
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            (at - (start + at) % PIECE).max(from)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }
}

/// The compared snapshot starts at offset before_from; results are offsets
/// in the Shadow. Both callers hold the referenced allocations live.
/// SAFETY: data+a..data+b and the matching snapshot subrange must be
/// readable, and protected by the caller's existing scan contract.
pub(in crate::shadow) unsafe fn scan_pieces(
    data: usize,
    start: usize,
    a: usize,
    b: usize,
    before: &[u8],
    before_from: usize,
) -> Vec<(usize, usize)> {
    let mut found = Vec::new();
    // SAFETY: inherited from this function's scan contract.
    unsafe {
        visit_pieces(data, start, a, b, before, before_from, |piece| {
            found.push(piece)
        });
    }
    found
}

pub(in crate::shadow) unsafe fn visit_pieces(
    data: usize,
    start: usize,
    a: usize,
    b: usize,
    before: &[u8],
    before_from: usize,
    mut visit: impl FnMut((usize, usize)),
) {
    let mut at = a;
    while at < b {
        let n = (PIECE - (start + at) % PIECE).min(b - at);
        let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
        if host != &before[at - before_from..at - before_from + n] {
            visit((at, n));
        }
        at += n;
    }
}

#[cfg(test)]
#[test]
fn scan_cuts_partial_and_unaligned_pieces_exactly() {
    let start = 0x123456usize;
    let n = 7 * PIECE + 13;
    let old = vec![7u8; n];
    let mut now = old.clone();
    let from = 9;
    let to = n - 5;
    for at in [0, from, PIECE, 2 * PIECE + 19, to - 1, to] {
        now[at] = 8;
    }
    let actual =
        unsafe { scan_pieces(now.as_ptr() as usize, start, from, to, &old[from..to], from) };
    let mut expected = Vec::new();
    let mut a = from;
    while a < to {
        let b = (a + PIECE - (start + a) % PIECE).min(to);
        if now[a..b] != old[a..b] {
            expected.push((a, b - a));
        }
        a = b;
    }
    assert_eq!(actual, expected);
}
