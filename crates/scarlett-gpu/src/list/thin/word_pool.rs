//! Bounded reusable command-stream buffers. No GPU or worker dependencies.
use super::CHUNK;

const MAX_BUFFERS: usize = 1024;
const MAX_WORDS: usize = 16 * CHUNK;

pub(super) struct WordPool {
    words: Vec<Vec<u64>>,
}

impl WordPool {
    pub(super) const fn new() -> Self {
        Self { words: Vec::new() }
    }

    pub(super) fn take(&mut self) -> Vec<u64> {
        self.words
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(CHUNK + 256))
    }

    pub(super) fn recycle(&mut self, streams: impl IntoIterator<Item = Vec<u64>>) {
        for mut stream in streams {
            if self.words.len() < MAX_BUFFERS && stream.capacity() <= MAX_WORDS {
                stream.clear();
                self.words.push(stream);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recycling_preserves_lifo_capacity_and_bounds() {
        let mut p = WordPool::new();
        let a = vec![7u64; 32];
        let b = vec![9u64; 64];
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        let oversized = Vec::with_capacity(MAX_WORDS + 1);
        p.recycle([a, oversized, b]);
        assert_eq!(p.words.len(), 2);
        let b = p.take();
        let a = p.take();
        assert_eq!((a.as_ptr(), b.as_ptr()), (ap, bp));
        assert!(a.is_empty() && b.is_empty());
        p.recycle((0..MAX_BUFFERS + 1).map(|_| Vec::with_capacity(1)));
        assert_eq!(p.words.len(), MAX_BUFFERS);
        for _ in 0..MAX_BUFFERS {
            assert!(p.take().is_empty());
        }
        assert!(p.words.is_empty());
        assert!(p.take().capacity() >= CHUNK + 256);
    }
}

/// Append a byte payload as native words with zero padding to a word boundary.
pub(super) fn append_blob(words: &mut Vec<u64>, blob: &[u8]) {
    if blob.is_empty() {
        return;
    }
    let from = words.len();
    let added = blob.len().div_ceil(8);
    words.reserve(added);
    // SAFETY: reserve provides at least added words of unused capacity.
    // Copy the payload, initialize the trailing padding, and only then
    // expose those fully initialized u64 words through set_len.
    unsafe {
        let dst = words.as_mut_ptr().add(from).cast::<u8>();
        std::ptr::copy_nonoverlapping(blob.as_ptr(), dst, blob.len());
        dst.add(blob.len()).write_bytes(0, added * 8 - blob.len());
        words.set_len(from + added);
    }
}

#[cfg(test)]
#[test]
fn blobs_match_zero_filled_reference_for_all_tail_sizes() {
    for size in 0..=1025 {
        let bytes: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        let mut expect = vec![17u64, 23];
        let mut actual = expect.clone();
        let at = expect.len();
        expect.resize(at + bytes.len().div_ceil(8), 0);
        // SAFETY: the resized destination holds the full payload.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                expect.as_mut_ptr().add(at).cast(),
                bytes.len(),
            );
        }
        append_blob(&mut actual, &bytes);
        assert_eq!(actual, expect, "size={size}");
    }
}
