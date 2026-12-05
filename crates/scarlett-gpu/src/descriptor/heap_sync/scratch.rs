//! Bounded reusable per-heap scan buffers.
use std::sync::Mutex;

const KEEP_CHUNKS: usize = 16;
const KEEP_SLOTS: usize = 65536;

#[derive(Default)]
pub(in crate::descriptor) struct Scratch {
    pub(super) parts: Vec<(usize, usize)>,
    pub(super) found: Vec<Mutex<ScanPart>>,
    pub(super) make: Vec<u32>,
}
impl Scratch {
    pub(super) fn trim(&mut self) {
        self.found.truncate(KEEP_CHUNKS);
        if self.parts.capacity() > KEEP_SLOTS {
            self.parts = Vec::new();
        }
        if self.make.capacity() > KEEP_SLOTS {
            self.make = Vec::new();
        }
    }
}

#[derive(Default)]
pub(super) struct ScanPart {
    pub(super) out: SyncPart,
    pub(super) page_bytes: Vec<u8>,
    pub(super) changed: Vec<u32>,
}
impl ScanPart {
    pub(super) fn reset(&mut self) {
        let make = std::mem::take(&mut self.out.make);
        let wait = std::mem::take(&mut self.out.wait);
        self.out = SyncPart {
            make,
            wait,
            ..Default::default()
        };
        self.out.make.clear();
        self.out.wait.clear();
        self.changed.clear();
    }
}

/// What a thread found on its pages of a heap, for [`sync_heaps`].
#[derive(Default)]
pub(super) struct SyncPart {
    pub(super) pages: u64,
    pub(super) views: u64,
    pub(super) bytes: u64,
    pub(super) looked: u64,
    pub(super) tabled: u64,
    pub(super) nothing: u64,
    pub(super) make: Vec<u32>,
    pub(super) wait: Vec<u32>,
    pub(super) kinds: [u64; 5],
}

pub(super) fn split_pages(
    parts: &mut Vec<(usize, usize)>,
    ranges: impl IntoIterator<Item = (usize, usize)>,
    page_size: usize,
) {
    debug_assert!(page_size.is_power_of_two());
    for (from, to) in ranges {
        let mut page = from & !(page_size - 1);
        while page < to {
            let end = page.saturating_add(page_size);
            parts.push((page.max(from), end.min(to)));
            page = end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn splits_and_reuses_without_reordering() {
        let mut out = Vec::with_capacity(64);
        let ptr = out.as_ptr();
        for _ in 0..3 {
            out.clear();
            split_pages(&mut out, [(3, 9), (16, 19), (31, 48)], 8);
            assert_eq!(
                out,
                [(3, 8), (8, 9), (16, 19), (31, 32), (32, 40), (40, 48)]
            );
            assert_eq!(out.as_ptr(), ptr);
        }
    }
    #[test]
    fn scan_reset_retains_allocations_not_previous_results() {
        let mut s = ScanPart::default();
        s.page_bytes.resize(65536, 1);
        s.changed.extend(0..300);
        s.out.make.extend(0..200);
        s.out.wait.extend(0..100);
        s.out.looked = 77;
        s.out.kinds = [9; 5];
        let capacities = [
            s.page_bytes.capacity(),
            s.changed.capacity(),
            s.out.make.capacity(),
            s.out.wait.capacity(),
        ];
        s.reset();
        assert_eq!(s.out.looked, 0);
        assert_eq!(s.out.kinds, [0; 5]);
        assert!(s.changed.is_empty() && s.out.make.is_empty() && s.out.wait.is_empty());
        assert_eq!(
            capacities,
            [
                s.page_bytes.capacity(),
                s.changed.capacity(),
                s.out.make.capacity(),
                s.out.wait.capacity()
            ]
        );
    }
}
