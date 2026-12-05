//! Reusable descriptor scan buffers and identity-based range aggregation.
use std::sync::{Arc, Mutex};

pub(super) const CHUNK_SIZE: usize = 256;
// Keep common incremental passes warm, but do not retain all transient
// buffers after a full scan of a million-entry descriptor namespace.
const KEEP_CHUNKS: usize = 128;

pub(super) struct ScanScratch<T> {
    chunks: Vec<Mutex<Vec<T>>>,
}
impl<T> Default for ScanScratch<T> {
    fn default() -> Self {
        Self { chunks: Vec::new() }
    }
}
impl<T> ScanScratch<T> {
    pub(super) fn prepare(&mut self, count: usize) -> &[Mutex<Vec<T>>] {
        if self.chunks.len() < count {
            self.chunks.resize_with(count, || Mutex::new(Vec::new()));
        }
        // An earlier unwound scan may have left temporary resource owners.
        // Never allow them to enter the next pass.
        for chunk in &mut self.chunks[..count] {
            chunk.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
        }
        &self.chunks[..count]
    }
    pub(super) fn consume(&mut self, slots: &[u32], mut visit: impl FnMut(u32, T)) {
        for (chunk, part) in self.chunks.iter_mut().zip(slots.chunks(CHUNK_SIZE)) {
            let values = chunk.get_mut().unwrap_or_else(|e| e.into_inner());
            assert_eq!(values.len(), part.len(), "incomplete descriptor scan");
            for (&slot, value) in part.iter().zip(values.drain(..)) {
                visit(slot, value);
            }
        }
        self.chunks.truncate(KEEP_CHUNKS);
    }
}

/// Aggregate every descriptor range, including aliases, by allocation identity.
/// The caller drains this map after use, preserving only its buckets.
pub(super) fn merge_spans<'a, T: 'a, S: std::hash::BuildHasher>(
    spans: &mut std::collections::HashMap<usize, (Arc<T>, u64, u64), S>,
    ranges: impl Iterator<Item = &'a (Arc<T>, u64, u64)>,
) -> u32 {
    debug_assert!(spans.is_empty());
    let mut views = 0;
    for (copy, from, to) in ranges {
        views += 1;
        let key = Arc::as_ptr(copy) as usize;
        let span = spans
            .entry(key)
            .or_insert_with(|| (copy.clone(), *from, *to));
        span.1 = span.1.min(*from);
        span.2 = span.2.max(*to);
    }
    views
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scratch_reuses_chunks_and_drains_resource_owners() {
        let mut scan = ScanScratch::default();
        let owner = Arc::new(());
        let slots: Vec<_> = (0..701).map(|i| i * 7).collect();
        let mut ptrs = Vec::new();
        for pass in 0..3 {
            let chunks = scan.prepare(slots.len().div_ceil(CHUNK_SIZE));
            for (chunk, part) in chunks.iter().zip(slots.chunks(CHUNK_SIZE)) {
                let mut out = chunk.lock().unwrap();
                out.extend(part.iter().map(|&i| (i, owner.clone())));
            }
            if pass == 0 {
                ptrs = chunks
                    .iter()
                    .map(|c| c.lock().unwrap().as_ptr() as usize)
                    .collect();
            } else {
                assert!(
                    chunks
                        .iter()
                        .zip(&ptrs)
                        .all(|(c, p)| c.lock().unwrap().as_ptr() as usize == *p)
                );
            }
            let mut observed = Vec::new();
            scan.consume(&slots, |slot, (value, _)| {
                assert_eq!(slot, value);
                observed.push(slot);
            });
            assert_eq!(observed, slots);
            assert_eq!(Arc::strong_count(&owner), 1);
        }
        let count = KEEP_CHUNKS + 3;
        let slots: Vec<u32> = (0..count * CHUNK_SIZE).map(|i| i as u32).collect();
        for chunk in scan.prepare(count) {
            chunk
                .lock()
                .unwrap()
                .resize_with(CHUNK_SIZE, || (0, owner.clone()));
        }
        scan.consume(&slots, |_, _| {});
        assert_eq!(scan.chunks.len(), KEEP_CHUNKS);
        assert_eq!(Arc::strong_count(&owner), 1);
    }
    #[test]
    fn merged_spans_match_reference_and_keep_allocation_without_owners() {
        use std::collections::HashMap;
        let copies: Vec<_> = (0..128).map(Arc::new).collect();
        let mut spans = HashMap::new();
        let mut seed = 17u64;
        for n in [8192, 0, 1, 16, 128, 4096, 0] {
            let ranges: Vec<_> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let from = seed % 8192;
                    (
                        copies[(seed >> 32) as usize % copies.len()].clone(),
                        from,
                        from + 64,
                    )
                })
                .collect();
            let mut expected = HashMap::new();
            for (copy, from, to) in &ranges {
                let span = expected
                    .entry(Arc::as_ptr(copy) as usize)
                    .or_insert((*from, *to));
                span.0 = span.0.min(*from);
                span.1 = span.1.max(*to);
            }
            assert_eq!(merge_spans(&mut spans, ranges.iter()), n);
            let capacity = spans.capacity();
            let actual: HashMap<_, _> = spans
                .drain()
                .map(|(key, (_, from, to))| (key, (from, to)))
                .collect();
            assert_eq!(actual, expected);
            assert_eq!(spans.capacity(), capacity);
            drop(ranges);
            assert!(copies.iter().all(|c| Arc::strong_count(c) == 1));
        }
    }
}
