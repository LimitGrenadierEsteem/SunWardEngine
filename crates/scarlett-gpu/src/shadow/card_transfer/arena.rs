//! CPU input journal for private GPU-owned address arenas.
//! One local DEFAULT allocation owns shader data. The only retained CPU
//! bytes are the last observed input for *live* guest pages: comparisons
//! must not overwrite GPU results in words the CPU has not changed.
//! Upload captures own exactly the changed spans until send::take moves
//! them into a submission-owned UPLOAD. No dense title reservation,
//! second CPU reference, permanent staging, or readback of arena data.
use std::collections::{BTreeMap, BTreeSet};

const PAGE: usize = 64 << 10;
type Span = (usize, usize);

// Only modified 256-byte blocks have a pending delta. The last
// captured input remains authoritative for detecting a CPU write that
// is reverted before submission. A forced repopulation is independent.
struct Delta {
    words: [u32; 64],
    changed: u64,
    forced: u64,
}
impl Default for Delta {
    fn default() -> Self {
        Self { words: [0; 64], changed: 0, forced: 0 }
    }
}
struct Page {
    input: Box<[u8]>,
    deltas: BTreeMap<usize, Delta>,
    initialize: bool,
}
impl Page {
    fn update(&mut self, from: usize, input: &[u8], force: bool) -> usize {
        let mut changed = 0;
        for (i, word) in input.chunks_exact(4).enumerate() {
            let at = from + 4 * i;
            let block = at / 256;
            let lane = at % 256 / 4;
            let bit = 1u64 << lane;
            let baseline = u32::from_le_bytes(self.input[at..at+4].try_into().unwrap());
            let wanted = u32::from_le_bytes(word.try_into().unwrap());
            let previous = self.deltas.get(&block)
                .filter(|d| d.changed & bit != 0).map_or(baseline, |d| d.words[lane]);
            if previous != wanted || force { changed += 4; }
            if previous == wanted && !force { continue; }
            let delta = self.deltas.entry(block).or_default();
            if wanted != baseline {
                delta.words[lane] = wanted;
                delta.changed |= bit;
            } else {
                delta.changed &= !bit;
            }
            if force { delta.forced |= bit; }
            if delta.changed | delta.forced == 0 { self.deltas.remove(&block); }
        }
        changed
    }

    fn capture(&mut self) -> Vec<Span> {
        let mut ranges = Vec::new();
        for (block, delta) in std::mem::take(&mut self.deltas) {
            let base = block * 256;
            let mut changed = delta.changed;
            while changed != 0 {
                let lane = changed.trailing_zeros() as usize;
                changed &= changed - 1;
                let at = base + lane * 4;
                self.input[at..at+4].copy_from_slice(&delta.words[lane].to_le_bytes());
            }
            let mut mask = delta.changed | delta.forced;
            while mask != 0 {
                let first = mask.trailing_zeros() as usize;
                let n = (mask >> first).trailing_ones() as usize;
                ranges.push((base + 4 * first, base + 4 * (first + n)));
                if first + n == 64 { break; }
                mask &= u64::MAX << (first + n);
            }
        }
        if std::mem::take(&mut self.initialize) { vec![(0, PAGE)] }
        else { joined(ranges) }
    }
}
struct Payload {
    start: usize,
    bytes: Box<[u8]>,
}
impl Payload {
    fn end(&self) -> usize { self.start + self.bytes.len() }
}

pub(in crate::shadow) struct Arena {
    bytes: usize,
    pages: BTreeMap<usize, Page>,
    pending: BTreeSet<usize>,
    captured: BTreeMap<usize, Vec<Payload>>,
}

fn joined(mut spans: Vec<Span>) -> Vec<Span> {
    spans.sort_unstable();
    let mut out: Vec<Span> = Vec::with_capacity(spans.len());
    for (from, to) in spans {
        if let Some(last) = out.last_mut()
            && last.1 >= from
        {
            last.1 = last.1.max(to);
        } else {
            out.push((from, to));
        }
    }
    out
}

impl Arena {
    pub(in crate::shadow) fn new(bytes: usize) -> Option<Self> {
        (bytes != 0 && bytes.is_multiple_of(PAGE)).then(|| Self {
            bytes, pages: BTreeMap::new(), pending: BTreeSet::new(),
            captured: BTreeMap::new(),
        })
    }

    /// The caller has acquired a physical page from PageEpochs, and read
    /// the complete new CPU input successfully. Never reuse the old input
    /// of an arena slot or publish a partially initialized page.
    pub(in crate::shadow) fn insert(&mut self, at: usize, input: Vec<u8>) -> Option<()> {
        if !at.is_multiple_of(PAGE) || input.len() != PAGE
            || at.checked_add(PAGE)? > self.bytes || self.pages.contains_key(&at)
        { return None; }
        self.pages.insert(at, Page {
            input: input.into_boxed_slice(), deltas: BTreeMap::new(), initialize: true,
        });
        self.pending.insert(at);
        Some(())
    }

    /// Update only CPU-changed words, or explicitly repopulate the
    /// requested range (packed structures are streamed again unchanged).
    /// The caller has exclusive CPU input access under the memory lock.
    pub(in crate::shadow) fn update(&mut self, at: usize, input: &[u8], force: bool) -> Option<usize> {
        if !at.is_multiple_of(4) || input.is_empty() || !input.len().is_multiple_of(4)
            || at.checked_add(input.len())? > self.bytes
        { return None; }
        let base = at / PAGE * PAGE;
        let from = at - base;
        let end = from.checked_add(input.len())?;
        if end > PAGE { return None; }
        let page = self.pages.get_mut(&base)?;
        let changed = page.update(from, input, force);
        if page.initialize || !page.deltas.is_empty() {
            self.pending.insert(base);
        } else {
            self.pending.remove(&base);
        }
        Some(changed)
    }

    /// The old page can be discarded only when its recording and GPU
    /// epochs have retired. Any capture already owned by a submission
    /// remains immutable until that submission has taken its UPLOAD.
    pub(in crate::shadow) fn release(&mut self, at: usize) -> Option<()> {
        self.pages.remove(&at)?;
        self.pending.remove(&at);
        Some(())
    }

    /// Capture at the same deferred submission frontier as the directory.
    /// If several deferred lists are prepared together, merge their
    /// spans. Later recording writes remain pending, never alter captured
    /// bytes. Only the captured payload (not live input) is sent.
    pub(in crate::shadow) fn capture(&mut self) -> Vec<Span> {
        let mut ranges = Vec::new();
        for base in std::mem::take(&mut self.pending) {
            let page = self.pages.get_mut(&base).expect("pending arena page");
            let mut spans = page.capture();
            ranges.extend(spans.iter().map(|&(a, b)| (base + a, base + b)));
            if let Some(old) = self.captured.remove(&base) {
                spans.extend(old.iter().map(|p| (p.start, p.end())));
                spans = joined(spans);
            }
            let payloads = spans.into_iter().map(|(a, b)| Payload {
                start: a, bytes: page.input[a..b].to_vec().into_boxed_slice(),
            }).collect();
            self.captured.insert(base, payloads);
        }
        ranges
    }

    /// Read exactly the captured bytes, even if a joined upload crosses
    /// page boundaries. A missing span is an error, not zero padding.
    pub(in crate::shadow) fn copy(&self, mut at: usize, dst: &mut [u8]) -> Option<()> {
        if at.checked_add(dst.len())? > self.bytes { return None; }
        let mut done = 0;
        while done < dst.len() {
            let base = at / PAGE * PAGE;
            let within = at - base;
            let spans = self.captured.get(&base)?;
            let p = spans.get(spans.partition_point(|p| p.end() <= within))?;
            if within < p.start { return None; }
            let n = (p.end() - within).min(dst.len() - done);
            let start = within - p.start;
            dst[done..done+n].copy_from_slice(&p.bytes[start..start+n]);
            at += n;
            done += n;
        }
        Some(())
    }

    pub(in crate::shadow) fn word(&self, at: usize) -> Option<u32> {
        if !at.is_multiple_of(4) { return None; }
        let mut bytes = [0; 4];
        self.copy(at, &mut bytes)?;
        Some(u32::from_le_bytes(bytes))
    }

    pub(in crate::shadow) fn finish(&mut self) { self.captured.clear(); }

    #[cfg(test)]
    fn input_bytes(&self) -> usize { self.pages.len() * PAGE }
    #[cfg(test)]
    fn captured_bytes(&self) -> usize {
        self.captured.values().flatten().map(|p| p.bytes.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_live_pages_and_exact_dirty_payload_are_retained() {
        let mut a = Arena::new(64 << 20).unwrap();
        assert_eq!(a.input_bytes(), 0);
        a.insert(3 * PAGE, vec![7; PAGE]).unwrap();
        assert_eq!(a.input_bytes(), PAGE);
        assert_eq!(a.capture(), [(3 * PAGE, 4 * PAGE)]);
        assert_eq!(a.captured_bytes(), PAGE);
        a.finish();
        assert_eq!(a.captured_bytes(), 0);
        assert_eq!(a.update(3 * PAGE + 4, &[8; 4], false), Some(4));
        assert_eq!(a.update(3 * PAGE + 12, &[9; 4], false), Some(4));
        assert_eq!(a.capture(), [(3 * PAGE + 4, 3 * PAGE + 8), (3 * PAGE + 12, 3 * PAGE + 16)]);
        assert_eq!(a.captured_bytes(), 8);
        assert_eq!(a.word(3 * PAGE + 4), Some(0x08080808));
        assert_eq!(a.word(3 * PAGE + 8), None);
        a.finish();
        a.release(3 * PAGE).unwrap();
        assert_eq!(a.input_bytes(), 0);
        assert!(a.capture().is_empty());
    }
    #[test]
    fn reverted_cpu_input_does_not_overwrite_independent_gpu_data() {
        let mut a = Arena::new(PAGE).unwrap();
        a.insert(0, vec![7; PAGE]).unwrap();
        a.capture(); a.finish();
        a.update(4, &[8; 4], false).unwrap();
        a.update(4, &[7; 4], false).unwrap();
        assert!(a.capture().is_empty());
        // Explicit repopulation still wins, even if a later CPU update
        // returns to the preceding input.
        a.update(4, &[8; 4], true).unwrap();
        a.update(4, &[7; 4], false).unwrap();
        assert_eq!(a.capture(), [(4, 8)]);
        assert_eq!(a.word(4), Some(0x07070707));
    }
    #[test]
    fn captured_upload_is_immutable_and_later_capture_merges_exact_spans() {
        let mut a = Arena::new(PAGE).unwrap();
        a.insert(0, vec![1; PAGE]).unwrap();
        a.capture(); a.finish();
        a.update(4, &[2; 4], false).unwrap();
        assert_eq!(a.capture(), [(4, 8)]);
        a.update(4, &[3; 4], false).unwrap();
        a.update(8, &[4; 4], false).unwrap();
        assert_eq!(a.word(4), Some(0x02020202));
        assert_eq!(a.word(8), None);
        assert_eq!(a.capture(), [(4, 12)]);
        assert_eq!(a.word(4), Some(0x03030303));
        assert_eq!(a.word(8), Some(0x04040404));
        assert_eq!(a.captured_bytes(), 8);
        a.finish();
        assert!(a.capture().is_empty());
    }
    #[test]
    fn retiring_a_page_does_not_mutate_a_captured_upload_and_reuse_is_full() {
        let mut a = Arena::new(2 * PAGE).unwrap();
        a.insert(0, vec![1; PAGE]).unwrap();
        a.capture();
        a.release(0).unwrap();
        assert_eq!(a.input_bytes(), 0);
        assert_eq!(a.word(0), Some(0x01010101));
        a.insert(0, vec![3; PAGE]).unwrap();
        assert_eq!(a.word(0), Some(0x01010101));
        assert_eq!(a.capture(), [(0, PAGE)]);
        assert_eq!(a.word(0), Some(0x03030303));
        a.finish();
        a.update(4, &[5; 4], false).unwrap();
        a.release(0).unwrap();
        assert!(a.capture().is_empty());
    }
    #[test]
    fn forced_packed_range_preserves_other_gpu_words() {
        let mut a = Arena::new(PAGE).unwrap();
        a.insert(0, vec![6; PAGE]).unwrap();
        a.capture(); a.finish();
        assert_eq!(a.update(16, &[6; 12], false), Some(0));
        assert_eq!(a.update(16, &[6; 12], true), Some(12));
        assert_eq!(a.capture(), [(16, 28)]);
        let mut gpu = [0xAA; 64];
        a.copy(16, &mut gpu[16..28]).unwrap();
        assert_eq!(&gpu[..16], &[0xAA;16]);
        assert_eq!(&gpu[16..28], &[6;12]);
        assert_eq!(&gpu[28..], &[0xAA;36]);
    }
    #[test]
    fn joined_upload_crosses_pages_without_reading_missing_input() {
        let mut a = Arena::new(2 * PAGE).unwrap();
        a.insert(0, vec![1; PAGE]).unwrap();
        a.insert(PAGE, vec![2; PAGE]).unwrap();
        a.capture(); a.finish();
        a.update(PAGE - 4, &[3; 4], false).unwrap();
        a.update(PAGE, &[4; 4], false).unwrap();
        a.capture();
        let mut out = [0; 8];
        a.copy(PAGE - 4, &mut out).unwrap();
        assert_eq!(out, [3,3,3,3,4,4,4,4]);
        assert!(a.copy(PAGE - 8, &mut out).is_none());
        assert!(a.update(PAGE - 4, &[0; 8], false).is_none());
        assert!(a.update(1, &[0; 4], false).is_none());
        assert!(a.insert(0, vec![0; PAGE]).is_none());
        assert!(a.insert(2 * PAGE, vec![0; PAGE]).is_none());
    }
}
