//! CPU-owned, shader-read-only address directory.
//! Only nonzero entries and unsent changes live in RAM. The GPU DEFAULT
//! buffer is the sole shader-visible owner. Captures contain changed
//! entries, not a byte-for-byte reference image of the entire resource.
use std::collections::BTreeMap;

pub(in crate::shadow) struct Directory {
    bytes: usize,
    entries: BTreeMap<usize, [u32; 2]>,
    pending: BTreeMap<usize, [u32; 2]>,
    captured: BTreeMap<usize, [u32; 2]>,
    initialized: bool,
    full_capture: bool,
}
impl Directory {
    pub(in crate::shadow) fn new(bytes: usize) -> Option<Self> {
        (bytes != 0 && bytes.is_multiple_of(8)).then(|| Self {
            bytes, entries: BTreeMap::new(), pending: BTreeMap::new(),
            captured: BTreeMap::new(), initialized: false, full_capture: false,
        })
    }

    pub(in crate::shadow) fn entry(&self, index: usize) -> Option<[u32; 2]> {
        (index < self.bytes / 8).then(|| self.entries.get(&index).copied().unwrap_or([0; 2]))
    }

    pub(in crate::shadow) fn set(&mut self, index: usize, words: [u32; 2]) -> Option<bool> {
        if self.entry(index)? == words {
            return Some(false);
        }
        if words == [0; 2] {
            self.entries.remove(&index);
        } else {
            self.entries.insert(index, words);
        }
        self.pending.insert(index, words);
        Some(true)
    }

    /// Called at the deferred refresh frontier. Later recording writes
    /// update pending, never captured bytes of the current submission.
    pub(in crate::shadow) fn capture(&mut self) -> Vec<(usize, usize)> {
        let changes = std::mem::take(&mut self.pending);
        if !self.initialized && !self.full_capture {
            self.full_capture = true;
            self.captured.extend(changes);
            return vec![(0, self.bytes)];
        }
        let ranges = changes.keys().map(|&i| (8 * i, 8 * i + 8)).collect();
        self.captured.extend(changes);
        ranges
    }

    /// A missing entry is zero only during explicit initial population.
    pub(in crate::shadow) fn word(&self, offset: usize) -> Option<u32> {
        if !offset.is_multiple_of(4) || offset.checked_add(4)? > self.bytes {
            return None;
        }
        let words = match self.captured.get(&(offset / 8)) {
            Some(words) => *words,
            None if self.full_capture => [0; 2],
            None => return None,
        };
        Some(words[(offset % 8) / 4])
    }

    /// Fill an owned UPLOAD span, never a persistent CPU mirror.
    pub(in crate::shadow) fn copy(&self, offset: usize, dst: &mut [u8]) -> Option<()> {
        if !offset.is_multiple_of(8) || !dst.len().is_multiple_of(8)
            || offset.checked_add(dst.len())? > self.bytes {
            return None;
        }
        if self.full_capture {
            dst.fill(0);
            let first = offset / 8;
            let end = first + dst.len() / 8;
            for (&i, words) in self.captured.range(first..end) {
                let at = (i - first) * 8;
                dst[at..at + 4].copy_from_slice(&words[0].to_le_bytes());
                dst[at + 4..at + 8].copy_from_slice(&words[1].to_le_bytes());
            }
        } else {
            for (i, chunk) in dst.chunks_exact_mut(8).enumerate() {
                let words = self.captured.get(&(offset / 8 + i))?;
                chunk[..4].copy_from_slice(&words[0].to_le_bytes());
                chunk[4..].copy_from_slice(&words[1].to_le_bytes());
            }
        }
        Some(())
    }

    /// The submission owns its UPLOAD bytes now. Retain neither old
    /// versions nor completed transfer payloads in the directory.
    pub(in crate::shadow) fn finish(&mut self) {
        self.initialized |= self.full_capture;
        self.full_capture = false;
        self.captured.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn initial_upload_is_zero_except_published_entries() {
        let mut d = Directory::new(64).unwrap();
        assert_eq!(d.set(3, [7, 65536]), Some(true));
        assert_eq!(d.capture(), vec![(0, 64)]);
        let mut upload = [255; 64];
        d.copy(0, &mut upload).unwrap();
        assert_eq!(&upload[24..32], &[7, 0, 0, 0, 0, 0, 1, 0]);
        assert!(upload[..24].iter().chain(&upload[32..]).all(|&b| b == 0));
        d.finish();
        assert!(d.capture().is_empty());
        assert!(d.captured.is_empty());
        assert_eq!(d.entries.len(), 1);
    }
    #[test]
    fn later_writes_do_not_mutate_captured_payload() {
        let mut d = Directory::new(64).unwrap();
        d.capture(); d.finish();
        assert_eq!(d.set(2, [1, 4]), Some(true));
        assert_eq!(d.capture(), vec![(16, 24)]);
        assert_eq!(d.set(2, [2, 8]), Some(true));
        assert_eq!(d.word(16), Some(1));
        assert_eq!(d.word(20), Some(4));
        d.finish();
        assert_eq!(d.capture(), vec![(16, 24)]);
        assert_eq!(d.word(16), Some(2));
        d.finish();
        assert_eq!(d.set(2, [0; 2]), Some(true));
        assert_eq!(d.capture(), vec![(16, 24)]);
        assert_eq!(d.word(16), Some(0));
        assert_eq!(d.entries.len(), 0);
        d.finish();
        assert_eq!(d.word(16), None);
    }
    #[test]
    fn multiple_captures_preserve_other_entries_and_reject_missing_bytes() {
        let mut d = Directory::new(64).unwrap();
        d.capture(); d.finish();
        assert_eq!(d.set(1, [1, 0]), Some(true));
        assert_eq!(d.capture(), vec![(8, 16)]);
        assert_eq!(d.set(2, [2, 0]), Some(true));
        assert_eq!(d.set(1, [3, 0]), Some(true));
        assert_eq!(d.capture(), vec![(8, 16), (16, 24)]);
        let mut upload = [0; 16];
        d.copy(8, &mut upload).unwrap();
        assert_eq!((upload[0], upload[8]), (3, 2));
        assert!(d.copy(0, &mut upload).is_none());
        assert_eq!(d.set(8, [1, 0]), None);
        assert!(d.word(usize::MAX).is_none());
        assert!(Directory::new(7).is_none());
    }
}
