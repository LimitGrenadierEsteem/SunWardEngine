//! Retire declared GPU writes and invalidate kept snapshots.
use super::*;
impl Shadow {
    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self
                .flights
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            remove_completed(&mut pending, ranges);
        }
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        // Detach under the original lifetime locks. Pool admission and
        // possible release of a large allocation need neither lock.
        let bytes = self.before.lock().unwrap_or_else(|e| e.into_inner()).take();
        drop(pending);
        if let Some(bytes) = bytes {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    pub(in crate::shadow) fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    pub(in crate::shadow) fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    pub(in crate::shadow) fn changed(&self, from: usize, to: usize) {
        self.changed_ranges(std::iter::once((from, to)));
    }

    /// All changed ranges are known before copy-back merges any title
    /// bytes. Invalidate their exact pieces under one lock.
    pub(super) fn changed_ranges(&self, ranges: impl IntoIterator<Item = (usize, usize)>) {
        if !keeps() {
            return;
        }
        let mut ranges = ranges
            .into_iter()
            .filter(|&(from, to)| from < to)
            .peekable();
        if ranges.peek().is_none() {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for (from, to) in ranges {
            kept.0[self.pieces(from, to)].fill(false);
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        !self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(a, e)| a < to && e > from)
    }
}

/// Exact identity removal, not interval subtraction. Preserve pending
/// order and multiplicity. Avoid a quadratic search for large batches.
fn remove_completed(pending: &mut Vec<(usize, usize)>, ranges: &[(usize, usize)]) {
    if ranges.len() < 16 || pending.len() < 16 {
        pending.retain(|r| !ranges.contains(r));
    } else if ranges.is_sorted() {
        pending.retain(|r| ranges.binary_search(r).is_err());
    } else {
        let mut sorted = ranges.to_vec();
        sorted.sort_unstable();
        pending.retain(|r| sorted.binary_search(r).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_retirement_preserves_overlapping_and_duplicate_declarations() {
        let mut seed = 31u64;
        for n in [0, 1, 7, 15, 16, 31, 128, 4096] {
            let original: Vec<_> = (0..n)
                .map(|i| (i % 127 * 16, i % 127 * 16 + 32 + i % 7))
                .collect();
            for count in [0, 1, 15, 16, 31, 128, 1024] {
                let mut ranges = Vec::new();
                for i in 0..count {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    if !original.is_empty() && i % 2 == 0 {
                        ranges.push(original[(seed >> 32) as usize % original.len()]);
                    } else {
                        ranges.push(((seed >> 32) as usize % 2048, 3000 + i));
                    }
                }
                let mut expected = original.clone();
                expected.retain(|r| !ranges.contains(r));
                for sorted in [false, true] {
                    if sorted {
                        ranges.sort_unstable();
                    }
                    let mut actual = original.clone();
                    remove_completed(&mut actual, &ranges);
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}
