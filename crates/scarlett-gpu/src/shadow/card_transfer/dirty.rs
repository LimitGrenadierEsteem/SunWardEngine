//! Dirty-range publication and submission-numbered draining.
use super::*;

impl Shadow {
    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    pub(in crate::shadow) fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    pub(in crate::shadow) fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(card) = &self.card else {
            return;
        };
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        for (from, to) in runs {
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => {
                    *last = (last.0.min(from), last.1.max(to))
                }
                _ => dirty.push((from, to)),
            }
        }
        // (Under the lock: what takes the list sees it or finds it set.)
        card.touched.store(true, Ordering::Release);
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| {
            c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone()
        })
    }

    /// Called only by the serialized submission's card_dirty walk. The
    /// registry lock is not needed while joining this copy's ranges.
    pub(in crate::shadow) fn take_card_dirty(
        &self,
        sent_as: u64,
        fetched: u64,
        relaying: bool,
    ) -> Vec<(usize, usize)> {
        let Some(card) = self.card.as_ref() else {
            return Vec::new();
        };
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        let ranges = joined(std::mem::take(&mut *dirty));
        if relaying && !self.is_private_upload() {
            let mut sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            sent.forget(fetched);
            sent.note_joined(sent_as, ranges.clone());
        }
        ranges
    }
}
