//! texture queue.
use super::*;

#[cfg(test)]
#[test]
fn paired_bake_snapshot_matches_two_independent_scans() {
    let mut q = TextureQueue::default();
    for i in 0..2048u32 {
        q.put(i, 1, 1 + u64::from(i % 10));
        let write = q.entry(i).unwrap().write;
        match i % 5 {
            0 => q.later(i, write, 2, 8),
            1 => q.partly(i, write, 4, 4096),
            2 => q.recheck(i, write, 8, (u64::from(i) << 16, 65536), 7, 0, 1),
            3 => q.hold(i, write, 12),
            _ => {}
        }
        // A rewritten slot must carry only the latest write; swap-removal
        // must not change either horizon's service order or census.
        if i % 17 == 0 {
            q.put(i, 3, 7);
        }
        if i % 23 == 0 {
            q.remove(i);
        }
    }
    for (frame, ahead) in [(0, 0), (2, 5), (5, 9), (20, 30)] {
        for partition in [false, true] {
            for max in [0, 1, 17, 100, 4096, 65536] {
                let (now, additional, c) = q.snapshot_pair(frame, ahead);
                let (now, future) = now.ordered_pair(additional, max, partition, partition);
                let (expected, expected_c) = q.snapshot(frame, true);
                assert_eq!(c, expected_c);
                assert_eq!(now, expected.ordered(max, partition));
                assert_eq!(future, q.snapshot(ahead, true).0.ordered(max, partition));
            }
        }
    }
}

impl TextureQueue {
    #[inline]
    pub(super) fn entry(&self, index: u32) -> Option<&Waiting> {
        self.by_slot.get(&index).map(|&pos| &self.entries[pos])
    }

    #[inline]
    pub(super) fn put(&mut self, index: u32, frame: u64, due: u64) {
        self.writes += 1;
        let waiting = Waiting {
            due,
            written: frame,
            write: self.writes,
            index,
            looks: 0,
            partly_mapped: false,
            has_recheck: false,
        };
        match self.by_slot.entry(index) {
            Entry::Occupied(pos) => {
                let old = std::mem::replace(&mut self.entries[*pos.get()], waiting);
                self.clear_metadata(old);
            }
            Entry::Vacant(pos) => {
                pos.insert(self.entries.len());
                self.entries.push(waiting);
            }
        }
    }

    /// The returned count includes previously uploaded slots even when
    /// the notice is census-only. The eligibility test and write update
    /// are performed against the same locked queue, in slot order.
    pub(super) fn wake_slots(
        &mut self,
        slots: &[u32],
        frame: u64,
        due: Option<u64>,
        uploaded_only: bool,
    ) -> usize {
        if !uploaded_only {
            if let Some(due) = due {
                for &slot in slots {
                    self.changed(slot, frame, due);
                }
            }
            return slots.len();
        }
        let mut count = 0;
        for &slot in slots {
            // Eligibility and earliest due are obtained in one lookup.
            let previous = self.entry(slot);
            if previous.is_some_and(|w| !w.uploaded()) {
                continue;
            }
            if let Some(due) = due {
                let due = previous.map_or(due, |w| w.due.min(due));
                self.put(slot, frame, due);
            }
            count += 1;
        }
        count
    }

    pub(super) fn clear_metadata(&mut self, waiting: Waiting) {
        if waiting.partly_mapped {
            self.partial_bytes.remove(&waiting.index);
        }
        if waiting.has_recheck {
            self.rechecks.remove(&waiting.index);
        }
        self.held.remove(&waiting.index);
    }

    /// A texture view was written into slot `index` in `frame`, due from
    /// frame `due`. `seen`: it was not written, a draw or the pass made
    /// the host slot from a view the queue may hold already, which then
    /// stays as it is.
    pub(super) fn written(&mut self, index: u32, frame: u64, due: u64, seen: bool) {
        if seen && self.by_slot.contains_key(&index) {
            return;
        }
        self.put(index, frame, due);
    }

    pub(super) fn remove(&mut self, index: u32) -> bool {
        self.remove_if(index, None)
    }

    fn remove_if(&mut self, index: u32, write: Option<u64>) -> bool {
        let Entry::Occupied(entry) = self.by_slot.entry(index) else {
            return false;
        };
        let pos = *entry.get();
        if write.is_some_and(|write| self.entries[pos].write != write) {
            return false;
        }
        entry.remove();
        let removed = self.entries.swap_remove(pos);
        if let Some(moved) = self.entries.get(pos) {
            self.by_slot.insert(moved.index, pos);
        }
        self.clear_metadata(removed);
        true
    }

    /// Up to `max` slots due at `frame`, each with its write number, in
    /// the order to serve them:
    /// - first the ones looked at before (their memory was not mapped, or
    ///   only part of it): the look is a query, and memory that has
    ///   arrived since is what the title streamed in last;
    /// - then the others, the newest write first and the oldest next, in
    ///   turns: slot order served the low slots of a backlog of
    ///   25,000-40,000 while the textures of the shot on screen waited
    ///   (run 52: 98% of the drawn pixels had no colour texture in the
    ///   first 3D frames).
    #[cfg(test)]
    pub(super) fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        self.snapshot(frame, max != 0).0.ordered(max, false)
    }

    /// The entry of `index` if it is still the write the pass was handed.
    pub(super) fn same(&mut self, index: u32, write: u64) -> Option<&mut Waiting> {
        let &pos = self.by_slot.get(&index)?;
        let waiting = &mut self.entries[pos];
        (waiting.write == write).then_some(waiting)
    }

    /// Slot `index` is up to date: out of the queue until written again.
    pub(super) fn done(&mut self, index: u32, write: u64) {
        self.remove_if(index, Some(write));
    }

    /// Nothing to upload at slot `index` now: looked at again after 1, 2,
    /// 4, ... frames, at most `most`.
    pub(super) fn later(&mut self, index: u32, write: u64, frame: u64, most: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = frame + (1u64 << w.looks.min(16)).min(most.max(1));
            w.looks = w.looks.saturating_add(1);
        }
    }

    // Do not change the memory-missing or VRAM-held classification.
    pub(super) fn defer_probe(&mut self, index: u32, write: u64, frame: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = w.due.max(frame.saturating_add(1));
        }
    }

    /// The card has no room for the host copy slot `index` needs: it is
    /// not handed out again before frame `due`, or before the card has
    /// room again ([`TextureQueue::room`]). Nothing else of it changes: it
    /// is not a slot "waiting for its memory", and when it is due it has
    /// its old place among the slots never looked at. (It stayed due, so
    /// every pass on a full card looked at the same few hundred slots
    /// again and stopped there, and the slots behind them were never
    /// reached: the ones whose host copy exists and only wants bringing up
    /// to date, and the ones whose memory went, which is what lets host
    /// copies go and makes room.)
    pub(super) fn hold(&mut self, index: u32, write: u64, due: u64) {
        if let Some(w) = self.same(index, write) {
            w.due = w.due.max(due);
            self.held.insert(index, write);
        }
    }

    /// The card has room again at `frame`: the slots held back for lack of
    /// it are due now, as if they had never been held. Returns how many.
    pub(super) fn room(&mut self, frame: u64) -> usize {
        let held = std::mem::take(&mut self.held);
        let mut back = 0;
        for (index, write) in held {
            if let Some(w) = self.same(index, write) {
                w.due = w.due.min(frame);
                back += 1;
            }
        }
        back
    }

    /// Slot `index` was uploaded with `mapped` bytes of its memory there,
    /// not all of it: looked at again from frame `due`.
    pub(super) fn partly(&mut self, index: u32, write: u64, due: u64, mapped: u64) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.partly_mapped) = (due, 0, true);
            self.partial_bytes.insert(index, mapped.max(1));
        }
    }

    /// Slot `index` was uploaded whole from memory `at` (address, bytes)
    /// with fingerprint `print`: looked at again from frame `due`, for a
    /// title that fills a texture's memory after it wrote the view (the
    /// `looks`-th such look; `uploaded` is the upload's frame).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn recheck(
        &mut self,
        index: u32,
        write: u64,
        due: u64,
        at: (u64, u64),
        print: u64,
        looks: u8,
        uploaded: u64,
    ) {
        if let Some(w) = self.same(index, write) {
            (w.due, w.looks, w.partly_mapped, w.has_recheck) = (due, 1, false, print != 0);
            self.partial_bytes.remove(&index);
            if print != 0 {
                self.rechecks
                    .insert(index, (at.0, at.1, print, looks, uploaded));
            } else {
                self.rechecks.remove(&index);
            }
        }
    }

    /// What [`TextureQueue::recheck`] noted of slot `index`, if it is
    /// waiting for such a look.
    pub(super) fn checked(&self, index: u32) -> Option<CheckedTexture> {
        self.rechecks.get(&index).copied()
    }

    /// Read the upload state for the same write that was selected for service.
    pub(super) fn upload_state(
        &self,
        index: u32,
        write: u64,
    ) -> Option<(Option<CheckedTexture>, u64)> {
        let waiting = self.entry(index).filter(|w| w.write == write)?;
        let checked = if waiting.has_recheck {
            self.checked(index)
        } else {
            None
        };
        let mapped = if waiting.partly_mapped {
            self.mapped(index)
        } else {
            0
        };
        Some((checked, mapped))
    }

    /// The memory slot `index`'s texture lies in was mapped, unmapped or
    /// written in `frame`: the slot is looked at from frame `due` as one
    /// written now, whatever was known of it (a pass at work on it does
    /// not take it out).
    #[inline]
    pub(super) fn changed(&mut self, index: u32, frame: u64, due: u64) {
        let due = self.entry(index).map_or(due, |w| w.due.min(due));
        self.put(index, frame, due);
    }

    /// Bytes of slot `index`'s memory that were mapped at its last upload
    /// (0: not uploaded, or all of it was).
    pub(super) fn mapped(&self, index: u32) -> u64 {
        self.partial_bytes.get(&index).copied().unwrap_or(0)
    }

    /// For the frame line: slots in the queue; of them due at `frame`;
    /// waiting for their memory (looked at, never uploaded); uploaded in
    /// part; and the frames the oldest due one has waited since its write.
    pub(super) fn snapshot(&self, frame: u64, collect_due: bool) -> (DueTextures, [u64; 5]) {
        let mut due = DueTextures::default();
        let mut c = [self.entries.len() as u64, 0, 0, 0, 0];
        for w in &self.entries {
            if w.partly_mapped {
                c[3] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            if w.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
                if collect_due {
                    let class = if w.looks > 0 || w.partly_mapped {
                        &mut due.again
                    } else {
                        &mut due.fresh
                    };
                    class.push((w.index, w.write));
                }
            }
        }
        (due, c)
    }

    /// Return the current horizon and only the extra writes due by the later horizon.
    pub(super) fn snapshot_pair(
        &self,
        frame: u64,
        ahead: u64,
    ) -> (DueTextures, DueTextures, [u64; 5]) {
        let mut current = DueTextures::default();
        let mut additional = DueTextures::default();
        let mut c = [self.entries.len() as u64, 0, 0, 0, 0];
        let ahead = ahead.max(frame);
        for w in &self.entries {
            if w.partly_mapped {
                c[3] += 1;
            } else if w.looks > 0 {
                c[2] += 1;
            }
            let retry = w.looks > 0 || w.partly_mapped;
            if w.due <= frame {
                c[1] += 1;
                c[4] = c[4].max(frame.saturating_sub(w.written));
                (if retry {
                    &mut current.again
                } else {
                    &mut current.fresh
                })
                .push((w.index, w.write));
            } else if w.due <= ahead {
                (if retry {
                    &mut additional.again
                } else {
                    &mut additional.fresh
                })
                .push((w.index, w.write));
            }
        }
        (current, additional, c)
    }

    #[cfg(test)]
    pub(super) fn census(&self, frame: u64) -> [u64; 5] {
        self.snapshot(frame, false).1
    }
}

#[cfg(test)]
#[test]
fn paired_horizons_preserve_order_with_rewrites_and_mixed_partition_modes() {
    let mut q = TextureQueue::default();
    let mut seed = 17u64;
    for i in 0..4096u32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let slot = (seed >> 32) as u32 % 2000;
        q.put(slot, u64::from(i), u64::from(i % 32));
        let write = q.entry(slot).unwrap().write;
        if i % 3 == 0 {
            q.later(slot, write, 3, 10);
        }
        if i % 7 == 0 {
            q.partly(slot, write, 9, 64);
        }
        if i % 19 == 0 {
            q.remove(slot);
        }
    }
    for (frame, ahead) in [(0, 0), (12, 3), (2, 18), (18, 19), (64, 65)] {
        for max in [0, 1, 7, 128, 8192] {
            for cp in [false, true] {
                for fp in [false, true] {
                    let (current, additional, c) = q.snapshot_pair(frame, ahead);
                    assert_eq!(
                        current.count() + additional.count(),
                        q.snapshot(ahead.max(frame), true).0.count()
                    );
                    let (actual, future) = current.ordered_pair(additional, max, cp, fp);
                    let (expected, ec) = q.snapshot(frame, true);
                    assert_eq!(c, ec);
                    assert_eq!(actual, expected.ordered(max, cp));
                    assert_eq!(
                        future,
                        q.snapshot(ahead.max(frame), true).0.ordered(max, fp)
                    );
                }
            }
        }
    }
}

#[cfg(test)]
#[test]
fn batched_wake_preserves_write_order_retry_state_and_stale_tokens() {
    fn fixture() -> TextureQueue {
        let mut q = TextureQueue::default();
        for i in 0..1024 {
            q.put(i, 1, u64::from(i % 17));
            let w = q.entry(i).unwrap().write;
            match i % 4 {
                0 => q.partly(i, w, 4, 128),
                1 => q.recheck(i, w, 5, (100, 64), 7, 1, 2),
                2 => q.later(i, w, 3, 8),
                _ => {}
            }
            if i % 13 == 0 {
                q.remove(i);
            }
        }
        q
    }
    let slots: Vec<_> = (0..1500).step_by(3).collect();
    for uploaded in [false, true] {
        for due in [None, Some(3), Some(25)] {
            let mut a = fixture();
            let mut b = fixture();
            let eligible: Vec<_> = slots
                .iter()
                .copied()
                .filter(|&i| !uploaded || b.entry(i).is_none_or(Waiting::uploaded))
                .collect();
            if let Some(due) = due {
                for i in &eligible {
                    let due = b.entry(*i).map_or(due, |w| w.due.min(due));
                    b.put(*i, 9, due);
                }
            }
            assert_eq!(a.wake_slots(&slots, 9, due, uploaded), eligible.len());
            assert_eq!(a.entries, b.entries);
            assert_eq!(a.writes, b.writes);
            assert_eq!(a.by_slot, b.by_slot);
            assert_eq!(a.partial_bytes, b.partial_bytes);
            assert_eq!(a.rechecks, b.rechecks);
            assert_eq!(a.held, b.held);
            for i in &slots {
                let old = a.entry(*i).map(|w| w.write);
                if let Some(old) = old {
                    a.done(*i, old.wrapping_add(1));
                    assert_eq!(a.entry(*i).unwrap().write, old);
                    a.done(*i, old);
                    assert!(a.entry(*i).is_none());
                }
            }
        }
    }
}
