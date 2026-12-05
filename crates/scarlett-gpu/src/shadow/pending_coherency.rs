//! pending coherency for Shadow.
use super::*;
mod merge;

impl Shadow {
    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from >= to {
            return false;
        }
        let mut busy: crate::small_list::Few<(usize, usize), 8> = Default::default();
        {
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            for r in clipped_pending(&pending, from, to) {
                busy.push(r);
            }
        }
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.iter().any(|&(a, e)| {
            // Unknown coverage already requires settlement, regardless of
            // whether the journal could answer. No journal allocation.
            if never_copied(base, &copied, a, e) {
                return true;
            }
            let pages = stamp_range(base, &copied, a, e);
            !crate::watch::asked_all(a, e, |p, w| {
                journal_entry_current(base, &copied, &pages, p, w)
            })
            .is_some_and(|(_, current)| current)
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(
        &self,
        address: usize,
        len: usize,
        runs_left: &mut usize,
    ) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<_> = {
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            clipped_pending(&pending, from, to).collect()
        };
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        // The declared ranges overlap (views of the title's whole heap from
        // dozens of offsets): as one range each page is asked about and
        // compared once. Every byte of it is in a declared range, and of a
        // copy in the PC's memory in the snapshot.
        let busy = if crate::watch::light() {
            joined(busy)
        } else {
            busy
        };
        let base = start / PAGE;
        let mut written = Vec::new();
        let mut stale = Vec::new();
        for (a, e) in busy {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, _)) = crate::watch::writes_refresh_into(a, e, true, 0, &mut written)
            else {
                note_stale(1);
                return true;
            };
            {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                stale_pages_into(base, &copied, a, e, &written, &mut stale);
            }
            if stale.is_empty() {
                continue;
            }
            if self.merge_pending_pages(start, end, a, e, now, &stale, runs_left) {
                return true;
            }
        }
        false
    }
}

fn clipped_pending(
    pending: &[(usize, usize)],
    from: usize,
    to: usize,
) -> impl Iterator<Item = (usize, usize)> + '_ {
    pending
        .iter()
        .filter(move |&&(a, e)| a < to && e > from)
        .map(move |&(a, e)| (a.max(from), e.min(to)))
}
