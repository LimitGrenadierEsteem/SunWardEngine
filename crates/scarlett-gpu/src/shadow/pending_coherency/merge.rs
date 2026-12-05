//! Merge title writes under in-flight GPU ranges without changing ordering.
use super::*;

struct PageMerge {
    // Only device-local copies need these exact spans after the worker
    // finishes. Shared-memory copies publish just their counters.
    runs: Vec<(usize, usize)>,
    count: u64,
    bytes: u64,
}
impl PageMerge {
    fn cpu(runs: &[(usize, usize)]) -> Self {
        Self {
            runs: Vec::new(),
            count: runs.len() as u64,
            bytes: runs.iter().map(|r| r.1 as u64).sum(),
        }
    }
    fn card(runs: Vec<(usize, usize)>) -> Self {
        let mut result = Self::cpu(&runs);
        result.runs = runs;
        result
    }
}

impl Shadow {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn merge_pending_pages(
        &self,
        start: usize,
        end: usize,
        a: usize,
        e: usize,
        now: u64,
        stale: &[usize],
        runs_left: &mut usize,
    ) -> bool {
        let base = start / PAGE;
        // The lock of the copy's reference (the snapshot, or the
        // CPU's side of a copy in the card's memory), from before
        // title memory is read until the title's bytes are in: with
        // the copy-back on its own thread ([`relay`]) that thread
        // puts what the card wrote into title memory and into the
        // reference under the same lock, and a page read before
        // such a merge and compared after it would take the card's
        // bytes for the title's.
        let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let held = if self.card.is_some() {
            self.data as usize
        } else {
            before
                .as_mut()
                .map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
        };
        if held == 0 {
            note_stale(3);
            return true;
        }
        // A page's part in the range, compared and put in: the runs it
        // changed; none for a page that is not there (left as it is, and
        // looked at again next time) or that had too many.
        let left = std::sync::atomic::AtomicI64::new((*runs_left).min(i64::MAX as usize) as i64);
        let over = std::sync::atomic::AtomicBool::new(false);
        let done: Vec<std::sync::OnceLock<PageMerge>> =
            stale.iter().map(|_| Default::default()).collect();
        let page_of = |i: usize| -> (usize, usize) {
            ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e))
        };
        let one = |i: usize| {
            let (lo, hi) = page_of(i);
            if lo < hi && !over.load(Ordering::Relaxed) {
                // SAFETY: the reference holds the copy's bytes at the
                // copy's offsets, and these are in a declared range; the
                // locks held above keep out what else writes them, and
                // no two pages are the same.
                let runs =
                    unsafe { self.merge_page_under_writes(lo, hi - lo, held as *mut u8, &left) };
                match runs {
                    Ok(Some(result)) => assert!(done[i].set(result).is_ok(), "page merged twice"),
                    Ok(None) => {}
                    Err(()) => over.store(true, Ordering::Relaxed),
                }
            }
        };
        // (Not on the threads of `wide`: the thread that waits there
        // takes whatever work comes, and a landing's takes the lock.)
        if stale.len() > 2 && under_wide() {
            crate::land::each_under(stale.len(), &one);
        } else {
            (0..stale.len()).for_each(one);
        }
        *runs_left = left.into_inner().max(0) as usize;
        let mut count = 0u64;
        let mut bytes = 0u64;
        for result in done.iter().filter_map(|slot| slot.get()) {
            count += result.count;
            bytes += result.bytes;
        }
        MERGED[1].fetch_add(count, Ordering::Relaxed);
        MERGED[2].fetch_add(bytes, Ordering::Relaxed);
        // Keep precisely the original per-page write spans and order. The
        // publication lock is taken once rather than once for every page.
        if self.card.is_some() {
            self.card_changed_runs(done.iter().enumerate().flat_map(|(i, slot)| {
                let lo = (stale[i] * PAGE).max(a) - start;
                slot.get().into_iter().flat_map(move |result| {
                    result.runs.iter().map(move |&(r, m)| (lo + r, lo + r + m))
                })
            }));
        }
        drop(before);
        drop(merging);
        {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            for (&page, slot) in stale.iter().zip(&done) {
                // A missing/unreadable/over-budget page never advances its stamp.
                if slot.get().is_some()
                    && (page * PAGE).max(start) >= a
                    && ((page + 1) * PAGE).min(end) <= e
                    && let Some(at) = copied.get_mut(page - base)
                {
                    *at = now;
                }
            }
        }
        if over.into_inner() {
            note_stale(2);
            return true;
        }
        false
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page, compared with the reference, which begins at `held`, and put in.
    /// The runs that changed, none if it cannot be read, and an error if
    /// there were more to copy one by one than `left`.
    ///
    /// # Safety
    /// The reference holds the copy's length, and nothing else writes these
    /// bytes of it during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<PageMerge>, ()> {
        thread_local! {
            static SCRATCH:std::cell::RefCell<(Vec<u8>,Vec<(usize,usize)>)>=const{std::cell::RefCell::new((Vec::new(),Vec::new()))};
        }
        SCRATCH.with_borrow_mut(|scratch| {
            let (title, changed) = scratch;
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            if !crate::host::read_into(lo as *const u8, title) {
                return Ok(None);
            }
            MERGED[0].fetch_add(1, Ordering::Relaxed);
            let at = lo - self.start as usize;
            // The caller holds the merge ownership. Native references
            // commit only the page actually being compared.
            let reference = if self.card.is_some() {
                self.reference_data(at, n)
            } else {
                unsafe { held.add(at) }
            };
            let held = unsafe { std::slice::from_raw_parts_mut(reference, n) };
            if self.card.is_some() {
                // Whole words go up as pairs, all of them in one
                // dispatch: only what is a copy of its own counts.
                let words = crate::host::words_under();
                let runs = if words {
                    word_runs(lo, title, held)
                } else {
                    changed_runs(title, held)
                };
                let own =
                    |&&(r, m): &&(usize, usize)| !words || !crate::host::goes_as_words(at + r, m);
                let copies = runs.iter().filter(own).count() as i64;
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                let was = (!runs.is_empty() && crate::host::upcheck::on()).then(|| held.to_vec());
                for &(r, m) in &runs {
                    held[r..r + m].copy_from_slice(&title[r..r + m]);
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at, &was, held);
                }
                return Ok(Some(PageMerge::card(runs)));
            }
            changed_runs_into(title, held, changed);
            for &(r, m) in changed.iter() {
                // SAFETY: inside the copy's mapping. The card may be
                // writing the copy beside these bytes; they are
                // written here and nothing around them.
                unsafe {
                    std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m)
                };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            let result = PageMerge::cpu(changed);
            if changed.capacity() > 8192 {
                *changed = Vec::new();
            }
            Ok(Some(result))
        })
    }
}

#[cfg(test)]
#[test]
fn shared_pending_merge_preserves_gpu_bytes_and_partial_page_stamps() {
    const N: usize = 3 * PAGE;
    let mut room = vec![7u8; N + PAGE];
    let start = (room.as_mut_ptr() as usize).next_multiple_of(PAGE);
    let offset = start - room.as_mut_ptr() as usize;
    let title = &mut room[offset..offset + N];
    let mut side = vec![7u8; N];
    let shadow = Shadow::unbacked(start as u64, side.as_mut_ptr(), N as u64, false);
    *shadow.before.lock().unwrap() = Some(vec![7; N]);

    title[11] = 9;
    title[PAGE + 31] = 10;
    title[2 * PAGE + 43] = 11;
    // Unrelated bytes already written by the card must not be overwritten.
    side[0] = 42;
    side[PAGE + 7] = 43;
    side[N - 1] = 44;
    let mut budget = 17;
    let base = start / PAGE;
    let pages = [base, base + 1, base + 2];
    assert!(!shadow.merge_pending_pages(
        start,
        start + N,
        start + 7,
        start + N - 9,
        123,
        &pages,
        &mut budget
    ));
    assert_eq!(budget, 17);
    assert_eq!(
        (side[11], side[PAGE + 31], side[2 * PAGE + 43]),
        (9, 10, 11)
    );
    assert_eq!((side[0], side[PAGE + 7], side[N - 1]), (42, 43, 44));
    assert_eq!(*shadow.copied.lock().unwrap(), [0, 123, 0]);
    let snapshot = shadow.before.lock().unwrap().take().unwrap();
    assert_eq!(snapshot[11], 9);
    assert_eq!(snapshot[PAGE + 31], 10);
    assert_eq!(snapshot[2 * PAGE + 43], 11);
    assert_eq!(
        (snapshot[0], snapshot[PAGE + 7], snapshot[N - 1]),
        (7, 7, 7)
    );
}
