//! card uploads.
use super::*;

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    // Only the submission thread consumes these marks. Keep live
    // references to the touched copies, and release the weak registry
    // before acquiring a copy's dirty/sent locks or joining its ranges.
    let (touched, fetched) = {
        let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
        let fetched = RELAY_FETCHED.load(Ordering::Acquire);
        let mut touched = Vec::new();
        carded.retain(|weak| {
            let Some(shadow) = weak.upgrade() else {
                return false;
            };
            if shadow
                .card
                .as_ref()
                .is_some_and(|c| c.touched.swap(false, Ordering::AcqRel))
            {
                touched.push(shadow);
            }
            true
        });
        (touched, fetched)
    };
    let relaying = relay();
    let mut out = Vec::with_capacity(touched.len());
    for shadow in touched {
        // A producer that races the mark exchange is either in this
        // drain or leaves touched set for the next submission. The
        // numbered sent journal is still updated under the dirty lock.
        let ranges = shadow.take_card_dirty(sent_as, fetched, relaying);
        if !ranges.is_empty() {
            out.push((shadow, ranges));
        }
    }
    out
}

/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(
    most: usize,
    say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32)),
) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = buffers_read()
        .values()
        .filter_map(|e| e.shadow.clone())
        .collect();
    all.extend(
        LOOSE
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned(),
    );
    all.retain(|s| s.place.is_none() && s.watched.load(Ordering::Relaxed) == 1);
    all.sort_by_key(|s| s.id);
    all.dedup_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied = shadow
            .copied
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping; nothing is in the air and the
            // submission lock is held.
            let held = unsafe {
                std::slice::from_raw_parts(shadow.reference_data(lo - start, hi - lo).cast_const(), hi - lo)
            };
            if held == title {
                continue;
            }
            let word =
                |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3)
                .step_by(4)
                .filter(|&k| word(held, k) != word(title, k))
                .collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true)
                .is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(
                    shadow,
                    lo,
                    differ.len(),
                    (lo + k, word(held, k), word(title, k)),
                );
            }
        }
    }
    done
}

/// Copies of memory (from, to, bytes: apart), on several threads if they are
/// many.
pub(crate) fn copy_all(copies: Vec<(usize, usize, usize)>) {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes > 4 << 20 {
        run_copies(copies);
        return;
    }
    for (src, dst, len) in copies {
        // SAFETY: the caller's ranges.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    }
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    for shadow in carded_copies() {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), (dst + len).min(end));
        if from >= to {
            continue;
        }
        let busy: Vec<(usize, usize)> = shadow
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, b)| a < to && b > from)
            .collect();
        for (a, b) in outside(from, to, busy) {
            shadow.copy(a, b);
        }
    }
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter(|s| !s.is_private_upload())
        .collect()
}
