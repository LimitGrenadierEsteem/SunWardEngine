//! generation query.
use super::sharded::History;
use super::*;

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
#[cfg(test)]
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    asked_with(start, end, |h, first, last| h.entries(first, last))
}

/// Inspect the exact same already-sampled journal as asked(), with no
/// temporary entry vector. False short-circuits the visit.
pub(crate) fn asked_all(
    start: usize,
    end: usize,
    mut keep: impl FnMut(usize, u64) -> bool,
) -> Option<(u64, bool)> {
    asked_with(start, end, |h, first, last| h.visit(first, last, &mut keep))
}

fn asked_with<R>(
    start: usize,
    end: usize,
    mut inspect: impl FnMut(History<'_>, usize, usize) -> R,
) -> Option<(u64, R)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if let Some(answer) = snapshot_ahead(first, last, |h| inspect(h, first, last)) {
        return Some(answer);
    }
    let j = journal();
    let mapping = mapping_generation();
    let result = j
        .ahead
        .held_at(first, last, mapping)
        .then(|| (j.ahead_asked, inspect(j.history(), first, last)));
    if mapping_epoch_on() && mapping != mapping_generation() {
        None
    } else {
        result
    }
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_with(start, end, guarded, |history, first, last| {
        history.entries(first, last)
    })
}

/// Same sampling policy as writes(), without collecting historical entries
/// when a covering range stamp proves that no newer write exists.
/// The caller must revalidate that stamp before using a clean answer.
pub(crate) fn writes_refresh_into(
    start: usize,
    end: usize,
    guarded: bool,
    since: u64,
    out: &mut Vec<(usize, u64)>,
) -> Option<(u64, bool)> {
    out.clear();
    writes_with(start, end, guarded, |history, first, last| {
        collect_refresh_entries(history, first, last, since, out)
    })
}

fn collect_refresh_entries(
    history: History<'_>,
    first: usize,
    last: usize,
    since: u64,
    out: &mut Vec<(usize, u64)>,
) -> bool {
    out.clear();
    let clean = since != 0 && history.visit(first, last, |_, w| w <= since);
    if !clean {
        // Keep the entire journal slice for the original per-page planner.
        history.visit(first, last, |p, w| {
            out.push((p, w));
            true
        });
    }
    clean
}

#[cfg(test)]
mod refresh_query_tests {
    use super::*;
    #[test]
    fn covered_clean_range_does_not_allocate() {
        let journal = [(1, 8), (2, 10), (4, 99)].into_iter().collect();
        let mut out = Vec::new();
        assert!(collect_refresh_entries(
            History::Legacy(&journal),
            1,
            4,
            10,
            &mut out
        ));
        assert_eq!(out.capacity(), 0);
        assert!(out.is_empty());
    }
    #[test]
    fn dirty_and_uncovered_queries_keep_full_sorted_slice() {
        let journal = [(0, 99), (1, 4), (2, 12), (4, 99)].into_iter().collect();
        let mut out = Vec::with_capacity(8);
        let capacity = out.capacity();
        assert!(!collect_refresh_entries(
            History::Legacy(&journal),
            1,
            4,
            10,
            &mut out
        ));
        assert_eq!(out, [(1, 4), (2, 12)]);
        assert!(collect_refresh_entries(
            History::Legacy(&journal),
            1,
            4,
            12,
            &mut out
        ));
        assert!(out.is_empty());
        assert!(!collect_refresh_entries(
            History::Legacy(&journal),
            1,
            4,
            0,
            &mut out
        ));
        assert_eq!(out, [(1, 4), (2, 12)]);
        assert_eq!(out.capacity(), capacity);
        assert!(!collect_refresh_entries(
            History::Legacy(&journal),
            3,
            4,
            0,
            &mut out
        ));
        assert!(out.is_empty());
    }
}

/// Same journal and sampling path as writes(), but inspect page generations
/// directly while the journal lock is held. No temporary result Vec.
pub(crate) fn writes_since(
    start: usize,
    end: usize,
    guarded: bool,
    since: u64,
) -> Option<(u64, bool)> {
    writes_with(start, end, guarded, |history, first, last| {
        since != 0 && history.visit(first, last, |_, w| w <= since)
    })
}

/// Conservative envelope of changed 64 KiB journal pages, without
/// allocating a list. A missing baseline requires the entire range.
pub(crate) fn dirty_bounds(
    start: usize,
    end: usize,
    since: u64,
) -> Option<(u64, Option<(usize, usize)>)> {
    writes_with(start, end, false, |history, first, last| {
        if since == 0 {
            return Some((start, end));
        }
        let mut bounds: Option<(usize, usize)> = None;
        history.visit(first, last, |p, w| {
            if w > since {
                bounds = Some((bounds.map_or(p, |b| b.0), p));
            }
            true
        });
        let (lo, hi) = bounds?;
        Some((
            start.max(lo.saturating_mul(PAGE)),
            end.min(hi.saturating_add(1).saturating_mul(PAGE)),
        ))
    })
}

fn snapshot_ahead<R>(
    first: usize,
    last: usize,
    mut inspect: impl FnMut(History<'_>) -> R,
) -> Option<(u64, R)> {
    super::sharded::with_snapshot(|snapshot, mapping| {
        (snapshot.ahead.valid_at(mapping) && snapshot.ahead.holds(first, last))
            .then(|| (snapshot.asking, inspect(History::Sharded(&snapshot.pages))))
    })
}

pub(super) fn mapping_epoch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    super::sharded::enabled()
        || *ON.get_or_init(|| {
            std::env::var_os("SCARLETT_WATCH_MAPPING_EPOCH").is_some_and(|v| v == "1")
        })
}

pub(super) static ALLOCATION_GENERATION: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

pub(crate) fn mapping_generation() -> (u64, u64) {
    (
        changes(),
        ALLOCATION_GENERATION.load(std::sync::atomic::Ordering::Acquire),
    )
}

pub(super) fn allocation_changed() {
    ALLOCATION_GENERATION.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
}

pub(super) fn writes_with<R>(
    start: usize,
    end: usize,
    guarded: bool,
    mut inspect: impl FnMut(History<'_>, usize, usize) -> R,
) -> Option<(u64, R)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if let Some(answer) = snapshot_ahead(first, last, |history| inspect(history, first, last)) {
        return Some(answer);
    }
    let mut of = |j: &Journal| inspect(j.history(), first, last);
    // Asked ahead with the submission's other ranges: the journal has it.
    let mut ahead = |j: &Journal| {
        let mapping = mapping_generation();
        let result = j
            .ahead
            .held_at(first, last, mapping)
            .then(|| (j.ahead_asked, of(j)));
        if mapping_epoch_on() && mapping != mapping_generation() {
            None
        } else {
            result
        }
    };
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    // Read-only since an asking noted it: the bits first, then the journal.
    if guarded && published(start, end) {
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    // Renderer port #6: view memory, which the kernel would refuse, and the
    // caller does not ask the guards (textures, which then guard by a way of
    // their own): no kernel call, ~300 a frame (run guard-2).
    if !guarded && refused_as_view(start, end) {
        return None;
    }
    // Asked, and the answer noted, with the range held: nothing else asks
    // about any of it in between.
    let _range = Asking::hold(first, last);
    if let Some(known) = ahead(&journal()) {
        return Some(known);
    }
    let mut guards_asked = false;
    // (View memory read-only by our hand: the kernel would refuse. With
    // renderer port #6 also view memory known as such, [`VIEWS`].)
    let protected = guarded && light() && PROTECTED.any(first, last);
    let viewed = guarded && !protected && known_views(first, last);
    if viewed {
        port6_count(P6_NOT_ASKED, 1);
    }
    let refused = protected || viewed;
    let pages = match if refused {
        None
    } else {
        kernel_written(first, last)
    } {
        Some(pages) => pages,
        None => {
            guards_asked = true;
            if !guarded {
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let mut written = guard(first * PAGE, last * PAGE)
                .map(|pages| pages.into_iter().map(|p| (p, WHOLE)).collect::<Vec<_>>());
            if written.is_none() && viewed {
                // Not a view after all (other memory there now): forgotten as
                // one, and the kernel asked as before.
                (first..last).for_each(|block| VIEWS.clear(block));
                if let Some(pages) = kernel_written(first, last) {
                    guards_asked = false;
                    written = Some(pages);
                }
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let us = guarding.elapsed().as_micros() as u64;
                add(C::GuardUs, us);
                if written.is_some() {
                    add(C::Watches, 1);
                    add(C::WatchUs, us);
                    slow(us);
                }
            }
            written?
        }
    };
    if pages.is_empty() {
        // Nothing to note: the others may go on reading.
        let j = journal();
        return Some((next_asking(), of(&j)));
    }
    let (now, result) = super::journal::commit_batch(&pages, false, |j, now| {
        if super::sharded::transactions_enabled() && super::sharded::stamp_commit_enabled() {
            if let Some(history) = &j.sharded_pages {
                return (now, Err(history.clone()));
            }
        }
        (now, Ok(of(j)))
    })
    .0;
    let answer = (
        now,
        match result {
            Ok(result) => result,
            Err(history) => inspect(History::Sharded(&history), first, last),
        },
    );
    // Noted: what the guards made clean of it is known by its bits from
    // now on. (The range is still held: no other asking of any of it came
    // between.)
    if guards_asked && light() {
        publish(&pages.iter().map(|p| p.0).collect::<Vec<_>>());
    }
    Some(answer)
}

/// Whether nothing of `[start, end)` was written that a copy with the notes
/// `copied` (the asking after which each page from page `base` on was taken)
/// and `ranged` (the asking after which a range that holds this one was
/// taken whole, or 0) does not hold, as [`writes`] would answer with nothing
/// asked: the submission's asking covers the range, or its blocks are known
/// by their bits. `false` if something would have to be asked.
pub(crate) fn nothing_new(
    start: usize,
    end: usize,
    base: usize,
    copied: &[u64],
    ranged: u64,
) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // The bits first, then the journal, as in `writes`.
    let mapping = mapping_generation();
    let known = published(start, end);
    #[cfg(feature = "diagnostics")]
    if known {
        crate::faultbook::note(crate::faultbook::What::Known, first, last, 1);
    }
    let Some(taken) = first
        .checked_sub(base)
        .and_then(|from| last.checked_sub(base).and_then(|to| copied.get(from..to)))
    else {
        return false;
    };
    if ranged == 0 && taken.iter().any(|&at| at == 0) {
        return false;
    }
    if let Some((_, same)) = snapshot_ahead(first, last, |h| {
        h.visit(first, last, |page, write| {
            write <= taken[page - first].max(ranged)
        })
    }) {
        return same && mapping == mapping_generation();
    }
    let j = journal();
    if (mapping_epoch_on() && mapping.0 & 1 != 0)
        || (!known && !j.ahead.held_at(first, last, mapping))
    {
        return false;
    }
    j.history().visit(first, last, |page, write| {
        write <= taken[page - first].max(ranged)
    }) && (!mapping_epoch_on() || mapping == mapping_generation())
}
