//! Write-watch generations, dirty subpage history and ahead coverage.
use super::{PARTS, PageHash, WHOLE, waited};
use std::collections::BTreeMap;
use std::sync::RwLock;

/// Whether the parts of a page that the kernel names are kept, and a refresh
/// copies those (`SCARLETT_PAGE_PARTS=0`: the 64 KiB page, as before).
///
/// The kernel says which 4 KiB pages were written, and a copy took the 64 KiB
/// around each: 29 MB a frame written so were most of 114 MB copied, and as
/// much sent up and hashed again on the card (session play-1125-0203, run
/// cpu-2). What is checked is as before, a page.
fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_PAGE_PARTS").is_none_or(|v| v != "0"))
}

impl Journal {
    pub(super) fn history(&self) -> super::sharded::History<'_> {
        match &self.sharded_pages {
            Some(pages) => super::sharded::History::Sharded(pages),
            None => super::sharded::History::Legacy(&self.written),
        }
    }

    /// Page `page` was found written by asking `now`: the parts in `parts`
    /// (a bit each). The asking that found it written before (0: none).
    pub(super) fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        if super::sharded::enabled() {
            return self
                .sharded_pages
                .get_or_insert_with(super::sharded::ShardedPages::new)
                .note(page, parts, now, parts_on());
        }
        let before = self.written.insert(page, now).unwrap_or(0);
        if parts == WHOLE || !parts_on() {
            self.parts.remove(&page);
            return before;
        }
        let all = self.parts.entry(page).or_insert([before; PARTS]);
        for (k, at) in all.iter_mut().enumerate() {
            if parts >> k & 1 != 0 {
                *at = now;
            }
        }
        before
    }

    /// The parts of `page` written by an asking after `taken`.
    pub(super) fn parts_since(&self, page: usize, taken: u64) -> u16 {
        if let Some(pages) = &self.sharded_pages {
            return pages.parts_since(page, taken);
        }
        match self.parts.get(&page) {
            Some(all) => all
                .iter()
                .enumerate()
                .filter(|(_, at)| **at > taken)
                .fold(0, |m, (k, _)| m | 1 << k),
            None => WHOLE,
        }
    }
}

/// Of the pages of a copy that were written after it took them (page number,
/// the asking it took the page at): the parts to take again, a bit for each
/// 4 KiB, in the same order.
pub(crate) fn parts_written(pages: &[(usize, u64)]) -> Vec<u16> {
    let mut out = Vec::new();
    parts_written_into(pages, &mut out);
    out
}

/// Reusable mask buffer for the shadow planner. No journal lock is needed
/// for an empty request, and the caller can retain capacity across refreshes.
pub(crate) fn parts_written_into(pages: &[(usize, u64)], out: &mut Vec<u16>) {
    out.clear();
    if pages.is_empty() {
        return;
    }
    // Reserve outside the lock; no allocation is needed in the critical section.
    out.reserve(pages.len());
    if super::sharded::with_snapshot(|snap, mapping| {
        if !snap.ahead.valid_at(mapping)
            || !pages
                .iter()
                .all(|&(p, _)| snap.ahead.holds(p, p.saturating_add(1)))
        {
            return None;
        }
        snap.pages.parts_since_batch_into(pages, out);
        Some(())
    })
    .is_some()
    {
        return;
    }
    out.clear();
    let j = journal();
    if let Some(history) = &j.sharded_pages {
        history.parts_since_batch_into(pages, out);
    } else {
        out.extend(
            pages
                .iter()
                .map(|&(page, taken)| j.parts_since(page, taken)),
        );
    }
}

/// Numbers the askings; 0 is "never". Counted up with the journal held
/// (shared will do: what notes an answer holds it alone).
pub(super) static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn next_asking() -> u64 {
    ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

pub(super) struct Journal {
    /// Page number → the asking that last found it written.
    pub(super) written: BTreeMap<usize, u64>,
    pub(super) sharded_pages: Option<super::sharded::ShardedPages>,
    /// The same for each of a page's sixteen parts ([`super::KERNEL_PAGE`]), where
    /// the parts are known ([`parts_on`]); a page that is not here was
    /// written whole, as far as anyone knows.
    pub(super) parts:
        std::collections::HashMap<usize, [u64; PARTS], std::hash::BuildHasherDefault<PageHash>>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    pub(super) ahead: Ahead,
    pub(super) ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    pub(super) kept: bool,
}

/// Page ranges `[a, b)` asked ahead, by start, each as asked (none merged):
/// whether one of them holds a range is asked at every refresh of a
/// submission (thousands a frame) and at every range of [`ask_rest`], where
/// a scan of all of them made the submission's asking quadratic in its
/// ranges. `reach[i]` is the furthest end of `ranges[..=i]`, so "some range
/// with `a <= first` ends at `last` or later", which is "one range holds
/// `[first, last)`", is one binary search.
#[derive(Clone)]
pub(super) struct Ahead {
    ranges: Vec<(usize, usize)>,
    reach: Vec<usize>,
    mapping: Option<(u64, u64)>,
}

impl Ahead {
    pub(super) const fn new() -> Ahead {
        Ahead {
            ranges: Vec::new(),
            reach: Vec::new(),
            mapping: None,
        }
    }

    pub(super) fn from(mut ranges: Vec<(usize, usize)>) -> Ahead {
        ranges.sort_unstable();
        let mut ahead = Ahead {
            ranges,
            reach: Vec::new(),
            mapping: None,
        };
        ahead.reach_from(0);
        ahead
    }

    /// Stamp the mapping generation from BEFORE the kernel queries.
    pub(super) fn seal(&mut self, mapping: (u64, u64)) {
        self.mapping = Some(mapping);
    }

    pub(super) fn valid_at(&self, mapping: (u64, u64)) -> bool {
        mapping.0 & 1 == 0 && self.mapping == Some(mapping)
    }

    pub(super) fn reusable_at(&self, mapping: (u64, u64)) -> bool {
        !super::mapping_epoch_on() || self.valid_at(mapping)
    }

    pub(super) fn held_at(&self, first: usize, last: usize, mapping: (u64, u64)) -> bool {
        self.reusable_at(mapping) && self.holds(first, last)
    }

    /// Whether one range asked holds all of `[first, last)`.
    pub(super) fn holds(&self, first: usize, last: usize) -> bool {
        let i = self.ranges.partition_point(|&(a, _)| a <= first);
        i > 0 && self.reach[i - 1] >= last
    }

    pub(super) fn push(&mut self, range: (usize, usize)) {
        let i = self.ranges.partition_point(|&r| r <= range);
        self.ranges.insert(i, range);
        self.reach_from(i);
    }

    /// `reach` again from range `i` on.
    fn reach_from(&mut self, i: usize) {
        self.reach.truncate(i);
        let mut far = i.checked_sub(1).map_or(0, |i| self.reach[i]);
        for &(_, b) in &self.ranges[i..] {
            far = far.max(b);
            self.reach.push(far);
        }
    }

    pub(super) fn clear(&mut self) {
        self.ranges.clear();
        self.reach.clear();
        self.mapping = None;
    }

    pub(super) fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }
}

/// Read by many threads at once (a submission's refreshes run on several),
/// written only to note an answer: the kernel is asked, and view memory
/// guarded, with the range held in [`ASKING`] and not under this lock. Under
/// one lock for all of it those threads ran one at a time: 22 of 96 looks at
/// the submitting thread, and one in six of those at the six threads beside
/// it, found it waiting for that lock (run pooloff1).
static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    written: BTreeMap::new(),
    sharded_pages: None,
    parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
    ahead: Ahead::new(),
    ahead_asked: 0,
    kept: false,
});

/// Opt-in measurements, separated by read and write mode. Counters are
/// updated after unlocking so instrumentation never extends a critical section.
#[cfg(feature = "diagnostics")]
static JOURNAL_PROFILE: [[std::sync::atomic::AtomicU64; 6]; 2] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 6] }; 2];

#[cfg(feature = "diagnostics")]
fn journal_profile_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_JOURNAL_LOCK_PROFILE").is_some_and(|v| v == "1"))
}

pub(super) struct JournalGuard<G> {
    guard: Option<G>,
    #[cfg(feature = "diagnostics")]
    sample: Option<(usize, std::time::Instant, u64, bool)>,
}
impl<G: std::ops::Deref> std::ops::Deref for JournalGuard<G> {
    type Target = G::Target;
    fn deref(&self) -> &Self::Target {
        self.guard.as_ref().unwrap().deref()
    }
}
impl<G: std::ops::DerefMut> std::ops::DerefMut for JournalGuard<G> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.guard.as_mut().unwrap().deref_mut()
    }
}
impl<G> Drop for JournalGuard<G> {
    fn drop(&mut self) {
        #[cfg(feature = "diagnostics")]
        let hold = self
            .sample
            .map(|(_, at, _, _)| at.elapsed().as_nanos() as u64);
        drop(self.guard.take());
        #[cfg(feature = "diagnostics")]
        if let (Some((mode, _, wait, contended)), Some(hold)) = (self.sample, hold) {
            use std::sync::atomic::Ordering::Relaxed;
            let c = &JOURNAL_PROFILE[mode];
            c[0].fetch_add(1, Relaxed);
            if contended {
                c[1].fetch_add(1, Relaxed);
            }
            c[2].fetch_add(wait, Relaxed);
            c[3].fetch_max(wait, Relaxed);
            c[4].fetch_add(hold, Relaxed);
            c[5].fetch_max(hold, Relaxed);
        }
    }
}

fn profiled_guard<G>(mode: usize, acquire: impl FnOnce() -> (G, bool)) -> JournalGuard<G> {
    #[cfg(feature = "diagnostics")]
    let start = journal_profile_enabled().then(std::time::Instant::now);
    let (guard, contended) = acquire();
    #[cfg(feature = "diagnostics")]
    let sample = start.map(|start| {
        let at = std::time::Instant::now();
        (
            mode,
            at,
            at.duration_since(start).as_nanos() as u64,
            contended,
        )
    });
    #[cfg(not(feature = "diagnostics"))]
    let _ = (mode, contended);
    JournalGuard {
        guard: Some(guard),
        #[cfg(feature = "diagnostics")]
        sample,
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn journal_profile_detail() -> String {
    if !journal_profile_enabled() {
        return String::new();
    }
    use std::sync::atomic::Ordering::Relaxed;
    let [r, w] = JOURNAL_PROFILE
        .each_ref()
        .map(|a| a.each_ref().map(|v| v.swap(0, Relaxed)));
    format!(
        "; journal_read_count={} journal_read_contended={} journal_read_wait_ns={} journal_read_wait_max_ns={} journal_read_hold_ns={} journal_read_hold_max_ns={} journal_write_count={} journal_write_contended={} journal_write_wait_ns={} journal_write_wait_max_ns={} journal_write_hold_ns={} journal_write_hold_max_ns={}",
        r[0], r[1], r[2], r[3], r[4], r[5], w[0], w[1], w[2], w[3], w[4], w[5]
    )
}

pub(super) fn journal() -> JournalGuard<std::sync::RwLockReadGuard<'static, Journal>> {
    profiled_guard(0, || {
        if let Ok(j) = JOURNAL.try_read() {
            return (j, false);
        }
        (
            waited(1, || JOURNAL.read().unwrap_or_else(|e| e.into_inner())),
            true,
        )
    })
}

pub(super) struct JournalWriteGuard {
    inner: JournalGuard<std::sync::RwLockWriteGuard<'static, Journal>>,
    publish: bool,
}
impl std::ops::Deref for JournalWriteGuard {
    type Target = Journal;
    fn deref(&self) -> &Journal {
        &self.inner
    }
}
impl std::ops::DerefMut for JournalWriteGuard {
    fn deref_mut(&mut self) -> &mut Journal {
        &mut self.inner
    }
}
impl Drop for JournalWriteGuard {
    fn drop(&mut self) {
        if self.publish {
            let value =
                if !std::thread::panicking() && self.inner.kept && !self.inner.ahead.is_empty() {
                    self.inner
                        .sharded_pages
                        .as_ref()
                        .map(|pages| super::sharded::Snapshot {
                            pages: pages.clone(),
                            ahead: self.inner.ahead.clone(),
                            asking: self.inner.ahead_asked,
                        })
                } else {
                    None
                };
            super::sharded::finish(value);
        }
    }
}
pub(super) fn journal_mut() -> JournalWriteGuard {
    let mut inner = profiled_guard(1, || {
        if let Ok(j) = JOURNAL.try_write() {
            return (j, false);
        }
        (
            waited(2, || JOURNAL.write().unwrap_or_else(|e| e.into_inner())),
            true,
        )
    });
    let publish = super::sharded::enabled();
    if publish {
        super::sharded::begin();
        inner
            .sharded_pages
            .get_or_insert_with(super::sharded::ShardedPages::new);
    }
    JournalWriteGuard { inner, publish }
}
/// Build shard replacements before entering the global commit section.
/// The callback runs under the same lock as the legacy operation, so the
/// asking number, dirty history and submission coverage are committed together.
pub(super) fn commit_batch<R>(
    writes: &[(usize, u16)],
    want_before: bool,
    finish: impl FnOnce(&mut Journal, u64) -> R,
) -> (R, Vec<u64>) {
    if super::sharded::transactions_enabled() && !writes.is_empty() {
        for _ in 0..2 {
            let base = { journal().sharded_pages.clone() };
            let Some(base) = base else {
                break;
            };
            let prepared =
                super::sharded::PreparedBatch::prepare(base, writes, parts_on(), want_before);
            let mut j = journal_mut();
            if j.sharded_pages
                .as_ref()
                .is_some_and(|p| prepared.matches(p))
            {
                let now = next_asking();
                let (mut before, retired) =
                    prepared.install(j.sharded_pages.as_mut().unwrap(), writes, now);
                let result = finish(&mut j, now);
                drop(j);
                drop(retired);
                super::sharded::resolve_previous(&mut before, now);
                super::sharded::transaction_stat(0);
                return (result, before);
            }
            drop(j);
            drop(prepared);
            super::sharded::transaction_stat(1);
        }
        super::sharded::transaction_stat(2);
    }
    let mut before = Vec::new();
    if want_before {
        before.reserve(writes.len());
    }
    let mut j = journal_mut();
    let now = next_asking();
    for &(page, mask) in writes {
        let previous = j.note(page, mask, now);
        if want_before {
            before.push(previous);
        }
    }
    let result = finish(&mut j, now);
    drop(j);
    (result, before)
}

#[cfg(test)]
mod mapping_epoch_tests {
    use super::*;
    #[test]
    fn ahead_epoch_rejects_remap_allocation_and_unsealed_evidence() {
        let mut a = Ahead::from(vec![(2, 9)]);
        assert!(!a.valid_at((2, 1)));
        a.seal((2, 1));
        assert!(a.valid_at((2, 1)));
        assert!(!a.valid_at((3, 1)));
        assert!(!a.valid_at((4, 1)));
        assert!(!a.valid_at((2, 2)));
        a.seal((3, 1));
        assert!(!a.valid_at((3, 1)));
        a.clear();
        assert!(!a.valid_at((3, 1)));
        assert!(!a.holds(2, 9));
    }
}
