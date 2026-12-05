//! refresh for Shadow.
use super::*;
mod copy;
mod plan;
mod scratch;

thread_local! {
    static REFRESH_WRITES: std::cell::RefCell<Vec<(usize, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}
static FAST_CLEAN_HITS: AtomicU64 = AtomicU64::new(0);
static FAST_CLEAN_BYTES: AtomicU64 = AtomicU64::new(0);
static FAST_REVALIDATION_MISSES: AtomicU64 = AtomicU64::new(0);

fn fast_refresh_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_SHADOW_REFRESH_FAST").is_none_or(|v| v != "0"))
}

pub(crate) fn refresh_fast_stats() -> (u64, u64, u64) {
    (
        FAST_CLEAN_HITS.load(Ordering::Relaxed),
        FAST_CLEAN_BYTES.load(Ordering::Relaxed),
        FAST_REVALIDATION_MISSES.load(Ordering::Relaxed),
    )
}

impl Shadow {
    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from >= to {
            return 0;
        }
        let mut busy: crate::small_list::Few<(usize, usize), 8> = Default::default();
        {
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            for &(a, e) in pending.iter().filter(|&&(a, e)| a < to && e > from) {
                busy.push((a, e));
            }
        }
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for &(a, e) in busy.iter() {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new`). `false` if it would have to ask.
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from >= to {
            return true;
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return false;
        }
        // Around ranges shaders are writing the refresh asks gap by gap.
        if self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(a, e)| a < to && e > from)
        {
            return false;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let same =
            crate::watch::nothing_new(from, to, start / PAGE, &copied, self.ranged(from, to));
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        same
    }

    /// The latest asking after which a range that holds `[from, to)` was
    /// taken whole (0: none is known). The caller holds `copied`'s lock.
    pub(super) fn ranged(&self, from: usize, to: usize) -> u64 {
        let ranged = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
        ranged
            .iter()
            .filter(|r| r.0 <= from && to <= r.1)
            .map(|r| r.2)
            .max()
            .unwrap_or(0)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    pub(super) fn update_free(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            let copied = if fast_refresh_enabled() {
                REFRESH_WRITES.with(|scratch| {
                    if let Ok(mut entries) = scratch.try_borrow_mut() {
                        let result = self.update_watched(from, to, &mut entries);
                        // Do not retain oversized transient journals per worker.
                        if entries.capacity() > 16384 {
                            *entries = Vec::new();
                        }
                        result
                    } else {
                        // Reentrant callers must never borrow the same scratch twice.
                        self.update_watched(from, to, &mut Vec::new())
                    }
                })
            } else {
                let written = {
                    let _profile =
                        crate::prep_profile::span(crate::prep_profile::Scope::RefreshWatch);
                    crate::watch::writes(from, to, true)
                };
                written.map(|(now, written)| {
                    self.mark_watched(from, to);
                    let _profile =
                        crate::prep_profile::span(crate::prep_profile::Scope::RefreshStale);
                    self.copy_stale(from, to, now, &written)
                })
            };
            if let Some(copied) = copied {
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        {
            let _profile = crate::prep_profile::span(crate::prep_profile::Scope::RefreshWhole);
            self.copy(from, to);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    fn mark_watched(&self, from: usize, to: usize) {
        let guarded =
            crate::watch::guarded(from, to) || self.watched.load(Ordering::Relaxed) == GUARDED;
        self.watched
            .store(if guarded { GUARDED } else { 1 }, Ordering::Relaxed);
    }

    fn update_watched(
        &self,
        from: usize,
        to: usize,
        entries: &mut Vec<(usize, u64)>,
    ) -> Option<usize> {
        // Snapshot coverage, but never hold the shadow lock during kernel
        // sampling or guard installation.
        let since = if crate::watch::light() {
            let _copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            self.ranged(from, to)
        } else {
            0
        };
        let (mut now, clean) = {
            let _profile = crate::prep_profile::span(crate::prep_profile::Scope::RefreshWatch);
            crate::watch::writes_refresh_into(from, to, true, since, entries)?
        };
        if clean {
            self.mark_watched(from, to);
            let _profile = crate::prep_profile::span(crate::prep_profile::Scope::RefreshStale);
            let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            // Coverage can be evicted by another refresh between the snapshot
            // and sampling. Never consume a filtered answer without proof.
            if self.ranged(from, to) >= since {
                self.note_clean_range(from, to, now);
                FAST_CLEAN_HITS.fetch_add(1, Ordering::Relaxed);
                FAST_CLEAN_BYTES.fetch_add((to - from) as u64, Ordering::Relaxed);
                return Some(0);
            }
            drop(copied);
            FAST_REVALIDATION_MISSES.fetch_add(1, Ordering::Relaxed);
            // Re-query with no baseline: the full journal is required.
            let _profile = crate::prep_profile::span(crate::prep_profile::Scope::RefreshWatch);
            now = crate::watch::writes_refresh_into(from, to, true, 0, entries)?.0;
        }
        self.mark_watched(from, to);
        let _profile = crate::prep_profile::span(crate::prep_profile::Scope::RefreshStale);
        Some(self.copy_stale(from, to, now, entries))
    }

    /// Caller holds copied's lock.
    fn note_clean_range(&self, from: usize, to: usize, now: u64) {
        CLEAN_RANGE_HITS.fetch_add(1, Ordering::Relaxed);
        CLEAN_RANGE_BYTES.fetch_add((to - from) as u64, Ordering::Relaxed);
        let mut covered = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
        covered[0] = (from, to, now);
        if to - from >= covered[1].1 - covered[1].0 {
            covered[1] = (from, to, now);
        }
    }

    /// Diagnostic (`SCARLETT_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    pub(super) fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("SCARLETT_REFRESH_CHECK").is_some_and(|v| v == "1"))
        {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe {
                    std::slice::from_raw_parts(self.reference_data(at - start, n).cast_const(), n)
                };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (SCARLETT_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    pub(super) fn copy_stale(
        &self,
        from: usize,
        to: usize,
        now: u64,
        written: &[(usize, u64)],
    ) -> usize {
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());

        // Pages the range holds in part are never noted in `copied`, and
        // were copied again at every refresh of the range, written or not:
        // of the heap's buffer views alone two ends for each of 4,400
        // copies, every frame. A range that was taken whole, and not written
        // since, is as it was.
        let ranged = if crate::watch::light() {
            self.ranged(from, to)
        } else {
            0
        };
        // The existing range stamp proves full coverage. The current
        // write journal has already been queried under the normal policy.
        // Skip the per-page walk if every recorded write predates it.
        if unchanged_ranged(ranged, written) {
            self.note_clean_range(from, to, now);
            return 0;
        }
        let bytes = scratch::with_plan(|scratch| {
            plan::refresh(
                self.start as usize,
                (self.start + self.len) as usize,
                &mut copied,
                from,
                to,
                now,
                ranged,
                written,
                &mut scratch.runs,
                &mut scratch.again_at,
            );
            crate::watch::parts_written_into(&scratch.again_at, &mut scratch.masks);
            let filtered = crate::watch::by_parts_into(
                &scratch.runs,
                &scratch.again_at,
                &scratch.masks,
                &mut scratch.filtered,
            );
            let runs = if filtered {
                &scratch.filtered
            } else {
                &scratch.runs
            };
            self.take_all(runs, &mut scratch.parallel)
        });
        if crate::watch::light() {
            // All of the range is in the copy as of this asking.
            let mut ranged = self.ranged.lock().unwrap_or_else(|e| e.into_inner());
            ranged[0] = (from, to, now);
            if to - from >= ranged[1].1 - ranged[1].0 {
                ranged[1] = (from, to, now);
            }
        }
        bytes
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    fn take_all(
        &self,
        runs: &[(usize, usize, bool)],
        parallel: &mut Vec<(usize, usize, bool)>,
    ) -> usize {
        const LONG: usize = 1 << 20;
        const PART: usize = 256 << 10;
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes < LONG || !crate::watch::light() {
            for &(from, to, known) in runs {
                self.take(from, to, known);
            }
            return bytes;
        }
        parallel.clear();
        parallel.reserve(bytes / PART + runs.len());
        for &(from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + PART).min(to);
                parallel.push((at, next, known));
                at = next;
            }
        }
        let this = std::ptr::from_ref(self) as usize;
        let _profile = crate::prep_profile::span(crate::prep_profile::Scope::RefreshParallel);
        *parallel = wide_visit(std::mem::take(parallel), 1, move |&(from, to, known)| {
            // SAFETY: wide_visit returns the allocation only after every
            // worker completed. The disjoint ranges remain inside self.
            let this = unsafe { &*(this as *const Shadow) };
            this.take(from, to, known);
        });
        parallel.clear();
        bytes
    }
}
