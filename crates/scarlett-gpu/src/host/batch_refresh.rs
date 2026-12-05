//! batch refresh for Batch.
use super::*;
mod planning;

impl Batch {
    pub(super) fn add(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if self
            .ahead
            .get(&key)
            .is_some_and(|&(from, to)| from <= address && end <= to)
        {
            return;
        }
        match self.index.entry(key) {
            std::collections::hash_map::Entry::Occupied(at) => {
                let r = &mut self.refreshes[*at.get()];
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(self.refreshes.len());
                self.refreshes.push((shadow.clone(), address, end));
            }
        }
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    pub(super) fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let _prep = crate::prep_profile::span(crate::prep_profile::Scope::SubmitRefresh);
        // From here on it is refreshed around what the shaders write. (What
        // is in front of all the steps was, up to here.)
        if !self.front {
            self.ahead
                .remove(&(std::sync::Arc::as_ptr(shadow) as usize));
        }
        let Some(at) = self
            .index
            .remove(&(std::sync::Arc::as_ptr(shadow) as usize))
        else {
            return;
        };
        let _frametl = crate::frametl::scope(crate::frametl::REFRESH);
        let (shadow, from, to) = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index
                .insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        if !(crate::watch::light() && shadow.nothing_new(from, to - from)) {
            Self::update(&shadow, from, to);
        }
        #[cfg(feature = "diagnostics")]
        {
            let ns = started.elapsed().as_nanos() as u64;
            SPLIT[6].fetch_add(ns, Ordering::Relaxed);
            SPLIT[9].fetch_add(ns, Ordering::Relaxed);
            SPLIT[10].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Brings `[from, to)` of a copy up to date, timed.
    pub(super) fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        let started = std::time::Instant::now();
        let _one = crate::timeline::span("a copy's refresh");
        let copied = {
            let _profile = crate::prep_profile::span(crate::prep_profile::Scope::RefreshShadow);
            shadow.update(from, to - from)
        };
        let us = started.elapsed().as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, us, 0);
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    pub(super) fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.textures
            .insert(std::sync::Arc::as_ptr(staging) as *const () as usize)
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    pub(super) fn title_written(&mut self) {
        self.flush();
        self.ahead.clear();
        self.textures.clear();
    }

    /// The rest of [`Batch::refresh_front`]: `spans` brought up to date in
    /// front, and the textures `due`.
    pub(super) fn refresh_spans(
        &mut self,
        spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        due: Vec<std::sync::Arc<crate::texture::Staging>>,
        planning: crate::timeline::Span,
    ) {
        scarlett_core::profile_scope!("refresh_spans", 0);
        planning.end();
        self.front = true;
        for (shadow, from, to) in &spans {
            self.ahead
                .insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        #[cfg(feature = "diagnostics")]
        {
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
        }
        let _flush = crate::timeline::span("refreshes of copies");
        let started = std::time::Instant::now();
        let before = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed));
        // Those known to copy nothing are said so here, unless they are very
        // many: then beside the others.
        const FEW: usize = 256;
        let mut spans = spans;
        // (Renderer port #6: on the threads beside, whatever their number.)
        let many =
            spans.len() > FEW || crate::watch::port_guard_plan() && spans.len() + due.len() >= 4;
        if !many {
            let _profile = crate::prep_profile::span(crate::prep_profile::Scope::RefreshKnown);
            let _known = crate::timeline::span("refreshes in front: those known to copy nothing");
            #[cfg(feature = "diagnostics")]
            let all = spans.len();
            spans.retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add((all - spans.len()) as u64, Ordering::Relaxed);
        }
        let ahead = spans.len() > 1;
        if ahead {
            let ranges = spans
                .iter()
                .filter(|r| r.0.asked_ahead())
                .map(|r| (r.1, r.2));
            let _profile = crate::prep_profile::span(crate::prep_profile::Scope::RefreshAhead);
            crate::watch::ask_ahead(ranges);
        }
        #[cfg(feature = "diagnostics")]
        FLUSHES[3].fetch_add(spans.len() as u64, Ordering::Relaxed);
        let worker_profile = crate::prep_profile::span(crate::prep_profile::Scope::RefreshWorkers);
        let grain = if due.is_empty() && spans.len() >= 256 {
            4
        } else {
            1
        };
        crate::shadow::wide_each_chunked(spans.len() + due.len(), grain, move |i| {
            // The textures first: they are the longer pieces.
            let Some(i) = i.checked_sub(due.len()) else {
                let _profile =
                    crate::prep_profile::span(crate::prep_profile::Scope::RefreshTexture);
                due[i].refresh();
                return;
            };
            let (shadow, from, to) = &spans[i];
            if many && shadow.nothing_new(*from, *to - *from) {
                #[cfg(feature = "diagnostics")]
                FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                return;
            }
            Self::update(shadow, *from, *to);
        });
        drop(worker_profile);
        if ahead {
            crate::watch::ask_ahead_done();
        }
        // The time counted is the time it took, not the threads' sum.
        let took = started.elapsed().as_micros() as u64;
        let summed = std::array::from_fn::<_, 2, _>(|i| {
            PREPARING[[0, 2][i]]
                .load(Ordering::Relaxed)
                .saturating_sub(before[i])
        });
        PREPARING[2].fetch_sub(summed[1], Ordering::Relaxed);
        PREPARING[0].fetch_sub(summed[0], Ordering::Relaxed);
        PREPARING[0].fetch_add(took, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        SPLIT[6].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// The fills noted are done.
    pub(super) fn fill(&mut self) {
        // Below this many the threads cost more than they save.
        const FEW: usize = 96;
        const PART: usize = 64;
        if self.fills.is_empty() {
            return;
        }
        let profile = crate::prep_profile::counters();
        let _prep = profile.span(crate::prep_profile::Scope::SubmitFill);
        profile.add(crate::prep_profile::Counter::SubmitFillBatches, 1);
        let started = std::time::Instant::now();
        if self.fills.len() < FEW || fills_here() {
            for (dst, src, len) in self.fills.drain(..) {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        } else {
            profile.add(crate::prep_profile::Counter::SubmitFillParallelBatches, 1);
            self.fills = crate::shadow::wide_visit(
                std::mem::take(&mut self.fills),
                PART,
                |&(dst, src, len)| {
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                },
            );
            self.fills.clear();
        }
        let took = started.elapsed();
        PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        SPLIT[7].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }

    /// The textures due are brought up to date.
    pub(super) fn refresh_textures(&mut self) {
        let _prep = (!self.due.is_empty())
            .then(|| crate::prep_profile::span(crate::prep_profile::Scope::SubmitTextures));
        if self.due.len() < 2 || !wide_textures() {
            self.due.drain(..).for_each(|staging| staging.refresh());
            return;
        }
        let _textures = crate::timeline::span("textures brought up to date");
        // The time counted is the time it took, not the threads' sum.
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        self.due = crate::shadow::wide_visit(std::mem::take(&mut self.due), 1, |staging| {
            let _profile = crate::prep_profile::span(crate::prep_profile::Scope::RefreshTexture);
            staging.refresh();
        });
        self.due.clear();
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[2].fetch_sub(
            summed.saturating_sub(started.elapsed().as_micros() as u64),
            Ordering::Relaxed,
        );
    }

    pub(super) fn flush(&mut self) {
        if self.due.is_empty() && self.refreshes.is_empty() {
            self.index.clear();
            return;
        }
        let _profile = crate::slow_profile::scope(
            "refresh",
            "BatchRefresh::flush",
            self.refreshes.len() as u64,
            "ranges",
        );
        self.refresh_textures();
        self.index.clear();
        if self.refreshes.is_empty() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let (began, all) = (std::time::Instant::now(), self.refreshes.len());
        let _prep = crate::prep_profile::span(crate::prep_profile::Scope::SubmitRefresh);
        let _flush = crate::timeline::span("refreshes of copies");
        let _frametl = crate::frametl::scope(crate::frametl::REFRESH);
        self.flush_all();
        #[cfg(feature = "diagnostics")]
        {
            SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(all as u64, Ordering::Relaxed);
        }
    }

    pub(super) fn flush_all(&mut self) {
        let _profile = crate::slow_profile::scope("refresh", "BatchRefresh::flush_all", 0, "none");
        // Most of a flush's copies are as they were: they are told so here,
        // from what the submission's asking found, before anything is asked
        // and any thread woken. (Thousands of them, the heap's buffer views
        // once a frame: on the threads, below.)
        const FEW: usize = 256;
        let light = crate::watch::light();
        // Renderer port #6: looked at on the threads beside, below.
        let beside =
            light && crate::watch::port_guard_plan() && wide_refresh() && self.refreshes.len() >= 4;
        if light && self.refreshes.len() <= FEW && !beside {
            let _profile = crate::prep_profile::span(crate::prep_profile::Scope::RefreshKnown);
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            let all = self.refreshes.len();
            self.refreshes
                .retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add((all - self.refreshes.len()) as u64, Ordering::Relaxed);
        }
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = self.refreshes.len() > 1;
        if ahead {
            let started = std::time::Instant::now();
            let ranges = self
                .refreshes
                .iter()
                .filter(|r| r.0.asked_ahead())
                .map(|r| (r.1, r.2));
            let _profile = crate::prep_profile::span(crate::prep_profile::Scope::RefreshAhead);
            crate::watch::ask_ahead(ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let worker_profile = crate::prep_profile::span(crate::prep_profile::Scope::RefreshWorkers);
        if wide_refresh() && self.refreshes.len() >= 4 {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            FLUSHES[3].fetch_add(self.refreshes.len() as u64, Ordering::Relaxed);
            let check = light && (self.refreshes.len() > FEW || beside);
            let grain = if self.refreshes.len() >= 256 { 4 } else { 1 };
            self.refreshes = crate::shadow::wide_visit(
                std::mem::take(&mut self.refreshes),
                grain,
                move |(shadow, from, to)| {
                    if check && shadow.nothing_new(*from, *to - *from) {
                        #[cfg(feature = "diagnostics")]
                        FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    Self::update(shadow, *from, *to);
                },
            );
            self.refreshes.clear();
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            PREPARING[0].fetch_sub(
                summed.saturating_sub(started.elapsed().as_micros() as u64),
                Ordering::Relaxed,
            );
        } else {
            for (shadow, from, to) in self.refreshes.drain(..) {
                Self::update(&shadow, from, to);
            }
        }
        drop(worker_profile);
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}
