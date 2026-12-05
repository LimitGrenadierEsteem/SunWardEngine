//! submission scheduler for Host.
use super::*;
#[path = "submission_packet.rs"]
mod submission_packet;

// Hold-time follows the returned guard into late flight publication,
// rather than ending at the return from Host::submit().
pub(super) struct ProfiledSubmissionGuard<'a> {
    guard: Option<std::sync::MutexGuard<'a, u64>>,
    acquired: Option<std::time::Instant>,
}
impl<'a> ProfiledSubmissionGuard<'a> {
    fn new(guard: std::sync::MutexGuard<'a, u64>) -> Self {
        Self {
            guard: Some(guard),
            acquired: crate::prep_profile::enabled().then(std::time::Instant::now),
        }
    }
}
impl std::ops::Deref for ProfiledSubmissionGuard<'_> {
    type Target = u64;
    fn deref(&self) -> &u64 {
        self.guard.as_deref().expect("held submission lock")
    }
}
impl std::ops::DerefMut for ProfiledSubmissionGuard<'_> {
    fn deref_mut(&mut self) -> &mut u64 {
        self.guard.as_deref_mut().expect("held submission lock")
    }
}
impl Drop for ProfiledSubmissionGuard<'_> {
    fn drop(&mut self) {
        let held = self.acquired.map(|at| at.elapsed());
        drop(self.guard.take());
        if let Some(held) = held {
            crate::prep_profile::observe(crate::prep_profile::Scope::SubmitLockHold, held);
        }
    }
}

mod capacity;
mod dispatch;
mod publication;
mod refresh_plan;
mod settlement;
use capacity::{
    admission_limit, byte_capacity_ready, flight_byte_limit, flight_capacity_ready,
    observe_flight_bytes, transient_bytes, unlocked_backpressure, wait_capacity,
};
pub(super) use capacity::{flight_byte_stats, unlocked_wait_stats};
use refresh_plan::RefreshSpanPlan;
pub(super) use refresh_plan::refresh_plan_stats;

impl Host {
    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        // Behind what the title's queues were given before it.
        crate::queue::before_sync();
        let _ = self.submit(runs, &[], false, true);
    }

    /// Runs a closed internal upload-only host list synchronously without
    /// draining title queues (`queue::before_sync`), so it is deadlock-safe
    /// when invoked from `SCARLETT_THIN=1` worker threads. Settles in-flight
    /// GPU work and waits for the upload list's fence before returning.
    pub(crate) fn execute_sync_internal(&self, list: &HostList) {
        let _ = self.submit(&[list], &[], false, true);
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
        let _profile = crate::slow_profile::scope(
            "submission",
            "Host::execute_late",
            lists.len() as u64,
            "command_lists",
        );
        self.execute_parts(lists, order, &[]);
    }

    /// [`Host::execute_late`] of parts of submissions in one: another begins
    /// at each place of `order` in `parts` ([`joins`]).
    pub(crate) fn execute_parts(
        &self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        parts: &[usize],
    ) {
        let _profile = crate::slow_profile::scope(
            "submission",
            "Host::execute_parts",
            lists.len() as u64,
            "command_lists",
        );
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        late_threads();
        let plan = crate::prep_profile::span(crate::prep_profile::Scope::DispatchPlan);
        // Keep the list of borrowed runs alive until submit returns.
        // One list stays on the stack, larger batches allocate once.
        let one;
        let many;
        let runs = if let [i] = order.as_slice() {
            one = [lists[*i].host()];
            &one[..]
        } else {
            many = order.iter().map(|&i| lists[i].host()).collect::<Vec<_>>();
            &many[..]
        };
        let cut = if runs.len() > 1 {
            card_steps::cut_for(runs)
        } else {
            None
        };
        drop(plan);
        if let Some(cut) = cut {
            match split(lists, order, cut) {
                Ok([(lists, order), (more, behind)]) => {
                    let first: Vec<usize> = parts.iter().copied().filter(|&p| p < cut).collect();
                    let second: Vec<usize> = parts
                        .iter()
                        .filter(|&&p| p > cut)
                        .map(|p| p - cut)
                        .collect();
                    self.execute_parts(lists, order, &first);
                    self.execute_parts(more, behind, &second);
                }
                Err((lists, order)) => self.send_late(lists, order, parts),
            }
            return;
        }
        let sent = self.prepare_late(runs, parts);
        self.publish_late(lists, order, sent);
    }

    fn prepare_late<'a>(
        &'a self,
        runs: &[&HostList],
        parts: &[usize],
    ) -> Option<(ProfiledSubmissionGuard<'a>, Sent)> {
        let _phase = crate::slow_profile::scope(
            "submission",
            "prepare_and_submit",
            runs.len() as u64,
            "lists",
        );
        self.submit(runs, parts, true, true)
    }

    fn send_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        let sent = if let [i] = order.as_slice() {
            self.prepare_late(&[lists[*i].host()], parts)
        } else {
            let runs: Vec<_> = order.iter().map(|&i| lists[i].host()).collect();
            self.prepare_late(&runs, parts)
        };
        self.publish_late(lists, order, sent);
    }

    fn publish_late(
        &self,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        sent: Option<(ProfiledSubmissionGuard<'_>, Sent)>,
    ) {
        let Some((mut submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let number = sent.number;
        let told = !sent.writes.is_empty();
        let sizes = crate::memory::asked_sizes(order.iter().map(|&i| lists[i].host()));
        // Snapshot the limit outside the relay predicate. A changing
        // budget must not move the goalpost of an in-progress wait.
        let incoming_lists = order.len();
        let base_limit = late_most();
        let byte_limit = flight_byte_limit();
        let (most, flight_limit) = {
            let _phase = crate::slow_profile::scope(
                "submission",
                "publish_flight",
                order.len() as u64,
                "lists",
            );
            let mut line = line();
            line.observe_gpu_pressure_with(incoming_lists);
            let flight_limit = crate::residency::adaptive_submit_depth(base_limit, 16);
            publication::publish(&mut line, *submitted, sent, lists, order, incoming_lists);
            let most = line.lists >= flight_limit
                || !byte_capacity_ready(line.transient_bytes, 0, byte_limit);
            line.observe_gpu_pressure();
            (most, flight_limit)
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        let backpressure = crate::slow_profile::scope(
            "submission",
            "flight_backpressure",
            flight_limit as u64,
            "limit",
        );
        if told && !late_writes() {
            self.settle(&mut submitted, WHY_WRITES);
        } else if sizes {
            self.settle(&mut submitted, WHY_READ);
        } else if most && unlocked_backpressure() {
            // Flight, ranges, ownership and bottom-of-pipe writes are already
            // published under LINE. The next producer must pass admission
            // again under submitted before it may issue additional GPU work.
            drop(submitted);
            let began = std::time::Instant::now();
            wait_capacity(flight_limit, byte_limit, 0, Some(number), true);
            if flight_limit < base_limit {
                crate::residency::note_submit_backpressure(
                    true,
                    began.elapsed().as_micros() as u64,
                );
            }
            drop(backpressure);
            land();
            return;
        } else if most {
            let began = std::time::Instant::now();
            if relay_exact() {
                relay_wait(WHY_MOST, |line| line.lists < flight_limit);
            } else {
                self.settle(&mut submitted, WHY_MOST);
            }
            if flight_limit < base_limit {
                crate::residency::note_submit_backpressure(
                    true,
                    began.elapsed().as_micros() as u64,
                );
            }
        } else {
            LINE_MOVED.notify_one();
        }
        drop(backpressure);
        drop(submitted);
        let _landing = crate::timeline::span("landed lists reset and given back");
        land();
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    pub(super) fn execute_own(&self, list: &HostList) -> u64 {
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], &[], true, false) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            publication::publish(&mut line, *submitted, sent, Vec::new(), Vec::new(), 1);
            line.observe_gpu_pressure();
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// Bounded private preparation. Retain the eligible staging owners
    /// under the list lock; schedule outside it.
    fn prefetch_texture_prefix(list: &HostList) {
        if !crate::texture::prepared::enabled() || crate::residency::pressured() {
            return;
        }
        let _phase = crate::slow_profile::scope("submission", "texture_prefix_prefetch", 0, "none");
        let mut candidates: [Option<std::sync::Arc<crate::texture::Staging>>; 8] =
            [const { None }; 8];
        let mut n = 0;
        {
            let deferred = list.deferred();
            for step in deferred.copies.iter().take(128) {
                match step {
                    Step::Texture(staging, ..) => {
                        if !candidates[..n]
                            .iter()
                            .flatten()
                            .any(|s| std::sync::Arc::ptr_eq(s, staging))
                        {
                            candidates[n] = Some(staging.clone());
                            n += 1;
                            if n == candidates.len() {
                                break;
                            }
                        }
                    }
                    Step::Copy(..)
                    | Step::Run(_)
                    | Step::Placed(_)
                    | Step::GpuWrite(..)
                    | Step::Host(..)
                    | Step::Plane(..) => break,
                    Step::Fill(..) | Step::Refresh(..) => {}
                }
            }
        }
        for staging in candidates.iter().flatten() {
            crate::texture::prepared::enqueue(staging);
        }
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    ///
    /// `parts`: the lists of `runs` at which another part begins
    /// ([`joins`]): those go to the queue in calls of their own, one after the
    /// other, as they would have.
    pub(super) fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        parts: &[usize],
        late: bool,
        profile_lists: bool,
    ) -> Option<(ProfiledSubmissionGuard<'a>, Sent)> {
        scarlett_core::profile_scope!("submit", runs.len());
        // Only caller-owned lists have the matching read_backs completion hook.
        // The card-steps list prepended below and execute_own's retained present
        // copy must not create tracked uses without that completion callback.
        let profile_runs = runs;
        let packet = submission_packet::SubmissionPacket::capture(profile_runs);
        if profile_lists && let Some(list) = runs.first() {
            Self::prefetch_texture_prefix(list);
        }
        crate::residency::recover_physical_before_submit();
        let refresh_plan = RefreshSpanPlan::capture(runs);
        // Reserve CPU-only scratch storage before acquiring the submission lock.
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * (runs.len() + 1));
        let mut firsts = Vec::with_capacity(runs.len() + 1);
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut stage = crate::timeline::span("submit: the submission lock");
        let _frametl = crate::frametl::root(crate::frametl::PREP);
        crate::frametl::count(1);
        let submitted = {
            let _profile = crate::prep_profile::span(crate::prep_profile::Scope::SubmitLockAcquire);
            let _lock = crate::frametl::scope(crate::frametl::LOCK);
            self.submitted.lock().unwrap_or_else(|e| e.into_inner())
        };
        let mut submitted = ProfiledSubmissionGuard::new(submitted);
        #[cfg(feature = "diagnostics")]
        let mut capacity_wait_time = std::time::Duration::ZERO;
        if late && unlocked_backpressure() {
            loop {
                // Check under the same mutex used to send and publish flights.
                // No reservation is needed: only this owner can add a flight.
                // The submitted guard serializes preparation. Sample
                // list-owned bytes before LINE, avoiding nested deferred
                // locks on the relay's publication critical section.
                let byte_limit = flight_byte_limit();
                let incoming = if byte_limit != 0 {
                    transient_bytes(runs)
                } else {
                    0
                };
                let state = line();
                state.observe_gpu_pressure_with(runs.len());
                let limit = admission_limit(
                    crate::residency::adaptive_submit_depth(late_most(), 16),
                    runs.len(),
                );
                if flight_capacity_ready(&state, limit, byte_limit, incoming, None) {
                    break;
                }
                drop(state);
                drop(submitted);
                #[cfg(feature = "diagnostics")]
                let waiting = std::time::Instant::now();
                stage.next("submit: capacity outside submission lock");
                wait_capacity(limit, byte_limit, incoming, None, false);
                #[cfg(feature = "diagnostics")]
                {
                    capacity_wait_time += waiting.elapsed();
                }
                stage.next("submit: reacquiring submission lock");
                let _profile =
                    crate::prep_profile::span(crate::prep_profile::Scope::SubmitLockAcquire);
                submitted = ProfiledSubmissionGuard::new(
                    self.submitted.lock().unwrap_or_else(|e| e.into_inner()),
                );
            }
        }
        if let Some(packet) = &packet {
            packet.observe(profile_runs, "lock_acquired");
        }
        crate::frametl::set(crate::frametl::PREP_CHECK);
        let was_working = working(true);
        submitting(1, runs.len());
        #[cfg(feature = "diagnostics")]
        let ahead = Split::begin();
        #[cfg(feature = "diagnostics")]
        SPLIT[11].fetch_add(
            called
                .elapsed()
                .saturating_sub(capacity_wait_time)
                .as_nanos() as u64,
            Ordering::Relaxed,
        );
        stage.next("submit: steps given to the card");
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        // Or the reads are done on the card, behind the flights.
        let _dependency_attempt = DependencyAttempt::begin();
        let mut dependency_wait = DependencyWait::new();
        let own = {
            let _phase = crate::slow_profile::scope(
                "submit_phase",
                "card_steps",
                runs.len() as u64,
                "lists",
            );
            if late { self.card_steps(runs) } else { None }
        };
        #[cfg(feature = "diagnostics")]
        ahead.part(12);
        stage.next("submit: waiting for flights it reads from");
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if own.is_none()
            && let Some(why) = late_blocked(runs, &mut dependency_wait)
        {
            let relay = relay_exact() && why == WHY_READ;
            let dependency_began = dependency_wait.begin_wait(why, relay, *submitted, &self.fence);
            if relay {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| {
                    blocked_by(&line.written, runs, false).is_none()
                        && !card_steps::copied_read(&card_steps::copies(line), runs)
                });
            } else {
                self.settle(&mut submitted, why);
            }
            dependency_wait.end_wait(dependency_began, *submitted);
        }
        #[cfg(feature = "diagnostics")]
        ahead.part(13);
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted.
        let heaps_synced = {
            let _profile = crate::prep_profile::span(crate::prep_profile::Scope::SubmitHeapBegin);
            crate::descriptor::begin_sync_heaps()
        };
        // That list runs first, and is one of the submission's from here on.
        let with: Vec<&HostList>;
        let runs = match &own {
            Some(own) => {
                with = std::iter::once(own.list())
                    .chain(runs.iter().copied())
                    .collect();
                &with[..]
            }
            None => runs,
        };
        // The usual case has no synthetic list. Borrow its original cuts
        // rather than allocate a copy under the submission mutex.
        let adjusted_parts: Vec<usize>;
        let parts = if own.is_some() {
            adjusted_parts = parts.iter().map(|&n| n + 1).collect();
            adjusted_parts.as_slice()
        } else {
            parts
        };
        stage.next("submit: the sweep");
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !behind {
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present()
            && now_ms() > SWEPT.load(Ordering::Relaxed) + 1500
            && (periodic_sweep_needed() || upcheck::on())
        {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for enabled maintenance.
            // SCARLETT_SWEEP=0 without in-place or upload diagnostics has
            // nothing to reclaim or probe, so no queue drain is needed.
            self.settle(&mut submitted, WHY_SYNC);
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        let behind = late && flying();
        stage.next("submit: gathering what to ask about");
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        ahead.part(14);
        #[cfg(feature = "diagnostics")]
        let lock = (started - called)
            .saturating_sub(capacity_wait_time)
            .as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        // Where each run's lists start in `lists`.
        let mut batch = Batch::default();
        #[cfg(feature = "diagnostics")]
        let split = Split::begin();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        let prep = crate::prep_profile::counters();
        let prep_watch = prep.span(crate::prep_profile::Scope::SubmitWatch);
        crate::frametl::set(crate::frametl::PREP_ASK);
        // One write-watch asking for everything the submission refreshes
        // (`SCARLETT_ASK_ONCE`): per copy, the span of its refreshed ranges.
        if crate::watch::once() {
            let ranges = refresh_plan
                .as_ref()
                .and_then(|plan| plan.ranges(runs))
                .unwrap_or_else(|| {
                    let mut spans: ByCopy<(usize, usize)> = ByCopy::default();
                    for list in runs {
                        for step in &list.deferred().copies {
                            if let Step::Refresh(shadow, address, len) = step
                                && shadow.asked_ahead()
                            {
                                let span = spans
                                    .entry(std::sync::Arc::as_ptr(shadow) as usize)
                                    .or_insert((*address, *address + *len));
                                *span = (span.0.min(*address), span.1.max(*address + *len));
                            }
                        }
                    }
                    spans.into_values().collect::<Vec<_>>()
                });
            #[cfg(feature = "diagnostics")]
            SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
            stage.next("submit: asking the write watch");
            {
                let _phase = crate::slow_profile::scope(
                    "submit_phase",
                    "ask_once",
                    ranges.len() as u64,
                    "ranges",
                );
                crate::watch::ask_once(&ranges);
            }
            #[cfg(feature = "diagnostics")]
            split.part(0);
            stage.next("submit: title bytes under flights' writes");
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if upcheck::on() {
                upcheck::order(runs);
                if behind {
                    upcheck::reads(runs);
                }
            }
            let stale = if behind {
                stale_under_flights(runs)
            } else {
                Vec::new()
            };
            if !stale.is_empty() {
                let settling = std::time::Instant::now();
                self.settle_stale(&mut submitted, runs, stale, &ranges);
                let took = settling.elapsed();
                settled += took;
                crate::prep_profile::observe(crate::prep_profile::Scope::SubmitSettled, took);
            }
        } else if behind && !stale_under_flights(runs).is_empty() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_STALE);
            let took = settling.elapsed();
            settled += took;
            crate::prep_profile::observe(crate::prep_profile::Scope::SubmitSettled, took);
        }
        #[cfg(feature = "diagnostics")]
        split.part(1);
        drop(prep_watch);
        let prep_steps = prep.span(crate::prep_profile::Scope::SubmitSteps);
        // What flights in the air may write.
        let air = line().written.clone();
        stage.next("submit: refreshes ahead of writes");
        crate::frametl::set(crate::frametl::PREP_STEPS);
        {
            let _phase = crate::slow_profile::scope(
                "submit_phase",
                "refresh_front",
                runs.len() as u64,
                "lists",
            );
            if refresh_front() {
                batch.refresh_front(runs, parts);
            } else if ahead_of_writes() {
                batch.refresh_ahead(runs, |list, i| {
                    own.as_ref().is_some_and(|own| own.takes(list, i))
                });
            }
        }
        stage.next("submit: the lists' steps");
        let mut texture_preludes =
            texture_prelude::Uploads::new(if crate::texture::prelude_upload_enabled() {
                let limit = flight_byte_limit();
                if limit == 0 {
                    u64::MAX
                } else {
                    let in_flight = line().transient_bytes;
                    limit
                        .saturating_sub(in_flight)
                        .saturating_sub(transient_bytes(runs))
                }
            } else {
                0
            });
        for list in runs {
            let mut uploads = texture_preludes.list(self);
            list.run_deferred(
                &mut batch,
                &air,
                |i| own.as_ref().is_some_and(|own| own.takes(list, i)),
                &mut uploads,
            );
            firsts.push(lists.len());
            if let Some(upload) = uploads.finish(&mut batch) {
                lists.push(Some(upload));
            }
            if let Some(prelude) = list.prelude() {
                lists.push(Some(prelude));
            }
            lists.push(list.list.cast().ok());
        }
        // The profiler times the layer's card steps list on its own.
        if own.is_some()
            && let Some((ahead, token)) =
                crate::gpuprof::inline(&self.queue, crate::gpuprof::Kind::OwnSteps)
        {
            let end = firsts.get(1).copied().unwrap_or(lists.len());
            let mut moved = 1;
            if let Some(behind) = crate::gpuprof::inline_end(token) {
                lists.insert(end, Some(behind));
                moved += 1;
            }
            lists.insert(firsts[0], Some(ahead));
            for f in firsts.iter_mut().skip(1) {
                *f += moved;
            }
        }
        {
            let _phase = crate::slow_profile::scope("submit_phase", "fill", 0, "none");
            batch.fill();
        }
        stage.next("submit: the last refreshes");
        crate::frametl::set(crate::frametl::PREP_SNAP);
        {
            let _phase = crate::slow_profile::scope("submit_phase", "refresh_flush", 0, "none");
            batch.flush();
        }
        crate::watch::ask_once_end();
        #[cfg(feature = "diagnostics")]
        split.part(2);
        drop(prep_steps);
        stage.next("submit: snapshots");
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            let _prep = prep.span(crate::prep_profile::Scope::SubmitSnapshots);
            let _phase = crate::slow_profile::scope("submit_phase", "snapshots", 0, "none");
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(
                crate::copystat::C::SnapshotUs,
                snapshots.elapsed().as_micros() as u64,
            );
        }
        #[cfg(feature = "diagnostics")]
        split.part(3);
        stage.next("submit: copies in the card's memory");
        crate::frametl::set(crate::frametl::PREP_CARD);
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let prep_card = prep.span(crate::prep_profile::Scope::SubmitCard);
        let flown = late && relay();
        if flown && self.card_results_low() {
            let settling = std::time::Instant::now();
            let _area = crate::frametl::scope(crate::frametl::WAIT);
            self.settle(&mut submitted, WHY_MOST);
            let took = settling.elapsed();
            settled += took;
            crate::prep_profile::observe(crate::prep_profile::Scope::SubmitSettled, took);
        }
        // What shaders may write through views they pick: last, so that no
        // refresh of this submission leaves it alone.
        let picked = crate::picked::declare(runs);
        for (shadow, at, len) in &picked.written {
            shadow.writing(*at, *len);
        }
        let declared = declared_writes(runs);
        let card = {
            let _phase = crate::slow_profile::scope(
                "submit_phase",
                "card_before",
                declared.len() as u64,
                "ranges",
            );
            let covering_direct_fence = (*submitted).checked_add(1).filter(|v| *v != u64::MAX)
                .unwrap_or_else(|| fail(format_args!("submission fence exhausted")));
            self.card_before(&declared, &picked, flown, covering_direct_fence)
        };
        // The sends are taken: from here on the references hold what the
        // copies in the lists put.
        for (shadow, at, bytes) in batch.placed.drain(..) {
            shadow.placed_copy(at, &bytes);
        }
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            let timed = crate::gpuprof::inline(&self.queue, crate::gpuprof::Kind::Check);
            let token = timed.map(|(ahead, token)| {
                lists.push(Some(ahead));
                token
            });
            lists.push(Some(check));
            if let Some(behind) = token.and_then(crate::gpuprof::inline_end) {
                lists.push(Some(behind));
            }
        }
        #[cfg(feature = "diagnostics")]
        split.part(4);
        drop(prep_card);
        let prep_heaps = prep.span(crate::prep_profile::Scope::SubmitHeaps);
        stage.next("submit: waiting for the heaps' records");
        crate::frametl::set(crate::frametl::PREP_SEND);
        {
            let _profile = prep.span(crate::prep_profile::Scope::SubmitHeapJoin);
            drop(heaps_synced);
        }
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        {
            let _profile = prep.span(crate::prep_profile::Scope::SubmitHeapWaitingViews);
            crate::descriptor::make_waiting();
        }
        #[cfg(feature = "diagnostics")]
        split.part(15);
        drop(prep_heaps);
        let prepared = std::time::Instant::now();
        stage.next("submit: sending");
        if let Some(packet) = &packet {
            packet.observe(profile_runs, "before_send");
        }
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            lists.insert(0, Some(ahead));
            lists.push(Some(behind));
            firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        if late {
            #[cfg(feature = "diagnostics")]
            if let Some([front, behind]) = self.span_lists() {
                lists.insert(0, Some(front));
                lists.push(Some(behind));
                firsts.iter_mut().for_each(|first| *first += 1);
            }
            let commands = dispatch::Commands {
                lists: &lists,
                firsts: &firsts,
                runs,
                profile_runs,
                profile_lists,
                texture_preludes: &texture_preludes,
                #[cfg(feature = "diagnostics")]
                sending,
                #[cfg(feature = "diagnostics")]
                stamp,
            };
            let (mut audit, signalled) = self.issue_late(commands, parts, &mut submitted);
            stage.next("submit: noting what is in the air");
            if let Err(e) = signalled {
                fail(format_args!(
                    "a submission sent ahead could not be followed by a signal ({e})"
                ));
            }
            audit.mark_signalled();
            audit_rt_submission(self, profile_runs, *submitted);
            #[cfg(feature = "diagnostics")]
            split.part(5);
            let back = crate::picked::with(declared, &picked.written);
            let mut texture_back_ranges = Vec::new();
            let mut writes = Vec::new();
            for list in runs {
                let deferred = list.deferred();
                texture_back_ranges.extend(
                    deferred
                        .texture_backs
                        .iter()
                        .map(crate::texback::Back::range),
                );
                writes.extend_from_slice(&deferred.writes);
            }
            SUBMISSION_US[0].fetch_add(
                (prepared - started).saturating_sub(settled).as_micros() as u64,
                Ordering::Relaxed,
            );
            crate::prep_profile::observe(
                crate::prep_profile::Scope::SubmitPrepareNet,
                (prepared - started).saturating_sub(settled),
            );
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let written_ranges = flight_written(&back, texture_back_ranges);
            let sent = Sent {
                transient_bytes: if flight_byte_limit() != 0 {
                    transient_bytes(runs).saturating_add(texture_preludes.bytes())
                } else {
                    0
                },
                audit,
                _texture_preludes: texture_preludes,
                number: this_submission,
                card,
                back,
                own,
                written_ranges,
                writes,
            };
            working(was_working);
            return Some((submitted, sent));
        }
        let commands = dispatch::Commands {
            lists: &lists,
            firsts: &firsts,
            runs,
            profile_runs,
            profile_lists,
            texture_preludes: &texture_preludes,
            #[cfg(feature = "diagnostics")]
            sending,
            #[cfg(feature = "diagnostics")]
            stamp,
        };
        self.issue_sync(commands, &mut submitted, this_submission);
        FINISHED.store(this_submission, Ordering::Release);
        #[cfg(feature = "diagnostics")]
        panel::retired(this_submission);
        bury(this_submission);
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        crate::prep_profile::observe(
            crate::prep_profile::Scope::SubmitPrepareNet,
            (prepared - started),
        );
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| {
                    l.pipelines
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone()
                })
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| {
                    l.pipelines
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone()
                })
                .collect();
            tracing::warn!(
                ms = gpu.as_millis(),
                lists = runs.len(),
                ?pipelines,
                "slow host submission"
            );
        }
        submitting(3, runs.len());
        stage.next("submit: copying back");
        let _back = crate::frametl::scope(crate::frametl::BACK);
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        let back = crate::picked::with(declared, &picked.written);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        working(was_working);
        None
    }
}
