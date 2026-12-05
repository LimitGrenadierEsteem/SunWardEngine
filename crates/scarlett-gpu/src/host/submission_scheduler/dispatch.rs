//! Native queue issue and checked synchronous completion.
use super::*;
mod groups;

/// A borrowed view of the prepared packet. Owners remain in the
/// submitting frame until fence retirement. No guest reads happen here.
#[derive(Clone, Copy)]
pub(super) struct Commands<'a> {
    pub(super) lists: &'a [Option<ID3D12CommandList>],
    pub(super) firsts: &'a [usize],
    pub(super) runs: &'a [&'a HostList],
    pub(super) profile_runs: &'a [&'a HostList],
    pub(super) profile_lists: bool,
    pub(super) texture_preludes: &'a texture_prelude::Uploads,
    #[cfg(feature = "diagnostics")]
    pub(super) sending: u64,
    #[cfg(feature = "diagnostics")]
    pub(super) stamp: Option<usize>,
}
fn next_fence(value: u64) -> u64 {
    value
        .checked_add(1)
        .filter(|&v| v != u64::MAX)
        .unwrap_or_else(|| fail(format_args!("submission fence exhausted")))
}

impl Host {
    pub(super) fn issue_late(
        &self,
        commands: Commands<'_>,
        parts: &[usize],
        submitted: &mut u64,
    ) -> (crate::fence_ownership::Audit, windows::core::Result<()>) {
        let Commands {
            lists,
            firsts,
            runs,
            profile_runs,
            profile_lists,
            texture_preludes,
            #[cfg(feature = "diagnostics")]
            sending,
            #[cfg(feature = "diagnostics")]
            stamp,
        } = commands;
        *submitted = next_fence(*submitted);
        let groups = groups::late_ranges(firsts, parts, lists.len());
        assert!(
            groups
                .clone()
                .all(|r| r.start <= r.end && r.end <= lists.len()),
            "invalid native submission cuts"
        );
        let audit =
            resource_retention::audit_main_submission(self, runs, *submitted, texture_preludes);
        // SAFETY: closed lists; the fence is ours.
        let signalled = unsafe {
            let _issue = pc_queue_order::lock_direct();
            if profile_lists {
                crate::gpuprof::lists_sent(profile_runs.iter().map(|list| &list.list));
            }
            let timed = crate::gpuprof::sending(&self.queue, crate::gpuprof::Kind::Title);
            for range in groups {
                {
                    let _profile = crate::slow_profile::scope(
                        "driver",
                        "ExecuteCommandLists::range",
                        range.len() as u64,
                        "command_lists",
                    );
                    self.queue.ExecuteCommandLists(&lists[range]);
                }
                #[cfg(feature = "diagnostics")]
                panel::submitted();
            }
            crate::gpuprof::sent(&self.queue, timed);
            self.queue.Signal(&self.fence, *submitted)
        };
        awake::sent(&self.device);
        #[cfg(feature = "diagnostics")]
        crate::timeline::sent(sending, *submitted, stamp);
        self.card_sent();
        (audit, signalled)
    }
    pub(super) fn issue_sync(
        &self,
        commands: Commands<'_>,
        submitted: &mut u64,
        this_submission: u64,
    ) {
        let Commands {
            lists,
            firsts,
            runs,
            profile_runs,
            profile_lists,
            texture_preludes,
            #[cfg(feature = "diagnostics")]
            sending,
            #[cfg(feature = "diagnostics")]
            stamp,
        } = commands;
        #[cfg(feature = "diagnostics")]
        let timed = timing();
        #[cfg(not(feature = "diagnostics"))]
        let timed = false;
        let groups = groups::SyncGroups::new(firsts, lists.len(), timed);
        assert!(
            groups
                .ranges()
                .all(|r| r.start <= r.end && r.end <= lists.len()),
            "invalid synchronous submission cuts"
        );
        submitting(2, runs.len());
        if profile_lists {
            // Mark every occurrence before any group executes. Captures follow
            // all checked group waits, including with per-list GPU_TIMING.
            crate::gpuprof::lists_sent(profile_runs.iter().map(|list| &list.list));
        }
        let audit_target = (*submitted)
            .checked_add(groups.len() as u64)
            .filter(|&v| v != u64::MAX)
            .unwrap_or_else(|| fail(format_args!("submission fence exhausted")));
        let mut audit =
            resource_retention::audit_main_submission(self, runs, audit_target, texture_preludes);
        // Cache frequency once for the timed path. The queue's clock
        // frequency is fixed; calibration is separate.
        #[cfg(feature = "diagnostics")]
        let frequency = if timed {
            unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1)
        } else {
            1
        };
        for (i, range) in groups.ranges().enumerate() {
            let group = &lists[range];
            *submitted = next_fence(*submitted);
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                let timed = crate::gpuprof::sending(&self.queue, crate::gpuprof::Kind::Title);
                {
                    let _profile = crate::slow_profile::scope(
                        "driver",
                        "ExecuteCommandLists::group",
                        group.len() as u64,
                        "command_lists",
                    );
                    let _issue = pc_queue_order::lock_direct();
                    self.queue.ExecuteCommandLists(group);
                }
                #[cfg(feature = "diagnostics")]
                panel::submitted();
                crate::gpuprof::sent(&self.queue, timed);
                self.card_sent();
                if let Err(e) = self.queue.Signal(&self.fence, *submitted) {
                    fail(format_args!(
                        "host submission {this_submission} queue Signal({}) failed ({e}; HRESULT {:#010x})",
                        *submitted,
                        e.code().0 as u32
                    ));
                }
                // In per-list timing mode only the final signal covers the whole batch.
                if i + 1 == groups.len() {
                    audit.mark_signalled();
                    audit_rt_submission(self, profile_runs, *submitted);
                }
                // A fence value already reached does not need an OS event.
                // Still reject the removal sentinel and early event wakes.
                let observed = self.fence.GetCompletedValue();
                let pending = crate::fence_completion::classify(observed, *submitted)
                    == crate::fence_completion::Observation::Pending;
                if pending {
                    if let Err(e) = self.fence.SetEventOnCompletion(*submitted, self.event) {
                        fail(format_args!(
                            "host submission {this_submission} SetEventOnCompletion({}) failed ({e}; HRESULT {:#010x})",
                            *submitted,
                            e.code().0 as u32
                        ));
                    }
                }
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent(sending, *submitted, stamp);
                let completed = crate::fence_completion::observe_or_wait(
                    observed,
                    *submitted,
                    || {
                        {
                            working(false);
                            let _frametl = crate::frametl::scope(crate::frametl::WAIT + WHY_SYNC);
                            #[cfg(feature = "diagnostics")]
                            let _card = crate::timeline::card_wait(Some(*submitted));
                            let waited = WaitForSingleObject(self.event, INFINITE);
                            if waited != windows::Win32::Foundation::WAIT_OBJECT_0 {
                                let error = (waited == windows::Win32::Foundation::WAIT_FAILED)
                                    .then(|| windows::Win32::Foundation::GetLastError().0);
                                fail(format_args!(
                                    "host submission {this_submission} fence {} wait failed (result {:#010x}, Win32 error {error:?})",
                                    *submitted, waited.0
                                ));
                            }
                            stood(started);
                            working(true);
                        }
                        self.fence.GetCompletedValue()
                    },
                );
                if !pending {
                    stood(started);
                }
                #[cfg(feature = "diagnostics")]
                panel::fence(completed);
                if completed == u64::MAX {
                    fail(format_args!(
                        "host GPU device removed while waiting for submission {this_submission}, fence {}{}{}",
                        *submitted,
                        self.removal_data(runs),
                        last_notes(runs)
                    ));
                }
                if completed < *submitted {
                    fail(format_args!(
                        "host submission {this_submission} fence {} woke before completion (completed {completed})",
                        *submitted
                    ));
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timed {
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    crate::copystat::command_took(&op, ms);
                }
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timed && started.elapsed() > std::time::Duration::from_millis(50) {
                let commands = runs[i]
                    .notes
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .len();
                tracing::warn!(
                    ms = started.elapsed().as_millis(),
                    commands,
                    "slow host list"
                );
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        // Validate removal and collect DRED before publishing completion or
        // releasing objects retained for this submission.
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        audit.complete();
    }
}
