//! Verified host-fence wait and settlement accounting.
use super::*;
impl Host {
    pub(super) fn wait_settlement(
        &self,
        submitted: &mut u64,
        why: usize,
        items: &std::collections::VecDeque<Late>,
        flights: usize,
    ) {
        submitting(2, flights);
        let waiting = std::time::Instant::now();
        // SAFETY: the fence and event are ours, under the
        // submission lock; `submitted` is the last value signalled.
        let completed = unsafe {
            let observed = self.fence.GetCompletedValue();
            let pending = crate::fence_completion::classify(observed, *submitted)
                == crate::fence_completion::Observation::Pending;
            let completed = crate::fence_completion::observe_or_wait(observed, *submitted, || {
                if let Err(e) = self.fence.SetEventOnCompletion(*submitted, self.event) {
                    fail(format_args!(
                        "late settlement SetEventOnCompletion({}) failed ({e}; HRESULT {:#010x})",
                        *submitted,
                        e.code().0 as u32
                    ));
                }
                {
                    working(false);
                    let _frametl = crate::frametl::scope(crate::frametl::WAIT + why);
                    #[cfg(feature = "diagnostics")]
                    let _card = crate::timeline::card_wait(Some(*submitted));
                    let waited = WaitForSingleObject(self.event, INFINITE);
                    if waited != windows::Win32::Foundation::WAIT_OBJECT_0 {
                        let error = (waited == windows::Win32::Foundation::WAIT_FAILED)
                            .then(|| windows::Win32::Foundation::GetLastError().0);
                        fail(format_args!(
                            "late settlement fence {} wait failed (result {:#010x}, Win32 error {error:?})",
                            *submitted, waited.0
                        ));
                    }
                    stood(waiting);
                    working(true);
                }
                self.fence.GetCompletedValue()
            });
            if !pending {
                stood(waiting);
            }
            completed
        };
        #[cfg(feature = "diagnostics")]
        panel::fence(completed);
        if completed != u64::MAX && completed < *submitted {
            fail(format_args!(
                "late settlement fence {} woke before completion (completed {completed})",
                *submitted
            ));
        }
        let gpu = waiting.elapsed();
        LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            format!("{flights} submissions sent ahead, settled together")
        });
        // SAFETY: a plain query.
        if completed == u64::MAX || unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            let runs: Vec<&HostList> = items
                .iter()
                .filter_map(|i| match i {
                    Late::Run(f) => Some(f),
                    _ => None,
                })
                .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                .collect();
            fail(format_args!(
                "host GPU device removed after {flights} submissions sent ahead (SCARLETT_LATE_WAIT=1) of {} lists{}{}",
                runs.len(),
                self.removal_data(&runs),
                last_notes(&runs)
            ));
        }
    }
}
