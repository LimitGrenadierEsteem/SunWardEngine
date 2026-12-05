//! Wait for submitted GPU work, merge write declarations and retire flights.
use super::*;
mod merge;
mod readback;
mod wait;

impl Host {
    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    pub(in crate::host) fn settle(&self, submitted: &mut u64, why: usize) {
        if !late() {
            return;
        }
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            return;
        }
        let was_working = working(true);
        let _settling = crate::timeline::span("settling flights");
        let mut counted = false;
        let mut items = std::collections::VecDeque::new();
        let mut retired = RetiredBatch::default();
        loop {
            {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    line.settling_since = None;
                    // Reuse the drained queue's allocation, but never
                    // overwrite a signal appended during settlement.
                    if items.capacity() > line.line.capacity() {
                        std::mem::swap(&mut items, &mut line.line);
                    }
                    if counted {
                        line.observe_gpu_pressure();
                    }
                    break;
                }
                line.settling = true;
                line.settling_since = line
                    .line
                    .iter()
                    .find_map(|item| match item {
                        Late::Run(flight) => Some(flight.submitted_at),
                        Late::Write(..) | Late::Signal(..) => None,
                    })
                    .or_else(|| Some(std::time::Instant::now()));
                line.written.clear();
                line.lists = 0;
                line.transient_bytes = 0;
                debug_assert!(items.is_empty());
                std::mem::swap(&mut items, &mut line.line);
            }
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                self.wait_settlement(submitted, why, &items, flights);
                self.merge_settlement(submitted, &items, flights);
            }
            // In the order given: what tells the title the card is done.
            // Match relay's device-removal check after CPU readback
            // and before guest signals or release of descriptor owners.
            if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                fail(format_args!(
                    "host GPU device removed before late settlement publication{}",
                    self.removal_data(&[])
                ));
            }
            for item in items.drain(..) {
                match item {
                    Late::Run(flight) => retired.retire(self, flight, false),
                    Late::Write(at, what, bytes) => what.write(at as *mut u8, bytes),
                    Late::Signal(fence, value) => {
                        crate::fence::set(fence as crate::object::This, value)
                    }
                }
            }
            retired.publish_finished();
            retired.drain_to(&mut line());
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// For a submission of `runs` that refreshes the ranges `stale` of host
    /// copies, which flights may be writing and the title wrote too
    /// ([`stale_under_flights`]): the flights land first. `ranges` are
    /// those of the submission's one asking, which is made again.
    ///
    /// With [`card_steps`] only the flights that declared them: a range of
    /// a copy nobody declared any more is refreshed like any other. What
    /// they landed is title memory written, so everything is asked and
    /// looked at again; what is left after three times waits as before.
    pub(in crate::host) fn settle_stale(
        &self,
        submitted: &mut u64,
        runs: &[&HostList],
        mut stale: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        ranges: &[(usize, usize)],
    ) {
        if relay_exact() && card_steps::stage() > 0 {
            for _ in 0..3 {
                #[cfg(feature = "diagnostics")]
                blame_stale(&stale);
                relay_wait(WHY_STALE, |_| {
                    stale
                        .iter()
                        .all(|(shadow, from, to)| !shadow.writes_pending_in(*from, *to))
                });
                crate::watch::ask_once(ranges);
                stale = stale_under_flights(runs);
                if stale.is_empty() {
                    return;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        blame_stale(&stale);
        self.settle(submitted, WHY_STALE);
        crate::watch::ask_once(ranges);
    }
}
