//! landing.
use super::*;
impl Host {
    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    pub(in crate::host) fn relay_land(
        &self,
        items: &mut Vec<Late>,
        fetch: &mut Option<RelayFetch>,
        retired: &mut RetiredBatch,
        writers: &mut Vec<card_steps::Writer>,
    ) {
        let landing = std::time::Instant::now();
        let mut stage = crate::timeline::span("landing: what is to be looked through");
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = flights
                        .iter()
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (SCARLETT_RELAY=1) of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                let plans: Vec<(&CardPlan, u64)> = flights
                    .iter()
                    .filter_map(|f| Some((f.card.as_ref()?, f.fence)))
                    .collect();
                // Aggregate CPU-visible declarations once; no repeated
                // linear lookup of all earlier resource identities.
                let mut hand_back =
                    relay_hand_back(flights.iter().flat_map(|flight| flight.back.iter()));
                stage.next("landing: copies in the card's memory");
                let no_back = diag_bypass("SCARLETT_DIAG_NO_BACK");
                if no_back {
                    let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
                    let after = match fetch.as_ref().is_some_and(|f| f.queue.is_some()) {
                        true => behind,
                        false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
                    };
                    crate::shadow::relay_fetched(after);
                } else {
                    self.relay_card_back(&plans, fetch, &mut || {
                        if crate::land::on() {
                            let _looking = crate::timeline::span(
                                "landing: looking through copies, beside the fetch",
                            );
                            hand_back.look(crate::land::stat::SCAN_BESIDE);
                        }
                    });
                }
                stage.next("landing: copies in the PC's memory");
                if !no_back {
                    hand_back.merge();
                }
                stage.next("landing: ranges done with");
                let finishing = std::time::Instant::now();
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                crate::land::spent(crate::land::stat::DONE, finishing);
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // The device can be removed while the CPU merges the completed
        // readback, e.g. by a later flight. Never publish guest completion
        // or retire descriptor owners after observing removal.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            let runs: Vec<&HostList> = items
                .iter()
                .filter_map(|item| match item {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                .collect();
            fail(format_args!(
                "host GPU device removed before guest completion publication{}{}",
                self.removal_data(&runs),
                last_notes(&runs)
            ));
        }
        // In the order given: what tells the title the card is done.
        stage.next("landing: read-backs, telling the title");

        let mut telling = std::time::Instant::now();
        for item in items.drain(..) {
            telling = match item {
                Late::Run(flight) => {
                    retired.retire(self, flight, true);
                    crate::land::spent(crate::land::stat::READ_BACKS, telling)
                }
                Late::Write(at, what, bytes) => {
                    what.write(at as *mut u8, bytes);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
                Late::Signal(fence, value) => {
                    crate::fence::set(fence as crate::object::This, value);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
            };
        }
        retired.publish_finished();
        stage.next("landing: the rest");
        self.log_messages();
        crate::land::spent(crate::land::stat::REST, telling);
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        {
            let mut line = line();
            let completed = retired.drain_to(&mut line);
            line.in_hand.clear();
            // The Writer owners may hold final Arc references to native
            // resources. Move them out of LINE and release after wakeup.
            debug_assert!(writers.is_empty());
            std::mem::swap(writers, &mut line.landing);
            line.retire_relay_usage(completed);
            line.settling = false;
            line.settling_since = None;
            // Publish current, not pre-landing, depth/age. Keep the
            // existing hysteresis, configured floor and memory limits.
            line.observe_gpu_pressure();
            line.poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
        writers.clear();
    }
}
