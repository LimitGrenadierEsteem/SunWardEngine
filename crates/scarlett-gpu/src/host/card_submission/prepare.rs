//! prepare.
use super::*;
mod compare;
mod hashes;
mod ranges;
mod upload;
impl Host {
    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    /// `picked`: ranges that may be written too, and ranges to look at
    /// (`crate::picked`).
    pub(in crate::host) fn card_before(
        &self,
        declared: &[Declared],
        picked: &crate::picked::Ranges,
        flown: bool,
        covering_direct_fence: u64,
    ) -> Option<CardPlan> {
        if !crate::shadow::cards() {
            return None;
        }
        let (declared, looked) = ranges::select(declared, picked);
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let sent_as = match order.as_mut() {
            Some(order) => {
                **order += 1;
                **order
            }
            None => 0,
        };
        let gathering = crate::timeline::span("copies in the card's memory: what changed");
        let mut dirty = crate::shadow::card_dirty(sent_as);
        gathering.end();
        if declared.is_empty() && dirty.is_empty() && looked.is_empty() {
            return None;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            if crate::resource::pc_native_profile::unified_memory() == Some(false) {
                fail(format_args!("native GPU transfer work unavailable"));
            }
            return None;
        };
        let whole = hashes::ensure(self, &declared, &looked, &mut dirty);
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        // The bytes as they are now, whatever later submissions put there.
        let taking = crate::timeline::span("copies in the card's memory: taken");
        let mut own = if send::own() {
            send::take(self, &dirty)
        } else {
            None
        };
        taking.end();
        if own.is_none()
            && dirty.iter().any(|(shadow, ranges)| {
                !ranges.is_empty() && shadow.card_sides().is_some_and(|(staging, _, _)| staging.is_none())
            })
        {
            // The allocator already tried reclaiming idle UPLOAD storage.
            // These dirty ranges have been taken for this submission. Do
            // not silently submit stale GPU bytes or read from live RAM.
            fail(format_args!("native owned upload unavailable after memory recovery"));
        }
        // The serialized scheduler owns the next DIRECT signal. The prelude
        // is enqueued before that signal (COMPUTE uses a DIRECT handoff).
        // No new queue signal or CPU wait is necessary.
        if let Some(own) = own.as_mut() {
            own.reserve_gpu(&self.fence, covering_direct_fence);
        }
        let (sync, looks) = self.record_card_upload(work, &dirty, &whole, own.as_ref());
        if let Some(sync) = sync {
            used.push((false, sync));
        }
        drop(order);
        let mut plan = CardPlan {
            ranges: Vec::new(),
            check: None,
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).collect(),
            lists: used,
            sent_as,
            looks,
            sends: own.map(send::Own::memory),
        };
        ranges::append(
            &mut plan.ranges,
            declared,
            looked,
            &mut work.taken,
            work.differs.2,
        );
        self.record_card_compare(work, &mut plan, flown);
        work.out += 1;
        Some(plan)
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod tests;
