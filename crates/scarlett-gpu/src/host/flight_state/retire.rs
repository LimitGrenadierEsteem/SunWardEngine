//! Fence-completed owner retirement shared by relay and synchronous settle.
use super::*;

type Lists = (Vec<crate::list::Detached>, Vec<usize>);

/// Reused by the relay worker. Nothing in this scratch retains an owner
/// after it has been published to the fence-delayed list recycling queue.
#[derive(Default)]
pub(in crate::host) struct RetiredBatch {
    last: u64,
    usage: FlightUsage,
    lists: Vec<Lists>,
}
impl RetiredBatch {
    /// Called only after the covering GPU fence, readback/merge, and
    /// device-removal checks. Preserve occurrence order for readbacks.
    pub(in crate::host) fn retire(&mut self, host: &Host, mut flight: Flight, relaying: bool) {
        self.usage.add(flight.usage());
        flight.audit.complete();
        self.last = flight.number;
        for &i in &flight.order {
            read_backs(flight.lists[i].host());
        }
        if let Some(card) = flight.card {
            host.card_done(card);
        }
        if relaying && let Some(own) = flight.own {
            own.landed();
        }
        for detached in &mut flight.lists {
            detached.release_tables();
        }
        self.lists.push((flight.lists, flight.order));
    }

    /// The caller has processed every following bottom-of-pipe write
    /// and guest fence signal. Keep retirement delay exactly as before.
    pub(in crate::host) fn publish_finished(&self) {
        if self.last != 0 {
            FINISHED.store(self.last, Ordering::Release);
            #[cfg(feature = "diagnostics")]
            panel::retired(self.last);
            bury(self.last);
        }
    }

    /// Under LINE: transfer completed lists without dropping GPU owners
    /// or resetting command allocators in the queue critical section.
    pub(in crate::host) fn drain_to(&mut self, line: &mut Line) -> FlightUsage {
        line.landed.extend(self.lists.drain(..));
        self.last = 0;
        std::mem::take(&mut self.usage)
    }
}
