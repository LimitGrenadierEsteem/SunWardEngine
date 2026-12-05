//! Range ownership protocol for the next native PC memory ABI.
//!
//! No payload or preimage is stored here. A single native allocation owns
//! the GPU bytes. A CPU lease must be explicit, and GPU work must reserve
//! its complete range before submission. The caller must enforce those
//! leases (including pointer lifetime) and retain the allocation until the
//! covering fence. Legacy title pointers cannot opt into this contract yet.

use std::ops::Range;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Fence {
    pub timeline: u64,
    pub value: u64,
}
impl Fence {
    fn valid(self) -> bool {
        self.timeline != 0 && self.value != 0 && self.value != u64::MAX
    }
    fn covers(self, required: Self) -> bool {
        self.valid() && self.timeline == required.timeline && self.value >= required.value
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Authority {
    Cpu,    // CPU bytes newer; upload required before GPU use.
    Synced, // CPU/GPU bytes equal; neither may change without a lease.
    Gpu,    // GPU bytes newer; readback required before CPU use.
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Access {
    CpuRead,
    CpuWrite,
    /// A complete CPU replacement; no old GPU bytes are consumed.
    CpuOverwrite,
    /// CPU writes the actual mapped, CPU-visible GPU allocation (UPLOAD).
    /// The caller must enforce the mapping's lifetime, not a title pointer.
    CpuMappedWrite,
    Upload,
    GpuRead,
    GpuWrite,
    /// A complete GPU replacement (copy/clear), not a possible shader write.
    GpuOverwrite,
    Readback,
    /// A GPU copy into a CPU-visible READBACK heap, with no CPU writes.
    Fetch,
}
impl Access {
    fn cpu(self) -> bool {
        matches!(self, Self::CpuRead | Self::CpuWrite | Self::CpuOverwrite | Self::CpuMappedWrite)
    }
    fn allows(self, old: Authority) -> bool {
        match self {
            Self::CpuRead | Self::CpuWrite => old != Authority::Gpu,
            Self::CpuOverwrite | Self::GpuOverwrite => true,
            Self::CpuMappedWrite => old == Authority::Synced,
            Self::Upload => old == Authority::Cpu,
            Self::GpuRead | Self::GpuWrite => old != Authority::Cpu,
            Self::Readback => old == Authority::Gpu,
            Self::Fetch => old == Authority::Synced,
        }
    }
    fn result(self, old: Authority) -> Authority {
        match self {
            Self::CpuRead | Self::GpuRead => old,
            Self::CpuWrite | Self::CpuOverwrite => Authority::Cpu,
            Self::GpuWrite | Self::GpuOverwrite => Authority::Gpu,
            Self::CpuMappedWrite | Self::Upload | Self::Readback | Self::Fetch => Authority::Synced,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OwnershipError {
    InvalidRange,
    InvalidFence,
    WrongGeneration,
    Busy,
    NeedsTransfer,
    Exhausted,
    WrongTicket,
    FenceIncomplete,
    NotPublished,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Ticket {
    owner: u64,
    generation: u64,
    serial: u64,
    from: u64,
    to: u64,
    access: Access,
    fence: Option<Fence>,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum State {
    Idle(Authority),
    Active { ticket: Ticket, previous: Authority },
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Span {
    from: u64,
    to: u64,
    state: State,
}

pub(crate) struct RangeOwnership {
    owner: u64,
    generation: u64,
    size: u64,
    next: u64,
    spans: Vec<Span>,
}
impl RangeOwnership {
    pub(crate) fn new(owner: u64, generation: u64, size: u64, initial: Authority) -> Option<Self> {
        (owner != 0 && generation != 0 && size != 0).then(|| Self {
            owner, generation, size, next: 0,
            spans: vec![Span { from: 0, to: size, state: State::Idle(initial) }],
        })
    }
    fn validate(&self, range: &Range<u64>) -> Result<(), OwnershipError> {
        if range.start >= range.end || range.end > self.size {
            Err(OwnershipError::InvalidRange)
        } else {
            Ok(())
        }
    }
    fn split(&mut self, at: u64) {
        if let Some(i) = self.spans.iter().position(|s| s.from < at && at < s.to) {
            let old = self.spans[i];
            self.spans[i].to = at;
            self.spans.insert(i + 1, Span { from: at, ..old });
        }
    }
    fn coalesce(&mut self) {
        let mut i = 1;
        while i < self.spans.len() {
            if self.spans[i-1].state == self.spans[i].state {
                self.spans[i-1].to = self.spans[i].to;
                self.spans.remove(i);
            } else {
                i += 1;
            }
        }
    }
    /// All-or-nothing reservation. No overlapping CPU/GPU access, including
    /// read access, can race a transfer. Disjoint ranges remain independent.
    /// GPU reads and partial writes may not start until their uploads have completed.
    /// Overwrite access is only for a proven complete replacement of every byte
    /// in the reserved interval; never use it for an ordinary shader UAV.
    pub(crate) fn begin(
        &mut self, generation: u64, range: Range<u64>, access: Access, fence: Option<Fence>,
    ) -> Result<Ticket, OwnershipError> {
        if generation != self.generation { return Err(OwnershipError::WrongGeneration); }
        self.validate(&range)?;
        if access.cpu() {
            if fence.is_some() { return Err(OwnershipError::InvalidFence); }
        } else if !fence.is_some_and(Fence::valid) {
            return Err(OwnershipError::InvalidFence);
        }
        // Validate the entire range before mutating any interval.
        for s in self.spans.iter().filter(|s| s.from < range.end && range.start < s.to) {
            match s.state {
                State::Active { .. } => return Err(OwnershipError::Busy),
                State::Idle(old) if !access.allows(old) => return Err(OwnershipError::NeedsTransfer),
                State::Idle(_) => {}
            }
        }
        let serial = self.next.checked_add(1).ok_or(OwnershipError::Exhausted)?;
        let ticket = Ticket {
            owner: self.owner, generation, serial, from: range.start, to: range.end, access, fence,
        };
        self.split(range.start);
        self.split(range.end);
        for s in self.spans.iter_mut().filter(|s| range.start <= s.from && s.to <= range.end) {
            let State::Idle(previous) = s.state else { unreachable!("reservation validated") };
            s.state = State::Active { ticket, previous };
        }
        self.next = serial;
        self.coalesce();
        Ok(ticket)
    }
    /// Publish only after the actual queue signal and covering completion
    /// have been verified by the caller. A READBACK additionally requires
    /// successful publication into the CPU destination under the lease.
    /// Failed/unknown submission completion must remain quarantined.
    pub(crate) fn complete(
        &mut self, ticket: Ticket, observed: Option<Fence>, readback_published: bool,
    ) -> Result<(), OwnershipError> {
        if ticket.owner != self.owner || ticket.generation != self.generation {
            return Err(OwnershipError::WrongGeneration);
        }
        self.validate(&(ticket.from..ticket.to))?;
        let mut covered = 0u64;
        for s in self.spans.iter().filter(|s| s.from < ticket.to && ticket.from < s.to) {
            if !matches!(s.state, State::Active { ticket: t, .. } if t == ticket) {
                return Err(OwnershipError::WrongTicket);
            }
            if s.from < ticket.from || s.to > ticket.to { return Err(OwnershipError::WrongTicket); }
            covered += s.to - s.from;
        }
        if covered != ticket.to - ticket.from { return Err(OwnershipError::WrongTicket); }
        match ticket.fence {
            Some(required) if !observed.is_some_and(|f| f.covers(required)) =>
                return Err(OwnershipError::FenceIncomplete),
            None if observed.is_some() => return Err(OwnershipError::InvalidFence),
            _ => {}
        }
        if matches!(ticket.access, Access::Readback | Access::Fetch) && !readback_published {
            return Err(OwnershipError::NotPublished);
        }
        for s in self.spans.iter_mut().filter(|s| ticket.from <= s.from && s.to <= ticket.to) {
            let State::Active { previous, .. } = s.state else { unreachable!("ticket validated") };
            s.state = State::Idle(ticket.access.result(previous));
        }
        self.coalesce();
        Ok(())
    }
    pub(crate) fn idle_authority(&self, offset: u64) -> Option<Authority> {
        self.spans.iter().find(|s| s.from <= offset && offset < s.to).and_then(|s| match s.state {
            State::Idle(owner) => Some(owner),
            State::Active { .. } => None,
        })
    }
    /// Resource/descriptor retirement is allowed only after all leases end.
    pub(crate) fn can_retire(&self) -> bool {
        self.spans.iter().all(|s| matches!(s.state, State::Idle(_)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn f(value: u64) -> Option<Fence> { Some(Fence { timeline: 7, value }) }
    fn journal() -> RangeOwnership { RangeOwnership::new(1, 3, 1024, Authority::Cpu).unwrap() }
    #[test]
    fn readback_destination_cannot_be_reused_until_fence_and_cpu_consumers_finish() {
        let mut j = RangeOwnership::new(1, 3, 1024, Authority::Synced).unwrap();
        let fetch = j.begin(3, 0..64, Access::Fetch, f(10)).unwrap();
        assert_eq!(j.begin(3, 0..64, Access::CpuRead, None), Err(OwnershipError::Busy));
        assert_eq!(j.complete(fetch, f(9), true), Err(OwnershipError::FenceIncomplete));
        assert_eq!(j.complete(fetch, Some(Fence { timeline: 8, value: 10 }), true), Err(OwnershipError::FenceIncomplete));
        assert_eq!(j.complete(fetch, f(10), false), Err(OwnershipError::NotPublished));
        j.complete(fetch, f(10), true).unwrap();
        let consume = j.begin(3, 0..64, Access::CpuRead, None).unwrap();
        assert!(!j.can_retire());
        assert_eq!(j.begin(3, 0..32, Access::Fetch, f(11)), Err(OwnershipError::Busy));
        j.complete(consume, None, false).unwrap();
        assert!(j.can_retire());
        let again = j.begin(3, 0..32, Access::Fetch, f(11)).unwrap();
        assert_ne!(fetch, again);
        assert_eq!(j.complete(fetch, f(11), true), Err(OwnershipError::WrongTicket));
        j.complete(again, f(11), true).unwrap();
        assert!(j.can_retire());
    }

    #[test]
    fn exact_range_upload_and_readback_without_preimage() {
        let mut j = journal();
        let up = j.begin(3, 64..128, Access::Upload, f(10)).unwrap();
        assert_eq!(j.begin(3, 64..65, Access::CpuWrite, None), Err(OwnershipError::Busy));
        assert_eq!(j.complete(up, f(9), false), Err(OwnershipError::FenceIncomplete));
        j.complete(up, f(10), false).unwrap();
        let write = j.begin(3, 80..96, Access::GpuWrite, f(11)).unwrap();
        j.complete(write, f(11), false).unwrap();
        assert_eq!(j.idle_authority(79), Some(Authority::Synced));
        assert_eq!(j.idle_authority(80), Some(Authority::Gpu));
        assert_eq!(j.idle_authority(96), Some(Authority::Synced));
        assert_eq!(j.begin(3, 80..96, Access::CpuRead, None), Err(OwnershipError::NeedsTransfer));
        let rb = j.begin(3, 80..96, Access::Readback, f(12)).unwrap();
        assert_eq!(j.complete(rb, f(12), false), Err(OwnershipError::NotPublished));
        j.complete(rb, f(12), true).unwrap();
        let cpu = j.begin(3, 80..96, Access::CpuWrite, None).unwrap();
        j.complete(cpu, None, false).unwrap();
        assert_eq!(j.idle_authority(80), Some(Authority::Cpu));
        assert_eq!(j.idle_authority(96), Some(Authority::Synced));
    }
    #[test]
    fn mapped_upload_bytes_are_exclusive_until_the_actual_gpu_read_fence() {
        let mut j = RangeOwnership::new(1, 3, 1024, Authority::Synced).unwrap();
        let fill = j.begin(3, 0..64, Access::CpuMappedWrite, None).unwrap();
        assert_eq!(j.begin(3, 0..64, Access::GpuRead, f(10)), Err(OwnershipError::Busy));
        j.complete(fill, None, false).unwrap();
        let read = j.begin(3, 0..64, Access::GpuRead, f(10)).unwrap();
        let tail = j.begin(3, 64..128, Access::CpuMappedWrite, None).unwrap();
        assert_eq!(j.begin(3, 16..32, Access::CpuMappedWrite, None), Err(OwnershipError::Busy));
        assert_eq!(j.complete(read, f(9), false), Err(OwnershipError::FenceIncomplete));
        assert_eq!(j.complete(read, Some(Fence { timeline: 8, value: 10 }), false), Err(OwnershipError::FenceIncomplete));
        j.complete(tail, None, false).unwrap();
        assert!(!j.can_retire());
        j.complete(read, f(10), false).unwrap();
        assert!(j.can_retire());
        let next = j.begin(3, 0..128, Access::CpuMappedWrite, None).unwrap();
        j.complete(next, None, false).unwrap();
        assert_eq!(j.spans.len(), 1);
    }
    #[test]
    fn complete_overwrite_discards_only_its_interval_without_readback_or_upload() {
        let mut j = journal();
        let gpu = j.begin(3, 64..128, Access::GpuOverwrite, f(10)).unwrap();
        assert_eq!(j.begin(3, 80..84, Access::CpuOverwrite, None), Err(OwnershipError::Busy));
        assert_eq!(j.complete(gpu, f(9), false), Err(OwnershipError::FenceIncomplete));
        j.complete(gpu, f(10), false).unwrap();
        assert_eq!(j.idle_authority(63), Some(Authority::Cpu));
        assert_eq!(j.idle_authority(64), Some(Authority::Gpu));
        assert_eq!(j.idle_authority(128), Some(Authority::Cpu));
        assert_eq!(j.begin(3, 80..96, Access::CpuWrite, None), Err(OwnershipError::NeedsTransfer));
        let cpu = j.begin(3, 80..96, Access::CpuOverwrite, None).unwrap();
        assert_eq!(j.begin(3, 80..96, Access::GpuOverwrite, f(11)), Err(OwnershipError::Busy));
        j.complete(cpu, None, false).unwrap();
        let upload = j.begin(3, 80..96, Access::Upload, f(12)).unwrap();
        j.complete(upload, f(12), false).unwrap();
        assert_eq!(j.idle_authority(79), Some(Authority::Gpu));
        assert_eq!(j.idle_authority(80), Some(Authority::Synced));
        assert_eq!(j.idle_authority(96), Some(Authority::Gpu));
        assert!(j.can_retire());
    }
    #[test]
    fn mixed_range_reservation_is_atomic_and_disjoint_access_allowed() {
        let mut j = journal();
        let cpu = j.begin(3, 128..256, Access::CpuWrite, None).unwrap();
        let before = j.spans.clone();
        assert_eq!(j.begin(3, 0..192, Access::Upload, f(10)), Err(OwnershipError::Busy));
        assert_eq!(j.spans, before);
        let upload = j.begin(3, 0..128, Access::Upload, f(10)).unwrap();
        assert!(!j.can_retire());
        j.complete(cpu, None, false).unwrap();
        j.complete(upload, f(10), false).unwrap();
        assert!(j.can_retire());
        assert_eq!(j.spans.len(), 2);
    }
    #[test]
    fn stale_owner_generation_and_ticket_rejected() {
        let mut j = journal();
        let old = j.begin(3, 0..64, Access::Upload, f(1)).unwrap();
        j.complete(old, f(1), false).unwrap();
        assert_eq!(j.complete(old, f(1), false), Err(OwnershipError::WrongTicket));
        let mut newer = RangeOwnership::new(1, 4, 1024, Authority::Cpu).unwrap();
        assert_eq!(newer.complete(old, f(1), false), Err(OwnershipError::WrongGeneration));
        assert_eq!(newer.begin(3, 0..64, Access::Upload, f(1)), Err(OwnershipError::WrongGeneration));
    }
    #[test]
    fn fences_must_match_timeline_and_reject_device_removed_sentinel() {
        let mut j = journal();
        let t = j.begin(3, 0..1024, Access::Upload, f(1)).unwrap();
        assert_eq!(j.complete(t, Some(Fence { timeline: 8, value: 99 }), false),
            Err(OwnershipError::FenceIncomplete));
        assert_eq!(j.complete(t, f(u64::MAX), false), Err(OwnershipError::FenceIncomplete));
        assert!(!j.can_retire());
        j.complete(t, f(2), false).unwrap();
        assert!(j.can_retire());
        assert_eq!(j.spans.len(), 1);
    }
    #[test]
    fn invalid_ranges_and_unsynchronized_gpu_access_never_modify_journal() {
        let mut j = journal();
        let before = j.spans.clone();
        for r in [0..0, 0..1025, 1024..u64::MAX] {
            assert_eq!(j.begin(3, r, Access::Upload, f(1)), Err(OwnershipError::InvalidRange));
        }
        assert_eq!(j.begin(3, 0..64, Access::GpuRead, f(1)), Err(OwnershipError::NeedsTransfer));
        assert_eq!(j.begin(3, 0..64, Access::Upload, None), Err(OwnershipError::InvalidFence));
        assert_eq!(j.begin(3, 0..64, Access::CpuRead, f(1)), Err(OwnershipError::InvalidFence));
        assert_eq!(j.spans, before);
    }
    #[test]
    fn reads_preserve_authority_and_completed_ranges_coalesce() {
        let mut j = RangeOwnership::new(1, 3, 1024, Authority::Gpu).unwrap();
        let r = j.begin(3, 16..32, Access::GpuRead, f(4)).unwrap();
        j.complete(r, f(4), false).unwrap();
        assert_eq!(j.spans.len(), 1);
        assert_eq!(j.idle_authority(16), Some(Authority::Gpu));
        let a = j.begin(3, 0..512, Access::Readback, f(5)).unwrap();
        let b = j.begin(3, 512..1024, Access::Readback, f(6)).unwrap();
        j.complete(a, f(5), true).unwrap();
        j.complete(b, f(6), true).unwrap();
        assert_eq!(j.spans.len(), 1);
        assert_eq!(j.idle_authority(1023), Some(Authority::Synced));
    }
}
