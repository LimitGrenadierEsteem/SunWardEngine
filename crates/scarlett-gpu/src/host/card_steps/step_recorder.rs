//! step recorder.
use super::*;
mod regions;
use regions::{Unique, adjacent};

/// A step done on the card.
pub(super) struct Op {
    pub(super) from: (Arc<Shadow>, usize),
    // Native offsets are fixed at preflight against these exact owners.
    // Guest coordinates above remain only for coherence bookkeeping.
    pub(super) from_offset: u64,
    pub(super) to_offset: u64,
    pub(super) len: usize,
    /// Its place in the buffer between.
    pub(super) at: u64,
    pub(super) level: u32,
    pub(super) to: To,
}

pub(super) enum To {
    /// A host copy, and the title address.
    Copy(Arc<Shadow>, usize),
    /// A descriptor slot (title heap, slot).
    Slot(usize, u32),
    /// A buffer's beginning.
    Buffer(ID3D12Resource),
}

/// Records a level of what [`stage`] describes into `list` (open): `reads`
/// are copied into `between` (source, offset in it, offset in `between`,
/// bytes), then `writes` out of it (destination, offset in it, offset in
/// `between`, bytes). `between` is left readable as constants (and must be
/// so, unless this is the `first` level), the others in the common state,
/// as the submission's lists expect them.
pub(super) fn record(
    first: bool,
    list: &ID3D12GraphicsCommandList,
    between: &ID3D12Resource,
    reads: &[(&ID3D12Resource, u64, u64, u64)],
    writes: &[(&ID3D12Resource, u64, u64, u64)],
) {
    let common = D3D12_RESOURCE_STATE_COMMON;
    let (source, dest) = (
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    let identity = |b: &ID3D12Resource| b.as_raw() as usize;
    let sources = Unique::collect(reads.iter().map(|r| r.0), identity);
    let dests = Unique::collect(writes.iter().map(|r| r.0), identity);
    let both = |b: &ID3D12Resource| dests.contains(identity(b), identity);
    let constants = source | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
    let mut barriers = vec![transition(between, dest, constants)];
    barriers.extend(
        sources
            .items()
            .iter()
            .map(|b| transition(b, source, if both(b) { dest } else { common })),
    );
    let done: Vec<D3D12_RESOURCE_BARRIER> = dests
        .items()
        .iter()
        .map(|b| transition(b, dest, common))
        .collect();
    // SAFETY: an open list; live buffers, and the callers' ranges lie in
    // them. The buffers start in the common state (the list is the first of
    // its call) and are promoted by their first use.
    unsafe {
        if first {
            // What earlier lists' shaders wrote, first.
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            }]);
        } else {
            list.ResourceBarrier(&[transition(between, constants, dest)]);
        }
        adjacent(
            reads,
            |a, b| identity(a) == identity(b),
            |(buffer, offset, at, len)| {
                list.CopyBufferRegion(between, at, buffer, offset, len);
            },
        );
        list.ResourceBarrier(&barriers);
        adjacent(
            writes,
            |a, b| identity(a) == identity(b),
            |(buffer, offset, at, len)| {
                list.CopyBufferRegion(buffer, offset, between, at, len);
            },
        );
        if !done.is_empty() {
            list.ResourceBarrier(&done);
        }
    }
}

/// The list in front of a submission's, and its buffer ([`BETWEEN`] bytes).
pub(super) struct Own {
    pub(super) list: HostList,
    pub(super) between: Option<ID3D12Resource>,
}

// SAFETY: D3D12 objects are free-threaded, and the list is touched by one
// thread at a time (the submitting one until it is sent, then the one that
// lands it, then nobody until it is taken out of `POOL`).
unsafe impl Send for Own {}

/// Those that have landed: closed, their steps dropped.
pub(super) static POOL: Mutex<Vec<Own>> = Mutex::new(Vec::new());

/// Since the last frame-rate line: fills and copies done on the card, their
/// bytes, and submissions that waited instead, refused by a check.
pub(super) static DONE: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last report: relaxed plans, successful recordings and alias
/// refusals. Planned is not served: later holder/mapping/allocation guards
/// may still send a plan back to the original wait.
pub(super) static FRONT_FILLS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// What [`Host::card_steps`] took off a submission: the list that does it,
/// for the submission to run first, and the steps the CPU leaves out (their
/// list by address, their place in it).
pub(in crate::host) struct Taken {
    pub(super) own: Own,
    pub(super) steps:
        std::collections::HashSet<(usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    pub(super) copied: Vec<(Arc<Shadow>, usize, usize)>,
}

impl Taken {
    pub(in crate::host) fn list(&self) -> &HostList {
        &self.own.list
    }

    /// Whether step `i` of `list` is done by this.
    pub(in crate::host) fn takes(&self, list: &HostList, i: usize) -> bool {
        self.steps.contains(&(std::ptr::from_ref(list) as usize, i))
    }

    pub(super) fn copied(&self) -> impl Iterator<Item = Writer> {
        self.copied.iter().map(|(shadow, from, to)| Writer {
            shadow: Some(shadow.clone()),
            from: *from,
            to: *to,
            copy: true,
        })
    }

    /// The submission has run and landed: the list and its buffer are free.
    pub(in crate::host) fn landed(self) {
        // The host copies its steps held go; its commands stay until the
        // next use resets it.
        drop(std::mem::take(&mut *self.own.list.deferred()));
        POOL.lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(self.own);
    }
}
