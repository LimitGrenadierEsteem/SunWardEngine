//! Private asynchronous snapshot submission. The queue/fence are exclusive
//! to the activation scheduler; the submitted bundle is installed before
//! Execute, including on an eventual failed Signal.
#![allow(dead_code)]
use super::{
    allocator::Error, registry::Error as RegistryError, scheduler, transaction::Publication,
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
};
use windows::{
    Win32::Graphics::Direct3D12::*,
    core::{IUnknown, Interface},
};
type Result<T> = std::result::Result<T, Error>;
static FLIGHTS: Mutex<Vec<Flight>> = Mutex::new(Vec::new());
static ACTIVE: AtomicU64 = AtomicU64::new(0);
static SUBMITTED: AtomicU64 = AtomicU64::new(0);
static RETIRED: AtomicU64 = AtomicU64::new(0);
static REJECTED: AtomicU64 = AtomicU64::new(0);
const MAX_FLIGHTS: usize = 32;
pub(super) struct Recording {
    device: ID3D12Device,
    pair: scheduler::Pair,
    snapshots: BTreeMap<(u64, u32, u64), Arc<Publication>>,
    objects: BTreeMap<usize, ID3D12DeviceChild>,
    mappings: Vec<Arc<super::indirection::gpu_buffer::MappingBuffer>>,
}
impl Recording {
    pub(super) fn new(device: &ID3D12Device) -> Result<Self> {
        let mut slot = scheduler::SHARED
            .lock()
            .map_err(|_| RegistryError::Poisoned)?;
        if slot.is_none() {
            *slot = Some(scheduler::Scheduler::new(device)?);
        }
        if !slot.as_ref().unwrap().matches(device) {
            return Err(RegistryError::Invalid.into());
        }
        let pair = scheduler::take_pair(device)?;
        Ok(Self {
            device: device.clone(),
            pair,
            snapshots: BTreeMap::new(),
            objects: BTreeMap::new(),
            mappings: Vec::new(),
        })
    }
    pub(super) fn list(&self) -> &ID3D12GraphicsCommandList {
        &self.pair.list
    }
    pub(super) fn keep(&mut self, object: &impl Interface) -> Result<()> {
        let object = object.cast::<ID3D12DeviceChild>()?;
        let identity = object.cast::<IUnknown>()?.as_raw() as usize;
        let mut device: Option<ID3D12Device> = None;
        unsafe { object.GetDevice(&mut device) }?;
        if device.as_ref().map(Interface::as_raw) != Some(self.device.as_raw()) {
            return Err(RegistryError::Invalid.into());
        }
        self.objects.entry(identity).or_insert(object);
        Ok(())
    }
    /// SAFETY: caller records valid resource transitions, PSO and root
    /// bindings. Every resource/COM operand must be retained by keep or bind.
    pub(super) unsafe fn bind_mapping_buffer(
        &mut self,
        m: &Arc<super::indirection::gpu_buffer::MappingBuffer>,
        root: u32,
    ) -> Result<()> {
        self.keep(m.buffer())?;
        unsafe {
            self.bind_mapping(m.snapshot())?;
            self.pair
                .list
                .SetComputeRootShaderResourceView(root, m.buffer().GetGPUVirtualAddress());
        }
        self.mappings.push(m.clone());
        Ok(())
    }
    pub(super) unsafe fn bind_mapping(&mut self, m: &super::indirection::Snapshot) -> Result<()> {
        for p in m.owners() {
            unsafe {
                self.bind(p)?;
            }
        }
        Ok(())
    }
    pub(super) unsafe fn bind(&mut self, p: &Arc<Publication>) -> Result<()> {
        if !p.matches(&self.device) {
            return Err(RegistryError::Invalid.into());
        }
        self.snapshots
            .entry(p.identity())
            .or_insert_with(|| p.clone());
        unsafe {
            self.pair.list.SetDescriptorHeaps(&[Some(p.heap().clone())]);
        }
        Ok(())
    }
    /// SAFETY: only this private scheduler submits this list; all operands
    /// have been kept, and resource state/order is valid on its queue.
    pub(super) unsafe fn submit(self) -> Result<Ticket> {
        unsafe {
            self.pair.list.Close()?;
        }
        let command = self.pair.list.cast::<ID3D12CommandList>()?;
        let mut shared = scheduler::SHARED
            .lock()
            .map_err(|_| RegistryError::Poisoned)?;
        let s = shared.as_mut().ok_or(RegistryError::Invalid)?;
        if !s.matches(&self.device) {
            return Err(RegistryError::Invalid.into());
        }
        let value = s.value()?;
        let ticket = Ticket {
            device: self.device.clone(),
            fence: s.fence.clone(),
            coverage: s.coverage(),
            value,
        };
        let mut flights = FLIGHTS.lock().map_err(|_| RegistryError::Poisoned)?;
        if flights.len() >= MAX_FLIGHTS {
            REJECTED.fetch_add(1, Relaxed);
            return Err(RegistryError::Busy.into());
        }
        // Reserve storage before execution. If Signal fails, this exact
        // bundle stays in the queue until a later recovery signal completes.
        // Only explicitly retained resource operands; backing allocations
        // and resources reached indirectly through publications are not covered.
        let resources: Vec<ID3D12Resource> = if crate::allocation_registry::enabled() {
            self.objects
                .values()
                .filter_map(|o| o.cast().ok())
                .collect()
        } else {
            Vec::new()
        };
        let audit = crate::fence_ownership::Audit::begin(&ticket.fence, value, 0, resources.iter());
        flights.push(Flight {
            ticket: ticket.clone(),
            _queue: s.queue.clone(),
            recording: self,
            audit,
        });
        ACTIVE.fetch_add(1, Relaxed);
        SUBMITTED.fetch_add(1, Relaxed);
        unsafe {
            s.execute(command, value)?;
        }
        flights.last_mut().expect("installed flight").audit.mark_signalled();
        Ok(ticket)
    }
}
#[derive(Clone)]
pub(super) struct Ticket {
    device: ID3D12Device,
    fence: ID3D12Fence,
    coverage: Arc<scheduler::SignalCoverage>,
    value: u64,
}
impl Ticket {
    pub(super) fn complete(&self) -> bool {
        let v = unsafe { self.fence.GetCompletedValue() };
        self.coverage.covers(self.value)
            && crate::fence_completion::reached(v, self.value)
            && unsafe { self.device.GetDeviceRemovedReason() }.is_ok()
    }
}
struct Flight {
    ticket: Ticket,
    _queue: ID3D12CommandQueue,
    recording: Recording,
    audit: crate::fence_ownership::Audit,
}
pub(crate) fn pump() {
    if ACTIVE.load(Relaxed) == 0 {
        return;
    }
    if let Ok(mut shared) = scheduler::SHARED.try_lock() {
        if let Some(s) = shared.as_mut() {
            s.recover();
        }
    }
    let mut done = Vec::new();
    if let Ok(mut flights) = FLIGHTS.try_lock() {
        let mut i = 0;
        while i < flights.len() {
            if flights[i].ticket.complete() {
                done.push(flights.swap_remove(i));
            } else {
                i += 1;
            }
        }
        ACTIVE.fetch_sub(done.len() as u64, Relaxed);
    }
    for mut f in done {
        // GPU has completed: return the closed pair, then release snapshots
        // and their allocation leases outside the flight lock.
        // Ticket::complete checked a successful covering signal on this
        // exact exclusive timeline, including the recovery-signal case.
        f.audit.mark_signalled();
        f.audit.complete();
        let Recording { pair, .. } = f.recording;
        unsafe {
            scheduler::return_pair(pair);
        }
        RETIRED.fetch_add(1, Relaxed);
    }
}
#[cfg(feature = "diagnostics")]
pub(super) fn report() {
    let Ok(flights) = FLIGHTS.try_lock() else {
        return;
    };
    let mut backings = BTreeMap::new();
    let mut slots = std::collections::BTreeSet::new();
    for f in flights.iter() {
        for p in f.recording.snapshots.values() {
            let (key, bytes) = p.backing();
            backings.insert(key, bytes);
            slots.insert(p.identity());
        }
    }
    let bytes = backings
        .values()
        .fold(0u64, |sum, b| sum.saturating_add(*b));
    tracing::info!(
        active = ACTIVE.load(Relaxed),
        submitted = SUBMITTED.load(Relaxed),
        retired = RETIRED.load(Relaxed),
        snapshot_slots = slots.len(),
        physical_backings = backings.len(),
        physical_heap_bytes = bytes,
        rejected = REJECTED.load(Relaxed),
        max_flights = MAX_FLIGHTS,
        "private snapshot flights (allocated heap bytes, not resident VRAM)"
    );
}
