//! Native fence ownership of known operands and immutable recording owners.
//! Legacy diagnostics remain optional; mutable direct heaps are not a complete bindless proof.
use crate::allocation_registry::{self, FenceKey};
use crate::pool::StagingFencePhase;
use std::sync::{
    Mutex,
    atomic::{AtomicU64, Ordering::Relaxed},
};
use windows::{
    Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Fence, ID3D12Resource},
    core::Interface,
};

type StagingRecords = Vec<std::sync::Arc<crate::texture::StagingRecording>>;
type MemoryEpochs = Vec<std::sync::Arc<crate::memory::PageEpoch>>;
type ResourceOwners = Vec<(Option<u64>, ID3D12Resource)>;

/// Keep wrappers, not just COM interfaces: a Shadow owns its transfer
/// state and a HostTexture may own tiled backing. A GuestMapping owns its
/// entire immutable descriptor tree (leases, resources and metadata).
#[derive(Default)]
pub(crate) struct RecordingOwners {
    pub(crate) buffers: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    pub(crate) textures: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    pub(crate) mappings: Vec<std::sync::Arc<crate::descriptor::host::GuestMapping>>,
    pub(crate) heaps: Vec<std::sync::Arc<crate::descriptor::host::HostHeap>>,
}
impl RecordingOwners {
    fn len(&self) -> usize {
        self.buffers.len() + self.textures.len() + self.mappings.len() + self.heaps.len()
    }
    fn is_empty(&self) -> bool { self.len() == 0 }
}
static RECORDING_QUARANTINED: AtomicU64 = AtomicU64::new(0);

fn finish_resources(owners: &mut ResourceOwners, key: FenceKey, value: u64) {
    // The caller has already checked the exact signal, real completion and
    // device state. Unregistered COM objects still have a lifetime owner.
    owners.retain(|(id, _)| id.is_some_and(|id| !allocation_registry::complete_fence(id, key, value)));
}
static MEMORY_QUARANTINED: AtomicU64 = AtomicU64::new(0);
static STAGING_QUARANTINED: AtomicU64 = AtomicU64::new(0);
static STAGING_COMPLETED: AtomicU64 = AtomicU64::new(0);
static STAGING_RECOVERED: AtomicU64 = AtomicU64::new(0);
pub(crate) fn staging_stats() -> [u64; 3] {
    [
        STAGING_COMPLETED.load(Relaxed),
        STAGING_QUARANTINED.load(Relaxed),
        STAGING_RECOVERED.load(Relaxed),
    ]
}
fn finish_staging(records: &mut StagingRecords, key: FenceKey, observed: u64) {
    for record in records.iter() {
        record.note_fence_event(key, StagingFencePhase::Completed, Some(observed));
        record.completed();
    }
    STAGING_COMPLETED.fetch_add(records.len() as u64, Relaxed);
    records.clear();
}
struct Held {
    staging: StagingRecords,
    memory_epochs: MemoryEpochs,
    key: FenceKey,
    fence: ID3D12Fence,
    resources: ResourceOwners,
    recordings: RecordingOwners,
    signalled: bool,
}
static QUARANTINE: Mutex<Vec<Held>> = Mutex::new(Vec::new());
static QUARANTINED: AtomicU64 = AtomicU64::new(0);
static RECOVERED: AtomicU64 = AtomicU64::new(0);
static PUMP: Mutex<()> = Mutex::new(());
static DESCRIPTOR_SNAPSHOTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(crate) fn note_descriptor_snapshot(count: usize, truncated: Option<bool>) {
    DESCRIPTOR_SNAPSHOTS[0].fetch_add(count as u64, Relaxed);
    if truncated == Some(true) {
        DESCRIPTOR_SNAPSHOTS[1].fetch_add(1, Relaxed);
    }
    if truncated.is_none() {
        DESCRIPTOR_SNAPSHOTS[2].fetch_add(1, Relaxed);
    }
}
pub(crate) fn descriptor_snapshot_stats() -> [u64; 3] {
    DESCRIPTOR_SNAPSHOTS.each_ref().map(|n| n.load(Relaxed))
}
fn observed(fence: &ID3D12Fence) -> u64 {
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        if fence.GetDevice(&mut device).is_err()
            || device
                .as_ref()
                .is_none_or(|d| d.GetDeviceRemovedReason().is_err())
        {
            return u64::MAX;
        }
        fence.GetCompletedValue()
    }
}
fn can_release(signalled: bool, value: u64, target: u64) -> bool {
    signalled && crate::fence_completion::reached(value, target)
}
// Recover only known-signalled work, never infer a signal from a failed
// submission. Driver queries and COM destruction happen outside the lock.
pub(crate) fn pump_quarantine() {
    if QUARANTINED.load(Relaxed) == 0
        && STAGING_QUARANTINED.load(Relaxed) == 0
        && MEMORY_QUARANTINED.load(Relaxed) == 0
        && RECORDING_QUARANTINED.load(Relaxed) == 0
    {
        return;
    }
    let Ok(_pump) = PUMP.try_lock() else {
        return;
    };
    let mut work = Vec::new();
    {
        let Ok(mut held) = QUARANTINE.try_lock() else {
            return;
        };
        let mut i = 0;
        while i < held.len() && work.len() < 16 {
            if held[i].signalled {
                work.push(held.remove(i));
            } else {
                i += 1;
            }
        }
    }
    for h in &mut work {
        let value = observed(&h.fence);
        if !can_release(h.signalled, value, h.key.value) {
            continue;
        }
        MEMORY_QUARANTINED.fetch_sub(h.memory_epochs.len() as u64, Relaxed);
        h.memory_epochs.clear();
        RECORDING_QUARANTINED.fetch_sub(h.recordings.len() as u64, Relaxed);
        h.recordings = RecordingOwners::default();
        let staging = h.staging.len() as u64;
        finish_staging(&mut h.staging, h.key, value);
        STAGING_QUARANTINED.fetch_sub(staging, Relaxed);
        STAGING_RECOVERED.fetch_add(staging, Relaxed);
        let before = h.resources.len();
        finish_resources(&mut h.resources, h.key, value);
        let released = (before - h.resources.len()) as u64;
        QUARANTINED.fetch_sub(released, Relaxed);
        RECOVERED.fetch_add(released, Relaxed);
    }
    work.retain(|h| {
        !h.resources.is_empty() || !h.staging.is_empty() || !h.memory_epochs.is_empty() || !h.recordings.is_empty()
    });
    if !work.is_empty() {
        QUARANTINE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(work);
    }
}
pub(crate) fn recovered() -> u64 {
    RECOVERED.load(Relaxed)
}

pub(crate) struct Audit {
    staging: StagingRecords,
    memory_epochs: MemoryEpochs,
    key: FenceKey,
    fence: Option<ID3D12Fence>,
    owners: ResourceOwners,
    recordings: RecordingOwners,
    signalled: bool,
}
impl Audit {
    pub(crate) fn begin<'a>(
        fence: &ID3D12Fence,
        value: u64,
        kind: usize,
        resources: impl IntoIterator<Item = &'a ID3D12Resource>,
    ) -> Self {
        Self::begin_policy(
            fence,
            value,
            kind,
            resources,
            allocation_registry::tracking_enabled(),
            crate::resource::pc_native_profile::enabled(),
        )
    }
    #[cfg(test)]
    pub(super) fn begin_inner<'a>(
        fence: &ID3D12Fence,
        value: u64,
        kind: usize,
        resources: impl IntoIterator<Item = &'a ID3D12Resource>,
        enabled: bool,
    ) -> Self {
        Self::begin_policy(fence, value, kind, resources, enabled, false)
    }

    fn begin_policy<'a>(
        fence: &ID3D12Fence,
        value: u64,
        kind: usize,
        resources: impl IntoIterator<Item = &'a ID3D12Resource>,
        enabled: bool,
        retain_unregistered: bool,
    ) -> Self {
        let key = FenceKey {
            timeline: fence.as_raw() as usize,
            value,
            kind,
        };
        let mut owners = Vec::new();
        if enabled || retain_unregistered {
            // All input references stay live for the duration of this
            // call. Exact native interface identity can avoid redundant
            // GetPrivateData queries; allocation ID remains the authority
            // for fence accounting even across distinct interfaces.
            let mut seen: crate::host::ByCopy<()> = crate::host::ByCopy::default();
            let mut ids = std::collections::HashSet::<
                u64,
                std::hash::BuildHasherDefault<crate::host::AddressHash>,
            >::default();
            for resource in resources {
                if seen.insert(resource.as_raw() as usize, ()).is_some() {
                    continue;
                }
                let id = crate::lifetime_notice::allocation_id(resource)
                    .filter(|&id| ids.insert(id) && allocation_registry::record_fence(id, key));
                // Placed, reserved and external resources need not have an
                // allocation registry token. Native retention is mandatory
                // even if diagnostic accounting or token attachment failed.
                if retain_unregistered || id.is_some() {
                    owners.push((id, resource.clone()));
                }
            }
            owners.sort_unstable_by_key(|(id, _)| *id);
        }
        let fence = (!owners.is_empty()).then(|| fence.clone());
        Self {
            key,
            fence,
            owners,
            recordings: RecordingOwners::default(),
            signalled: false,
            staging: Vec::new(),
            memory_epochs: Vec::new(),
        }
    }
    /// Retain the exact source ranges, independently of allocation diagnostics.
    /// Must be called before ExecuteCommandLists.
    pub(crate) fn retain_staging(&mut self, fence: &ID3D12Fence, records: StagingRecords) {
        if records.is_empty() {
            return;
        }
        debug_assert_eq!(self.key.timeline, fence.as_raw() as usize);
        self.fence.get_or_insert_with(|| fence.clone());
        for record in &records {
            record.submitted();
            record.note_fence_event(self.key, StagingFencePhase::Retained, None);
        }
        self.staging.extend(records);
    }
    /// Retain the directory epoch even when no allocation diagnostics are enabled.
    /// The pin is a recording owner, and only the covering GPU fence can
    /// release the submission's additional reference.
    pub(crate) fn retain_memory_epochs(&mut self, fence: &ID3D12Fence, epochs: MemoryEpochs) {
        if epochs.is_empty() {
            return;
        }
        debug_assert_eq!(self.key.timeline, fence.as_raw() as usize);
        self.fence.get_or_insert_with(|| fence.clone());
        self.memory_epochs.extend(epochs);
    }
    /// The actual game-resource wrappers and immutable descriptor maps are
    /// part of this submission, independently of diagnostics. Called before
    /// ExecuteCommandLists. Never expand an opaque mutable heap as proof.
    pub(crate) fn retain_recordings(&mut self, fence: &ID3D12Fence, recordings: RecordingOwners) {
        if recordings.is_empty() { return; }
        debug_assert_eq!(self.key.timeline, fence.as_raw() as usize);
        self.fence.get_or_insert_with(|| fence.clone());
        assert!(self.recordings.is_empty(), "recording owners already captured");
        self.recordings = recordings;
    }
    /// Only call after successful queue Signal of this exact batch.
    pub(crate) fn mark_signalled(&mut self) {
        self.signalled = true;
        for record in &self.staging {
            record.note_fence_event(self.key, StagingFencePhase::Signalled, None);
        }
    }
    /// Completion never manufactures proof of a signal. Callers must mark
    /// the exact successful queue signal or prove a covering signal on an
    /// exclusive, ordered timeline before invoking this method.
    pub(crate) fn complete(self) {
        let value = self.fence.as_ref().map_or(0, observed);
        self.completed(value);
    }
    fn completed(mut self, value: u64) {
        if !can_release(self.signalled, value, self.key.value) {
            return;
        }
        self.memory_epochs.clear();
        finish_staging(&mut self.staging, self.key, value);
        self.recordings = RecordingOwners::default();
        finish_resources(&mut self.owners, self.key, value);
    }
}
impl Drop for Audit {
    fn drop(&mut self) {
        if self.owners.is_empty() && self.staging.is_empty() && self.memory_epochs.is_empty() && self.recordings.is_empty() {
            return;
        }
        for record in &self.staging {
            record.note_fence_event(self.key, StagingFencePhase::Unresolved, None);
        }
        let count = self.owners.len() as u64;
        QUARANTINED.fetch_add(count, Relaxed);
        STAGING_QUARANTINED.fetch_add(self.staging.len() as u64, Relaxed);
        MEMORY_QUARANTINED.fetch_add(self.memory_epochs.len() as u64, Relaxed);
        RECORDING_QUARANTINED.fetch_add(self.recordings.len() as u64, Relaxed);
        tracing::error!(
            timeline = self.key.timeline,
            value = self.key.value,
            kind = self.key.kind,
            resources = count,
            staging = self.staging.len(),
            recording_owners = self.recordings.len(),
            signalled = self.signalled,
            "allocation fence ownership unresolved; retaining resources"
        );
        if let Some(fence) = self.fence.take() {
            let held = Held {
                key: self.key,
                fence,
                resources: std::mem::take(&mut self.owners),
                recordings: std::mem::take(&mut self.recordings),
                signalled: self.signalled,
                staging: std::mem::take(&mut self.staging),
                memory_epochs: std::mem::take(&mut self.memory_epochs),
            };
            QUARANTINE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(held);
        }
    }
}
pub(crate) fn quarantined() -> u64 {
    QUARANTINED.load(Relaxed)
}

/// Exercise actual title-buffer backing and an obsolete immutable descriptor
/// mapping. The hardware queue is gated before its copy, then the production
/// unresolved-flight path retains the owner until the real fence completes.
/// The readback is deliberately not in allocation diagnostics.
#[cfg(feature = "diagnostics")]
pub(crate) fn pc_game_owner_fence_probe(
    original: &std::sync::Arc<crate::shadow::Shadow>,
    mapping: std::sync::Arc<crate::descriptor::host::GuestMapping>,
) -> Result<(), String> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    let host = crate::host::host().ok_or("native resource owner device")?;
    let device = &host.device;
    let (source, data) = host.upload_buffer(64).ok_or("native resource owner upload")?;
    if data.is_null() || original.width() < 64 { return Err("native owner buffer geometry".into()); }
    let pattern: [u8; 64] = std::array::from_fn(|i| (i as u8).wrapping_mul(13).wrapping_add(17));
    unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, pattern.len()); }
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 64, Height: 1,
        DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
    };
    let mut readback: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
            D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback).map_err(|e| e.to_string())?;
    }
    let readback = readback.ok_or("unregistered native owner")?;
    if crate::lifetime_notice::allocation_id(&readback).is_some() {
        return Err("unregistered fixture unexpectedly has a token".into());
    }
    let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() })
    }.map_err(|e| e.to_string())?;
    let gate: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(|e| e.to_string())?;
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(|e| e.to_string())?;
    let alloc: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(kind) }.map_err(|e| e.to_string())?;
    let list: ID3D12GraphicsCommandList = unsafe { device.CreateCommandList(0, kind, &alloc, None) }.map_err(|e| e.to_string())?;
    unsafe {
        use crate::host::transition;
        list.ResourceBarrier(&[transition(&original.buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
        list.CopyBufferRegion(&original.buffer, 0, &source, 0, 64);
        list.ResourceBarrier(&[transition(&original.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.CopyBufferRegion(&readback, 0, &original.buffer, 0, 64);
        list.ResourceBarrier(&[transition(&original.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
        list.Close().map_err(|e| e.to_string())?;
    }
    let command: ID3D12CommandList = list.cast().map_err(|e| e.to_string())?;
    let weak = std::sync::Arc::downgrade(&mapping);
    let mut audit = Audit::begin(&fence, 1, 0, [&original.buffer, &source, &readback, &readback]);
    if audit.owners.len() != 3 || !audit.owners.iter().any(|(id, r)| id.is_none() && r.as_raw() == readback.as_raw()) {
        // Nothing has been submitted. Release this test-only audit normally
        // using a completed CPU fence, before returning the setup failure.
        unsafe { fence.Signal(1).map_err(|e| e.to_string())?; }
        audit.mark_signalled();
        audit.complete();
        return Err("native owner retention depends on diagnostic registry".into());
    }
    audit.retain_recordings(&fence, RecordingOwners {
        buffers: vec![original.clone()], mappings: vec![mapping], ..Default::default()
    });
    unsafe {
        // All fallible allocation and recording work was done before this
        // point. An unresolved queue operation must fail closed.
        if queue.Wait(&gate, 1).is_err() { std::process::abort(); }
        queue.ExecuteCommandLists(&[Some(command)]);
        if queue.Signal(&fence, 1).is_err() { std::process::abort(); }
    }
    audit.mark_signalled();
    drop(audit);
    pump_quarantine();
    let pending = observed(&fence) == 0 && weak.upgrade().is_some();
    // Always release the gate before inspecting the final assertions.
    if unsafe { gate.Signal(1) }.is_err() { std::process::abort(); }
    let started = std::time::Instant::now();
    loop {
        let v = observed(&fence);
        if v == u64::MAX || started.elapsed() > std::time::Duration::from_secs(10) {
            std::process::abort();
        }
        if v >= 1 { break; }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let started = std::time::Instant::now();
    while weak.upgrade().is_some() && started.elapsed() < std::time::Duration::from_secs(2) {
        pump_quarantine();
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let released = weak.upgrade().is_none();
    let mut ptr = std::ptr::null_mut::<std::ffi::c_void>();
    unsafe { readback.Map(0, None, Some(&mut ptr)) }.map_err(|e| e.to_string())?;
    let bytes_match = !ptr.is_null() && unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), 64) } == pattern;
    unsafe { readback.Unmap(0, None); }
    if !pending || !released || !bytes_match {
        return Err(format!("native recording owner fence: pending={pending} released={released} data={bytes_match}"));
    }
    println!("PC_GAME_OWNER_FENCE_PROBE PASS: real native buffer copy, unregistered COM operand, obsolete descriptor mapping held through actual GPU fence, exact readback");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn quarantine_requires_signal_and_valid_completion() {
        assert!(!can_release(false, 20, 10));
        assert!(!can_release(true, u64::MAX, 10));
        assert!(!can_release(true, 9, 10));
        assert!(can_release(true, 10, 10));
        assert!(can_release(true, 11, 10));
    }
}
