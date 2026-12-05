//! Ordered device-local buffer readback on a discrete GPU.
//! Never wait on the CPU while holding the DIRECT issue gate.
use super::*;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering as AtomicOrdering};

static PROFILE: AtomicU8 = AtomicU8::new(0);
static ISSUE: Mutex<()> = Mutex::new(());
static HANDOFFS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn enable(discrete: bool) {
    PROFILE.store(if discrete { 2 } else { 1 }, AtomicOrdering::Release);
    tracing::info!(
        discrete,
        "PC native queue profile; ordered GPU fence handoffs"
    );
}
pub(super) fn selected() -> Option<bool> {
    match PROFILE.load(AtomicOrdering::Acquire) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}
pub(in crate::host) fn lock_direct() -> std::sync::MutexGuard<'static, ()> {
    ISSUE.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) struct Handoff {
    // Dedicated producer timeline, independent of title fence values.
    marker: ID3D12Fence,
    last: AtomicU64,
}
impl Handoff {
    pub(super) fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        Ok(Self {
            marker: unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? },
            last: AtomicU64::new(0),
        })
    }

    /// SAFETY: lists are closed and match the consumer queue type. All
    /// operands and both timelines are retained until completion. Buffer
    /// states and accesses are proven by the caller; buffers decay to
    /// COMMON between separate ExecuteCommandLists calls. The caller holds
    /// the issue gate through the sequence. On any failure, fail closed.
    pub(super) unsafe fn enqueue(
        &self,
        _gate: &std::sync::MutexGuard<'static, ()>,
        direct: &ID3D12CommandQueue,
        copy: &ID3D12CommandQueue,
        completion: &ID3D12Fence,
        value: u64,
        lists: &[Option<ID3D12CommandList>],
    ) -> windows::core::Result<()> {
        let kind = unsafe { copy.GetDesc() }.Type;
        if value <= self.last.load(AtomicOrdering::Relaxed)
            || value == u64::MAX
            || unsafe { direct.GetDesc() }.Type != D3D12_COMMAND_LIST_TYPE_DIRECT
            || !matches!(kind, D3D12_COMMAND_LIST_TYPE_COPY | D3D12_COMMAND_LIST_TYPE_COMPUTE)
            || lists.is_empty()
            || lists.iter().any(|list| list.as_ref().is_none_or(|list| unsafe {list.GetType()} != kind))
            || direct.as_raw() == copy.as_raw()
            || self.marker.as_raw() == completion.as_raw()
        {
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_INVALIDARG,
            ));
        }
        // The return wait follows an already-enqueued COPY signal.
        // No cyclic wait on a future, not-yet-issued producer is introduced.
        unsafe {
            direct.Signal(&self.marker, value)?;
            copy.Wait(&self.marker, value)?;
            copy.ExecuteCommandLists(lists);
            copy.Signal(completion, value)?;
            direct.Wait(completion, value)?;
        }
        self.last.store(value, AtomicOrdering::Relaxed);
        Ok(())
    }
}

pub(super) fn handoffs() -> u64 {
    HANDOFFS.load(AtomicOrdering::Relaxed)
}
#[cfg(test)]
pub(super) fn test_handoffs() -> u64 { handoffs() }

pub(super) fn record(bytes: u64) {
    let count = HANDOFFS.fetch_add(1, AtomicOrdering::Relaxed) + 1;
    BYTES.fetch_add(bytes, AtomicOrdering::Relaxed);
    if count == 1 || count.is_multiple_of(1024) {
        tracing::info!(
            count,
            bytes = BYTES.load(AtomicOrdering::Relaxed),
            "ordered DIRECT-COPY-DIRECT readback handoffs"
        );
    }
}

/// Additional shape/heap check on the established carded-shadow backing path.
pub(super) fn device_local_buffer(resource: &ID3D12Resource) -> bool {
    buffer_heap(resource,D3D12_HEAP_TYPE_DEFAULT)
}
pub(super) fn buffer_heap(resource:&ID3D12Resource,kind:D3D12_HEAP_TYPE)->bool {
    unsafe {
        let desc = resource.GetDesc();
        let mut heap = D3D12_HEAP_PROPERTIES::default();
        let mut flags = D3D12_HEAP_FLAGS::default();
        desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
            && desc.Layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR
            && resource
                .GetHeapProperties(Some(&mut heap), Some(&mut flags))
                .is_ok()
            && heap.Type == kind
            && (flags.0 & (D3D12_HEAP_FLAG_SHARED.0 | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER.0)) == 0
    }
}

mod probe;
pub(crate) use probe::probe;
