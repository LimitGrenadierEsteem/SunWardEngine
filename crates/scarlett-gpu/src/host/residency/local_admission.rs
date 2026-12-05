//! Explicit admission for native DEFAULT heaps, independent of whether the
//! driver honors DENY_OVERBUDGET. No copy to system memory on rejection.
use super::*;
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_OUTOFMEMORY};

// The host has one physical device. Hold this gate from DXGI budget query
// through the covering residency fence; concurrent callers cannot all
// consume the same observed headroom. Never enter a pool or sweep from it.
pub(super) static LOCAL_GATE: Mutex<()> = Mutex::new(());

// Successful admissions, policy budget denials, driver OOMs,
// missing/invalid budget or size. Counts do not claim physical VRAM OOM.
static LOCAL: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

pub(crate) fn local_admission_stats() -> [u64; 4] {
    LOCAL.each_ref().map(|n| n.load(Ordering::Relaxed))
}

fn fits(budget: u64, usage: u64, bytes: u64) -> bool {
    budget != 0 && bytes != 0 && bytes != u64::MAX
        && usage.checked_add(bytes).is_some_and(|end| end <= budget)
}

/// Called only for a committed resource or its actual backing heap, never
/// for each placed view of an already admitted heap.
pub(super) fn check(device: &ID3D12Device, object: &impl Interface) -> windows::core::Result<()> {
    let Some(h) = made_host().filter(|h| &h.device == device) else {
        LOCAL[3].fetch_add(1, Ordering::Relaxed);
        return Err(windows::core::Error::from_hresult(E_FAIL));
    };
    let bytes = if let Ok(heap) = object.cast::<ID3D12Heap>() {
        unsafe { heap.GetDesc() }.SizeInBytes
    } else if let Ok(resource) = object.cast::<ID3D12Resource>() {
        let desc = unsafe { resource.GetDesc() };
        unsafe { device.GetResourceAllocationInfo(0, &[desc]) }.SizeInBytes
    } else {
        LOCAL[3].fetch_add(1, Ordering::Relaxed);
        return Err(windows::core::Error::from_hresult(E_INVALIDARG));
    };
    let Some([budget, usage]) = h.local_video_memory() else {
        LOCAL[3].fetch_add(1, Ordering::Relaxed);
        return Err(windows::core::Error::from_hresult(E_FAIL));
    };
    if bytes == 0 || bytes == u64::MAX || budget == 0 {
        LOCAL[3].fetch_add(1, Ordering::Relaxed);
        return Err(windows::core::Error::from_hresult(E_INVALIDARG));
    }
    if !fits(budget, usage, bytes) {
        LOCAL[1].fetch_add(1, Ordering::Relaxed);
        tracing::warn!(budget, usage, requested = bytes,
            "native local admission refused by explicit DXGI budget policy");
        return Err(windows::core::Error::new(E_OUTOFMEMORY, "native local DXGI budget exhausted"));
    }
    Ok(())
}

pub(super) fn driver_result(result: &windows::core::Result<()>) {
    if result.as_ref().is_err_and(|e| e.code() == E_OUTOFMEMORY) {
        LOCAL[2].fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn admitted() {
    LOCAL[0].fetch_add(1, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn admission_never_uses_more_than_the_observed_headroom() {
        assert!(fits(1024, 512, 512));
        assert!(fits(1024, 0, 1024));
        assert!(!fits(1024, 512, 513));
        assert!(!fits(1024, 1025, 1));
        assert!(!fits(1024, 1024, 1));
        assert!(!fits(0, 0, 1));
        assert!(!fits(1024, 0, 0));
        assert!(!fits(u64::MAX, 1, u64::MAX - 0));
        assert!(!fits(u64::MAX, u64::MAX - 1, 2));
    }
}
