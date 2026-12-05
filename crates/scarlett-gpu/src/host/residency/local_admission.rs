//! Explicit admission for native DEFAULT heaps, independent of whether the
//! driver honors DENY_OVERBUDGET. No copy to system memory on rejection.
use super::*;
use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_OUTOFMEMORY};
use std::time::{Duration, Instant};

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

// Cache only a real, short-lived negative budget observation. This never
// grants residency or bypasses the serialized DXGI/driver checks. It avoids
// millions of repeated budget queries and driver allocation-info calls
// during one exhausted-budget burst. Recheck at most 10 ms later.
#[derive(Clone, Copy)]
struct DenialSample { at: Instant, headroom: u64 }
static DENIAL: Mutex<Option<DenialSample>> = Mutex::new(None);
static CACHED_DENIALS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const DENIAL_TTL: Duration = Duration::from_millis(10);
fn cached_insufficient(headroom: u64, bytes: u64, age: Duration) -> bool {
    bytes != 0 && bytes != u64::MAX && bytes > headroom && age < DENIAL_TTL
}
fn denied_error() -> windows::core::Error {
    windows::core::Error::new(E_OUTOFMEMORY, "native local DXGI budget exhausted")
}
fn reject_cached(bytes: u64) -> windows::core::Result<()> {
    let Some(sample) = DENIAL.try_lock().ok().and_then(|sample| *sample) else {
        return Ok(());
    };
    if !cached_insufficient(sample.headroom, bytes, sample.at.elapsed()) {
        return Ok(());
    }
    let n = CACHED_DENIALS.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(requested=bytes, headroom=sample.headroom, count=n, "native local preflight cached denial");
    }
    Err(denied_error())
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
    check_bytes(h, bytes)
}

/// Cheap preflight, before allocating a committed object. It never grants
/// permission to publish: the serialized resident_local check repeats the
/// actual allocation size and DXGI query immediately before Enqueue.
pub(crate) fn preflight(host: &Host, desc: &D3D12_RESOURCE_DESC) -> windows::core::Result<()> {
    if crate::resource::pc_native_profile::unified_memory() != Some(false) {
        return Ok(());
    }
    // A buffer's width is a lower bound on its allocation size. Reject an
    // obviously impossible request without another driver query. Textures
    // always use actual allocation info, not a guessed bytes-per-pixel size.
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        reject_cached(desc.Width)?;
    }
    let bytes = unsafe { host.device.GetResourceAllocationInfo(0, &[*desc]) }.SizeInBytes;
    reject_cached(bytes)?;
    check_bytes(host, bytes)
}

fn check_bytes(h: &Host, bytes:u64) -> windows::core::Result<()> {
    let Some([budget, usage]) = h.local_video_memory() else {
        LOCAL[3].fetch_add(1, Ordering::Relaxed);
        return Err(windows::core::Error::from_hresult(E_FAIL));
    };
    if bytes == 0 || bytes == u64::MAX || budget == 0 {
        LOCAL[3].fetch_add(1, Ordering::Relaxed);
        return Err(windows::core::Error::from_hresult(E_INVALIDARG));
    }
    if !fits(budget, usage, bytes) {
        if let Ok(mut sample) = DENIAL.try_lock() {
            *sample = Some(DenialSample { at: Instant::now(), headroom: budget.saturating_sub(usage) });
        }
        let denied=LOCAL[1].fetch_add(1, Ordering::Relaxed)+1;
        // A denied budget used to produce thousands of synchronous log
        // writes in the last seconds before watchdog. Retain every count.
        if denied<=16 || denied.is_power_of_two() {
            tracing::warn!(budget, usage, requested = bytes, denied,
                "native local admission refused by explicit DXGI budget policy");
        }
        return Err(denied_error());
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
    fn negative_preflight_cache_never_grants_admission_and_expires() {
        let fresh = Duration::from_millis(9);
        assert!(cached_insufficient(0, 65536, fresh));
        assert!(cached_insufficient(65536, 65537, fresh));
        assert!(!cached_insufficient(65536, 65536, fresh));
        assert!(!cached_insufficient(0, 65536, DENIAL_TTL));
        assert!(!cached_insufficient(0, 0, fresh));
        assert!(!cached_insufficient(0, u64::MAX, fresh));
    }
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
