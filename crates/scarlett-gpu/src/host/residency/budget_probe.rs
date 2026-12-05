//! Opt-in hardware stress of the WDDM local residency budget.
//! Only private, never-submitted DEFAULT resources are admitted/evicted.
//! The diagnostic uses DENY_OVERBUDGET, never deliberately oversubscribes
//! the physical adapter, and stops on a time/byte cap rather than treating
//! an inconclusive run as a pass.
use super::*;

const STEP: u64 = 256 << 20;
const MIN: u64 = 64 << 20;
const MAX_TEST: u64 = 16 << 30;

fn next_bytes(budget: u64, used: u64) -> u64 {
    // At low headroom, make one bounded request that may be refused.
    budget.saturating_sub(used).saturating_add(MIN)
        .clamp(MIN, STEP).next_multiple_of(MIN).min(STEP)
}

fn private_buffer(device: &ID3D12Device, bytes: u64) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer = None;
    // SAFETY: private nonresident allocation, no GPU access until admission.
    unsafe { device.CreateCommittedResource(
        &heap, D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT, &desc,
        D3D12_RESOURCE_STATE_COMMON, None, &mut buffer,
    )?; }
    buffer.ok_or_else(windows::core::Error::empty)
}

pub(crate) fn pc_local_budget_probe() -> Result<(), String> {
    use crate::resource::pc_native_profile::{Domain, domain, unified_memory};
    use windows::Win32::Foundation::E_OUTOFMEMORY;
    if unified_memory() != Some(false) {
        return Err("budget stress requires a discrete local segment".into());
    }
    let host = host().ok_or("budget stress host")?;
    let device = &host.device;
    let [initial_budget, initial_used] = host.local_video_memory().ok_or("initial local budget")?;
    if initial_budget == 0 || initial_budget > MAX_TEST {
        return Err("local budget absent or beyond bounded diagnostic capacity".into());
    }
    let limit = initial_budget.saturating_sub(initial_used)
        .saturating_add(2 * STEP).min(MAX_TEST);
    let began = std::time::Instant::now();
    let mut held: Vec<ID3D12Resource> = Vec::new();
    let mut admitted = 0u64;
    let mut peak = initial_used;
    let (denied, bytes, budget_at_deny, used_at_deny, origin) = loop {
        if began.elapsed() > std::time::Duration::from_secs(60) {
            return Err("local budget stress time cap reached without admission denial".into());
        }
        let [budget, used] = host.local_video_memory().ok_or("local budget during stress")?;
        if budget == 0 { return Err("local budget disappeared".into()); }
        peak = peak.max(used);
        let bytes = next_bytes(budget, used);
        if admitted.checked_add(bytes).is_none_or(|n| n > limit) {
            return Err(format!("local budget stress byte cap reached without denial: admitted={admitted} budget={budget} used={used}"));
        }
        let resource = private_buffer(device, bytes)
            .map_err(|e| format!("nonresident allocation failed before residency decision: {e}"))?;
        if domain(&resource) != Domain::Local {
            return Err("pressure resource outside local DEFAULT domain".into());
        }
        let before_admission = local_admission_stats();
        match resident_local(device, &resource) {
            Ok(()) => {
                admitted += bytes;
                held.push(resource);
                if held.len().is_multiple_of(8) {
                    println!("PC_LOCAL_BUDGET_PROGRESS admitted={admitted} budget={budget} used={used}");
                }
            }
            Err(e) if e.code() == E_OUTOFMEMORY => {
                let [b, u] = host.local_video_memory().ok_or("local budget at denial")?;
                peak = peak.max(u);
                let after = local_admission_stats();
                let origin = if after[1] > before_admission[1] { "dxgi_policy" }
                    else if after[2] > before_admission[2] { "driver" }
                    else { return Err("unattributed residency OOM".into()); };
                break (resource, bytes, b, u, origin);
            }
            Err(e) => return Err(format!("unexpected local admission failure: {e}")),
        }
    };
    if held.is_empty() {
        return Err("budget stress denied before any controlled allocation was admitted".into());
    }
    let identity = denied.as_raw();
    // SAFETY: none of these allocations has ever been recorded or submitted.
    // Each successful admission owns exactly one residency reference.
    let pageable = held.iter().map(|b| b.cast::<ID3D12Pageable>().map(Some))
        .collect::<windows::core::Result<Vec<_>>>().map_err(|e| e.to_string())?;
    unsafe { device.Evict(&pageable) }.map_err(|e| format!("controlled idle eviction: {e}"))?;
    drop(pageable);
    drop(held);
    // Retry the same denied allocation; no fallback to another memory domain.
    resident_local(device, &denied).map_err(|e| format!("same-owner admission after idle eviction: {e}"))?;
    mapped(device).map_err(|e| e.to_string())?;
    if denied.as_raw() != identity || domain(&denied) != Domain::Local {
        return Err("budget recovery changed native owner/domain".into());
    }
    unsafe { device.GetDeviceRemovedReason() }.map_err(|e| e.to_string())?;
    let [after_budget, after_used] = host.local_video_memory().ok_or("local budget after recovery")?;
    println!("PC_LOCAL_BUDGET_PROBE PASS: budget refusal, idle eviction, same-owner restoration; denial_origin={origin} initial_budget={initial_budget} initial_used={initial_used} admitted={admitted} peak={peak} denied_bytes={bytes} denied_budget={budget_at_deny} denied_used={used_at_deny} recovered_budget={after_budget} recovered_used={after_used}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Run in a fresh test process on the selected physical adapter.
    /// No game data or installed executable is involved.
    #[test]
    #[ignore = "explicit opt-in physical adapter residency pressure test"]
    fn native_hardware_budget_denial_and_recovery() {
        assert_eq!(std::env::var("SCARLETT_PC_BUDGET_PROBE").as_deref(), Ok("1"));
        let version = std::env::var("SUNWARD_TEST_SDK_VERSION").unwrap().parse().unwrap();
        let path = std::ffi::CString::new(std::env::var("SUNWARD_TEST_SDK_RELATIVE").unwrap()).unwrap();
        crate::agility::configure(version, &path).expect("selected Agility SDK");
        assert_eq!(crate::device::enable_pc_capabilities(), crate::object::S_OK);
        assert_eq!(crate::device::enable_pc_queue_profile(), crate::object::S_OK);
        assert_eq!(crate::device::enable_pc_native_resources(), crate::object::S_OK);
        assert_eq!(crate::resource::pc_native_profile::unified_memory(), Some(false));
        pc_local_budget_probe().expect("physical local segment budget denial and restoration");
    }

    #[test]
    fn bounded_chunks_approach_current_budget_without_overflow() {
        assert_eq!(next_bytes(10 << 30, 0), STEP);
        assert_eq!(next_bytes(10 << 30, 10 << 30), MIN);
        assert_eq!(next_bytes(10 << 30, (10 << 30) - (1 << 20)), 2 * MIN);
        assert_eq!(next_bytes(0, u64::MAX), MIN);
        assert_eq!(next_bytes(u64::MAX, 0), STEP);
    }
}
