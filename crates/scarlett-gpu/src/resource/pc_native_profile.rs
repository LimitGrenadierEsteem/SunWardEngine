//! PC V6: host heap properties and preferred memory domains.
//! Guest CPU addresses remain in the compatibility ABI. Native D3D12
//! operations must use resource-owned GPU addresses and exact ranges.
use super::{HRESULT, HeapProperties, S_OK};
use std::sync::OnceLock;
use windows::Win32::Graphics::Direct3D12::*;

struct Profile {
    heaps: [D3D12_HEAP_PROPERTIES; 3],
    gpu_upload: Option<D3D12_HEAP_PROPERTIES>,
    unified: bool,
}
static PROFILE: OnceLock<Profile> = OnceLock::new();

/// D3D12 DEFAULT is local on a discrete GPU; CPU transfer heaps are
/// system memory. On UMA these three heaps share the native L0 pool.
fn valid_heap_topology(heaps: &[D3D12_HEAP_PROPERTIES; 3], unified: bool) -> bool {
    let pools = if unified {
        [D3D12_MEMORY_POOL_L0; 3]
    } else {
        [D3D12_MEMORY_POOL_L1, D3D12_MEMORY_POOL_L0, D3D12_MEMORY_POOL_L0]
    };
    heaps.iter().zip(pools).all(|(heap, pool)| {
        heap.Type == D3D12_HEAP_TYPE_CUSTOM && heap.MemoryPoolPreference == pool
    })
}

#[cfg(test)]
#[test]
fn heap_topology_does_not_confuse_ram_with_discrete_vram() {
    let heap = |pool| D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        MemoryPoolPreference: pool,
        ..Default::default()
    };
    let ram = heap(D3D12_MEMORY_POOL_L0);
    let vram = heap(D3D12_MEMORY_POOL_L1);
    assert!(valid_heap_topology(&[vram, ram, ram], false));
    assert!(!valid_heap_topology(&[ram, ram, ram], false));
    assert!(!valid_heap_topology(&[vram, vram, ram], false));
    assert!(valid_heap_topology(&[ram, ram, ram], true));
    assert!(!valid_heap_topology(&[vram, ram, ram], true));
}

pub(crate) fn enabled() -> bool {
    PROFILE.get().is_some()
}

pub(crate) fn enable() -> HRESULT {
    let Some(host) = crate::host::made_host() else {
        return super::E_INVALIDARG;
    };
    let device = &host.device;
    // The existing runtime is a single-node D3D12 device.
    if unsafe { device.GetNodeCount() } != 1 {
        return super::E_INVALIDARG;
    }
    let mut architecture = D3D12_FEATURE_DATA_ARCHITECTURE::default();
    if let Err(e) = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_ARCHITECTURE,
            (&mut architecture as *mut D3D12_FEATURE_DATA_ARCHITECTURE).cast(),
            std::mem::size_of_val(&architecture) as u32,
        )
    } {
        return e.code().0;
    }
    let heaps = [
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_HEAP_TYPE_READBACK,
    ]
    .map(|kind| unsafe { device.GetCustomHeapProperties(1, kind) });
    let unified = architecture.UMA.as_bool();
    if !valid_heap_topology(&heaps, unified) {
        tracing::error!(unified, ?heaps, "native heap properties disagree with adapter topology");
        return super::E_INVALIDARG;
    }
    // GPU_UPLOAD is optional; query it only on a device which reports
    // support, and never manufacture a local heap if the query is invalid.
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
    let gpu_upload = if unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS16,
            (&mut options as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS16).cast(),
            std::mem::size_of_val(&options) as u32,
        )
    }
    .is_ok()
        && options.GPUUploadHeapSupported.as_bool()
    {
        let p = unsafe { device.GetCustomHeapProperties(1, D3D12_HEAP_TYPE_GPU_UPLOAD) };
        (p.Type == D3D12_HEAP_TYPE_CUSTOM
            && p.MemoryPoolPreference == if unified {
                D3D12_MEMORY_POOL_L0
            } else {
                D3D12_MEMORY_POOL_L1
            })
        .then_some(p)
    } else {
        None
    };
    PROFILE.get_or_init(|| Profile {
        heaps,
        gpu_upload,
        unified,
    });
    scarlett_shader::emit::set_native_view_extents(true);
    crate::descriptor::host::probe_view_limit();
    if !scarlett_shader::emit::native_view_extents() {
        tracing::error!("PC V6 requires immutable native descriptor extents; legacy alignment copies are not supported");
        return super::E_INVALIDARG;
    }
    tracing::info!(
        unified,
        "PC V6 native heap properties and allocation domains enabled"
    );
    S_OK
}

/// Cached topology from the actual native device. None preserves the
/// pre-V6 compatibility policy, including allocations before activation.
pub(crate) fn unified_memory() -> Option<bool> {
    PROFILE.get().map(|p| p.unified)
}

/// A CPU-readable and CPU-writable CUSTOM heap needs write-back pages.
/// Use the native READBACK equivalent's properties, not console constants.
/// Do not substitute UPLOAD/write-combine for CPU read-modify-write.
pub(crate) fn cpu_writeback_heap() -> Option<D3D12_HEAP_PROPERTIES> {
    let heap = PROFILE.get()?.heaps[2];
    (heap.Type == D3D12_HEAP_TYPE_CUSTOM
        && heap.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
        && heap.MemoryPoolPreference == D3D12_MEMORY_POOL_L0)
        .then_some(heap)
}

fn convert(p: D3D12_HEAP_PROPERTIES) -> HeapProperties {
    HeapProperties {
        kind: p.Type.0 as u32,
        cpu_pages: p.CPUPageProperty.0 as u32,
        pool: p.MemoryPoolPreference.0 as u32,
        creation_nodes: p.CreationNodeMask,
        visible_nodes: p.VisibleNodeMask,
    }
}
/// The struct-returning guest ABI has no HRESULT. Invalid requests return
/// unknown properties, not invented memory capabilities.
pub(super) fn query(nodes: u32, kind: u32) -> Option<HeapProperties> {
    let p = PROFILE.get()?;
    Some(if nodes <= 1 && (1..=3).contains(&kind) {
        convert(p.heaps[(kind - 1) as usize])
    } else {
        HeapProperties {
            kind: 4,
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 0,
            visible_nodes: 0,
        }
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Domain {
    Local,
    System,
    Unified,
    Unknown,
}

/// Preferred heap segment, not physical residency. Placed/reserved or
/// unqueryable resources remain unknown; no guessing from allocation class.
pub(crate) fn domain(resource: &ID3D12Resource) -> Domain {
    let Some(profile) = PROFILE.get() else {
        return Domain::Unknown;
    };
    let mut heap = D3D12_HEAP_PROPERTIES::default();
    if unsafe { resource.GetHeapProperties(Some(&mut heap), None) }.is_err() {
        return Domain::Unknown;
    }
    let pool = match heap.Type {
        D3D12_HEAP_TYPE_DEFAULT => profile.heaps[0].MemoryPoolPreference,
        D3D12_HEAP_TYPE_UPLOAD => profile.heaps[1].MemoryPoolPreference,
        D3D12_HEAP_TYPE_READBACK => profile.heaps[2].MemoryPoolPreference,
        D3D12_HEAP_TYPE_GPU_UPLOAD => match profile.gpu_upload {
            Some(p) => p.MemoryPoolPreference,
            None => return Domain::Unknown,
        },
        D3D12_HEAP_TYPE_CUSTOM => heap.MemoryPoolPreference,
        _ => return Domain::Unknown,
    };
    match pool {
        D3D12_MEMORY_POOL_L0 if profile.unified => Domain::Unified,
        D3D12_MEMORY_POOL_L0 => Domain::System,
        D3D12_MEMORY_POOL_L1 if !profile.unified => Domain::Local,
        _ => Domain::Unknown,
    }
}

pub(crate) fn probe() -> Result<(), String> {
    let host = crate::host::made_host().ok_or("no created native device")?;
    let profile = PROFILE.get().ok_or("PC V6 heap contract not enabled")?;
    for (i, kind) in [
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_HEAP_TYPE_UPLOAD,
        D3D12_HEAP_TYPE_READBACK,
    ]
    .into_iter()
    .enumerate()
    {
        let expected = convert(unsafe { host.device.GetCustomHeapProperties(1, kind) });
        let mut got = HeapProperties {
            kind: 0,
            cpu_pages: 0,
            pool: 0,
            creation_nodes: 0,
            visible_nodes: 0,
        };
        super::custom_heap_properties(&mut got, std::ptr::null_mut(), 1, (i + 1) as u32);
        if (
            got.kind,
            got.cpu_pages,
            got.pool,
            got.creation_nodes,
            got.visible_nodes,
        ) != (
            expected.kind,
            expected.cpu_pages,
            expected.pool,
            expected.creation_nodes,
            expected.visible_nodes,
        ) {
            return Err(format!("heap property mismatch for kind {}", i + 1));
        }
        println!(
            "PC_RESOURCE heap={} cpu_page={} pool={}",
            i + 1,
            got.cpu_pages,
            got.pool
        );
    }
    let local = host.uav_buffer(4096).ok_or("native default allocation")?;
    let (upload, _) = host.upload_buffer(4096).ok_or("native upload allocation")?;
    let readback = host
        .read_back_buffer(4096)
        .ok_or("native readback allocation")?;
    let expected = if profile.unified {
        [Domain::Unified; 3]
    } else {
        [Domain::Local, Domain::System, Domain::System]
    };
    for (buffer, expected) in [local, upload, readback].into_iter().zip(expected) {
        let id =
            crate::lifetime_notice::allocation_id(&buffer).ok_or("untracked native allocation")?;
        if domain(&buffer) != expected
            || crate::allocation_registry::domain_of(id) != Some(expected)
        {
            return Err(format!("memory domain mismatch for {id}"));
        }
        let clone = buffer.clone();
        drop(buffer);
        if crate::allocation_registry::domain_of(id) != Some(expected) {
            return Err("allocation owner released too early".into());
        }
        drop(clone);
        if crate::allocation_registry::domain_of(id).is_some() {
            return Err("allocation owner leaked".into());
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        // Check the production CPU-visible UAV allocation and its actual
        // COM owner, including a real CPU read-modify-write on mapped RAM.
        let expected = cpu_writeback_heap().ok_or("native writeback heap properties")?;
        let (shared, data) = host.shared_buffer(4096).ok_or("native CPU-visible UAV")?;
        if data.is_null() {
            return Err("native writeback mapping returned null".into());
        }
        let mut actual = D3D12_HEAP_PROPERTIES::default();
        unsafe { shared.GetHeapProperties(Some(&mut actual), None) }.map_err(|e| e.to_string())?;
        if actual.Type != expected.Type
            || actual.CPUPageProperty != expected.CPUPageProperty
            || actual.MemoryPoolPreference != expected.MemoryPoolPreference
            || actual.CreationNodeMask != expected.CreationNodeMask
            || actual.VisibleNodeMask != expected.VisibleNodeMask
        {
            return Err("CPU-visible UAV heap differs from native writeback properties".into());
        }
        let id =
            crate::lifetime_notice::allocation_id(&shared).ok_or("writeback allocation owner")?;
        let expected_domain = if profile.unified {
            Domain::Unified
        } else {
            Domain::System
        };
        if domain(&shared) != expected_domain
            || crate::allocation_registry::domain_of(id) != Some(expected_domain)
        {
            return Err("writeback allocation memory domain".into());
        }
        unsafe {
            data.cast::<u32>().write(0x1234_5678);
            let word = data.cast::<u32>().read();
            data.cast::<u32>().write(word ^ 0xffff_ffff);
            if data.cast::<u32>().read() != 0xedcb_a987 {
                return Err("CPU writeback access".into());
            }
        }
        drop(shared);
        if crate::allocation_registry::domain_of(id).is_some() {
            return Err("writeback allocation owner leaked".into());
        }
        if let Some(p) = profile.gpu_upload {
            println!(
                "PC_MEMORY_DOMAIN gpu_upload_supported=true pool={}",
                p.MemoryPoolPreference.0
            );
        } else {
            println!("PC_MEMORY_DOMAIN gpu_upload_supported=false_or_unclassified");
        }
        println!(
            "PC_MEMORY_DOMAIN_PROBE PASS: native CPU writeback heap, mapped read/write, allocation domain and lifetime"
        );
        let guest = super::test_buffer(4096);
        let start = super::buffer_bytes(guest).ok_or("guest fixture")?.0 as u64;
        // Exercise the same ABI functions as the title, not a second map API.
        let empty = [0usize, 0];
        let outside = [4090usize, 4097];
        let written = [32usize, 48];
        let mut mapped = start as *mut u8;
        if super::map(guest, 0, outside.as_ptr().cast(), &mut mapped) != super::E_INVALIDARG
            || !mapped.is_null()
            || super::map(guest, 1, empty.as_ptr().cast(), &mut mapped) != super::E_INVALIDARG
            || !mapped.is_null()
            || super::map(guest, 0, empty.as_ptr().cast(), &mut mapped) != S_OK
            || mapped as u64 != start
        {
            super::resource_release(guest);
            return Err("native buffer Map range validation".into());
        }
        unsafe { std::ptr::write_bytes(mapped.add(32), 0x5a, 16); }
        super::unmap(guest, 0, written.as_ptr().cast());
        let mut actual = [0u8; 16];
        if !crate::host::read_into(mapped.wrapping_add(32), &mut actual) || actual != [0x5a; 16] {
            super::resource_release(guest);
            return Err("native buffer Unmap changed CPU data".into());
        }
        println!("PC_BUFFER_ACCESS_PROBE PASS: Map validates extent/subresource; Unmap declares written bytes");
        let shadow = crate::shadow::find(start, 4096).ok_or("native buffer materialization")?;
        if crate::indirect::source_offset(&shadow, start + 32, 24)
            != shadow.native_span(start + 32, 24).map(|s| s.offset)
            || crate::indirect::source_offset(&shadow, start + 32, 24).is_none()
            || crate::indirect::source_offset(&shadow, start + 4090, 8).is_some()
            || crate::indirect::source_offset(&shadow, start + 1, 4).is_some()
        {
            return Err("native indirect source resolution".into());
        }
        crate::descriptor::host::pc_portable_twin_probe(&shadow, start, guest as usize)?;
        let lease = super::capture_native_buffer_offset(guest as usize, 32, 64)
            .ok_or("native VA lease by resource and offset")?;
        let token = lease.token();
        let correct = lease.gpu_address()
            == unsafe { lease.resource().GetGPUVirtualAddress() } + lease.offset()
            && lease.offset_for_gpu_range(lease.gpu_address() + 63, 1) == Some(lease.offset() + 63)
            && lease
                .offset_for_gpu_range(lease.gpu_address() + 63, 2)
                .is_none()
            && super::capture_native_buffer(guest as usize, start + 32, 64).is_some_and(|old| {
                old.token() == token && old.gpu_address() == lease.gpu_address()
            })
            && super::capture_native_buffer_offset(guest as usize, 4090, 8).is_none()
            && super::capture_native_buffer_offset(guest as usize, u64::MAX, 8).is_none()
            && lease.resource_offset() == 32
            && super::resolve_native_buffer(token).is_some_and(|resolved| {
                resolved.token() == token
                    && resolved.offset() == lease.offset()
                    && resolved.gpu_address() == lease.gpu_address()
            })
            && super::capture_native_buffer_offset(guest as usize, 33, 63)
                .is_some_and(|other| other.token() != token && other.resource_offset() == 33);
        super::resource_release(guest);
        if !correct || super::resolve_native_buffer(token).is_some() {
            return Err("native VA range or stale token".into());
        }
        println!("PC_NATIVE_VA_PROBE PASS: actual GPU VA, exact span and stale generation");
        crate::descriptor::host::pc_native_descriptor_probe()?;
        crate::indirect::pc_indirect_probe()?;
        crate::host::pc_native_copy_probe()?;
        crate::host::pc_native_copy_pool_probe()?;
        crate::host::pc_native_copy_batch_probe()?;
        crate::memory::pc_page_fence_probe()?;
        crate::memory::pc_native_page_directory_probe()?;
        crate::host::pc_directory_upload_probe()?;
        crate::host::pc_range_readback_probe()?;
        crate::host::pc_local_residency_probe()?;
        if std::env::var_os("SCARLETT_PC_BUDGET_PROBE").is_some_and(|v| v == "1") {
            crate::host::pc_local_budget_probe()?;
        }
        crate::host::pc_private_arena_range_probe()?;
        crate::descriptor::host::pc_resident_retirement_probe()?;
    }
    println!(
        "PC_RESOURCE_PROBE PASS: 3 heap queries, 3 native allocation domains, retained COM lifetime"
    );
    Ok(())
}
