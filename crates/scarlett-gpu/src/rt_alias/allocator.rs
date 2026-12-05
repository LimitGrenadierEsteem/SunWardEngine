//! Native private transient color RT allocator. Guest resources are not
//! eligible until their full ownership contract is available.
#![allow(dead_code)]
use super::{
    policy::{Budget, Candidate, Reason},
    registry::{Layout, Owner, Range, Registry, Timeline},
};
use std::{mem::ManuallyDrop, sync::Mutex};
use windows::Win32::Graphics::Direct3D12::*;

const MIB: u64 = 1 << 20;
const CAP: u64 = 128 * MIB;
const RESERVE: u64 = 256 * MIB;
static LIVE: Mutex<u64> = Mutex::new(0);
struct Charge(u64);
impl Charge {
    fn new(host: &crate::host::Host, bytes: u64) -> std::result::Result<Self, Reason> {
        let mut live = LIVE.lock().map_err(|_| Reason::Budget)?;
        let [budget, usage, _, _] = host.video_memory().ok_or(Reason::Budget)?;
        Budget {
            cap: CAP,
            local_budget: budget,
            local_usage: usage.saturating_add(*live),
            reserve: RESERVE,
            tracked: *live,
            pending: 0,
            pressure: crate::residency::pressured() || crate::residency::critical_commit(),
        }
        .admit(bytes)?;
        *live = live.checked_add(bytes).ok_or(Reason::Budget)?;
        Ok(Self(bytes))
    }
}
impl Drop for Charge {
    fn drop(&mut self) {
        if let Ok(mut live) = LIVE.lock() {
            *live = live.saturating_sub(self.0);
        }
    }
}
pub(super) fn live_heap_bytes() -> u64 {
    LIVE.lock().map(|v| *v).unwrap_or(u64::MAX)
}

#[derive(Debug)]
pub(super) enum Error {
    Admission(Reason),
    Native(windows::core::Error),
    Registry(super::registry::Error),
}
impl From<windows::core::Error> for Error {
    fn from(e: windows::core::Error) -> Self {
        Self::Native(e)
    }
}
impl From<super::registry::Error> for Error {
    fn from(e: super::registry::Error) -> Self {
        Self::Registry(e)
    }
}
type Result<T> = std::result::Result<T, Error>;

pub(super) struct RtHeap {
    heap: ID3D12Heap,
    backing: super::backing::Backing,
    _charge: Charge,
    device: ID3D12Device,
    desc: D3D12_RESOURCE_DESC,
    pub layout: Layout,
    pub registry: std::sync::Arc<Registry>,
}
impl RtHeap {
    /// SAFETY: explicit private transient contract, no escaping resources
    /// or descriptors; caller retains heap/resources/lists until all fences.
    pub unsafe fn new_private(host: &crate::host::Host, desc: D3D12_RESOURCE_DESC) -> Result<Self> {
        Candidate {
            flags: desc.Flags.0 as u32,
            dimension: desc.Dimension.0 as u32,
            samples: desc.SampleDesc.Count,
            layers: u32::from(desc.DepthOrArraySize),
            mips: u32::from(desc.MipLevels),
            explicit_transient: true,
            full_initialization: true,
            private_descriptors: true,
            complete_dependencies: true,
            ..Default::default()
        }
        .classify(true)
        .map_err(Error::Admission)?;
        let info = unsafe { host.device.GetResourceAllocationInfo(0, &[desc]) };
        if info.SizeInBytes == 0
            || info.SizeInBytes == u64::MAX
            || !info.Alignment.is_power_of_two()
        {
            return Err(Error::Admission(Reason::Unsupported));
        }
        let charge = Charge::new(host, info.SizeInBytes).map_err(Error::Admission)?;
        let properties = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
            ..Default::default()
        };
        let flags = D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES;
        let mut heap: Option<ID3D12Heap> = None;
        unsafe {
            host.device.CreateHeap(
                &D3D12_HEAP_DESC {
                    SizeInBytes: info.SizeInBytes,
                    Properties: properties,
                    Alignment: info.Alignment,
                    Flags: flags,
                },
                &mut heap,
            )?
        };
        let backing = super::backing::Backing::new(info.SizeInBytes)?;
        Ok(Self {
            heap: heap.ok_or_else(windows::core::Error::empty)?,
            backing,
            _charge: charge,
            device: host.device.clone(),
            desc,
            layout: Layout {
                device: 1,
                heap_type: properties.Type.0 as u32,
                flags: flags.0 as u32,
                creation_node: 1,
                visible_nodes: 1,
                size: info.SizeInBytes,
                alignment: info.Alignment,
            },
            registry: std::sync::Arc::new(Registry::default()),
        })
    }
    pub(super) fn device(&self) -> &ID3D12Device {
        &self.device
    }
    pub(super) fn backing(&self) -> (u64, u64) {
        self.backing.identity()
    }
    pub unsafe fn first_pending(&self) -> Result<(Owner, ID3D12Resource)> {
        let owner = self.registry.register_pending(
            Range {
                heap: self.backing().0,
                offset: 0,
            },
            self.layout,
        )?;
        self.create(owner)
    }
    pub unsafe fn first(&self) -> Result<(Owner, ID3D12Resource)> {
        let owner = self.registry.register(
            Range {
                heap: self.backing().0,
                offset: 0,
            },
            self.layout,
        )?;
        self.create(owner)
    }
    pub unsafe fn successor(&self, old: Owner) -> Result<(Owner, ID3D12Resource)> {
        let owner = self.registry.reserve(old, self.layout)?;
        self.create(owner)
    }
    fn create(&self, owner: Owner) -> Result<(Owner, ID3D12Resource)> {
        let mut r: Option<ID3D12Resource> = None;
        let result = unsafe {
            self.device.CreatePlacedResource(
                &self.heap,
                0,
                &self.desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut r,
            )
        };
        match (result, r) {
            (Ok(()), Some(r)) => Ok((owner, r)),
            (result, _) => {
                let _ = self.registry.quarantine(owner);
                Err(Error::Native(
                    result.err().unwrap_or_else(windows::core::Error::empty),
                ))
            }
        }
    }
}
/// Initial allocation for a private transient consumer. Caller explicitly
/// controls the whole lifetime. No placed allocation is attempted when off.
/// Device removal is propagated rather than disguised as budget fallback.
pub(super) enum PrivateAllocation {
    Placed {
        resource: ID3D12Resource,
        owner: Owner,
        heap: RtHeap,
    },
    Committed {
        resource: ID3D12Resource,
    },
}
/// SAFETY: same private lifetime contract as RtHeap::new_private.
pub(super) unsafe fn allocate_private(
    host: &crate::host::Host,
    desc: D3D12_RESOURCE_DESC,
    enabled: bool,
) -> Result<PrivateAllocation> {
    choose_private(host, desc, enabled, || {
        let heap = unsafe { RtHeap::new_private(host, desc) }?;
        let (owner, resource) = unsafe { heap.first() }?;
        Ok(PrivateAllocation::Placed {
            resource,
            owner,
            heap,
        })
    })
}
// The injectable attempt is private; never alters game allocation policy.
fn choose_private(
    host: &crate::host::Host,
    desc: D3D12_RESOURCE_DESC,
    enabled: bool,
    attempt: impl FnOnce() -> Result<PrivateAllocation>,
) -> Result<PrivateAllocation> {
    if enabled {
        match attempt() {
            Ok(p) => return Ok(p),
            Err(e) => {
                // No GPU work has been submitted in this allocation attempt.
                if unsafe { host.device.GetDeviceRemovedReason() }.is_err() {
                    return Err(e);
                }
                tracing::debug!(?e, "private RT placed allocation rejected; using committed");
            }
        }
    }
    Ok(PrivateAllocation::Committed {
        resource: committed(&host.device, &desc)?,
    })
}
#[cfg(test)]
pub(super) fn verify_injected_fallback(host: &crate::host::Host, desc: D3D12_RESOURCE_DESC) {
    let before = live_heap_bytes();
    let result =
        choose_private(host, desc, true, || Err(Error::Admission(Reason::Budget))).unwrap();
    assert!(matches!(result, PrivateAllocation::Committed { .. }));
    drop(result);
    let result = choose_private(host, desc, true, || {
        let heap = unsafe { RtHeap::new_private(host, desc) }?;
        assert!(live_heap_bytes() > before);
        drop(heap);
        Err(Error::Admission(Reason::Unsupported))
    })
    .unwrap();
    assert!(matches!(result, PrivateAllocation::Committed { .. }));
    drop(result);
    assert_eq!(live_heap_bytes(), before);
    eprintln!("RT_ALIAS_INJECTED_FALLBACK_PASS: budget denial and post-heap failure");
}
/// Private fallback; no overlapping allocation and no alias barrier.
pub(super) fn committed(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
) -> Result<ID3D12Resource> {
    let mut r: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                CreationNodeMask: 1,
                VisibleNodeMask: 1,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            desc,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            None,
            &mut r,
        )?
    };
    Ok(r.ok_or_else(windows::core::Error::empty)?)
}
/// SAFETY: open direct list, full-resource RTV, prior use finished, both
/// resources and their heap retained until activation fence completes.
pub(super) unsafe fn activate(
    list: &ID3D12GraphicsCommandList,
    before: Option<&ID3D12Resource>,
    after: &ID3D12Resource,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    color: &[f32; 4],
) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: ManuallyDrop::new(
                    before.map(|r| unsafe { std::mem::transmute_copy(r) }),
                ),
                pResourceAfter: ManuallyDrop::new(Some(unsafe { std::mem::transmute_copy(after) })),
            }),
        },
    };
    unsafe {
        list.ResourceBarrier(&[barrier]);
        list.ClearRenderTargetView(rtv, color, None);
    }
}
/// Nonblocking fence poll; removal never proves completion.
pub(super) fn poll_activation(
    device: &ID3D12Device,
    fence: &ID3D12Fence,
    registry: &Registry,
    owner: Owner,
    timeline: Timeline,
    required: u64,
) -> Result<bool> {
    let mut completed = unsafe { fence.GetCompletedValue() };
    if unsafe { device.GetDeviceRemovedReason() }.is_err() {
        completed = u64::MAX;
    }
    registry.observe(timeline, completed)?;
    if completed < required {
        return Ok(false);
    }
    registry.finish_activation(owner)?;
    Ok(true)
}
