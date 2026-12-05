//! Private transient RT lifecycle closure. All native objects are owned by
//! the activation ticket until the exact fence completes. No guest handles,
//! bindless descriptors or external queue submissions are exposed here.
#![allow(dead_code)]
use super::{
    allocator::{self, RtHeap},
    registry::{Error as RegistryError, Owner, Timeline},
};
use std::sync::{
    Mutex,
    atomic::{AtomicU64, Ordering},
};
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};

type Result<T> = std::result::Result<T, allocator::Error>;
use super::scheduler;
static OUTSTANDING: AtomicU64 = AtomicU64::new(0);
static RETIRED: Mutex<Vec<Flight>> = Mutex::new(Vec::new());

/// Only a completed activation can yield a Ready. Resource precedes heap
/// in drop order; the budget charge lives as long as the heap.
pub(super) struct Ready {
    resource: ID3D12Resource,
    owner: Owner,
    heap: RtHeap,
}
struct Flight {
    old: Option<ID3D12Resource>,
    next: Ready,
    pair: Option<scheduler::Pair>,
    _rtv: ID3D12DescriptorHeap,
    _queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    coverage: std::sync::Arc<scheduler::SignalCoverage>,
    device: ID3D12Device,
    timeline: Timeline,
    value: u64,
}
impl Flight {
    fn recycle_pair(&mut self) {
        if self.complete() {
            if let Some(pair) = self.pair.take() {
                unsafe {
                    scheduler::return_pair(pair);
                }
            }
        }
    }
    fn complete(&self) -> bool {
        // SAFETY: all native identities are retained by this ticket.
        let value = unsafe { self.fence.GetCompletedValue() };
        self.coverage.covers(self.value)
            && crate::fence_completion::reached(value, self.value)
            && unsafe { self.device.GetDeviceRemovedReason() }.is_ok()
    }
}
/// An abandoned activation never makes its range available to another owner.
/// Reap only known-complete abandoned tickets, without CPU/GPU waits.
/// Unknown submission state or device removal stays quarantined until exit.
pub(super) fn reap_abandoned() -> usize {
    if let Ok(mut slot) = scheduler::SHARED.try_lock() {
        if let Some(s) = slot.as_mut() {
            s.recover();
        }
    }
    let Ok(mut retired) = RETIRED.try_lock() else {
        return 0;
    };
    let before = retired.len();
    let mut i = 0;
    while i < retired.len() {
        if retired[i].complete() {
            let mut f = retired.swap_remove(i);
            f.recycle_pair();
        } else {
            i += 1;
        }
    }
    let n = before - retired.len();
    OUTSTANDING.fetch_sub(n as u64, Ordering::Relaxed);
    n
}
pub(crate) fn retirement_pump() {
    if OUTSTANDING.load(Ordering::Relaxed) != 0 {
        reap_abandoned();
    }
}
pub(super) fn abandoned_count() -> usize {
    RETIRED.lock().unwrap_or_else(|e| e.into_inner()).len()
}
pub(super) struct Pending(Option<Flight>);
impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(mut f) = self.0.take() {
            let _ = f.next.heap.registry.quarantine(f.next.owner);
            if !f.complete() {
                let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
                retired.push(f);
                OUTSTANDING.fetch_add(1, Ordering::Relaxed);
            } else {
                f.recycle_pair();
            }
        }
    }
}
impl Pending {
    /// Start a new private color target. This API never publishes a native
    /// handle until full initialization completes.
    pub(super) fn start(
        host: &crate::host::Host,
        desc: D3D12_RESOURCE_DESC,
        color: [f32; 4],
    ) -> Result<Self> {
        reap_abandoned();
        // SAFETY: no resource or descriptor escapes this private interface.
        let heap = unsafe { RtHeap::new_private(host, desc) }?;
        let (owner, resource) = unsafe { heap.first_pending() }?;
        Self::submit(
            &host.device,
            None,
            Ready {
                resource,
                owner,
                heap,
            },
            color,
        )
    }
    fn submit(
        device: &ID3D12Device,
        old: Option<ID3D12Resource>,
        next: Ready,
        color: [f32; 4],
    ) -> Result<Self> {
        let mut slot = scheduler::SHARED
            .lock()
            .map_err(|_| RegistryError::Poisoned)?;
        if slot.is_none() {
            *slot = Some(scheduler::Scheduler::new(device)?);
        }
        let shared = slot.as_mut().unwrap();
        if !shared.matches(device) {
            return Err(RegistryError::Invalid.into());
        }
        let value = shared.value()?;
        let timeline = Timeline {
            device: 1,
            queue: 1,
            fence_epoch: 1,
        };
        // SAFETY: private direct queue, no external commands; all native
        // objects are transferred into Flight before the first Execute.
        unsafe {
            let queue = shared.queue.clone();
            let fence = shared.fence.clone();
            let pair = scheduler::take_pair(device)?;
            let list = &pair.list;
            let rtv: ID3D12DescriptorHeap =
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    ..Default::default()
                })?;
            let handle = rtv.GetCPUDescriptorHandleForHeapStart();
            device.CreateRenderTargetView(Some(&next.resource), None, handle);
            allocator::activate(list, old.as_ref(), &next.resource, handle, &color);
            list.Close()?;
            let execute = list.cast::<ID3D12CommandList>()?;
            let mut pending = Self(Some(Flight {
                old,
                next,
                pair: Some(pair),
                _rtv: rtv,
                _queue: queue,
                fence,
                coverage: shared.coverage(),
                device: device.clone(),
                timeline,
                value,
            }));
            let f = pending.0.as_mut().unwrap();
            shared.execute(execute, value)?;
            f.next
                .heap
                .registry
                .activate_submitted(f.next.owner, timeline, value, true)?;
            Ok(pending)
        }
    }
    pub(super) fn poll(&mut self) -> Result<Option<Ready>> {
        let f = self.0.as_ref().ok_or(RegistryError::WrongPhase)?;
        if !allocator::poll_activation(
            &f.device,
            &f.fence,
            &f.next.heap.registry,
            f.next.owner,
            f.timeline,
            f.value,
        )? {
            return Ok(None);
        }
        let mut flight = self.0.take().unwrap();
        flight.recycle_pair();
        let Flight { old, next, .. } = flight;
        drop(old);
        Ok(Some(next))
    }
}
impl Ready {
    pub(super) fn device(&self) -> &ID3D12Device {
        self.heap.device()
    }
    pub(super) fn native(&self) -> &ID3D12Resource {
        &self.resource
    }
    pub(super) fn descriptor_pin(
        &self,
    ) -> std::result::Result<super::registry::OwnedDescriptorLease, RegistryError> {
        self.heap.registry.owned_descriptor_lease(self.owner)
    }
    pub(super) fn backing(&self) -> (u64, u64) {
        self.heap.backing()
    }
    /// No outstanding external work is allowed; only the private activation
    /// path can obtain this Ready. Consumes the old generation atomically.
    pub(super) fn recycle(self, color: [f32; 4]) -> Result<Pending> {
        let Self {
            resource: old,
            owner,
            heap,
        } = self;
        heap.registry.seal(owner)?;
        heap.registry.retire_descriptors(owner)?;
        // SAFETY: old generation has no outstanding uses, ownership sealed.
        let (owner, resource) = unsafe { heap.successor(owner) }?;
        let device = heap.device().clone();
        Pending::submit(
            &device,
            Some(old),
            Ready {
                resource,
                owner,
                heap,
            },
            color,
        )
    }
    #[cfg(test)]
    pub(super) fn generation(&self) -> u64 {
        self.owner.generation
    }
    #[cfg(test)]
    pub(super) fn heap_bytes(&self) -> u64 {
        self.heap.layout.size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

    fn desc() -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        }
    }
    fn await_ready(mut p: Pending) -> Ready {
        let start = std::time::Instant::now();
        loop {
            if let Some(r) = p.poll().unwrap() {
                return r;
            }
            assert!(
                start.elapsed() < std::time::Duration::from_secs(10),
                "activation timeout"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    // Test-only private readback. It never lets a raw handle escape and waits
    // for the test copy before returning the resource in its original state.
    fn verify(r: &Ready, expected: [u8; 4]) {
        let d = r.heap.device();
        unsafe {
            let q: ID3D12CommandQueue = d
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let f: ID3D12Fence = d.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let a: ID3D12CommandAllocator = d
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let l: ID3D12GraphicsCommandList = d
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &a, None)
                .unwrap();
            let mut buffer: Option<ID3D12Resource> = None;
            d.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    CreationNodeMask: 1,
                    VisibleNodeMask: 1,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: 1024,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .unwrap();
            let buffer = buffer.unwrap();
            l.ResourceBarrier(&[crate::host::transition(
                &r.resource,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&r.resource),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: 4,
                            Height: 4,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            l.ResourceBarrier(&[crate::host::transition(
                &r.resource,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
            l.Close().unwrap();
            let command = l.cast::<ID3D12CommandList>().unwrap();
            q.ExecuteCommandLists(&[Some(command)]);
            if q.Signal(&f, 1).is_err() {
                std::process::abort();
            }
            let start = std::time::Instant::now();
            loop {
                let done = f.GetCompletedValue();
                if done == u64::MAX
                    || d.GetDeviceRemovedReason().is_err()
                    || start.elapsed() > std::time::Duration::from_secs(10)
                {
                    std::process::abort();
                }
                if done >= 1 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let mut p = std::ptr::null_mut();
            buffer
                .Map(
                    0,
                    Some(&D3D12_RANGE {
                        Begin: 0,
                        End: 1024,
                    }),
                    Some(&mut p),
                )
                .unwrap();
            let bytes = std::slice::from_raw_parts(p.cast::<u8>(), 1024);
            let valid = (0..4)
                .all(|y| (0..4).all(|x| bytes[y * 256 + x * 4..y * 256 + x * 4 + 4] == expected));
            buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            assert!(valid, "unexpected RAII activation pixels {expected:?}");
        }
    }
    #[test]
    #[ignore = "explicit hardware acceptance; separate process"]
    fn native_concurrent_activation_pool() {
        let host = crate::host::host().expect("native host required");
        let baseline = allocator::live_heap_bytes();
        let before = scheduler::PAIRS_REUSED.load(Ordering::Relaxed);
        std::thread::scope(|scope| {
            for n in 0..4 {
                scope.spawn(move || {
                    let mut r =
                        await_ready(Pending::start(host, desc(), [1.0, 0.0, 0.0, 1.0]).unwrap());
                    for _ in 0..7 {
                        r = await_ready(r.recycle([0.0, 1.0, 0.0, 1.0]).unwrap());
                    }
                    verify(&r, [0, 255, 0, 255]);
                    eprintln!("activation worker {n} complete");
                });
            }
        });
        assert_eq!(allocator::live_heap_bytes(), baseline);
        assert_eq!(scheduler::QUEUES.load(Ordering::Relaxed), 1);
        assert_eq!(scheduler::SUBMISSIONS.load(Ordering::Relaxed), 32);
        let reused = scheduler::PAIRS_REUSED.load(Ordering::Relaxed) - before;
        assert!(reused > 0);
        eprintln!(
            "RT_ALIAS_CONCURRENT_PASS: 32 submissions, 4 workers, {} pairs created, {reused} reused",
            scheduler::PAIRS_CREATED.load(Ordering::Relaxed)
        );
    }
    #[test]
    #[ignore = "explicit hardware acceptance; separate process"]
    fn native_raii_recycle_and_abandon() {
        let host = crate::host::host().expect("native host required");
        let baseline = allocator::live_heap_bytes();
        let mut r = await_ready(Pending::start(host, desc(), [1.0, 0.0, 0.0, 1.0]).unwrap());
        let bytes = r.heap_bytes();
        assert_eq!(allocator::live_heap_bytes(), baseline + bytes);
        verify(&r, [255, 0, 0, 255]);
        for i in 0..4 {
            let old = r.generation();
            let (color, pixels) = if i % 2 == 0 {
                ([0.0, 1.0, 0.0, 1.0], [0, 255, 0, 255])
            } else {
                ([0.0, 0.0, 1.0, 1.0], [0, 0, 255, 255])
            };
            r = await_ready(r.recycle(color).unwrap());
            assert!(r.generation() > old);
            assert_eq!(r.heap_bytes(), bytes);
            assert_eq!(allocator::live_heap_bytes(), baseline + bytes);
            verify(&r, pixels);
        }
        let p = r.recycle([1.0, 1.0, 1.0, 1.0]).unwrap();
        drop(p); // if still in flight, its native bundle is retained.
        let start = std::time::Instant::now();
        while allocator::live_heap_bytes() != baseline {
            reap_abandoned();
            assert!(
                start.elapsed() < std::time::Duration::from_secs(10),
                "abandoned ticket did not retire"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(abandoned_count(), 0);
        allocator::verify_injected_fallback(host, desc());
        let before = scheduler::RECOVERIES.load(Ordering::Relaxed);
        scheduler::INJECT.store(true, Ordering::Relaxed);
        assert!(Pending::start(host, desc(), [0.0; 4]).is_err());
        let start = std::time::Instant::now();
        while allocator::live_heap_bytes() != baseline {
            retirement_pump();
            assert!(start.elapsed() < std::time::Duration::from_secs(10));
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(abandoned_count(), 0);
        assert!(scheduler::RECOVERIES.load(Ordering::Relaxed) > before);
        assert_eq!(scheduler::QUEUES.load(Ordering::Relaxed), 1);
        eprintln!(
            "RT_ALIAS_SCHEDULER_PASS: one queue, {} submissions, {} recovery signals",
            scheduler::SUBMISSIONS.load(Ordering::Relaxed),
            scheduler::RECOVERIES.load(Ordering::Relaxed)
        );
        eprintln!(
            "RT_ALIAS_RAII_PASS: five verified generations, one {bytes}-byte heap, abandoned activation retired"
        );
    }
}
