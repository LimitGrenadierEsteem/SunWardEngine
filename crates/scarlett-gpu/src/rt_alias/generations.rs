//! Opt-in native descriptor generation ownership observations.
//! Publication is observed at HostHeap::keep, after descriptor writes.
//! This is NOT a complete bindless mutation/alias admission proof.
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
};
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};
static NEXT: AtomicU64 = AtomicU64::new(1);
static OVERFLOW: AtomicU64 = AtomicU64::new(0);
const MAX_RECORD_VERSIONS: usize = 8192;
pub(crate) fn enabled() -> bool {
    super::runtime::enabled()
}
fn id() -> Option<u64> {
    NEXT.fetch_update(Relaxed, Relaxed, |v| v.checked_add(1))
        .ok()
}
pub(crate) fn source_generation() -> Option<u64> {
    if enabled() { id() } else { None }
}
#[derive(Debug)]
struct Version {
    id: u64,
    slot: u32,
    source: Option<u64>,
    dynamic: bool,
    _resource: ID3D12Resource,
}
struct Fence {
    device: ID3D12Device,
    _queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: u64,
}
impl Fence {
    fn done(&self) -> bool {
        let v = unsafe { self.fence.GetCompletedValue() };
        v != u64::MAX && v >= self.value && unsafe { self.device.GetDeviceRemovedReason() }.is_ok()
    }
}
#[derive(Default)]
struct Record {
    versions: BTreeMap<u64, Arc<Version>>,
    fences: BTreeMap<(usize, usize, usize), Fence>,
    truncated: bool,
}
#[derive(Default)]
struct Heap {
    current: BTreeMap<u32, Arc<Version>>,
    records: BTreeMap<u64, Record>,
}
#[derive(Default)]
struct State {
    heaps: BTreeMap<u64, Heap>,
    retired: Vec<Record>,
    published: u64,
    copied: u64,
    dynamic: u64,
}
fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(Default::default)
}
pub(crate) fn publish(
    heap: u64,
    slot: u32,
    resource: Option<&ID3D12Resource>,
    source: Option<u64>,
    dynamic: bool,
) {
    if !enabled() {
        return;
    }
    let resource = resource.filter(|r| super::writable(unsafe { r.GetDesc() }.Flags.0 as u32));
    let Ok(mut s) = state().lock() else {
        return;
    };
    if resource.is_none() {
        if let Some(h) = s.heaps.get_mut(&heap) {
            h.current.remove(&slot);
        }
        return;
    }
    let Some(id) = id() else {
        OVERFLOW.fetch_add(1, Relaxed);
        return;
    };
    let version = Arc::new(Version {
        id,
        slot,
        source,
        dynamic,
        _resource: resource.unwrap().clone(),
    });
    s.published = s.published.saturating_add(1);
    if source.is_some() {
        s.copied = s.copied.saturating_add(1);
    }
    if dynamic {
        s.dynamic = s.dynamic.saturating_add(1);
    }
    let h = s.heaps.entry(heap).or_default();
    // Conservative union: retain all observed versions during this heap's
    // recorded lifetime, including replacements after binding.
    h.current.insert(slot, version.clone());
    for r in h.records.values_mut() {
        if r.versions.len() < MAX_RECORD_VERSIONS {
            r.versions.insert(id, version.clone());
        } else if !r.truncated {
            r.truncated = true;
            OVERFLOW.fetch_add(1, Relaxed);
        }
    }
}
pub(crate) fn heap_dropped(heap: u64) {
    if !enabled() {
        return;
    }
    if let Ok(mut s) = state().lock() {
        // Recording owners retain HostHeap. If that invariant is violated,
        // preserve records instead of discarding their native references.
        if s.heaps.get(&heap).is_some_and(|h| h.records.is_empty()) {
            s.heaps.remove(&heap);
        }
    }
}
pub(crate) struct Recording {
    heap: u64,
    id: u64,
}
impl Recording {
    pub(crate) fn new(heap: u64) -> Option<Self> {
        if !enabled() {
            return None;
        }
        let id = id()?;
        let mut s = state().lock().ok()?;
        let h = s.heaps.entry(heap).or_default();
        let truncated = h.current.len() > MAX_RECORD_VERSIONS;
        if truncated {
            OVERFLOW.fetch_add(1, Relaxed);
        }
        let versions = h
            .current
            .values()
            .take(MAX_RECORD_VERSIONS)
            .map(|v| (v.id, v.clone()))
            .collect();
        h.records.insert(
            id,
            Record {
                versions,
                truncated,
                ..Default::default()
            },
        );
        Some(Self { heap, id })
    }
    /// Snapshot the observed versions only; later publications and truncated
    /// records remain the responsibility of the existing generation owner.
    pub(crate) fn allocation_operands(&self, out: &mut Vec<ID3D12Resource>) -> Option<bool> {
        let s = state().lock().ok()?;
        let r = s.heaps.get(&self.heap)?.records.get(&self.id)?;
        out.extend(r.versions.values().map(|v| v._resource.clone()));
        Some(r.truncated)
    }
    pub(crate) fn submitted(
        &self,
        device: &ID3D12Device,
        queue: &ID3D12CommandQueue,
        fence: &ID3D12Fence,
        value: u64,
    ) {
        if value == 0 || value == u64::MAX {
            return;
        }
        let Ok(mut s) = state().lock() else {
            return;
        };
        let Some(r) = s
            .heaps
            .get_mut(&self.heap)
            .and_then(|h| h.records.get_mut(&self.id))
        else {
            return;
        };
        let k = (
            device.as_raw() as usize,
            queue.as_raw() as usize,
            fence.as_raw() as usize,
        );
        r.fences
            .entry(k)
            .and_modify(|f| f.value = f.value.max(value))
            .or_insert_with(|| Fence {
                device: device.clone(),
                _queue: queue.clone(),
                fence: fence.clone(),
                value,
            });
    }
}
impl Drop for Recording {
    fn drop(&mut self) {
        let Ok(mut s) = state().lock() else {
            return;
        };
        if let Some(r) = s
            .heaps
            .get_mut(&self.heap)
            .and_then(|h| h.records.remove(&self.id))
        {
            if r.fences.values().any(|f| !f.done()) {
                s.retired.push(r);
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    #[test]
    #[ignore = "explicit hardware acceptance with SCARLETT_RT_ALIAS_AUDIT=1"]
    fn native_generation_overwrite_and_retirement() {
        assert!(enabled(), "generation audit required");
        let host = crate::host::host().expect("native host required");
        let d = &host.device;
        let desc = D3D12_RESOURCE_DESC {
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
        };
        let a = super::super::allocator::committed(d, &desc).unwrap();
        let b = super::super::allocator::committed(d, &desc).unwrap();
        let heap = u64::MAX;
        publish(heap, 0, Some(&a), None, false);
        let recording = Recording::new(heap).unwrap();
        let source = source_generation().unwrap();
        publish(heap, 0, Some(&a), None, false);
        publish(heap, 0, Some(&b), None, false);
        publish(heap, 4, Some(&b), Some(source), true);
        publish(heap, 0, None, None, false);
        {
            let s = state().lock().unwrap();
            let h = &s.heaps[&heap];
            let r = &h.records[&recording.id];
            assert_eq!(r.versions.len(), 4);
            assert_eq!(r.versions.values().filter(|v| v.slot == 0).count(), 3);
            assert_eq!(h.current.len(), 1);
            assert_eq!(h.current[&4].source, Some(source));
            assert!(h.current[&4].dynamic);
        }
        let (q, f, gate): (ID3D12CommandQueue, ID3D12Fence, ID3D12Fence) = unsafe {
            (
                d.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap(),
                d.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(),
                d.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(),
            )
        };
        unsafe {
            q.Wait(&gate, 1).unwrap();
            if q.Signal(&f, 1).is_err() {
                std::process::abort();
            }
        }
        let (q2, f2, gate2): (ID3D12CommandQueue, ID3D12Fence, ID3D12Fence) = unsafe {
            (
                d.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap(),
                d.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(),
                d.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap(),
            )
        };
        unsafe {
            if q2.Wait(&gate2, 1).is_err() || q2.Signal(&f2, 1).is_err() {
                std::process::abort();
            }
        }
        recording.submitted(d, &q, &f, 1);
        recording.submitted(d, &q2, &f2, 1);
        drop(recording);
        heap_dropped(heap);
        pump();
        let retained = state()
            .lock()
            .unwrap()
            .retired
            .iter()
            .any(|r| r.versions.len() == 4);
        unsafe {
            if gate.Signal(1).is_err() {
                std::process::abort();
            }
        }
        let start = std::time::Instant::now();
        while unsafe { f.GetCompletedValue() } < 1 {
            if start.elapsed() > std::time::Duration::from_secs(10) {
                std::process::abort();
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        pump();
        let retained_second = state()
            .lock()
            .unwrap()
            .retired
            .iter()
            .any(|r| r.versions.len() == 4);
        unsafe {
            if gate2.Signal(1).is_err() {
                std::process::abort();
            }
        }
        let start = std::time::Instant::now();
        loop {
            pump();
            if state().lock().unwrap().retired.is_empty() {
                break;
            }
            if start.elapsed() > std::time::Duration::from_secs(10) {
                std::process::abort();
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(
            retained && retained_second,
            "both independent fences must complete"
        );
        eprintln!(
            "RT_ALIAS_DESCRIPTOR_GENERATION_PASS: four versions, copied origin, dynamic slot, two independent native fences"
        );
    }
}
pub(crate) fn pump() {
    if !enabled() {
        return;
    }
    if let Ok(mut s) = state().try_lock() {
        s.retired.retain(|r| r.fences.values().any(|f| !f.done()));
    }
}
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    if !enabled() {
        return;
    }
    let Ok(s) = state().lock() else {
        return;
    };
    let current = s.heaps.values().map(|h| h.current.len()).sum::<usize>();
    let records = s.heaps.values().map(|h| h.records.len()).sum::<usize>();
    let pins = s
        .heaps
        .values()
        .flat_map(|h| h.records.values())
        .map(|r| r.versions.len())
        .sum::<usize>();
    let retired_pins = s.retired.iter().map(|r| r.versions.len()).sum::<usize>();
    let current_resources: BTreeMap<usize, ID3D12Resource> = s
        .heaps
        .values()
        .flat_map(|h| h.current.values())
        .map(|v| (v._resource.as_raw() as usize, v._resource.clone()))
        .collect();
    let pinned_resources: BTreeMap<usize, ID3D12Resource> = s
        .heaps
        .values()
        .flat_map(|h| h.records.values())
        .chain(s.retired.iter())
        .flat_map(|r| r.versions.values())
        .map(|v| (v._resource.as_raw() as usize, v._resource.clone()))
        .collect();
    let distinct = pinned_resources.len();
    let copied_current = s
        .heaps
        .values()
        .flat_map(|h| h.current.values())
        .filter(|v| v.source.is_some())
        .count();
    let dynamic_current = s
        .heaps
        .values()
        .flat_map(|h| h.current.values())
        .filter(|v| v.dynamic)
        .count();
    tracing::info!(
        current,
        records,
        pins,
        retired_pins,
        distinct,
        copied_current,
        dynamic_current,
        retired = s.retired.len(),
        published = s.published,
        copied = s.copied,
        dynamic = s.dynamic,
        overflow = OVERFLOW.load(Relaxed),
        "descriptor generation ownership audit (not alias permission)"
    );
    drop(s);
    // D3D12 allocation requirements, deduplicated by native object identity.
    // Not resident VRAM: reserved resources and shared backing can differ.
    let (current_estimate, current_unknown) = allocation_estimate(current_resources.values());
    let (retained_only_estimate, retained_only_unknown) = allocation_estimate(
        pinned_resources
            .iter()
            .filter(|(k, _)| !current_resources.contains_key(k))
            .map(|(_, r)| r),
    );
    tracing::info!(
        current_estimate,
        retained_only_estimate,
        current_unknown,
        retained_only_unknown,
        "descriptor retained allocation requirements (not resident VRAM)"
    );
}

#[cfg(feature = "diagnostics")]
fn allocation_estimate<'a>(resources: impl Iterator<Item = &'a ID3D12Resource>) -> (u64, usize) {
    let mut bytes = 0u64;
    let mut unknown = 0usize;
    for resource in resources {
        let mut device: Option<ID3D12Device> = None;
        if unsafe { resource.GetDevice(&mut device) }.is_err() {
            unknown += 1;
            continue;
        }
        let Some(device) = device else {
            unknown += 1;
            continue;
        };
        let desc = unsafe { resource.GetDesc() };
        let size = unsafe { device.GetResourceAllocationInfo(0, &[desc]) }.SizeInBytes;
        if size == 0 || size == u64::MAX {
            unknown += 1;
            continue;
        }
        bytes = bytes.saturating_add(size);
    }
    (bytes, unknown)
}
