//! Reuse or replace a completed readback buffer without overlapping capacities.
use super::*;

use crate::memory::native_ownership::{Access, Authority, Fence, RangeOwnership, Ticket};
use crate::memory::read_mapping::ReadMapping;
use windows::core::Interface;

/// The only CPU mapping of this transient transfer allocation. The journal
/// contains interval metadata, never another image of the resource.
pub(in crate::host) struct ReadbackOwner {
    mapping: ReadMapping,
    capacity: u64,
    generation: u64,
    ownership: RangeOwnership,
}

pub(in crate::host) type ReadbackBuffer = (ReadbackOwner, u64);

pub(super) struct FetchTicket {
    ticket: Ticket,
    bytes: u64,
}

impl ReadbackOwner {
    fn new(resource: ID3D12Resource, capacity: u64) -> Option<Self> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let generation = NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1)).ok()?;
        let owner = resource.as_raw() as usize as u64;
        let ownership = RangeOwnership::new(owner, generation, capacity, Authority::Synced)?;
        let bytes = usize::try_from(capacity).ok()?;
        let read = D3D12_RANGE { Begin: 0, End: bytes };
        // SAFETY: newly allocated READBACK resource; access to its mapping
        // is gated by the range ownership journal below.
        let mapping = unsafe { ReadMapping::new(&resource, Some(&read)) }?;
        Some(Self { mapping, capacity, generation, ownership })
    }

    pub(super) fn resource(&self) -> &ID3D12Resource { self.mapping.resource() }

    fn fence(fence: &ID3D12Fence, value: u64) -> Fence {
        Fence { timeline: fence.as_raw() as usize as u64, value }
    }

    /// The caller records exactly the packed destination extent. No CPU
    /// mapping is exposed from this point until the actual fence is observed.
    pub(super) fn begin_fetch(&mut self, fence: &ID3D12Fence, value: u64, bytes: u64) -> FetchTicket {
        let ticket = self.ownership.begin(self.generation, 0..bytes, Access::Fetch,
            Some(Self::fence(fence, value))).unwrap_or_else(|e| {
                fail(format_args!("readback fetch lease refused ({bytes} bytes): {e:?}"))
            });
        FetchTicket { ticket, bytes }
    }

    /// Completion is supplied by Host::wait_fetch, which checks the real
    /// fence value, device removal and the wait result. READBACK memory is
    /// CPU-visible then. Retain the CPU lease across every merge worker.
    pub(super) fn consume<T>(
        &mut self, fetched: FetchTicket, fence: &ID3D12Fence, observed: u64,
        merge: impl FnOnce(usize) -> T,
    ) -> T {
        self.ownership.complete(fetched.ticket, Some(Self::fence(fence, observed)), true)
            .unwrap_or_else(|e| fail(format_args!("readback fence lease incomplete: {e:?}")));
        let cpu = self.ownership.begin(self.generation, 0..fetched.bytes, Access::CpuRead, None)
            .unwrap_or_else(|e| fail(format_args!("readback CPU lease refused: {e:?}")));
        let result = merge(self.mapping.address());
        self.ownership.complete(cpu, None, false)
            .unwrap_or_else(|e| fail(format_args!("readback CPU lease incomplete: {e:?}")));
        result
    }

    fn idle(&self) -> bool { self.ownership.can_retire() }
}

impl Drop for ReadbackOwner {
    fn drop(&mut self) {
        if !self.idle() {
            tracing::error!(generation = self.generation, capacity = self.capacity,
                "refusing to destroy an unretired readback owner");
            std::process::abort();
        }
        // ReadMapping owns and releases the single Map claim after this check.
    }
}

fn ensure<T>(
    slot: &mut Option<(T, u64)>,
    needed: u64,
    mut allocate: impl FnMut(u64) -> Option<T>,
) -> bool {
    if slot.as_ref().is_some_and(|b| b.1 >= needed) {
        return true;
    }
    drop(slot.take());
    let Some(rounded) = needed.checked_next_multiple_of(16 << 20) else {
        return false;
    };
    let Some(exact) = needed.checked_next_multiple_of(64 << 10) else {
        return false;
    };
    for size in [rounded, exact] {
        if let Some(resource) = allocate(size) {
            *slot = Some((resource, size));
            return true;
        }
        if rounded == exact { break; }
    }
    false
}

/// Under system-memory pressure, release an oversized *completed* buffer
/// rather than retaining the largest transfer ever observed.
fn reuse_readback(capacity: u64, needed: u64, pressure: bool) -> bool {
    capacity >= needed && !(pressure && capacity > (64 << 20) && needed <= capacity / 4)
}

impl Host {
    pub(super) fn ensure_completed_readback(
        &self,
        slot: &mut Option<ReadbackBuffer>,
        needed: u64,
    ) -> bool {
        if slot.as_ref().is_some_and(|b| !b.0.idle()) {
            fail(format_args!("readback allocation still has a GPU or CPU lease"));
        }
        let pressure = crate::resource::pc_native_profile::enabled()
            && (crate::residency::shared_tight() || crate::residency::commit_tight());
        if slot.as_ref().is_some_and(|b| reuse_readback(b.1, needed, pressure)) {
            return true;
        }
        let _scope = crate::prep_profile::span(crate::prep_profile::Scope::ReadbackGrow);
        let previous = slot.as_ref().map_or(0, |b| b.1);
        drop(slot.take());
        let ok = ensure(slot, needed, |size| {
            ReadbackOwner::new(self.read_back_buffer(size)?, size)
        });
        tracing::info!(
            previous,
            needed,
            capacity = slot.as_ref().map_or(0, |b| b.1),
            ok,
            "completed readback growth"
        );
        ok
    }
}

/// Hardware acceptance for the same owner used by card_back and
/// relay_card_back. Do not expose a raw mapping to the CPU before the
/// covering fence or release the owner while its consumer is active.
#[cfg(feature = "diagnostics")]
pub(crate) fn pc_range_readback_probe() -> Result<(), String> {
    let host = host().ok_or("range readback host")?;
    let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let device = &host.device;
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() })
    }.map_err(|e| e.to_string())?;
    let allocator: ID3D12CommandAllocator = unsafe {
        device.CreateCommandAllocator(kind)
    }.map_err(|e| e.to_string())?;
    let list: ID3D12GraphicsCommandList = unsafe {
        device.CreateCommandList(0, kind, &allocator, None)
    }.map_err(|e| e.to_string())?;
    let fence: ID3D12Fence = unsafe {
        device.CreateFence(0, D3D12_FENCE_FLAG_NONE)
    }.map_err(|e| e.to_string())?;
    let (source, ptr) = host.upload_buffer(64).ok_or("range readback upload")?;
    if ptr.is_null() { return Err("null range upload".into()); }
    // A lifetime mapping must be reused, not nested through another
    // COM reference. The data copy below verifies the original pointer.
    use crate::memory::read_mapping::{persistent, persistent_address};
    if persistent_address(&source.clone()) != Some(ptr.cast_const())
        || unsafe { persistent(&source, None) }.is_ok()
        || unsafe { ReadMapping::new(&source, None) }.is_some()
    {
        return Err("native upload mapping identity or exclusivity".into());
    }
    println!("PC_MAPPING_OWNER_PROBE PASS: one lifetime upload mapping, nested mapping rejected");
    let mut slot = None;
    const WIDTH: u64 = 64;
    let mut expected = [0u8; WIDTH as usize];
    for (i, byte) in expected.iter_mut().enumerate() { *byte = (i as u8).wrapping_mul(13); }
    unsafe { std::ptr::copy_nonoverlapping(expected.as_ptr(), ptr, expected.len()); }
    if !host.ensure_completed_readback(&mut slot, WIDTH) {
        return Err("range readback allocation".into());
    }
    let (owner, _) = slot.as_mut().ok_or("range readback owner")?;
    // Even another COM reference must not acquire a second CPU mapping.
    if unsafe { ReadMapping::new(&owner.resource().clone(), None) }.is_some() {
        return Err("second mapping of owned readback was admitted".into());
    }
    let ticket = owner.begin_fetch(&fence, 1, WIDTH);
    if owner.idle()
        || owner.ownership.begin(owner.generation, 0..WIDTH, Access::CpuRead, None).is_ok()
    {
        fail(format_args!("range readback exposed an active fetch"));
    }
    unsafe {
        list.CopyBufferRegion(owner.resource(), 0, &source, 0, WIDTH);
        if list.Close().is_err() { fail(format_args!("range readback probe close")); }
        let command = list.cast::<ID3D12CommandList>()
            .unwrap_or_else(|e| fail(format_args!("range readback probe command: {e}")));
        queue.ExecuteCommandLists(&[Some(command)]);
        if queue.Signal(&fence, 1).is_err() {
            fail(format_args!("range readback probe signal"));
        }
    }
    let began = std::time::Instant::now();
    let completed = loop {
        let value = unsafe { fence.GetCompletedValue() };
        if value == u64::MAX || began.elapsed() > std::time::Duration::from_secs(10) {
            fail(format_args!("range readback probe completion not proven"));
        }
        if value >= 1 { break value; }
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    if unsafe { device.GetDeviceRemovedReason() }.is_err() {
        fail(format_args!("range readback probe removed device"));
    }
    let correct = owner.consume(ticket, &fence, completed, |data| {
        let bytes = unsafe { std::slice::from_raw_parts(data as *const u8, WIDTH as usize) };
        bytes == expected
    });
    if !correct || !owner.idle() { return Err("range readback probe data or lease".into()); }
    let generation = owner.generation;
    if !host.ensure_completed_readback(&mut slot, 32)
        || slot.as_ref().is_none_or(|(owner, _)| owner.generation != generation)
    {
        return Err("completed range readback was not reusable".into());
    }
    println!("PC_RANGE_READBACK_PROBE PASS: exclusive fetch lease, real D3D12 fence, CPU consumption, owner reuse");
    Ok(())
}

/// Validate exact GPU-owned arena transfers with real queue fences and full
/// backing readback, not a synthetic CPU-only merge. The journal in this
/// probe owns the explicit fixture operations; it is NOT authority for
/// unrestricted game CPU pointers or arbitrary shader-address accesses.
#[cfg(feature = "diagnostics")]
pub(crate) fn pc_private_arena_range_probe() -> Result<(), String> {
    use crate::resource::pc_native_profile::{Domain, domain, unified_memory};
    if unified_memory() != Some(false) {
        println!("PC_PRIVATE_ARENA_RANGE_PROBE SKIP: no discrete local heap");
        return Ok(());
    }
    let host = host().ok_or("arena probe host")?;
    const PAGE: usize = 64 << 10;
    const SIZE: usize = 2 * PAGE;
    let arena = crate::shadow::native_arena(SIZE as u64).ok_or("native private arena")?;
    if !arena.is_arena() || domain(&arena.buffer) != Domain::Local
        || arena.card_sides().is_none_or(|(staging, hashes, _)| staging.is_some() || hashes.is_some())
    { return Err("arena is not one local DEFAULT owner".into()); }
    let device = &host.device;
    let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() })
    }.map_err(|e| e.to_string())?;
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
        .map_err(|e| e.to_string())?;
    let key = |value| Fence { timeline: fence.as_raw() as usize as u64, value };
    let mut ranges = RangeOwnership::new(arena.id(), 1, SIZE as u64, Authority::Cpu)
        .ok_or("arena range journal")?;
    let mut slot = None;
    if !host.ensure_completed_readback(&mut slot, SIZE as u64) {
        return Err("arena readback allocation".into());
    }
    let (owner, _) = slot.as_mut().ok_or("arena readback owner")?;
    let (gpu_source, ptr) = host.upload_buffer(4).ok_or("arena GPU overwrite input")?;
    if ptr.is_null() { return Err("arena overwrite mapping".into()); }
    unsafe { std::ptr::copy_nonoverlapping([0xA7u8; 4].as_ptr(), ptr, 4); }
    let mut submit = |number: u64, dirty: Vec<(usize, usize)>,
                      state, gpu_write: bool, expected: &[u8]| -> Result<u64, String> {
        let dirty = [(arena.clone(), dirty)];
        let mut owned = if dirty[0].1.is_empty() { None } else {
            Some(crate::host::send::take(host, &dirty).ok_or("arena captured upload")?)
        };
        let alloc: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(kind) }
            .map_err(|e| e.to_string())?;
        let list: ID3D12GraphicsCommandList = unsafe { device.CreateCommandList(0, kind, &alloc, None) }
            .map_err(|e| e.to_string())?;
        if let Some(owned) = owned.as_mut() { owned.reserve_gpu(&fence, number); }
        let read = owner.begin_fetch(&fence, number, SIZE as u64);
        unsafe {
            if let Some(owned) = &owned { owned.record(host, &list, &dirty, |_| false); }
            if gpu_write { list.CopyBufferRegion(&arena.buffer, 8, &gpu_source, 0, 4); }
            list.ResourceBarrier(&[transition(&arena.buffer, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(owner.resource(), 0, &arena.buffer, 0, SIZE as u64);
            // After reserving the readback lease, an unknown submission must
            // never release it, its source, or its captured upload.
            if list.Close().is_err() { fail(format_args!("arena probe close")); }
            let command = list.cast::<ID3D12CommandList>()
                .unwrap_or_else(|e| fail(format_args!("arena probe command: {e}")));
            queue.ExecuteCommandLists(&[Some(command)]);
            if queue.Signal(&fence, number).is_err() { fail(format_args!("arena probe signal")); }
        }
        let began = std::time::Instant::now();
        let observed = loop {
            let value = unsafe { fence.GetCompletedValue() };
            if value == u64::MAX || began.elapsed() > std::time::Duration::from_secs(10) {
                fail(format_args!("arena probe fence incomplete"));
            }
            if value >= number { break value; }
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        if unsafe { device.GetDeviceRemovedReason() }.is_err() { fail(format_args!("arena probe device removed")); }
        let correct = owner.consume(read, &fence, observed, |data| {
            let bytes = unsafe { std::slice::from_raw_parts(data as *const u8, SIZE) };
            bytes == expected
        });
        if let Some(owned) = owned { crate::host::send::give_back(host, owned.memory()); }
        if !correct { return Err(format!("arena transfer {number} modified unexpected bytes")); }
        Ok(observed)
    };
    let mut expected = vec![0x11u8; SIZE];
    expected[PAGE..].fill(0x22);
    arena.arena_insert(0, expected[..PAGE].to_vec()).ok_or("arena page 0")?;
    arena.arena_insert(PAGE, expected[PAGE..].to_vec()).ok_or("arena page 1")?;
    arena.capture_private_upload();
    let dirty = arena.drain_private_upload_probe();
    if dirty != [(0, SIZE)] { return Err("initial arena extent".into()); }
    let initial = ranges.begin(1, 0..SIZE as u64, Access::Upload, Some(key(1)))
        .map_err(|e| format!("initial upload: {e:?}"))?;
    let observed = submit(1, dirty, D3D12_RESOURCE_STATE_COPY_DEST, false, &expected)?;
    ranges.complete(initial, Some(key(observed)), false).map_err(|e| format!("initial fence: {e:?}"))?;

    let gpu = ranges.begin(1, 8..12, Access::GpuOverwrite, Some(key(2)))
        .map_err(|e| format!("GPU overwrite: {e:?}"))?;
    if ranges.begin(1, 8..12, Access::CpuOverwrite, None).is_ok() {
        return Err("CPU accessed active GPU range".into());
    }
    expected[8..12].fill(0xA7);
    let observed = submit(2, Vec::new(), D3D12_RESOURCE_STATE_COPY_DEST, true, &expected)?;
    ranges.complete(gpu, Some(key(observed)), false).map_err(|e| format!("GPU fence: {e:?}"))?;

    // Capture one CPU update, then mutate a second disjoint word. The first
    // dispatch must see the captured input, not a later live CPU write.
    let cpu = ranges.begin(1, 4..8, Access::CpuOverwrite, None)
        .map_err(|e| format!("CPU overwrite: {e:?}"))?;
    arena.arena_update(4, &[0x33; 4], false).ok_or("arena delta")?;
    ranges.complete(cpu, None, false).map_err(|e| format!("CPU release: {e:?}"))?;
    arena.capture_private_upload();
    let cpu = ranges.begin(1, (PAGE + 12) as u64..(PAGE + 16) as u64, Access::CpuOverwrite, None)
        .map_err(|e| format!("late CPU overwrite: {e:?}"))?;
    arena.arena_update(PAGE + 12, &[0x44; 4], false).ok_or("late arena delta")?;
    ranges.complete(cpu, None, false).map_err(|e| format!("late CPU release: {e:?}"))?;
    let dirty = arena.drain_private_upload_probe();
    if dirty != [(4, 8)] { return Err("arena capture was not immutable".into()); }
    let up = ranges.begin(1, 4..8, Access::Upload, Some(key(3))).map_err(|e| format!("delta lease: {e:?}"))?;
    expected[4..8].fill(0x33);
    let observed = submit(3, dirty, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, false, &expected)?;
    ranges.complete(up, Some(key(observed)), false).map_err(|e| format!("delta fence: {e:?}"))?;
    arena.capture_private_upload();
    let dirty = arena.drain_private_upload_probe();
    if dirty != [(PAGE + 12, PAGE + 16)] { return Err("late arena delta extent".into()); }
    let up = ranges.begin(1, (PAGE + 12) as u64..(PAGE + 16) as u64, Access::Upload, Some(key(4)))
        .map_err(|e| format!("late delta lease: {e:?}"))?;
    expected[PAGE + 12..PAGE + 16].fill(0x44);
    let observed = submit(4, dirty, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, false, &expected)?;
    ranges.complete(up, Some(key(observed)), false).map_err(|e| format!("late delta fence: {e:?}"))?;
    if ranges.idle_authority(8) != Some(Authority::Gpu) || !ranges.can_retire() {
        return Err("arena GPU authority lost".into());
    }
    // A fully overwritten, already-retired page needs no old GPU preimage.
    let cpu = ranges.begin(1, 0..PAGE as u64, Access::CpuOverwrite, None)
        .map_err(|e| format!("arena page replacement: {e:?}"))?;
    arena.arena_release(0).ok_or("arena retire")?;
    arena.arena_insert(0, vec![0x55; PAGE]).ok_or("arena reuse")?;
    ranges.complete(cpu, None, false).map_err(|e| format!("arena page release: {e:?}"))?;
    arena.capture_private_upload();
    let dirty = arena.drain_private_upload_probe();
    if dirty != [(0, PAGE)] { return Err("arena page reuse extent".into()); }
    let up = ranges.begin(1, 0..PAGE as u64, Access::Upload, Some(key(5)))
        .map_err(|e| format!("arena reuse lease: {e:?}"))?;
    expected[..PAGE].fill(0x55);
    let observed = submit(5, dirty, D3D12_RESOURCE_STATE_COPY_DEST, false, &expected)?;
    ranges.complete(up, Some(key(observed)), false).map_err(|e| format!("arena reuse fence: {e:?}"))?;
    if !ranges.can_retire() || ranges.idle_authority(8) != Some(Authority::Synced) {
        return Err("arena replacement authority".into());
    }
    println!("PC_PRIVATE_ARENA_RANGE_PROBE PASS: 5 real GPU submissions; immutable captures, disjoint writes, fenced readback and page replacement without preimage");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, rc::Rc};
    struct Owned(Rc<Cell<u64>>, u64);
    impl Drop for Owned {
        fn drop(&mut self) {
            self.0.set(self.0.get() - self.1);
        }
    }
    #[test]
    fn oversized_completed_readback_is_only_reclaimed_under_pressure() {
        assert!(reuse_readback(128 << 20, 16 << 20, false));
        assert!(!reuse_readback(128 << 20, 16 << 20, true));
        assert!(reuse_readback(128 << 20, 64 << 20, true));
        assert!(reuse_readback(64 << 20, 1, true));
        assert!(!reuse_readback(64 << 20, (64 << 20) + 1, false));
    }

    #[test]
    fn growth_releases_old_owner_before_attempt_and_retries_exact() {
        let live = Rc::new(Cell::new(32 << 20));
        let mut slot = Some((Owned(live.clone(), 32 << 20), 32 << 20));
        let need = (32 << 20) + 1;
        let mut attempts = Vec::new();
        assert!(ensure(&mut slot, need, |size| {
            assert_eq!(live.get(), 0);
            attempts.push(size);
            if attempts.len() == 1 {
                return None;
            }
            live.set(size);
            Some(Owned(live.clone(), size))
        }));
        assert_eq!(attempts, vec![48 << 20, (32 << 20) + (64 << 10)]);
        assert_eq!(live.get(), (32 << 20) + (64 << 10));
        assert!(ensure(&mut slot, need, |_| panic!("reuse")));
        drop(slot);
        assert_eq!(live.get(), 0);
    }
    #[test]
    #[ignore = "native D3D12 readback growth with verified GPU fences"]
    fn native_completed_readback_growth() {
        let host = crate::host::host().expect("native D3D12 device");
        let allocator: ID3D12CommandAllocator = unsafe {
            host.device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
        }
        .unwrap();
        let list: ID3D12GraphicsCommandList = unsafe {
            host.device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }
        .unwrap();
        unsafe { list.Close() }.unwrap();
        let fence: ID3D12Fence =
            unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let mut slot = None;
        for (i, size) in [16u64 << 20, 33u64 << 20, 8u64 << 20]
            .into_iter()
            .enumerate()
        {
            assert!(host.ensure_completed_readback(&mut slot, size));
            let (owner, capacity) = slot.as_mut().unwrap();
            assert_eq!(*capacity, if i == 0 { 16 << 20 } else { 48 << 20 });
            let (src, ptr) = host.upload_buffer(4).unwrap();
            let marker = 0x5a5a0000u32 + i as u32;
            let value = i as u64 + 1;
            let ticket = owner.begin_fetch(&fence, value, size);
            let dst = owner.resource();
            // Each growth follows a confirmed completion and synchronous CPU read.
            unsafe {
                std::ptr::write_unaligned(ptr.cast::<u32>(), marker);
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
                list.CopyBufferRegion(dst, size - 4, &src, 0, 4);
                list.Close().unwrap();
                host.queue()
                    .ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                host.queue().Signal(&fence, value).unwrap();
                fence
                    .SetEventOnCompletion(value, HANDLE::default())
                    .unwrap();
                let completed = fence.GetCompletedValue();
                assert!(completed >= value && completed != u64::MAX);
                owner.consume(ticket, &fence, completed, |data| {
                    assert_eq!(
                        std::ptr::read_unaligned(
                            (data as *const u8).add(size as usize - 4).cast::<u32>()
                        ),
                        marker
                    );
                });
            }
            println!(
                "readback_growth request={} capacity={} fence={value}",
                size, capacity
            );
        }
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }
    #[test]
    fn failure_does_not_publish_a_short_or_invalid_buffer() {
        let mut slot = Some(((), 1));
        assert!(!ensure(&mut slot, 2, |_| None));
        assert!(slot.is_none());
        assert!(!ensure(&mut slot, u64::MAX, |_| panic!("overflow")));
    }
}
