//! Completed upload-buffer ownership and best-fit cache.
use super::*;
use crate::memory::native_ownership::{Access, Authority, Fence, RangeOwnership, Ticket};
/// Memory a submission's sends come from, mapped.
pub(in crate::host) struct Memory {
    pub(super) buffer: ID3D12Resource,
    data: usize,
    pub(super) size: u64,
    generation: u64,
    ownership: RangeOwnership,
    used: u64,
    gpu: Option<(ID3D12Fence, Ticket)>,
}

impl Memory {
    fn new(buffer: ID3D12Resource, data: usize, size: u64) -> Option<Self> {
        if data == 0 { return None; }
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let generation = NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1)).ok()?;
        let owner = buffer.as_raw() as usize as u64;
        let ownership = RangeOwnership::new(owner, generation, size, Authority::Synced)?;
        Some(Self { buffer, data, size, generation, ownership, used: 0, gpu: None })
    }

    /// The capture workers may write only this allocation's reserved span.
    /// No worker retains the pointer after the joined capture returns.
    pub(super) fn begin_fill(&mut self, bytes: u64) -> (Ticket, usize) {
        if self.used != 0 || self.gpu.is_some() {
            fail(format_args!("upload owner is already in use"));
        }
        let ticket = self.ownership.begin(self.generation, 0..bytes, Access::CpuMappedWrite, None)
            .unwrap_or_else(|e| fail(format_args!("upload CPU lease: {e:?}")));
        self.used = bytes;
        (ticket, self.data)
    }

    pub(super) fn finish_fill(&mut self, ticket: Ticket) {
        self.ownership.complete(ticket, None, false)
            .unwrap_or_else(|e| fail(format_args!("upload CPU release: {e:?}")));
    }

    fn key(fence: &ID3D12Fence, value: u64) -> Fence {
        Fence { timeline: fence.as_raw() as usize as u64, value }
    }

    /// Reserve the actual GPU-visible upload before the prelude executes.
    /// The covering DIRECT signal also covers ordered COMPUTE uploads.
    pub(super) fn reserve_gpu(&mut self, fence: &ID3D12Fence, value: u64) {
        if self.gpu.is_some() { fail(format_args!("upload already has a GPU lease")); }
        let ticket = self.ownership.begin(self.generation, 0..self.used, Access::GpuRead,
                Some(Self::key(fence, value)))
            .unwrap_or_else(|e| fail(format_args!("upload GPU lease: {e:?}")));
        self.gpu = Some((fence.clone(), ticket));
    }

    pub(super) fn reserved(&self) -> bool { self.gpu.is_some() }

    fn finish_gpu(&mut self, host: &Host) {
        if let Some((fence, ticket)) = self.gpu.as_ref() {
            if unsafe { host.device.GetDeviceRemovedReason() }.is_err() {
                fail(format_args!("removed device cannot retire upload owner"));
            }
            let value = unsafe { fence.GetCompletedValue() };
            self.ownership.complete(*ticket, Some(Self::key(fence, value)), false)
                .unwrap_or_else(|e| fail(format_args!("upload GPU fence: {e:?}")));
            self.gpu = None;
            self.used = 0;
        }
        if self.used != 0 || !self.ownership.can_retire() {
            fail(format_args!("uncompleted upload cannot enter idle pool"));
        }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // An unknown submission must not release its source allocation.
        if self.gpu.is_some() {
            tracing::error!(generation = self.generation, "unretired mapped upload owner");
            std::process::abort();
        }
    }
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<crate::idle_pool::BestFit<Memory>> =
    Mutex::new(crate::idle_pool::BestFit::new());

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    if on_card() { 256 << 20 } else { 768 << 20 }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`SCARLETT_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_SEND_BAR").is_some_and(|v| v == "1"))
}

/// Best-fit lookup accepts any completed allocation large enough for the
/// request. New native allocations use smaller size classes.
fn transfer_class(bytes: u64, native: bool) -> Option<u64> {
    if bytes == 0 { return None; }
    bytes.max(if native { 64 << 10 } else { 8 << 20 }).checked_next_power_of_two()
}

#[cfg(test)]
#[test]
fn transfer_classes_are_bounded_and_reusable() {
    assert_eq!(transfer_class(0, true), None);
    assert_eq!(transfer_class(64, true), Some(64 << 10));
    assert_eq!(transfer_class(65537, true), Some(128 << 10));
    assert_eq!(transfer_class(64, false), Some(8 << 20));
    assert_eq!(transfer_class(u64::MAX, true), None);
}

pub(super) fn memory(host: &Host, bytes: u64) -> Option<Memory> {
    let native = crate::resource::pc_native_profile::unified_memory() == Some(false);
    let size = transfer_class(bytes, native)?;
    let idle = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.take(bytes)
    };
    if idle.is_some() {
        return idle;
    }
    let make = |size| {
        let mapped = if !native && on_card() {
            host.mapped_card_buffer(size, false)
        } else {
            None
        };
        let (buffer, data) = match mapped {
            Some(made) => made,
            None => host.upload_buffer(size)?,
        };
        name(&buffer, || "bytes a submission sends up".into());
        Memory::new(buffer, data as usize, size)
    };
    if let Some(made) = make(size) {
        return Some(made);
    }
    if native {
        // Only completed uploads are cached in SPARE. Release them outside
        // its lock; pending submissions and quarantine are never trimmed.
        let retired = SPARE.lock().unwrap_or_else(|e| e.into_inner()).drain();
        let released = retired.iter().map(|memory| memory.size).sum::<u64>();
        drop(retired);
        let exact = bytes.checked_next_multiple_of(64 << 10)?;
        if released != 0 || exact < size {
            tracing::info!(bytes, exact, released, "retry native upload after completed transfer reclamation");
            return make(exact);
        }
    }
    None
}

/// The submission has run; only completed owners enter this pool.
/// Drop any evicted D3D resources after releasing the shared lock.
pub(in crate::host) fn give_back(host: &Host, mut memory: Memory) {
    memory.finish_gpu(host);
    let size = memory.size;
    let released = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.give(memory, size, kept())
    };
    drop(released);
}

#[cfg(all(test, feature = "diagnostics"))]
#[test]
#[ignore = "fresh native D3D12 process: completed upload owner recycling"]
fn native_completed_upload_buffer_is_reused_and_busy_owner_is_not() {
    use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    let _turn = crate::indirect::tests::warp_turn();
    let host = host().expect("native adapter");
    let mut a = memory(host, 64).expect("first upload");
    let busy = memory(host, 64).expect("second upload");
    let identity = a.buffer.as_raw();
    assert_ne!(identity, busy.buffer.as_raw());
    let (dst, data) = host.shared_buffer(64).expect("readback");
    let (fill, mapped) = a.begin_fill(64);
    unsafe { std::ptr::write_bytes(mapped as *mut u8, 0x71, 64); }
    a.finish_fill(fill);
    let (allocator, list) = host.make_prelude().expect("direct prelude");
    let fence: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    a.reserve_gpu(&fence, 1);
    unsafe {
        allocator.Reset().unwrap();
        list.Reset(&allocator, None).unwrap();
        list.CopyBufferRegion(&dst, 0, &a.buffer, 0, 64);
        list.Close().unwrap();
        host.queue
            .ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        host.queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, event).unwrap();
        assert_eq!(WaitForSingleObject(event, INFINITE), WAIT_OBJECT_0);
        CloseHandle(event).unwrap();
        assert!(crate::fence_completion::reached(
            fence.GetCompletedValue(),
            1
        ));
        assert!(host.device.GetDeviceRemovedReason().is_ok());
        assert!(
            std::slice::from_raw_parts(data, 64)
                .iter()
                .all(|&x| x == 0x71)
        );
    }
    give_back(host, a);
    let recycled = memory(host, 64).expect("reuse");
    assert_eq!(recycled.buffer.as_raw(), identity);
    assert_ne!(recycled.buffer.as_raw(), busy.buffer.as_raw());
    give_back(host, recycled);
    give_back(host, busy);
    println!("UPLOAD_POOL_PASS completed_reuse=true busy_distinct=true bytes=64");
}
