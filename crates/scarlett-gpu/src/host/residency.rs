//! residency.
use super::*;

/// Coalesce mapping flushes whose allocations were complete before one queue
/// submission. Adapted from VIctory-NVIDIA a0acea90498ed544f704b4f171d09f05d1f7592c.
struct MappedBarrier<S> {
    needed: std::sync::atomic::AtomicU64,
    done: std::sync::atomic::AtomicU64,
    state: Mutex<S>,
}

impl<S> MappedBarrier<S> {
    const fn new(state: S) -> Self {
        Self {
            needed: std::sync::atomic::AtomicU64::new(0),
            done: std::sync::atomic::AtomicU64::new(0),
            state: Mutex::new(state),
        }
    }

    /// The caller has already created its resource and made it resident.
    /// The flush must succeed only after its queue fence has completed.
    fn wait<E>(&self, flush: impl FnOnce(&mut S) -> Result<(), E>) -> Result<bool, E> {
        let ticket = self.needed.fetch_add(1, Ordering::AcqRel) + 1;
        if self.done.load(Ordering::Acquire) >= ticket {
            return Ok(false);
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.done.load(Ordering::Acquire) >= ticket {
            return Ok(false);
        }
        // Cut coverage before the queue submission. An arrival during the
        // flush needs a later flush, even if it is waiting on this same lock.
        let covered = self.needed.load(Ordering::Acquire);
        flush(&mut state)?;
        // Errors and panics leave coverage unchanged.
        self.done.store(covered, Ordering::Release);
        Ok(true)
    }
}

/// Opt in until an isolated A/B establishes whether concurrent waits matter.
fn mapped_coalescing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_MAPPED_COALESCE").is_some_and(|v| v == "1")
    })
}

fn mapped_fence_ready(completed: u64, target: u64) -> windows::core::Result<bool> {
    if completed == u64::MAX {
        return Err(windows::core::Error::from_hresult(
            windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED,
        ));
    }
    Ok(completed >= target)
}


fn mapped_require_completed(completed: u64, target: u64) -> windows::core::Result<()> {
    if mapped_fence_ready(completed, target)? {
        Ok(())
    } else {
        Err(windows::core::Error::new(
            windows::Win32::Foundation::E_FAIL,
            "mapping fence has not completed",
        ))
    }
}

fn mapped_wait_succeeded(
    result: windows::Win32::Foundation::WAIT_EVENT,
) -> windows::core::Result<()> {
    use windows::Win32::Foundation::{E_FAIL, WAIT_FAILED, WAIT_OBJECT_0};
    if result == WAIT_OBJECT_0 {
        Ok(())
    } else if result == WAIT_FAILED {
        // Read GetLastError before another Windows call can replace it.
        Err(windows::core::Error::from_thread())
    } else {
        Err(windows::core::Error::from_hresult(E_FAIL))
    }
}

/// New memory of the card is mapped into its address space when this
/// returns: a copy of a few bytes is sent to a queue of ours after the
/// memory was made, which the system starts only when all mappings asked
/// for so far are done, and waited for. (`MakeResident` came back before
/// that: run n11 was lost as n08 was with it alone.) Best done off a hot
/// path: a tenth of a millisecond to some. With SCARLETT_MAPPED_COALESCE=1,
/// callers already waiting share a flush submitted after their arrival.
pub(crate) fn mapped(device: &ID3D12Device) -> windows::core::Result<()> {
    static ASIDE: MappedBarrier<Option<Aside>> = MappedBarrier::new(None);
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let flushed = if mapped_coalescing() {
        ASIDE.wait(|aside| flush_mapped(device, aside))?
    } else {
        let mut aside = ASIDE.state.lock().unwrap_or_else(|e| e.into_inner());
        flush_mapped(device, &mut aside)?;
        true
    };
    if flushed {
        MAPPED_FLUSHES.fetch_add(1, Ordering::Relaxed);
    } else {
        MAPPED_COALESCED.fetch_add(1, Ordering::Relaxed);
    }
    let us = started.elapsed().as_micros() as u64;
    MAPPED[0].fetch_add(1, Ordering::Relaxed);
    MAPPED[1].fetch_add(us, Ordering::Relaxed);
    MAPPED[2].fetch_max(us, Ordering::Relaxed);
    let n = MAPPED[0].load(Ordering::Relaxed);
    if n == 1 || n.is_multiple_of(200) {
        tracing::info!(
            mapping_flushes = MAPPED_FLUSHES.load(Ordering::Relaxed),
            mapping_coalesced = MAPPED_COALESCED.load(Ordering::Relaxed),
            "new card memory waited for until it is mapped (SCARLETT_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            MAPPED[1].load(Ordering::Relaxed) as f64 / 1000.0,
            MAPPED[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    Ok(())
}


/// One checked mapping round trip, under the barrier's state lock.
fn flush_mapped(
    device: &ID3D12Device,
    aside: &mut Option<Aside>,
) -> windows::core::Result<()> {
    // SAFETY: plain object creation; the objects the list names are kept.
    unsafe {
        if aside.is_none() {
            let buffer = |kind: D3D12_HEAP_TYPE,
                          state: D3D12_RESOURCE_STATES|
             -> windows::core::Result<ID3D12Resource> {
                let mut made: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: kind,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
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
                    state,
                    None,
                    &mut made,
                )?;
                made.ok_or_else(windows::core::Error::empty)
            };
            let from = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let to = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    ..Default::default()
                })?;
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.CopyBufferRegion(&to, 0, &from, 0, 16);
            list.Close()?;
            *aside = Some(Aside {
                queue,
                list: list.cast()?,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                event: CreateEventW(None, false, false, None)?,
                value: 0,
                _keep: (allocator, [from, to]),
            });
        }
        let a = aside.as_mut().ok_or_else(windows::core::Error::empty)?;
        // A previous attempt can fail after Execute (including a failed
        // Signal). Keep its objects, but never resubmit this same list while
        // that execution's fence target is still unresolved.
        let previous = a.fence.GetCompletedValue();
        device.GetDeviceRemovedReason()?;
        mapped_require_completed(previous, a.value)?;
        a.queue.ExecuteCommandLists(&[Some(a.list.clone())]);
        a.value += 1;
        a.queue.Signal(&a.fence, a.value)?;
        let completed = a.fence.GetCompletedValue();
        device.GetDeviceRemovedReason()?;
        if !mapped_fence_ready(completed, a.value)? {
            a.fence.SetEventOnCompletion(a.value, a.event)?;
            mapped_wait_succeeded(WaitForSingleObject(a.event, INFINITE))?;
            let completed = a.fence.GetCompletedValue();
            device.GetDeviceRemovedReason()?;
            mapped_require_completed(completed, a.value)?;
        }
    }
    Ok(())
}

static MAPPED_FLUSHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MAPPED_COALESCED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Calls, caller microseconds and the longest successful call of [`mapped`].
/// Includes coalesced callers, preserving the existing inclusive timing basis.
pub(super) static MAPPED: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// New memory (made with [`not_resident`]) is resident when this returns.
pub(crate) fn resident(
    device: &ID3D12Device,
    object: &impl Interface,
) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let object: ID3D12Pageable = object.cast()?;
    // SAFETY: a live heap or resource of the device's.
    let made = unsafe { device.MakeResident(&[Some(object)]) };
    let us = started.elapsed().as_micros() as u64;
    RESIDENT[0].fetch_add(1, Ordering::Relaxed);
    RESIDENT[1].fetch_add(us, Ordering::Relaxed);
    RESIDENT[2].fetch_max(us, Ordering::Relaxed);
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = RESIDENT[0].load(Ordering::Relaxed);
    if n >= 1000 * (SAID.load(Ordering::Relaxed) + 1) {
        SAID.store(n / 1000, Ordering::Relaxed);
        tracing::info!(
            "new memory waited for (SCARLETT_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            RESIDENT[1].load(Ordering::Relaxed) as f64 / 1000.0,
            RESIDENT[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    made
}

mod local_admission;
pub(crate) use local_admission::{local_admission_stats,preflight as local_preflight};

/// Native DEFAULT memory must satisfy the current local DXGI budget and
/// WDDM admission before publication. CPU-visible transfer heaps still
/// use the existing system-memory residency path. Never publish an object
/// before the actual residency fence completes.
pub(crate) fn resident_local(
    device: &ID3D12Device,
    object: &impl Interface,
) -> windows::core::Result<()> {
    if crate::resource::pc_native_profile::unified_memory() != Some(false) {
        return resident(device, object);
    }
    let started = std::time::Instant::now();
    // Do not call reclaim while this guard is held. Callers retry only
    // after the failed allocation and its admission gate are released.
    let _admission = local_admission::LOCAL_GATE.lock().unwrap_or_else(|e| e.into_inner());
    local_admission::check(device, object)?;
    let device3: ID3D12Device3 = device.cast()?;
    let pageable: ID3D12Pageable = object.cast()?;
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }?;
    // The event and fence exist before submission. An enqueue failure is
    // returned to the allocator; an unknown completion must never retire
    // an allocation still owned by an outstanding paging operation.
    let event = unsafe { CreateEventW(None, false, false, None) }?;
    struct Close(HANDLE);
    impl Drop for Close {
        fn drop(&mut self) { let _ = unsafe { windows::Win32::Foundation::CloseHandle(self.0) }; }
    }
    let _close = Close(event);
    unsafe {
        let admission = device3.EnqueueMakeResident(
            D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET,
            &[Some(pageable)],
            &fence,
            1,
        );
        local_admission::driver_result(&admission);
        admission?;
        let completed = fence.GetCompletedValue();
        if !matches!(mapped_fence_ready(completed, 1), Ok(true)) {
            if fence.SetEventOnCompletion(1, event).is_err()
                || mapped_wait_succeeded(WaitForSingleObject(event, 30_000)).is_err()
                || mapped_require_completed(fence.GetCompletedValue(), 1).is_err()
            {
                fail(format_args!("native local residency completion unknown"));
            }
        }
        device.GetDeviceRemovedReason()?;
    }
    local_admission::admitted();
    let us = started.elapsed().as_micros() as u64;
    RESIDENT[0].fetch_add(1, Ordering::Relaxed);
    RESIDENT[1].fetch_add(us, Ordering::Relaxed);
    RESIDENT[2].fetch_max(us, Ordering::Relaxed);
    Ok(())
}

/// Exercise the production local admission API and preserve contents
/// across explicit eviction of an isolated allocation. There is no game
/// workload and no outstanding queue reference when it is evicted.
/// Deliberately do not consume the adapter's entire physical VRAM here.
#[cfg(feature = "diagnostics")]
pub(crate) fn pc_local_residency_probe() -> Result<(), String> {
    use crate::resource::pc_native_profile::{Domain, domain, unified_memory};
    if unified_memory() != Some(false) {
        println!("PC_LOCAL_RESIDENCY_PROBE SKIP: no discrete local segment");
        return Ok(());
    }
    let host = host().ok_or("local residency host")?;
    let device = &host.device;
    let [budget, used] = host.local_video_memory().ok_or("DXGI local video memory budget")?;
    if budget == 0 { return Err("DXGI local video memory budget zero".into()); }
    let buffer = host.uav_buffer(64 << 10).ok_or("strict local admission")?;
    if domain(&buffer) != Domain::Local { return Err("not a local DEFAULT owner".into()); }
    let pageable: ID3D12Pageable = buffer.cast().map_err(|e| e.to_string())?;
    let (source, data) = host.upload_buffer(64).ok_or("residency upload")?;
    let readback = host.read_back_buffer(64).ok_or("residency readback")?;
    if data.is_null() { return Err("residency upload map".into()); }
    let pattern: [u8; 64] = std::array::from_fn(|i| (i as u8).wrapping_mul(17).wrapping_add(3));
    unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), data, pattern.len()); }
    let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
    let queue: ID3D12CommandQueue = unsafe {
        device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() })
    }.map_err(|e| e.to_string())?;
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
        .map_err(|e| e.to_string())?;
    let submit = |value: u64, upload: bool| -> Result<(), String> {
        let alloc: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(kind) }
            .map_err(|e| e.to_string())?;
        let list: ID3D12GraphicsCommandList = unsafe { device.CreateCommandList(0, kind, &alloc, None) }
            .map_err(|e| e.to_string())?;
        unsafe {
            let state = if upload { D3D12_RESOURCE_STATE_COPY_DEST } else { D3D12_RESOURCE_STATE_COPY_SOURCE };
            list.ResourceBarrier(&[transition(&buffer, D3D12_RESOURCE_STATE_COMMON, state)]);
            if upload { list.CopyBufferRegion(&buffer, 0, &source, 0, 64); }
            else { list.CopyBufferRegion(&readback, 0, &buffer, 0, 64); }
            list.ResourceBarrier(&[transition(&buffer, state, D3D12_RESOURCE_STATE_COMMON)]);
            list.Close().map_err(|e| e.to_string())?;
            let command: ID3D12CommandList = list.cast().map_err(|e| e.to_string())?;
            queue.ExecuteCommandLists(&[Some(command)]);
            if queue.Signal(&fence, value).is_err() { fail(format_args!("residency probe signal")); }
        }
        let began = std::time::Instant::now();
        loop {
            let completed = unsafe { fence.GetCompletedValue() };
            if completed == u64::MAX || began.elapsed() > std::time::Duration::from_secs(10) {
                fail(format_args!("residency probe fence incomplete"));
            }
            if completed >= value { break; }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        unsafe { device.GetDeviceRemovedReason() }.map_err(|e| e.to_string())
    };
    submit(1, true)?;
    // No command or descriptor refers to this fixture outside the probe.
    // The covering DIRECT fence has completed, so eviction is safe.
    let identity = buffer.as_raw();
    unsafe { device.Evict(&[Some(pageable)]) }.map_err(|e| e.to_string())?;
    resident_local(device, &buffer).map_err(|e| e.to_string())?;
    mapped(device).map_err(|e| e.to_string())?;
    if buffer.as_raw() != identity || domain(&buffer) != Domain::Local {
        return Err("residency changed the resource identity/domain".into());
    }
    submit(2, false)?;
    let mapping = unsafe { crate::memory::read_mapping::ReadMapping::new(&readback, None) }
        .ok_or("residency readback map")?;
    let exact = unsafe { std::slice::from_raw_parts(mapping.ptr(), 64) } == pattern;
    drop(mapping);
    if !exact { return Err("resident resource contents changed across eviction".into()); }
    println!("PC_LOCAL_RESIDENCY_PROBE PASS: local budget={budget} used={used}; DENY_OVERBUDGET admission, fence, Evict, same native owner and exact GPU readback");
    Ok(())
}

#[cfg(feature = "diagnostics")]
mod budget_probe;
#[cfg(feature = "diagnostics")]
pub(crate) use budget_probe::pc_local_budget_probe;
mod local_retry;
pub(crate) use local_retry::with_local_reclaim;

/// Times, microseconds and the longest of [`resident`].
pub(super) static RESIDENT: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(test)]
mod mapped_barrier_tests {
    use super::*;
    use std::sync::{Arc, mpsc};
    use std::time::{Duration, Instant};

    fn await_tickets<S>(gate: &MappedBarrier<S>, target: u64) -> bool {
        let deadline = Instant::now() + Duration::from_secs(5);
        while gate.needed.load(Ordering::Acquire) < target {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::yield_now();
        }
        true
    }

    #[test]
    fn serial_arrivals_each_require_a_fresh_flush() {
        let gate = MappedBarrier::new(0usize);
        for ticket in 1..=3 {
            assert_eq!(
                gate.wait(|n| -> Result<(), ()> {
                    *n += 1;
                    Ok(())
                }),
                Ok(true),
            );
            assert_eq!(gate.done.load(Ordering::Acquire), ticket);
        }
        assert_eq!(*gate.state.lock().unwrap(), 3);
    }

    #[test]
    fn waiters_before_the_coverage_cut_share_one_flush() {
        let gate = Arc::new(MappedBarrier::new(0usize));
        let held = gate.state.lock().unwrap();
        let mut waiters = Vec::new();
        for _ in 0..6 {
            let g = gate.clone();
            waiters.push(std::thread::spawn(move || {
                g.wait(|n| -> Result<(), ()> {
                    *n += 1;
                    Ok(())
                })
            }));
        }
        let all_arrived = await_tickets(&gate, 6);
        // Release before asserting so a failing test cannot strand the workers.
        drop(held);
        let results: Vec<_> = waiters.into_iter().map(|t| t.join().unwrap()).collect();
        assert!(all_arrived);
        assert_eq!(results.iter().filter(|r| **r == Ok(true)).count(), 1);
        assert_eq!(results.iter().filter(|r| **r == Ok(false)).count(), 5);
        assert_eq!(*gate.state.lock().unwrap(), 1);
        assert_eq!(gate.done.load(Ordering::Acquire), 6);
    }

    #[test]
    fn arrivals_during_a_flush_require_the_next_flush() {
        let gate = Arc::new(MappedBarrier::new(0usize));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (returned_tx, returned_rx) = mpsc::channel();
        let first = gate.clone();
        let leader = std::thread::spawn(move || {
            first.wait(|n| -> Result<(), &'static str> {
                *n += 1;
                entered_tx.send(()).map_err(|_| "entry receiver")?;
                release_rx
                    .recv_timeout(Duration::from_secs(5))
                    .map_err(|_| "release timeout")?;
                Ok(())
            })
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let mut waiters = Vec::new();
        for _ in 0..5 {
            let g = gate.clone();
            let returned = returned_tx.clone();
            waiters.push(std::thread::spawn(move || {
                let result = g.wait(|n| -> Result<(), &'static str> {
                    *n += 1;
                    Ok(())
                });
                returned.send(()).unwrap();
                result
            }));
        }
        let all_arrived = await_tickets(&gate, 6);
        let before = gate.done.load(Ordering::Acquire);
        let returned_early = returned_rx.try_recv().is_ok();
        release_tx.send(()).unwrap();
        let first_result = leader.join().unwrap();
        let results: Vec<_> = waiters.into_iter().map(|t| t.join().unwrap()).collect();
        assert!(all_arrived);
        assert_eq!(before, 0);
        assert!(!returned_early);
        assert_eq!(first_result, Ok(true));
        assert_eq!(results.iter().filter(|r| **r == Ok(true)).count(), 1);
        assert_eq!(results.iter().filter(|r| **r == Ok(false)).count(), 4);
        assert_eq!(*gate.state.lock().unwrap(), 2);
        assert_eq!(gate.done.load(Ordering::Acquire), 6);
    }

    #[test]
    fn failed_flush_does_not_publish_coverage_and_can_retry() {
        let gate = MappedBarrier::new(0usize);
        let failed = gate.wait(|n| {
            *n += 1;
            Err("flush failed")
        });
        assert_eq!(failed, Err("flush failed"));
        assert_eq!(gate.done.load(Ordering::Acquire), 0);
        assert_eq!(
            gate.wait(|n| -> Result<(), ()> {
                *n += 1;
                Ok(())
            }),
            Ok(true),
        );
        assert_eq!(gate.done.load(Ordering::Acquire), 2);
        assert_eq!(*gate.state.lock().unwrap(), 2);
    }

    #[test]
    fn panicking_flush_does_not_publish_coverage_and_poison_can_retry() {
        let gate = MappedBarrier::new(0usize);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            gate.wait(|_| -> Result<(), ()> { panic!("flush panic") })
        }));
        assert!(panicked.is_err());
        assert_eq!(gate.done.load(Ordering::Acquire), 0);
        assert_eq!(
            gate.wait(|n| -> Result<(), ()> {
                *n += 1;
                Ok(())
            }),
            Ok(true),
        );
        assert_eq!(gate.done.load(Ordering::Acquire), 2);
    }

    #[test]
    fn fence_completion_rejects_pending_and_removed_values() {
        assert!(!mapped_fence_ready(3, 4).unwrap());
        assert!(mapped_fence_ready(4, 4).unwrap());
        assert!(mapped_fence_ready(5, 4).unwrap());
        assert_eq!(
            mapped_fence_ready(u64::MAX, 4).unwrap_err().code(),
            windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED,
        );
        let gate = MappedBarrier::new(0usize);
        let pending = gate.wait(|_| {
            if mapped_fence_ready(3, 4)? {
                Ok(())
            } else {
                Err(windows::core::Error::from_hresult(
                    windows::Win32::Foundation::E_FAIL,
                ))
            }
        });
        assert!(pending.is_err());
        assert_eq!(gate.done.load(Ordering::Acquire), 0);
        let removed = gate.wait(|_| mapped_fence_ready(u64::MAX, 4).map(|_| ()));
        assert!(removed.is_err());
        assert_eq!(gate.done.load(Ordering::Acquire), 0);
    }


    #[test]
    fn failed_native_submission_cannot_reuse_an_unresolved_list() {
        // Model the native closure's prior-fence guard and submitted target.
        let gate = MappedBarrier::new((0u64, 0u64));
        let failed = gate.wait(|(completed, submitted)| {
            mapped_require_completed(*completed, *submitted)?;
            *submitted += 1;
            Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ))
        });
        assert!(failed.is_err());
        assert_eq!(gate.done.load(Ordering::Acquire), 0);
        let refused = gate.wait(|(completed, submitted)| -> windows::core::Result<()> {
            mapped_require_completed(*completed, *submitted)?;
            *submitted += 1;
            Ok(())
        });
        assert!(refused.is_err());
        assert_eq!(*gate.state.lock().unwrap(), (0, 1));
        assert_eq!(gate.done.load(Ordering::Acquire), 0);
        // A wait error may recover only after the actual earlier completion.
        gate.state.lock().unwrap().0 = 1;
        let recovered = gate.wait(|(completed, submitted)| -> windows::core::Result<()> {
            mapped_require_completed(*completed, *submitted)?;
            *submitted += 1;
            *completed = *submitted;
            Ok(())
        });
        assert!(recovered.unwrap());
        assert_eq!(*gate.state.lock().unwrap(), (2, 2));
        assert_eq!(gate.done.load(Ordering::Acquire), 3);
    }

    #[test]
    fn only_a_signaled_wait_result_is_successful() {
        use windows::Win32::Foundation::{
            WAIT_ABANDONED, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT,
        };
        assert!(mapped_wait_succeeded(WAIT_OBJECT_0).is_ok());
        assert!(mapped_wait_succeeded(WAIT_FAILED).is_err());
        assert!(mapped_wait_succeeded(WAIT_TIMEOUT).is_err());
        assert!(mapped_wait_succeeded(WAIT_ABANDONED).is_err());
    }

    #[test]
    #[ignore = "explicit NVIDIA COPY/fence handoff acceptance"]
    fn native_mapped_barrier_waits_for_copy_fences_and_late_cut() {
        const WAIT_MS: u32 = 10_000;
        const EXPECTED: [u32; 4] = [0x1357_2468, 0x1122_3344, 0xCAFE_BABE, 0x5566_7788];

        fn flush(
            device: &ID3D12Device,
            control: &ID3D12Fence,
            aside: &mut Aside,
            entered: &mpsc::Sender<u64>,
        ) -> windows::core::Result<()> {
            // The test bounds its wait; completion and reuse checks are the
            // production checks, and the work is a real COPY submission.
            unsafe {
                let previous = aside.fence.GetCompletedValue();
                device.GetDeviceRemovedReason()?;
                mapped_require_completed(previous, aside.value)?;
                let target = aside.value + 1;
                aside.queue.Wait(control, target)?;
                aside.queue.ExecuteCommandLists(&[Some(aside.list.clone())]);
                aside.value = target;
                aside.queue.Signal(&aside.fence, target)?;
                aside.fence.SetEventOnCompletion(target, aside.event)?;
                entered.send(target).map_err(|_| {
                    windows::core::Error::new(
                        windows::Win32::Foundation::E_FAIL,
                        "native mapping test lost its coordinator",
                    )
                })?;
                mapped_wait_succeeded(WaitForSingleObject(aside.event, WAIT_MS))?;
                let completed = aside.fence.GetCompletedValue();
                device.GetDeviceRemovedReason()?;
                mapped_require_completed(completed, target)?;
            }
            Ok(())
        }

        // Any panic/failed cleanup releases the queue gates and retains the
        // native objects. Never drop a list or registered event whose actual
        // completion could not be established.
        struct KeepOnFailure {
            control: ID3D12Fence,
            keep: Option<Arc<MappedBarrier<Aside>>>,
        }
        impl Drop for KeepOnFailure {
            fn drop(&mut self) {
                unsafe { let _ = self.control.Signal(2); }
                if let Some(keep) = self.keep.take() {
                    std::mem::forget((keep, self.control.clone()));
                }
            }
        }

        let _turn = crate::indirect::tests::warp_turn();
        let host = crate::host::host().expect("native mapping handoff host");
        let device = &host.device;
        let adapter = unsafe {
            let factory: IDXGIFactory4 =
                CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("DXGI factory");
            let adapter: IDXGIAdapter1 = factory
                .EnumAdapterByLuid(device.GetAdapterLuid())
                .expect("actual mapping-test adapter");
            adapter.GetDesc1().expect("actual adapter description")
        };
        let end = adapter.Description.iter().position(|&x| x == 0)
            .unwrap_or(adapter.Description.len());
        eprintln!(
            "MAPPED_HANDOFF_ADAPTER: name={:?} vendor_id={:#06x} device_id={:#06x}",
            String::from_utf16_lossy(&adapter.Description[..end]),
            adapter.VendorId, adapter.DeviceId,
        );
        assert_eq!(adapter.VendorId, 0x10de, "acceptance requires NVIDIA");
        assert_eq!(adapter.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0);

        let (from, data) = host.upload_buffer(16).expect("native COPY source");
        let to = host.read_back_buffer(16).expect("native COPY readback");
        // SAFETY: the upload buffer owns at least the sixteen written bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(EXPECTED.as_ptr().cast::<u8>(), data, 16);
        }
        let (aside, control) = unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(
                &D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    ..Default::default()
                },
            ).expect("native COPY queue");
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)
                .expect("native COPY allocator");
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(
                0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None,
            ).expect("native COPY list");
            list.CopyBufferRegion(&to, 0, &from, 0, 16);
            list.Close().expect("close native COPY list");
            let list = list.cast().expect("closed COPY interface");
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .expect("native completion fence");
            let control: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .expect("CPU-controlled queue gate");
            let event = CreateEventW(None, false, false, None)
                .expect("native completion event");
            (Aside {
                queue, list, fence, event, value: 0,
                _keep: (allocator, [from, to]),
            }, control)
        };
        let completion = aside.fence.clone();
        let gate = Arc::new(MappedBarrier::new(aside));
        let mut keep = KeepOnFailure {
            control: control.clone(),
            keep: Some(gate.clone()),
        };
        let (entered_tx, entered_rx) = mpsc::channel();
        let (result_tx, result_rx) = mpsc::channel();
        let spawn = |id: u32| {
            let gate = gate.clone();
            let device = device.clone();
            let control = control.clone();
            let entered = entered_tx.clone();
            let result = result_tx.clone();
            std::thread::spawn(move || {
                let waited = gate.wait(|aside| flush(&device, &control, aside, &entered))
                    .map_err(|e| e.to_string());
                let _ = result.send((id, waited));
            })
        };
        let mut workers = vec![spawn(1)];
        let mut outcomes = Vec::new();
        let mut checked: Result<(), String> = (|| {
            let first = entered_rx.recv_timeout(Duration::from_secs(5))
                .map_err(|e| format!("first submitted COPY: {e}"))?;
            if first != 1 || gate.done.load(Ordering::Acquire) != 0
                || unsafe { completion.GetCompletedValue() } != 0
                || result_rx.try_recv().is_ok()
            {
                return Err("first blocked COPY published completion early".into());
            }
            // This ticket is issued after the first flush's coverage cut.
            workers.push(spawn(2));
            if !await_tickets(&gate, 2) {
                return Err("late caller did not reach the barrier".into());
            }
            if gate.done.load(Ordering::Acquire) != 0 || result_rx.try_recv().is_ok() {
                return Err("a caller returned while the first queue gate was held".into());
            }
            unsafe { control.Signal(1) }.map_err(|e| e.to_string())?;
            let second = entered_rx.recv_timeout(Duration::from_secs(5))
                .map_err(|e| format!("late caller's submitted COPY: {e}"))?;
            if second != 2 || gate.done.load(Ordering::Acquire) != 1
                || unsafe { completion.GetCompletedValue() } != 1
            {
                return Err("late caller did not require a separate completed flush".into());
            }
            while let Ok(outcome) = result_rx.try_recv() {
                if outcome.0 == 2 {
                    return Err("late caller returned while the second gate was held".into());
                }
                outcomes.push(outcome);
            }
            unsafe { control.Signal(2) }.map_err(|e| e.to_string())?;
            while outcomes.len() < 2 {
                outcomes.push(result_rx.recv_timeout(Duration::from_secs(5))
                    .map_err(|e| format!("completed native caller: {e}"))?);
            }
            outcomes.sort_by_key(|r| r.0);
            if outcomes != [(1, Ok(true)), (2, Ok(true))]
                || gate.done.load(Ordering::Acquire) != 2
            {
                return Err(format!("native handoff results: {outcomes:?}"));
            }
            Ok(())
        })();

        // Release both queue gates on every exit path before waiting for
        // workers. Never call join unless the thread is already finished.
        let released = unsafe { control.Signal(2) }.map_err(|e| e.to_string());
        if checked.is_ok() {
            checked = released;
        }
        let deadline = Instant::now() + Duration::from_secs(12);
        while workers.iter().any(|t| !t.is_finished()) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        let finished = workers.iter().all(|t| t.is_finished());
        if finished {
            for worker in workers {
                if worker.join().is_err() && checked.is_ok() {
                    checked = Err("native mapping worker panicked".into());
                }
            }
        } else {
            // Dropping unfinished JoinHandles detaches them; KeepOnFailure
            // retains every native object they or the GPU could still use.
            drop(workers);
            checked = Err("native mapping workers exceeded the cleanup deadline".into());
        }
        if checked.is_ok() {
            checked = (|| {
                let aside = gate.state.lock().unwrap_or_else(|e| e.into_inner());
                unsafe {
                    device.GetDeviceRemovedReason().map_err(|e| e.to_string())?;
                    mapped_require_completed(aside.fence.GetCompletedValue(), 2)
                        .map_err(|e| e.to_string())?;
                    let mut data = std::ptr::null_mut();
                    let read = D3D12_RANGE { Begin: 0, End: 16 };
                    aside._keep.1[1].Map(0, Some(&read), Some(&mut data))
                        .map_err(|e| e.to_string())?;
                    if data.is_null() {
                        aside._keep.1[1].Unmap(0, None);
                        return Err("native COPY readback mapping is null".into());
                    }
                    let actual = data.cast::<[u32; 4]>().read_unaligned();
                    aside._keep.1[1].Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
                    if actual != EXPECTED {
                        return Err(format!("native COPY bytes: {actual:08x?}"));
                    }
                    windows::Win32::Foundation::CloseHandle(aside.event)
                        .map_err(|e| e.to_string())?;
                }
                Ok(())
            })();
        }
        if checked.is_ok() {
            // Both workers have joined, both COPY submissions completed,
            // bytes were read back, and the event is no longer registered.
            drop(keep.keep.take());
        }
        assert!(checked.is_ok(), "native mapping handoff: {checked:?}");
        eprintln!("MAPPED_HANDOFF_PASS: flushes=2 late_cut=true checked_copy=true");
    }
}
