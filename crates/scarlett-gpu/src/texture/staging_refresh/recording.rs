//! Retain exact staging allocations through verified GPU fences.
use super::super::*;

/// One exact pooled copy source per native recording. Each submitted
/// occurrence also retains this token through its verified GPU fence.
pub(crate) struct StagingRecording {
    owner: Arc<Staging>,
    verified: std::sync::atomic::AtomicBool,
    pending: std::sync::atomic::AtomicUsize,
}
impl StagingRecording {
    pub(crate) fn new(owner: &Arc<Staging>) -> Option<Self> {
        owner._piece.as_ref()?;
        Some(Self {
            owner: owner.clone(),
            verified: std::sync::atomic::AtomicBool::new(false),
            pending: std::sync::atomic::AtomicUsize::new(0),
        })
    }
    pub(crate) fn note_fence_event(
        &self,
        key: crate::allocation_registry::FenceKey,
        phase: crate::pool::StagingFencePhase,
        observed: Option<u64>,
    ) {
        if let Some(piece) = &self.owner._piece {
            piece.note_fence_event(key, phase, observed);
        }
    }
    /// Retain each submitted occurrence, including replayed recordings.
    pub(crate) fn submitted(&self) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        self.pending
            .fetch_update(AcqRel, Acquire, |n| n.checked_add(1))
            .expect("staging submission count exhausted");
    }
    pub(crate) fn completed(&self) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        self.pending
            .fetch_update(AcqRel, Acquire, |n| n.checked_sub(1))
            .expect("staging completion without retained submission");
        self.verified
            .store(true, std::sync::atomic::Ordering::Release);
    }
}
impl Drop for StagingRecording {
    fn drop(&mut self) {
        if let Some(piece) = &self.owner._piece {
            piece.note_graphics_result(
                self.verified.load(std::sync::atomic::Ordering::Acquire)
                    && self.pending.load(std::sync::atomic::Ordering::Acquire) == 0,
            );
        }
    }
}

#[cfg(test)]
#[test]
fn exact_staging_recording_waits_for_both_real_fences() {
    use windows::Win32::Foundation::HANDLE;
    use windows::core::Interface;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    let host = crate::host::host().expect("native D3D12 device");
    let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
    let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            whole,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    assert!(!at.is_null());
    let resource = crate::resource::texture_at(at as u64, &desc).unwrap();
    crate::resource::want_level(resource, 0);
    let copy = crate::resource::host_copy(resource).unwrap();
    let owner = super::super::staging(resource, &copy, 0).expect("staging");
    let piece = owner._piece.as_ref().expect("pooled staging");
    piece.note_graphics_recording();
    let record = Arc::new(StagingRecording::new(&owner).unwrap());
    let weak = Arc::downgrade(&record);
    let device = host.device();
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let copy_queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })
            .unwrap();
        let first: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let second: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let gate: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .unwrap();
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .unwrap();
        let copy_allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)
            .unwrap();
        let copy_list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &copy_allocator, None)
            .unwrap();
        let back = host.read_back_buffer(256).unwrap();
        let copy_back = host.read_back_buffer(256).unwrap();
        std::ptr::write_bytes(owner.data, 0x5a, 256);
        list.CopyBufferRegion(&back, 0, &owner.buffer, owner.base, 256);
        list.Close().unwrap();
        copy_list.CopyBufferRegion(&copy_back, 0, &owner.buffer, owner.base, 256);
        copy_list.Close().unwrap();
        let copy_command = Some(copy_list.cast::<ID3D12CommandList>().unwrap());
        let command = Some(list.cast::<ID3D12CommandList>().unwrap());
        let mut a = crate::fence_ownership::Audit::begin(
            &first,
            1,
            0,
            std::iter::empty::<&ID3D12Resource>(),
        );
        let mut b = crate::fence_ownership::Audit::begin(
            &second,
            1,
            2,
            std::iter::empty::<&ID3D12Resource>(),
        );
        a.retain_staging(&first, vec![record.clone()]);
        b.retain_staging(&second, vec![record.clone()]);
        drop(record);
        queue.ExecuteCommandLists(&[command.clone()]);
        queue.Signal(&first, 1).unwrap();
        a.mark_signalled();
        first.SetEventOnCompletion(1, HANDLE::default()).unwrap();
        a.complete();
        copy_queue.Wait(&gate, 1).unwrap();
        copy_queue.ExecuteCommandLists(&[copy_command]);
        copy_queue.Signal(&second, 1).unwrap();
        b.mark_signalled();
        let pending = second.GetCompletedValue() == 0
            && weak
                .upgrade()
                .is_some_and(|r| r.pending.load(std::sync::atomic::Ordering::Acquire) == 1)
            && !piece.exact_confirmed();
        let attribution =
            std::env::var_os("SCARLETT_STAGING_ATTRIBUTION").is_some_and(|v| v == "1");
        let va = owner
            .buffer
            .GetGPUVirtualAddress()
            .checked_add(owner.base)
            .unwrap();
        let before = if attribution {
            crate::pool::staging_fault_context(Some(va))
        } else {
            String::new()
        };
        gate.Signal(1).unwrap();
        second.SetEventOnCompletion(1, HANDLE::default()).unwrap();
        b.complete();
        if attribution {
            let after = crate::pool::staging_fault_context(Some(va));
            let first_done = format!(
                "timeline={:#x} kind=0 target=1 phase=Completed observed=Some(1)",
                first.as_raw() as usize
            );
            let second_done = format!(
                "timeline={:#x} kind=2 target=1 phase=Completed observed=Some(1)",
                second.as_raw() as usize
            );
            let second_signal = format!(
                "timeline={:#x} kind=2 target=1 phase=Signalled",
                second.as_raw() as usize
            );
            assert!(before.contains("staging active allocation_id="), "{before}");
            assert!(
                before.contains(&first_done) && before.contains(&second_signal),
                "{before}"
            );
            assert!(!before.contains(&second_done), "{before}");
            assert!(
                after.contains(&first_done) && after.contains(&second_done),
                "{after}"
            );
            assert_eq!(crate::pool::staging_ownership_validation()[5], 0);
            println!("staging attribution verified: {after}");
        }
        assert!(pending);
        assert!(weak.upgrade().is_none());
        assert!(piece.exact_confirmed());
        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data)).unwrap();
        assert!(
            std::slice::from_raw_parts(data.cast::<u8>(), 256)
                .iter()
                .all(|&b| b == 0x5a)
        );
        back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        let mut data = std::ptr::null_mut();
        copy_back.Map(0, None, Some(&mut data)).unwrap();
        assert!(
            std::slice::from_raw_parts(data.cast::<u8>(), 256)
                .iter()
                .all(|&b| b == 0x5a)
        );
        copy_back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
    }
    // A discarded recording without observed execution is conservative.
    drop(StagingRecording::new(&owner).unwrap());
    assert!(!piece.exact_confirmed());
}
