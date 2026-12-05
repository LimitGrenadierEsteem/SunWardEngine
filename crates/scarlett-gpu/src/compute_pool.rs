//! Experimental two-slot compute pool; caller supplies barriers and leases.
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{IUnknown, Interface};

struct Slot {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    pending: u64,
    leases: Vec<IUnknown>,
    timestamps: Option<crate::gpuprof::queue_clock::SlotTimestamps>,
}

pub(crate) struct ComputePool {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    slots: Vec<Slot>,
    last: u64,
}

impl ComputePool {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    ..Default::default()
                })?;
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let mut slots = Vec::new();
            for _ in 0..2 {
                let allocator: ID3D12CommandAllocator =
                    device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)?;
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    &allocator,
                    None,
                )?;
                list.Close()?;
                slots.push(Slot {
                    allocator,
                    list,
                    pending: 0,
                    leases: Vec::new(),
                    timestamps: crate::gpuprof::queue_clock::SlotTimestamps::new(device, false),
                });
            }
            Ok(Self {
                queue,
                fence,
                slots,
                last: 0,
            })
        }
    }

    pub(crate) fn fence(&self) -> &ID3D12Fence {
        &self.fence
    }

    pub(crate) fn retire(&mut self) {
        let done = unsafe { self.fence.GetCompletedValue() };
        if done == u64::MAX || done > self.last {
            crate::host::fail(format_args!("compute pool invalid completion {done}"));
        }
        for slot in &mut self.slots {
            if slot.pending != 0 && slot.pending <= done {
                if let Some(t) = &slot.timestamps {
                    unsafe { t.report(&self.queue, "compute") };
                }
                slot.pending = 0;
                slot.leases.clear();
            }
        }
    }

    /// SAFETY: all objects retained in leases; correct barriers, producer
    /// signals already enqueued, exclusive recording, no escaped list.
    pub(crate) unsafe fn try_submit(
        &mut self,
        waits: &[(&ID3D12Fence, u64)],
        leases: Vec<IUnknown>,
        record: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> windows::core::Result<Option<u64>> {
        self.retire();
        let Some(slot) = self.slots.iter_mut().find(|s| s.pending == 0) else {
            return Ok(None);
        };
        let value = self
            .last
            .checked_add(1)
            .filter(|v| *v != u64::MAX)
            .expect("fence exhausted");
        let mut leases = leases;
        for &(fence, _) in waits {
            leases.push(fence.cast()?);
        }
        unsafe {
            slot.allocator.Reset()?;
            slot.list.Reset(&slot.allocator, None)?;
            if let Some(t) = &slot.timestamps {
                t.begin(&slot.list);
            }
            record(&slot.list);
            if let Some(t) = &slot.timestamps {
                t.end(&slot.list);
            }
            slot.list.Close()?;
            let list = slot.list.cast::<ID3D12CommandList>()?;
            for &(fence, target) in waits {
                let observed = fence.GetCompletedValue();
                if observed == u64::MAX || target == u64::MAX {
                    crate::host::fail(format_args!("invalid compute producer fence"));
                }
                if observed < target {
                    if let Err(e) = self.queue.Wait(fence, target) {
                        crate::host::fail(format_args!("compute queue wait failed: {e}"));
                    }
                }
            }
            slot.leases = leases;
            self.queue.ExecuteCommandLists(&[Some(list)]);
            if let Err(e) = self.queue.Signal(&self.fence, value) {
                crate::host::fail(format_args!("compute signal failed: {e}"));
            }
        }
        slot.pending = value;
        self.last = value;
        Ok(Some(value))
    }
}
impl Drop for ComputePool {
    fn drop(&mut self) {
        if self.last == 0 {
            return;
        }
        unsafe {
            if let Err(e) = self
                .fence
                .SetEventOnCompletion(self.last, HANDLE::default())
            {
                crate::host::fail(format_args!("compute shutdown wait failed: {e}"));
            }
        }
        self.retire();
        if self.slots.iter().any(|s| s.pending != 0) {
            crate::host::fail(format_args!("compute shutdown incomplete"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_compute_pool_retires_and_reuses_slots() {
        let host = crate::host::host().expect("native D3D12 device required");
        let mut pool = ComputePool::new(host.device()).unwrap();
        if crate::gpuprof::queue_clock::on() {
            assert!(
                pool.slots.iter().all(|s| s.timestamps.is_some()),
                "compute timestamps unavailable"
            );
        }
        assert_eq!(
            unsafe { pool.try_submit(&[], Vec::new(), |_| {}) }.unwrap(),
            Some(1)
        );
        assert_eq!(
            unsafe { pool.try_submit(&[], Vec::new(), |_| {}) }.unwrap(),
            Some(2)
        );
        unsafe {
            pool.fence()
                .SetEventOnCompletion(2, HANDLE::default())
                .unwrap();
        }
        pool.retire();
        assert!(pool.slots.iter().all(|s| s.pending == 0));
        assert_eq!(
            unsafe { pool.try_submit(&[], Vec::new(), |_| {}) }.unwrap(),
            Some(3)
        );
    }
}
