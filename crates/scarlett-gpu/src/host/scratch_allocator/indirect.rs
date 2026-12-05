//! Device-local indirect scratch and batch range allocation.
use super::*;
impl HostList {
    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        use crate::prep_profile::{Counter as PC, Scope as PS};
        let profile = crate::prep_profile::counters();
        let _allocation = profile.span(PS::IndirectScratchAllocate);
        profile.add(PC::IndirectScratchRequestedBytes, size);
        let result = (|| {
            let needed = size.max(64 << 10);
            let mut slot = {
                let _phase = profile.span(PS::IndirectScratchLock);
                self.indirect_args.lock().unwrap_or_else(|e| e.into_inner())
            };
            if let Some((buffer, cap)) = &*slot
                && *cap >= needed
            {
                profile.add(PC::IndirectScratchReuses, 1);
                return Some(buffer.clone());
            }
            let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
            let alloc = prev
                .saturating_mul(2)
                .max(needed)
                .checked_next_multiple_of(64 << 10)?;
            let (buffer,alloc) = if super::direct::enabled(){
                super::direct::take(self,super::direct::Class::Indirect,needed)?
            } else if let Some(buffer) = super::retired::take(alloc) {
                profile.add(PC::IndirectScratchPoolHits, 1);
                (buffer,alloc)
            } else {
                let _phase = profile.span(PS::IndirectScratchGrow);
                let buffer = host()?.uav_buffer(alloc)?;
                profile.add(PC::IndirectScratchGrows, 1);
                profile.add(PC::IndirectScratchAllocatedBytes, alloc);
                name(&buffer, || format!("indirect arguments {alloc:#x}"));
                (buffer,alloc)
            };
            let old = slot.replace((buffer.clone(), alloc));
            drop(slot);
            if let Some((old_buf, old_size)) = old {
                let _phase = profile.span(PS::IndirectScratchRetire);
                // It ends the list common, as every scratch buffer does.
                self.indirect_common(&old_buf);
                if batch_pool() && !super::direct::enabled() {
                    self.deferred().retired_indirect.push((old_buf, old_size));
                } else {
                    self.keep(&old_buf);
                }
            }
            Some(buffer)
        })();
        if result.is_none() {
            profile.add(PC::IndirectScratchFailures, 1);
        }
        result
    }

    /// Where the next batch of clamped records goes: a device-local buffer
    /// the list keeps from recording to recording, the batch's place in it
    /// and the state the buffer is in. Every batch of a recording has a place
    /// of its own: the executions before it may still read theirs.
    pub(crate) fn batch_place(&self) -> Option<(ID3D12Resource, u32, D3D12_RESOURCE_STATES)> {
        use crate::prep_profile::{Counter as PC, Scope as PS};
        let profile = crate::prep_profile::counters();
        let _allocation = profile.span(PS::IndirectBatchAllocate);
        let result = (|| {
            use crate::indirect::batch::{JOBS, SLOT};
            let mut args = {
                let _phase = profile.span(PS::IndirectBatchLock);
                self.batch_args.lock().unwrap_or_else(|e| e.into_inner())
            };
            let (buffer, i) = ((args.1 / BATCHES) as usize, args.1 % BATCHES);
            if buffer == args.0.len() {
                let size = u64::from(BATCHES * JOBS * SLOT);
                let made = if let Some(buffer) = take_batch_buffer(size) {
                    profile.add(PC::BatchScratchPoolHits, 1);
                    buffer
                } else {
                    let _phase = profile.span(PS::IndirectBatchGrow);
                    let buffer = host()?.uav_buffer(size)?;
                    profile.add(PC::BatchScratchGrows, 1);
                    profile.add(PC::BatchScratchAllocatedBytes, size);
                    name(&buffer, || format!("indirect batches {size:#x}"));
                    buffer
                };
                args.0.push(made);
            } else {
                profile.add(PC::BatchScratchReuses, 1);
            }
            args.1 += 1;
            // (Its first batch finds it as the recording before left it:
            // `batches_common`.)
            let state = if i == 0 {
                D3D12_RESOURCE_STATE_COMMON
            } else {
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
            };
            Some((args.0[buffer].clone(), i * JOBS * SLOT, state))
        })();
        if result.is_none() {
            profile.add(PC::BatchScratchFailures, 1);
        }
        result
    }

    /// Before the list closes: the scratch buffers of the batched clamps go
    /// back to the common state, where the next recording expects them.
    pub(in crate::host) fn batches_common(&self) {
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let used = std::mem::take(&mut args.1).div_ceil(BATCHES) as usize;
        let buffers = &args.0[..used];
        if buffers.is_empty() {
            return;
        }
        let barrier = |b: &ID3D12Resource| {
            transition(
                b,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                D3D12_RESOURCE_STATE_COMMON,
            )
        };
        if used <= 8 {
            let barriers: [D3D12_RESOURCE_BARRIER; 8] =
                std::array::from_fn(|i| buffers.get(i).map_or_else(Default::default, barrier));
            // SAFETY: the live resources are retained by args through the call.
            unsafe {
                self.list.ResourceBarrier(&barriers[..used]);
            }
        } else {
            let barriers: Vec<_> = buffers.iter().map(barrier).collect();
            // SAFETY: same ownership as the small-buffer path.
            unsafe {
                self.list.ResourceBarrier(&barriers);
            }
        }
    }

    /// Moves `scratch` back to the common state if a clamp left it readable
    /// as indirect arguments ([`HostList::indirect_readable`]): where the
    /// list's first clamp expects it. Done before the list closes and before
    /// a bigger scratch buffer replaces it: one barrier per list (where
    /// there was one per indirect execution), and the list ends as it
    /// begins however it is submitted.
    pub(in crate::host) fn indirect_common(&self, scratch: &ID3D12Resource) {
        {
            let mut deferred = self.deferred();
            if deferred.indirect_readable != scratch.as_raw() as usize {
                return;
            }
            deferred.indirect_readable = 0;
        }
        let barrier = transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: an open list and a live buffer this recording left in
        // `INDIRECT_ARGUMENT`.
        unsafe { self.list.ResourceBarrier(&[barrier]) };
    }

    /// The state the list's indirect scratch buffer `scratch` is in at this
    /// point of the recording: indirect arguments if a clamp in this
    /// recording left it so ([`HostList::indirect_readable`]), otherwise
    /// common: the state a buffer is made in, and the one a recording
    /// leaves it in when it closes or replaces it ([`HostList::indirect_common`]).
    pub(crate) fn indirect_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        if self.deferred().indirect_readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    /// A clamp recorded in this list left `scratch` readable as indirect
    /// arguments. It stays so for every execution that reads it, until the
    /// next clamp moves it back to unordered access.
    pub(crate) fn indirect_readable(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_readable = scratch.as_raw() as usize;
    }
}
