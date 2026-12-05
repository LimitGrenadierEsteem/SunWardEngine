//! scratch allocator for HostList.
use super::*;
mod budget;
mod indirect;
pub(super) mod direct;
pub(super) mod retired;
#[cfg(all(test, feature = "diagnostics"))]
#[path = "scratch_allocator/tests.rs"]
mod scratch_tests;

impl HostList {
    /// Private DEFAULT scratch, never aliases a title allocation.
    /// On the native DIRECT queue, each use starts and ends COMMON and
    /// different recordings can retain the same queue-owned generation.
    pub(crate) fn mesh_scratch_buffer(&self, plan: bool, bytes: u64) -> Option<ID3D12Resource> {
        let size = bytes.max(64 << 10).checked_next_power_of_two()?;
        let mut slots = self.mesh_scratch.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &mut slots[usize::from(plan)];
        if let Some((b,n)) = slot.as_ref() && *n >= size { return Some(b.clone()); }
        let (resource,cap)=if direct::enabled(){
            direct::take(self,if plan{direct::Class::Plan}else{direct::Class::Geometry},size)?
        }else{
            let resource=retired::take_mesh(size).or_else(||host()?.uav_buffer(size))?;
            name(&resource, || format!("PC mesh {} {size:#x}",if plan {"plan"} else {"geometry"}));
            (resource,size)
        };
        if let Some((old,_)) = slot.replace((resource.clone(),cap)) {
            self.keep(&old);
        }
        Some(resource)
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset.
    ///
    /// shortcut: one buffer per copy; pool them once uploads are frequent.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // With [`card_steps`] the card may be the one that fills it.
        let (buffer, data) = if card_steps::stage() > 1 {
            host.shared_buffer(size)?
        } else {
            host.upload_buffer(size)?
        };
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        self.scratch_reserve(len, |_, base, at, data| (base + at, data))
    }

    /// The descriptor slot needs its own COM reference, unlike scratch().
    pub(crate) fn scratch_held(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        self.scratch_reserve(len, |buffer, base, at, data| {
            (buffer.clone(), base + at, data)
        })
    }

    /// The buffer, offset and CPU pointer for a native copy command.
    pub(super) fn scratch_at(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        self.scratch_reserve(len, |buffer, _, at, data| (buffer.clone(), at, data))
    }

    /// Keep range reservation and resource ownership in the same recording.
    /// Address-only callers borrow the chunk; only resource callers AddRef.
    #[inline]
    fn scratch_reserve<T>(
        &self,
        len: u64,
        finish: impl FnOnce(&ID3D12Resource, u64, u64, *mut u8) -> T,
    ) -> Option<T> {
        use crate::prep_profile::{Counter as PC, Scope as PS};
        let profile = crate::prep_profile::counters();
        let _allocation = profile.span(PS::ScratchAllocate);
        profile.add(PC::ScratchRequestedBytes, len);
        let result = (|| {
            let len = len.max(1).checked_next_multiple_of(256)?;
            // Standalone buffers do not share the scratch cursor.
            if len > SCRATCH_CHUNK {
                let (buffer, data) = host()?.upload_buffer_owned(
                    len,
                    crate::allocation_registry::Class::Scratch,
                    std::panic::Location::caller(),
                )?;
                profile.add(PC::ScratchLargeAllocations, 1);
                profile.add(PC::ScratchReservedBytes, len);
                name(&buffer, || format!("list scratch {len:#x}"));
                // SAFETY: a live upload resource, retained before returning.
                let base = unsafe { buffer.GetGPUVirtualAddress() };
                let result = finish(&buffer, base, 0, data);
                self.deferred().hold_upload(buffer, len);
                return Some(result);
            }
            self.scratch.reserve(len, profile, finish)
        })();
        if result.is_none() {
            profile.add(PC::ScratchFailures, 1);
        }
        result
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        self.scratch.kept()
    }
}
