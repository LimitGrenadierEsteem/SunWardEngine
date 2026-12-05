//! transfer buffers for Host.
use super::*;

impl Host {
    /// The queue everything of ours runs on, for a call that must go to it
    /// in order with the lists (`crate::tiles`: a texture's levels are
    /// given memory ahead of the list that uploads them).
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// A buffer in the upload heap, mapped for writing.
    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need.
    #[track_caller]
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let pending = crate::allocation_registry::begin(
            crate::allocation_registry::Class::Readback,
            size,
            std::panic::Location::caller(),
        );
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => {
                let buffer = buffer?;
                crate::lifetime_notice::watch_allocation(&buffer, pending);
                Some(buffer)
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no read-back buffer");
                None
            }
        }
    }

    #[track_caller]
    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let caller = std::panic::Location::caller();
        let class = crate::allocation_registry::class_for(
            caller.file(),
            crate::allocation_registry::Class::Upload,
        );
        self.upload_buffer_owned(size, class, caller)
    }

    pub(super) fn upload_buffer_owned(
        &self,
        size: u64,
        class: crate::allocation_registry::Class,
        caller: &'static std::panic::Location<'static>,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        let pending = crate::allocation_registry::begin(class, size, caller);
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        use crate::prep_profile::Scope as PS;
        let profile = crate::prep_profile::counters();
        let _scope = profile.span(PS::UploadAllocation);
        for attempt in 0..2 {
            if attempt != 0 {
                MADE[0].fetch_add(1, Ordering::Relaxed);
                MADE[1].fetch_add(size, Ordering::Relaxed);
            }
            let mut buffer: Option<ID3D12Resource> = None;
            let mut data = std::ptr::null_mut();
            // SAFETY: a private unpublished upload resource.
            let made = unsafe {
                let created = {
                    let _create = profile.span(PS::UploadCreate);
                    self.device.CreateCommittedResource(
                        &heap,
                        not_resident(),
                        &desc,
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                        None,
                        &mut buffer,
                    )
                };
                created.and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    {
                        let _resident = profile.span(PS::UploadResident);
                        resident(&self.device, b)?;
                    }
                    let _map = profile.span(PS::UploadMap);
                    crate::memory::read_mapping::persistent(b, Some(&D3D12_RANGE { Begin: 0, End: 0 })).map(|p| data = p)
                })
            };
            match made {
                Ok(()) => {
                    let buffer = buffer?;
                    #[cfg(feature = "diagnostics")]
                    crate::book::made(&buffer, || "an upload buffer".into());
                    crate::lifetime_notice::watch_allocation(&buffer, pending);
                    return Some((buffer, data.cast()));
                }
                Err(e) => {
                    crate::residency::allocation_error(&e);
                    drop(buffer);
                    static FAILED: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    let failed = FAILED.fetch_add(1, Ordering::Relaxed) + 1;
                    if failed <= 16 || failed.is_power_of_two() {
                        tracing::warn!(error=%e,size,failed,caller_file=caller.file(),caller_line=caller.line(),"no upload buffer");
                    }
                    if attempt == 0 && e.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
                        let _recover = profile.span(PS::UploadRecovery);
                        static NEXT: std::sync::atomic::AtomicU64 =
                            std::sync::atomic::AtomicU64::new(0);
                        let now = crate::host::coarse_ms();
                        let next = NEXT.load(Ordering::Relaxed);
                        if now >= next
                            && NEXT
                                .compare_exchange(
                                    next,
                                    now.saturating_add(16),
                                    Ordering::AcqRel,
                                    Ordering::Relaxed,
                                )
                                .is_ok()
                        {
                            let scratch = super::scratch_pool::try_trim_spare_chunks();
                            let staging = crate::pool::trim_staging_for_shared();
                            if scratch != 0 || staging != 0 {
                                tracing::info!(
                                    scratch,
                                    staging,
                                    size,
                                    "retry upload after idle memory reclamation"
                                );
                                continue;
                            }
                        }
                    }
                    return None;
                }
            }
        }
        None
    }
}
