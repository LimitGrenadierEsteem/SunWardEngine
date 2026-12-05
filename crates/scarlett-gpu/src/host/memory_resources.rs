//! memory resources for Host.
use super::*;

impl Host {
    /// Adapter retained by the actual host D3D12 device LUID.
    pub(crate) fn native_adapter_desc(&self) -> Option<DXGI_ADAPTER_DESC1> {
        unsafe { self.adapter.as_ref()?.GetDesc1().ok() }
    }

    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in runs 179 to 185, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] =
            [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::info!(
                "the system changed the budget of the card's memory from {} MB to {} MB (frame {}); at the last look {} MB of the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        Some([
            own.Budget,
            own.CurrentUsage,
            shared.Budget,
            shared.CurrentUsage,
        ])
    }

    /// Budget and current usage for decisions that only allocate local memory.
    pub(crate) fn local_video_memory(&self) -> Option<[u64; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: the query fills the matching DXGI structure.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
                .ok()?;
        }
        Some([info.Budget, info.CurrentUsage])
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [
                m.Budget,
                m.CurrentUsage,
                m.AvailableForReservation,
                m.CurrentReservation,
            ]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::info!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved (the layer reserves none)",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    #[track_caller]
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let caller = std::panic::Location::caller();
        let class = crate::allocation_registry::class_for(
            caller.file(),
            crate::allocation_registry::Class::Other,
        );
        let pending = crate::allocation_registry::begin(class, size, caller);
        crate::residency::shared_before_allocation(self, size);
        let heap = if crate::resource::pc_native_profile::enabled() {
            crate::resource::pc_native_profile::cpu_writeback_heap()?
        } else {
            D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            }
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
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        for attempt in 0..2 {
            MADE[2].fetch_add(1, Ordering::Relaxed);
            MADE[3].fetch_add(size, Ordering::Relaxed);
            let mut buffer: Option<ID3D12Resource> = None;
            let mut data = std::ptr::null_mut();
            let mut phase = "create";
            // SAFETY: plain creation and mapping of a CPU-visible buffer.
            let made = unsafe {
                self.device
                    .CreateCommittedResource(
                        &heap,
                        not_resident(),
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .and_then(|()| {
                        let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                        phase = "resident";
                        resident(&self.device, b)?;
                        phase = "mapped";
                        mapped(&self.device)?;
                        phase = "map";
                        crate::memory::read_mapping::persistent(b, None).map(|p| data = p)
                    })
            };
            #[cfg(feature = "diagnostics")]
            if made.is_ok()
                && let Some(b) = &buffer
            {
                crate::book::made(b, || "a shared buffer".into());
            }
            crate::residency::record_shared_allocation(caller, size, made.is_ok());
            match made {
                Ok(()) => {
                    if attempt != 0 {
                        crate::residency::shared_retry_succeeded();
                    }
                    let buffer = buffer?;
                    crate::lifetime_notice::watch_allocation(&buffer, pending);
                    return Some((buffer, data.cast()));
                }
                Err(e) => {
                    crate::residency::allocation_error(&e);
                    crate::residency::record_shared_failure_phase(phase);
                    // Release the unpublished failed allocation before recovery.
                    drop(buffer);
                    static FAILED: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    let failed = FAILED.fetch_add(1, Ordering::Relaxed) + 1;
                    if failed <= 16 || failed.is_power_of_two() {
                        tracing::warn!(error = %e, phase, size, caller_file = caller.file(),
                            caller_line = caller.line(), failed, "no shared buffer");
                    }
                    if attempt == 0
                        && e.code() == windows::Win32::Foundation::E_OUTOFMEMORY
                        && crate::residency::recover_shared_allocation(self)
                    {
                        continue;
                    }
                    return None;
                }
            }
        }
        None
    }

    /// Whether the adapter uses one physical memory pool for CPU and GPU.
    /// If the query fails, treat the topology as unified: duplicating large
    /// windows into another default heap would be a risky fallback.
    pub(crate) fn unified_memory(&self) -> bool {
        if let Some(unified) = crate::resource::pc_native_profile::unified_memory() {
            return unified;
        }
        static UMA: OnceLock<bool> = OnceLock::new();
        *UMA.get_or_init(|| {
            let mut architecture = D3D12_FEATURE_DATA_ARCHITECTURE::default();
            // SAFETY: the feature query fills the matching structure.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_ARCHITECTURE,
                        (&raw mut architecture).cast(),
                        size_of_val(&architecture) as u32,
                    )
                    .is_ok()
            };
            let unified = !ok || architecture.UMA.as_bool();
            tracing::info!(query_succeeded = ok, unified, "adapter memory topology");
            unified
        })
    }

    /// Whether buffers can lie in the card's memory and be mapped by the CPU
    /// (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, and a system and driver
    /// that offer it); logged once.
    pub(crate) fn mapped_card_memory(&self) -> bool {
        static THERE: OnceLock<bool> = OnceLock::new();
        *THERE.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS16,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.GPUUploadHeapSupported.as_bool();
            tracing::info!(supported, "card memory the CPU maps");
            supported
        })
    }

    /// A buffer in the card's own memory that the CPU maps, shaders read and
    /// (with `written`) may write. The CPU should only write it: a read of the
    /// mapping crosses the bus a few bytes at a time.
    #[track_caller]
    pub(crate) fn mapped_card_buffer(
        &self,
        size: u64,
        written: bool,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        if !self.mapped_card_memory() {
            return None;
        }
        let caller = std::panic::Location::caller();
        let class = crate::allocation_registry::class_for(
            caller.file(),
            crate::allocation_registry::Class::Other,
        );
        let pending = crate::allocation_registry::begin(class, size, caller);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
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
            Flags: if written {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    resident(&self.device, b)?;
                    mapped(&self.device)?;
                    crate::memory::read_mapping::persistent(b, None).map(|p| data = p)
                })
        };
        match made {
            Ok(()) => {
                let buffer = buffer?;
                crate::lifetime_notice::watch_allocation(&buffer, pending);
                Some((buffer, data.cast()))
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no buffer in card memory the CPU maps");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    #[track_caller]
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let caller = std::panic::Location::caller();
        let class = crate::allocation_registry::class_for(
            caller.file(),
            crate::allocation_registry::Class::Other,
        );
        let pending = crate::allocation_registry::begin(class, size, caller);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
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
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        // A DEFAULT resource is not replaced with a CPU-visible resource.
        // On OOM, reclaim already eligible empty local pool blocks and
        // retry once only if this actually freed native storage.
        let mut attempt = 0;
        let buffer = loop {
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a device-local buffer.
            let made = local_preflight(self,&desc).and_then(|()| unsafe {
                self.device.CreateCommittedResource(
                    &heap,
                    not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
            });
            #[cfg(feature = "diagnostics")]
            if let Some(b) = &buffer {
                crate::book::made(b, || "an unordered access buffer".into());
            }
            let made = made.and_then(|()| {
                buffer.as_ref().map_or_else(
                    || Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL)),
                    |b| resident_local(&self.device, b),
                )
            });
            match made {
                Ok(()) => break buffer?,
                Err(e) => {
                    // Destroy the failed allocation before attempting recovery.
                    drop(buffer);
                    if attempt == 0
                        && crate::resource::pc_native_profile::enabled()
                        && e.code() == windows::Win32::Foundation::E_OUTOFMEMORY
                    {
                        let released = crate::pool::trim_local_for_allocation();
                        if released != 0 {
                            tracing::info!(size, released, "retrying DEFAULT allocation after local pool reclamation");
                            attempt += 1;
                            continue;
                        }
                    }
                    crate::residency::allocation_error(&e);
                    static FAILURES: std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(0);
                    let failed=FAILURES.fetch_add(1,Ordering::Relaxed)+1;
                    if failed<=16 || failed.is_power_of_two() || e.code()!=windows::Win32::Foundation::E_OUTOFMEMORY {
                        tracing::error!(error = %e,size,failed,caller_file=caller.file(),caller_line=caller.line(),
                            "DEFAULT buffer allocation or residency failed");
                    }
                    return None;
                }
            }
        };
        // A mapping synchronization error is not an allocation retry.
        if let Err(e) = mapped(&self.device) {
            tracing::error!(error = %e, size, "DEFAULT buffer synchronization failed");
            return None;
        }
        crate::lifetime_notice::watch_allocation(&buffer, pending);
        Some(buffer)
    }
}
