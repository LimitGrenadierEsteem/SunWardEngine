//! heap creation for HostHeap.
use super::*;

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // SAFETY: plain heap creation.
            unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            }
        };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the dynamic ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            scarlett_shader::emit::view_heap_limit()
        };
        let raw = if sampler {
            0
        } else {
            scarlett_shader::emit::raw_views()
        };
        let virtualized = !sampler && scarlett_shader::emit::guest_view_mapping();
        let size = if sampler {
            count
        } else if raw == 0 {
            null.checked_add(1)?
        } else {
            raw.checked_mul(2)?
        };
        let null_bank_start = if virtualized {
            null.checked_sub(scarlett_shader::emit::GUEST_VIEW_NULL_BANK_COUNT.checked_sub(1)?)?
        } else {
            null
        };
        let extra = if sampler {
            0
        } else {
            dynamic_slots(count, null_bank_start)
        };
        let dynamic_base = if virtualized {
            null_bank_start.checked_sub(extra)?
        } else {
            count
        };
        // The entire guest namespace stays intact. Only the resident working
        // set and transient tables consume native shader-visible slots.
        if count == 0
            || (!sampler && count > virtual_slots::MAX_GUEST_DESCRIPTORS)
            || dynamic_base
                .checked_add(extra)
                .is_none_or(|end| !sampler && end > null_bank_start)
        {
            tracing::warn!(count, size, extra, "invalid descriptor heap layout");
            return None;
        }
        let residency = if virtualized {
            Some(Mutex::new(GuestResidency::new(count, dynamic_base, null)?))
        } else {
            None
        };
        let heap = match make(size) {
            Ok(heap) => heap,
            Err(e) => {
                tracing::warn!(error = %e, count, size, sampler, "no host descriptor heap");
                return None;
            }
        };
        if virtualized {
            tracing::info!(
                guest_count = count,
                physical_count = size,
                resident_capacity = dynamic_base,
                dynamic_capacity = extra,
                null_bank_start,
                null_slot = null,
                "virtual descriptor heap"
            );
        }
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(size) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let extent_slots = if !sampler && scarlett_shader::emit::native_view_extents() {
            null + 1
        } else { 0 };
        let strides = (!sampler)
            .then(|| {
                use scarlett_shader::emit::{SLOT_EXTENT_BASE, SLOT_EXTENT_BYTES};
                let bytes = u64::from(SLOT_EXTENT_BASE)
                    + u64::from(extent_slots) * u64::from(SLOT_EXTENT_BYTES);
                let (buffer, data) = host.upload_buffer(bytes)?;
                // SAFETY: the buffer's whole mapping; a live buffer.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress()
                };
                crate::host::name(&buffer, || "element strides by view heap slot".to_owned());
                Some((buffer, gpu, data as usize))
            })
            .flatten();
        if !sampler && strides.is_none() {
            tracing::warn!("descriptor stride buffer allocation failed");
            return None;
        }
        let mut h = HostHeap {
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            ready_flips: Default::default(),
            buffer_sweep: Mutex::default(),
            buffer_prepare: Mutex::new(()),
            buffer_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
            bake_served: Default::default(),
            heap,
            cpu,
            step,
            count,
            physical_size: size,
            dynamic_base,
            null_slot: null,
            null_bank_start,
            residency,
            dynamic: extra,
            remap_cursor: Mutex::new(REMAPPED.lock().unwrap_or_else(|e| e.into_inner()).latest()),
            dynamic_peak: std::sync::atomic::AtomicU32::new(0),
            title_high_water: std::sync::atomic::AtomicU32::new(0),
            sampler,
            raw,
            twins: (0..if raw == 0 { 0 } else { dynamic_base + extra })
                .map(|_| std::sync::atomic::AtomicBool::new(false))
                .collect(),
            #[cfg(feature = "diagnostics")]
            written: (0..if sampler || !crate::book::on() {
                0
            } else {
                size
            })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            made: Made::new(count as usize),
            quick: (0..count)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            copied: Mutex::new(Vec::new()),
            waiting: Mutex::default(),
            away: Mutex::default(),
            kept: (0..dynamic_base + extra)
                .map(|_| Mutex::new(None))
                .collect(),
            next: Mutex::new(FreeRanges::new(extra)),
            free: std::sync::atomic::AtomicU32::new(extra),
            too_long: std::sync::atomic::AtomicU32::new(u32::MAX),
            strides,
            extent_slots,
            buffers: Slots::new(count as usize),
            changed: Slots::new(count as usize),
            textures: Mutex::default(),
            tabled: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU32::new(0))
                .collect(),
            placed: {
                let spans = std::sync::Arc::<Mutex<Spans>>::default();
                if !sampler {
                    PLACED_SPANS
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(std::sync::Arc::downgrade(&spans));
                }
                spans
            },
        };
        // Bind cleanup only to the native V6 contract. The legacy direct
        // descriptor path does not have immutable mapping leases.
        if virtualized
            && crate::resource::pc_native_profile::enabled()
            && !h.install_resident_retirement()
        {
            tracing::warn!("native descriptor residency cleanup unavailable");
            return None;
        }
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, size) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
            return None;
        }
        if virtualized && h.fill_null_bank().is_none() {
            tracing::warn!(
                null_bank_start,
                null_slot = null,
                "typed null descriptor bank initialization failed"
            );
            return None;
        }
        tracing::debug!(
            ms = started.elapsed().as_millis(),
            "host descriptor heap made null"
        );
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    pub(super) fn fill_null(
        &self,
        kind: D3D12_DESCRIPTOR_HEAP_TYPE,
        total: u32,
    ) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        if total > self.physical_size {
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_INVALIDARG,
            ));
        }
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: BLOCK,
                        ..Default::default()
                    })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            // (The twins are null buffer views.)
            let ends = if self.raw == 0 {
                [total, total]
            } else {
                [self.raw.min(total), total]
            };
            let mut done = 0;
            for (twin, end) in ends.into_iter().enumerate() {
                if done == end {
                    continue;
                }
                if self.sampler {
                    null_sampler(start);
                } else if twin == 1 {
                    null_buffer_view(start);
                } else {
                    null_view(start);
                }
                let mut filled = 1;
                while filled < BLOCK {
                    let n = filled.min(BLOCK - filled);
                    host.device
                        .CopyDescriptorsSimple(n, at(filled), start, kind);
                    filled += n;
                }
                while done < end {
                    let n = BLOCK.min(end - done);
                    let destination = self.cpu_range(done, n).ok_or_else(|| {
                        windows::core::Error::from_hresult(windows::Win32::Foundation::E_INVALIDARG)
                    })?;
                    host.device
                        .CopyDescriptorsSimple(n, destination, start, kind);
                    done += n;
                }
            }
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    pub(super) fn null_sampler(&self, index: u32) {
        let Some(at) = self.at(index) else { return };
        null_sampler(at);
        self.put(index);
    }
}
