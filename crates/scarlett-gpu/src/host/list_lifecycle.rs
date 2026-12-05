//! list lifecycle for HostList.
use super::*;

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    pub(super) fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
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
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC {
                                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                                Count: STAMPS,
                                NodeMask: 0,
                            },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    pub(super) fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let range = D3D12_RANGE {
            Begin: 0,
            End: (count + 1) * 8,
        };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            let Some(mapping) = crate::memory::read_mapping::ReadMapping::new(back, Some(&range)) else {
                return Vec::new();
            };
            std::slice::from_raw_parts(mapping.ptr().cast::<u64>(), count + 1).to_vec()
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (
                    ticks as f64 * 1e3 / frequency.max(1) as f64,
                    notes[i].0.chars().take(300).collect(),
                )
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    pub(crate) fn close(&self) {
        scarlett_core::profile_scope!("close", 0);
        self.native_open.store(false, Ordering::Release);
        let _closing = crate::timeline::span("closing a host list");
        self.twins_to_depth();
        self.textures_back();
        let scratch = self
            .indirect_args
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some((scratch, _)) = scratch {
            self.indirect_common(&scratch);
        }
        self.batches_common();
        self.card_budget_out();
        self.take_coming();
        crate::gpuprof::end(&self.list);
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count =
                (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list
                    .ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        crate::residency::before_command_close();
        // SAFETY: our list. Failed Close is terminal for this recording;
        // never reset/retry it or submit incomplete commands.
        if let Err(e) = unsafe { self.list.Close() } {
            let close_pressure = crate::residency::command_close_stats();
            tracing::error!(
                ?close_pressure,
                hresult = format_args!("{:#010x}", e.code().0 as u32),
                "command close guard snapshot"
            );
            let memory = host().and_then(|h| h.video_memory_groups());
            let staging = crate::pool::staging_capacity();
            let shared_failures = crate::residency::shared_failure_totals();
            let mut status =
                windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX::default();
            status.dwLength =
                size_of::<windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX>() as u32;
            let status_ok = unsafe {
                windows_sys::Win32::System::SystemInformation::GlobalMemoryStatusEx(&mut status)
            } != 0;
            let shared_phases = crate::residency::shared_failure_phases();
            let shared_recovery = crate::residency::shared_recovery_stats();
            tracing::error!(error=%e, ?memory, ?staging, ?shared_failures, ?shared_phases, ?shared_recovery,
                ?status_ok, system_commit_free_mib=status.ullAvailPageFile>>20,
                system_commit_limit_mib=status.ullTotalPageFile>>20,
                reserve_rollbacks=crate::upload::rolled_back(),
                started=STARTED.load(Ordering::Acquire),
                finished=FINISHED.load(Ordering::Acquire),
                notes=%last_notes(&[self]),
                "command list close failure snapshot");
            fail(format_args!(
                "a host command list did not close ({e}); recording or allocation failure"
            ));
        }
    }

    /// `work` finds, on a thread of ours, refreshes that belong at this
    /// place among the list's steps; they are there when the list is closed.
    pub(crate) fn refreshes_coming(
        &self,
        work: impl FnOnce() -> Vec<aside::Refresh> + Send + 'static,
    ) {
        self.take_coming();
        let at = self.deferred().copies.len();
        let coming = aside::begin(work);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, coming));
    }

    /// The refreshes that were still to come are put among the steps.
    pub(super) fn take_coming(&self) {
        let Some((at, coming)) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take()
        else {
            return;
        };
        let found = coming.wait();
        let mut deferred = self.deferred();
        let at = at.min(deferred.copies.len());
        deferred.copies.splice(
            at..at,
            found.into_iter().map(|(shadow, from, to)| {
                Step::Refresh(shadow, from as usize, (to - from) as usize)
            }),
        );
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        scarlett_core::profile_scope!("reset", 0);
        crate::gpuprof::discard(&self.list);
        let closed = !self.native_open.swap(false, Ordering::AcqRel);
        self.changed_something();
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let _resetting = crate::timeline::span("resetting a host list");
        self._alive.used();
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = None;
        // The old recording contains COM owners, descriptor leases,
        // staging records and closures. Their destructors may take other
        // locks. Preserve reset timing, but don't run them under deferred.
        let mut previous = {
            let mut deferred = self.deferred();
            std::mem::take(&mut *deferred)
        };
        let retired_indirect = std::mem::take(&mut previous.retired_indirect);
        let mesh_scratch = std::mem::take(&mut *self.mesh_scratch.lock().unwrap_or_else(|e|e.into_inner())).into_iter().flatten().collect();
        drop(previous);
        self.states
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.pipelines
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        #[cfg(feature = "diagnostics")]
        self.indirects
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.scratch.reset();
        // SAFETY: the list is not executing.
        let reset = unsafe {
            self.allocator
                .Reset()
                .and_then(|()| self.list.Reset(&self.allocator, None))
        };
        if let Err(e) = reset {
            fail(format_args!("a host command list did not reset ({e})"));
        }
        // The existing reset contract guarantees that every submission
        // has completed. Only closed batches (index reset by batches_common)
        // may transfer to other lists. Do not pool discarded open recordings.
        if super::scratch_allocator::direct::enabled(){
            // The queue's current generation is shared. Never put it in
            // the private pool, even after this particular list completed.
            drop(retired_indirect);
            drop(mesh_scratch);
            let old=self.indirect_args.lock().unwrap_or_else(|e|e.into_inner()).take();
            drop(old);
        }else if closed {
            super::scratch_allocator::retired::give(retired_indirect);
            super::scratch_allocator::retired::give_mesh(mesh_scratch);
        } else {
            drop(retired_indirect);
            drop(mesh_scratch);
        }
        if batch_pool() {
            let returned = {
                let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
                if args.1 == 0 {
                    std::mem::take(&mut args.0)
                } else {
                    Vec::new()
                }
            };
            let size =
                u64::from(BATCHES * crate::indirect::batch::JOBS * crate::indirect::batch::SLOT);
            give_batch_buffers(returned, size);
        }
        self.recording_id.store(next_epoch(), Ordering::Release);
        self.native_recorded.store(false, Ordering::Release);
        self.native_open.store(true, Ordering::Release);
        crate::gpuprof::begin(&self.list);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::ResetNs,
            started.elapsed().as_nanos() as u64,
        );
    }

    /// Something changed in this list that bringing a draw's textures and
    /// buffers up to date depends on: a texture's state, a twin, what was
    /// refreshed.
    pub(crate) fn native_recording_open(&self) -> bool {
        self.native_open.load(Ordering::Acquire)
    }

    pub(crate) fn mark_native_recording(&self) {
        self.native_recorded.store(true, Ordering::Release);
        self.changed_something();
    }

    pub(crate) fn changed_something(&self) {
        self.epoch.store(next_epoch(), Ordering::Relaxed);
    }

    /// See [`HostList::changed_something`].
    pub(crate) fn recording_id(&self) -> u64 {
        self.recording_id.load(Ordering::Acquire)
    }

    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// Whether any deferred steps or texture state transitions have been
    /// recorded into this list since creation or its last [`HostList::reset`].
    pub(crate) fn has_recorded_work(&self) -> bool {
        !self.deferred().copies.is_empty()
            || !self
                .states
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
    }
}
