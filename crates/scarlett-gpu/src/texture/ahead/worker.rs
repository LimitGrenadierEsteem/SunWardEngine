//! Copy-queue workers and fence-owned batch recording.
use super::batch::Batch;
use super::*;

/// The copy queue and its threads, made on first use.
pub(super) fn workers() -> Option<&'static ID3D12CommandQueue> {
    /// Free-threaded.
    struct Queue(ID3D12CommandQueue);
    // SAFETY: a command queue is free-threaded.
    unsafe impl Send for Queue {}
    // SAFETY: as above.
    unsafe impl Sync for Queue {}
    static WORKERS: OnceLock<Option<Queue>> = OnceLock::new();
    WORKERS
        .get_or_init(|| {
            let host = crate::host::host()?;
            // SAFETY: plain object creation.
            let queue: ID3D12CommandQueue = unsafe {
                host.device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        ..Default::default()
                    })
                    .ok()?
            };
            for n in 0..2 {
                let worker = Worker::new(&host.device, queue.clone()).ok()?;
                let extra = if pipeline() {
                    Worker::new(&host.device, queue.clone()).ok()
                } else {
                    None
                };
                std::thread::Builder::new()
                    .name(format!("uploads ahead {n}"))
                    .spawn(move || worker.work(extra))
                    .ok()?;
            }
            Some(Queue(queue))
        })
        .as_ref()
        .map(|q| &q.0)
}

// One query pair per copy slot; its existing fence owns the readback.
struct Worker {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    timestamps: Option<crate::gpuprof::queue_clock::SlotTimestamps>,
}

// SAFETY: a worker's objects are its thread's own; the queue is free-threaded.
unsafe impl Send for Worker {}

impl Worker {
    fn new(device: &ID3D12Device, queue: ID3D12CommandQueue) -> windows::core::Result<Worker> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            Ok(Worker {
                queue,
                allocator,
                list,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                timestamps: crate::gpuprof::queue_clock::SlotTimestamps::new(device, true),
            })
        }
    }

    fn work(self, extra: Option<Worker>) {
        let mut slots = vec![self];
        if let Some(extra) = extra {
            slots.push(extra);
        }
        let mut free: Vec<usize> = (0..slots.len()).rev().collect();
        let mut buffers: Vec<_> = (0..slots.len())
            .map(|_| Batch::with_capacity(BATCH.1))
            .collect();
        let mut pending: VecDeque<(usize, u64, Batch<Arc<Job>>, crate::fence_ownership::Audit)> =
            VecDeque::with_capacity(slots.len());
        let mut value = 0u64;
        loop {
            let ready = free.last().copied().filter(|&slot| {
                let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                while queue.is_empty() && pending.is_empty() {
                    queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
                }
                buffers[slot].fill(&mut queue, BATCH.0, BATCH.1, |job: &Arc<Job>| {
                    job.staging.read as u64
                });
                !buffers[slot].jobs.is_empty()
            });
            if let Some(ready) = ready {
                let batch = std::mem::take(&mut buffers[ready]);
                let jobs = &batch.jobs;
                for job in jobs {
                    crate::slow_profile::record(
                        "ahead_stage",
                        "admission_to_dequeue",
                        job.asked.elapsed(),
                        job.staging.read as u64,
                        "bytes",
                    );
                }
                let slot = free.pop().expect("a free copy slot");
                debug_assert_eq!(slot, ready);
                value = value
                    .checked_add(1)
                    .filter(|v| *v != u64::MAX)
                    .expect("copy fence exhausted");
                let mut audit = crate::fence_ownership::Audit::begin(
                    &slots[slot].fence,
                    value,
                    2,
                    jobs.iter()
                        .flat_map(|job| [&job.staging.buffer, &job.copy.texture]),
                );
                let key = crate::allocation_registry::FenceKey {
                    timeline: slots[slot].fence.as_raw() as usize,
                    value,
                    kind: 2,
                };
                for job in jobs {
                    if let Some(piece) = &job.staging._piece {
                        piece.note_fence_event(key, crate::pool::StagingFencePhase::Retained, None);
                    }
                }
                if let Err(e) = slots[slot].submit(jobs, batch.bytes, value) {
                    for job in jobs {
                        if let Some(piece) = &job.staging._piece {
                            piece.note_fence_event(
                                key,
                                crate::pool::StagingFencePhase::Unresolved,
                                None,
                            );
                        }
                    }
                    crate::host::fail(format_args!("ahead copy submit failed: {e}"));
                }
                PIPE_STATS[0].fetch_add(1, Relaxed);
                if !pending.is_empty() {
                    PIPE_STATS[1].fetch_add(1, Relaxed);
                }
                audit.mark_signalled();
                for job in jobs {
                    if let Some(piece) = &job.staging._piece {
                        piece.note_fence_event(
                            key,
                            crate::pool::StagingFencePhase::Signalled,
                            None,
                        );
                    }
                }
                pending.push_back((slot, value, batch, audit));
            } else if let Some((slot, target, mut batch, audit)) = pending.pop_front() {
                let jobs = &batch.jobs;
                // Own the jobs and allocator until this slot's fence has
                // really completed. No CPU-visible descriptor is published
                // early, even if a later slot has already been submitted.
                let key = crate::allocation_registry::FenceKey {
                    timeline: slots[slot].fence.as_raw() as usize,
                    value: target,
                    kind: 2,
                };
                match slots[slot].wait(target) {
                    Ok(()) => {
                        // wait() verified this exact target; no second driver query.
                        for job in jobs {
                            if let Some(piece) = &job.staging._piece {
                                piece.note_fence_event(
                                    key,
                                    crate::pool::StagingFencePhase::Completed,
                                    None,
                                );
                            }
                        }
                    }
                    Err(e) => {
                        for job in jobs {
                            if let Some(piece) = &job.staging._piece {
                                piece.note_fence_event(
                                    key,
                                    crate::pool::StagingFencePhase::Unresolved,
                                    None,
                                );
                            }
                        }
                        crate::host::fail(format_args!("ahead copy completion failed: {e}"));
                    }
                }
                audit.complete();
                finish(jobs);
                // Only after verified GPU completion and all callbacks may
                // the allocation return to the same worker's free slot.
                batch.clear();
                buffers[slot] = batch;
                free.push(slot);
            }
        }
    }

    fn submit(&self, jobs: &[Arc<Job>], bytes: u64, value: u64) -> windows::core::Result<()> {
        {
            let _span = super::super::tex_span(19, bytes);
            for job in jobs {
                let _phase = crate::slow_profile::scope(
                    "ahead_stage",
                    "prepare_job",
                    job.staging.read as u64,
                    "bytes",
                );
                job.staging.refresh();
            }
        }
        // SAFETY: this worker's allocator and list, whose last submission has
        // run; the jobs hold what the list names until after the wait.
        unsafe {
            let record_span = super::super::tex_span(20, bytes);
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            if let Some(t) = &self.timestamps {
                t.begin(&self.list);
            }
            for job in jobs {
                job.record(&self.list);
            }
            if let Some(t) = &self.timestamps {
                t.end(&self.list);
            }
            self.list.Close()?;
            drop(record_span);
            let _phase = crate::slow_profile::scope("ahead_stage", "submit_signal", bytes, "bytes");
            let timed = crate::gpuprof::sending(&self.queue, crate::gpuprof::Kind::TextureAhead);
            self.queue.ExecuteCommandLists(&[Some(self.list.cast()?)]);
            crate::gpuprof::sent(&self.queue, timed);
            self.queue.Signal(&self.fence, value)?;
        }
        Ok(())
    }

    fn wait(&self, value: u64) -> windows::core::Result<()> {
        let _span = super::super::tex_span(21, 0);
        let started = std::time::Instant::now();
        // SAFETY: this worker owns the fence and submitted value.
        unsafe {
            let observed = self.fence.GetCompletedValue();
            if observed == u64::MAX {
                crate::host::fail(format_args!(
                    "ahead copy device removed before fence {value}"
                ));
            }
            if completed(observed, value) {
                PIPE_STATS[2].fetch_add(1, Relaxed);
            } else {
                PIPE_STATS[3].fetch_add(1, Relaxed);
                // Null event blocks only this worker; no graphics thread wait.
                self.fence
                    .SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())?;
            }
            let observed = self.fence.GetCompletedValue();
            if !completed(observed, value) {
                crate::host::fail(format_args!(
                    "ahead copy fence incomplete: expected {value}, observed {observed}"
                ));
            }
            PIPE_STATS[4].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        }
        if let Some(t) = &self.timestamps {
            unsafe { t.report(&self.queue, "copy") };
        }
        Ok(())
    }
}

impl Job {
    /// # Safety
    /// `list` is an open copy list, and the job lives until it has run.
    unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        let (s, texture) = (&self.staging, &self.copy.texture);
        for (i, footprint) in s.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: s.first - s.level0 + i as u32,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&s.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: s.base + footprint.Offset,
                        ..*footprint
                    },
                },
            };
            // SAFETY: the caller's.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}
