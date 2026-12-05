//! Staging-only reuse before trimming idle blocks. No fence policy changes.
use super::*;

pub(super) fn reuse_before_trim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_STAGING_REUSE_BEFORE_TRIM").is_none_or(|v| v != "0")
    })
}

impl<B: Clone> Pool<B> {
    /// Returns only ranges eligible under existing fence/time rules.
    pub(super) fn reclaim_ranges(&mut self, now: u64) -> bool {
        self.reclaim_ranges_at(now, crate::host::submissions().1)
    }

    pub(super) fn reclaim_ranges_at(&mut self, now: u64, completed: u64) -> bool {
        // The native frontier derives from the GPU fence and successful
        // landing. The device-removal sentinel must not release ranges.
        if completed == u64::MAX { return false; }
        let mut any = self.reclaim_fenced(completed);
        while let Some(&(ready, frontier, piece)) = self.resting.front()
            && ready <= now
            && frontier.is_none_or(|required| completed >= required && required != u64::MAX)
        {
            self.resting.pop_front();
            any |= self.release_owned_piece(piece, ReturnState::Timed);
        }
        any
    }

    /// Does not touch held or quarantined ranges. Slot indices stay stable.
    pub(super) fn trim_spares(&mut self, limit: usize, sweep: bool) {
        let most = limit.min(self.most);
        let previous = std::mem::replace(&mut self.spare, most);
        if sweep || most != previous {
            let mut spare = 0;
            for (i, block) in self.blocks.iter_mut().enumerate() {
                if block.as_ref().is_some_and(|b| b.free.whole(b.capacity)) {
                    spare += 1;
                    if spare > most {
                        self.capacity_bytes -= block.as_ref().unwrap().capacity;
                        self.active_blocks -= 1;
                        if let Some(index) = &mut self.global_index {
                            index.remove_empty(i, block.as_ref().unwrap());
                        }
                        *block = None;
                    }
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn take_staging_policy(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        reuse: bool,
        make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        self.take_staging_sized(len, align, now, reuse, BLOCK, make)
    }

    pub(super) fn take_staging_sized(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
        reuse: bool,
        capacity: u64,
        mut make: impl FnMut() -> Option<B>,
    ) -> Option<(Piece, B, bool)> {
        if !reuse && capacity == BLOCK {
            return self.take(len, align, now, make);
        }
        if len == 0 || len > BLOCK / 2 {
            return None;
        }
        if let Some(piece) = self.reuse_staging_first(len, align, now) {
            return Some(piece);
        }
        // The entire eligible pool was already searched under this lock.
        // Do not reclaim or scan it again before attempting growth.
        let memory = self.grow(now, &mut make)?;
        let i = self.add_sized(memory, Ripe::ALL.started, capacity);
        let start = if self.global_index.is_some() {
            let (s, z, at) = self.blocks[i].as_ref()?.free.fit(len, align)?;
            self.cut_indexed(i, s, z, at, len);
            at
        } else {
            self.blocks[i].as_mut()?.free.take(len, align)?
        };
        self.finish_piece(i, start, len)
    }

    /// Called only on the staging allocation path, after reuse quota has
    /// been claimed. Reclaim, reserve one suitable range, trim the leftovers.
    /// No driver call or allocation of a new block is performed here.
    pub(super) fn reuse_staging_first(
        &mut self,
        len: u64,
        align: u64,
        now: u64,
    ) -> Option<(Piece, B, bool)> {
        if len == 0 || len > BLOCK / 2 {
            return None;
        }
        let any = self.reclaim_ranges(now);
        let best_fit = super::fragmentation::best_fit_enabled();
        let result = if best_fit && super::global_index::enabled() {
            self.take_adaptive_index(len, align)
        } else if let Some(class) = self.affinity {
            self.take_affinity(len, align, class, best_fit)
        } else if best_fit {
            self.take_best_fit(len, align)
        } else {
            self.blocks.iter_mut().enumerate().find_map(|(i, slot)| {
                let b = slot.as_mut()?;
                Some((i, b.free.take(len, align)?))
            })
        };
        let limit = self
            .idle_override
            .unwrap_or_else(|| SPARES.load(Ordering::Relaxed));
        self.trim_spares(limit, any);
        let (i, start) = result?;
        self.finish_piece(i, start, len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_spare_reuses_completed_block_before_trim() {
        let run = |reuse: bool| {
            let mut p = Pool::new(8);
            p.idle_override = Some(0);
            let mut creates = 0;
            let mut generation = 0;
            for i in 0..64u64 {
                let (piece, _, _) = p
                    .take_staging_policy(BLOCK / 4, 512, i, reuse, || {
                        creates += 1;
                        Some(creates)
                    })
                    .unwrap();
                if i == 0 {
                    generation = piece.generation;
                }
                if reuse {
                    assert_eq!(piece.generation, generation);
                }
                // A fence of zero is already complete; this models an owner
                // which has observed all required queue completions.
                p.give_fenced(piece, 0);
            }
            p.rested(64);
            assert_eq!(p.blocks(), 0);
            creates
        };
        assert_eq!(run(false), 64);
        assert_eq!(run(true), 1);
    }
    #[test]
    #[ignore = "native D3D12 upload block reuse; requires hardware"]
    fn native_zero_spare_upload_reuse() {
        use std::time::Instant;
        use windows::Win32::Foundation::HANDLE;
        let host = crate::host::host().expect("native D3D12 device");
        let device = host.device();
        const N: u64 = 32;
        // SAFETY: every submitted copy is completed before resetting the list,
        // reading back the value, or returning the upload range to the pool.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap();
            let back = host.read_back_buffer(4).unwrap();
            list.Close().unwrap();
            let mut fence_value = 0;
            for reuse in [false, true] {
                let mut p = Pool::new(8);
                p.idle_override = Some(0);
                let mut creates = 0;
                let mut peak = 0;
                let start = Instant::now();
                let mut previous: Option<Piece> = None;
                for i in 0..N {
                    let (piece, (upload, data), _) = p
                        .take_staging_policy(BLOCK / 4, 512, i, reuse, || {
                            creates += 1;
                            host.upload_buffer(BLOCK)
                        })
                        .expect("upload allocation");
                    peak = peak.max(p.blocks());
                    if reuse && let Some(old) = previous {
                        assert_eq!(
                            (old.block, old.generation, old.start, old.len),
                            (piece.block, piece.generation, piece.start, piece.len)
                        );
                        assert_ne!(old.allocation, piece.allocation);
                        assert!(!p.give_fenced(old, 0));
                        assert!(!p.give(old, 0));
                    }
                    previous = Some(piece);
                    let value = (i as u32) ^ 0xa5a55a5a;
                    std::ptr::write_unaligned(data.add(piece.start as usize).cast::<u32>(), value);
                    allocator.Reset().unwrap();
                    list.Reset(&allocator, None).unwrap();
                    list.CopyBufferRegion(&back, 0, &upload, piece.start, 4);
                    list.Close().unwrap();
                    queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
                    fence_value += 1;
                    queue.Signal(&fence, fence_value).unwrap();
                    fence
                        .SetEventOnCompletion(fence_value, HANDLE::default())
                        .unwrap();
                    let completed = fence.GetCompletedValue();
                    assert!(completed >= fence_value && completed != u64::MAX);
                    let mut read = std::ptr::null_mut();
                    back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 4 }), Some(&mut read))
                        .unwrap();
                    assert_eq!(std::ptr::read_unaligned(read.cast::<u32>()), value);
                    back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
                    // The actual copy fence was observed; no future recording
                    // uses this piece. Drop its local COM owner before return.
                    drop(upload);
                    p.give_fenced(piece, 0);
                }
                p.rested(N);
                assert_eq!(p.blocks(), 0);
                assert_eq!(peak, 1);
                assert_eq!(creates, if reuse { 1 } else { N });
                assert!(device.GetDeviceRemovedReason().is_ok());
                println!(
                    "native_reuse enabled={reuse} copies={N} driver_creates={creates} cumulative_mib={} peak_pool_mib={} elapsed_ms={:.3}",
                    creates * (BLOCK >> 20),
                    peak as u64 * (BLOCK >> 20),
                    start.elapsed().as_secs_f64() * 1000.
                );
            }
        }
    }

    #[test]
    fn reuse_first_preserves_incomplete_fence_and_time_quarantine() {
        let mut p = Pool::new(8);
        p.idle_override = Some(0);
        let (a, _, _) = p.take(BLOCK / 2, 512, 0, || Some(1)).unwrap();
        let (b, _, _) = p.take(BLOCK / 2, 512, 0, || Some(2)).unwrap();
        assert_eq!(a.block, b.block);
        p.give_fenced(a, u64::MAX);
        p.give(b, 0);
        assert!(p.reuse_staging_first(BLOCK / 2, 512, REST - 1).is_none());
        let (c, _, _) = p.reuse_staging_first(BLOCK / 2, 512, REST).unwrap();
        assert_eq!(
            (c.block, c.generation, c.start, c.len),
            (b.block, b.generation, b.start, b.len)
        );
        assert_ne!(c.allocation, b.allocation);
        assert_eq!(p.fenced.len(), 1);
    }
    #[test]
    fn reuse_first_trims_only_other_empty_blocks() {
        let mut p = Pool::new(8);
        let first = p.add(1, 0);
        p.add(2, 0);
        p.add(3, 0);
        p.spare = 3;
        p.idle_override = Some(0);
        let (piece, _, _) = p.reuse_staging_first(512, 512, 0).unwrap();
        assert_eq!(piece.block, first);
        assert_eq!(p.blocks(), 1);
    }
}
