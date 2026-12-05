//! readback.
use super::*;
mod merge;
impl Host {
    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    pub(in crate::host) fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe {
            std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize)
        };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<merge::Piece> = Vec::new();
        let mut total = 0u64;
        let mut compared = 0u64;
        plan.picked_found(differs);
        #[cfg(feature = "diagnostics")]
        plan.check_gpu_ro(differs);
        for (i, r) in plan.ranges.iter().enumerate().filter(|(_, r)| !r.picked) {
            let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
            for p in 0..r.span.pieces {
                if r.compared && !torn::flagged(differs[(r.at + p) as usize]) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((copy, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            compared += u64::from(r.span.pieces);
        }
        crate::shadow::CARD_STATS[2].fetch_add(compared, Ordering::Relaxed);
        if pieces.is_empty() {
            merge::report(plan, &[]);
            return;
        }
        let written = {
            // The previous fetch completed under the submission lock.
            self.ensure_completed_readback(&mut work.fetched, total);
            let Some((owner, _)) = &mut work.fetched else {
                fail(format_args!(
                    "no memory to fetch what shaders wrote to the card's memory ({total} bytes)"
                ));
            };
            let target = submitted
                .checked_add(1)
                .filter(|v| *v != u64::MAX)
                .unwrap_or_else(|| fail(format_args!("card fetch fence exhausted")));
            let ticket = owner.begin_fetch(&self.fence, target, total);
            let fetched = owner.resource();
            let phase = crate::shadow::back_phase(5, total as usize);
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the previous list ran, all resources are retained,
            // and the packed destination has a GPU fetch lease.
            let ran = unsafe {
                (|| -> windows::core::Result<u64> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    super::fetch::record_runs(
                        &pieces,
                        |&(i, lo, hi, at)| (i, lo, hi, at),
                        |&(i, lo, _, at), hi| {
                            list.CopyBufferRegion(
                                fetched,
                                at,
                                &plan.ranges[i].shadow.buffer,
                                lo as u64,
                                (hi - lo) as u64,
                            );
                        },
                    );
                    list.Close()?;
                    let timed = crate::gpuprof::sending(&self.queue, crate::gpuprof::Kind::Fetch);
                    {
                        let _issue = pc_queue_order::lock_direct();
                        self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    }
                    #[cfg(feature = "diagnostics")]
                    panel::submitted();
                    crate::gpuprof::sent(&self.queue, timed);
                    self.card_sent();
                    *submitted = target;
                    self.queue.Signal(&self.fence, target)?;
                    let completed = self.wait_fetch(
                        &self.fence,
                        target,
                        self.event,
                        super::fetch::WaitKind::Direct,
                    )?;
                    stood(waiting);
                    Ok(completed)
                })()
            };
            drop(phase);
            let completed = ran.unwrap_or_else(|e| {
                fail(format_args!(
                    "what shaders wrote to the card's memory could not be fetched ({e})"
                ))
            });
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            owner.consume(ticket, &self.fence, completed, |data| merge::merge(plan, pieces, data))
        };
        merge::report(plan, &written);
    }
}
