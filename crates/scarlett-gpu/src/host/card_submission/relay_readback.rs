//! relay_readback.
use super::*;
mod gather;
mod merge;
mod wanted;
impl Host {
    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up. `plans` come with the value signalled behind
    /// their flight. `meanwhile` is called while the fetch is on its way, if
    /// there is one.
    pub(in crate::host) fn relay_card_back(
        &self,
        plans: &[(&CardPlan, u64)],
        fetch: &mut Option<RelayFetch>,
        meanwhile: &mut dyn FnMut(),
    ) {
        let gathering = std::time::Instant::now();
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref()
                .map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        // SAFETY: the mapping of the results. The compares of these plans
        // have run, and their dwords are given to no other plan before these
        // are done with (`card_done`).
        let differs = differs.map(|(differs, dwords)| unsafe {
            std::slice::from_raw_parts(differs as *const u32, dwords)
        });
        let (mut pieces, mut total) = gather::gather(plans, fetch, differs, gathering);
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        let ordered = fetch.as_ref().is_some_and(|f| f.handoff.is_some());
        // A successful heap/shape proof belongs to the immutable
        // backing's Shadow, not to an address that might be recycled.
        // Keep the full ordered GPU handoff for every eligible fetch.
        let eligible = !ordered
            || pieces
                .chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0))
                .all(|run| {
                    run[0]
                        .0
                        .prove_ordered_copy(pc_queue_order::device_local_buffer)
                });
        // The legacy experimental path retains torn-read checking. The new
        // path orders subsequent DIRECT writers behind the COPY fence.
        let check = (!ordered && torn::on() && fetch.as_ref().is_some_and(|f| f.queue.is_some()))
            .then(|| {
                torn::Check::new(
                    plans.iter().map(|p| p.0),
                    differs.unwrap_or_default(),
                    &mut pieces,
                )
            });
        if let Some(check) = &check {
            total = check.total;
        }
        #[cfg(feature = "diagnostics")]
        for (shadow, lo, hi, _) in &pieces {
            traffic::moved(traffic::FETCHED, shadow.span(), std::iter::once((*lo, *hi)));
        }
        // The sends these flights ran behind, all a fetch on the copy queue
        // is known to have run behind.
        let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
        if pieces.is_empty() {
            // Nothing to fetch: every send so far is older than the next
            // fetch, if that goes to the queue the sends went to.
            let after = match fetch.as_ref().is_some_and(|f| f.queue.is_some()) {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!(
                "no list, fence or event to fetch what shaders wrote to the card's memory (SCARLETT_RELAY=1)"
            ));
        };
        // The previous fetch and all mapped CPU consumers completed on this landing thread.
        self.ensure_completed_readback(&mut f.buffer, total);
        let Some((owner, capacity)) = f.buffer.as_mut() else {
            fail(format_args!(
                "no memory to fetch what shaders wrote to the card's memory ({total} bytes, SCARLETT_RELAY=1)"
            ));
        };
        #[cfg(test)]
        upcheck::RELAY_FETCH_BYTES.store(*capacity, Ordering::Release);
        #[cfg(not(test))]
        let _ = capacity;
        f.sent = f
            .sent
            .checked_add(1)
            .filter(|v| *v != u64::MAX)
            .unwrap_or_else(|| fail(format_args!("relay readback fence exhausted")));
        // Each readback completes on this thread before any list/allocator
        // is reset. A fallback has its own single-producer fence timeline.
        let (pair, completion) = if eligible {
            (&f.list, &f.fence)
        } else {
            let (pair, completion) = f
                .direct_fallback
                .as_ref()
                .expect("direct fallback for unproven buffer");
            (pair, completion)
        };
        let ((allocator, list), fence, event, sent) = (pair, completion, f.event, f.sent);
        let ticket = owner.begin_fetch(fence, sent, total);
        let buffer = owner.resource();
        let copy_queue = if eligible { f.queue.as_ref() } else { None };
        let ordered_copy = f.handoff.as_ref().filter(|_| copy_queue.is_some());
        let waiting = std::time::Instant::now();
        // The flights the fetch runs behind: those in the line by now have
        // been given to the queue. On the copy queue, those landed here.
        let ahead = if copy_queue.is_some() && ordered_copy.is_none() {
            0
        } else {
            // Capture before the marker, never claim a later unpublished
            // flight was fetched.
            line().target
        };
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        // Track the actual readback operands against the fetch timeline,
        // not only the main graphics submission. The local Arcs/COM
        // references remain live throughout this operation.
        let mut audit = crate::fence_ownership::Audit::begin(
            fence,
            sent,
            if copy_queue.is_some() { 2 } else { 0 },
            std::iter::once(buffer).chain(
                check
                    .as_ref()
                    .map_or(&pieces, |c| &c.copies)
                    .iter()
                    .map(|(shadow, ..)| &shadow.buffer),
            ),
        );
        let ran = unsafe {
            (|| -> windows::core::Result<(u64, u64)> {
                allocator.Reset()?;
                list.Reset(allocator, None)?;
                let copies = check.as_ref().map_or(&pieces, |c| &c.copies);
                super::fetch::record_runs(
                    copies,
                    |(shadow, lo, hi, at)| (std::sync::Arc::as_ptr(shadow) as usize, *lo, *hi, *at),
                    |(shadow, lo, _, at), hi| {
                        list.CopyBufferRegion(
                            buffer,
                            *at,
                            &shadow.buffer,
                            *lo as u64,
                            (hi - lo) as u64,
                        );
                    },
                );
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                let _fetching = crate::timeline::span("landing: fetching pieces");
                if let Some(queue) = copy_queue {
                    let after = if let Some(handoff) = ordered_copy {
                        // Same lock order as card_before: QUEUE_ORDER then
                        // ISSUE. Never wait for the GPU while holding either.
                        let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                        let gate = pc_queue_order::lock_direct();
                        handoff.enqueue(&gate, &self.queue, queue, fence, sent, &lists)?;
                        let after = *order;
                        drop(gate);
                        drop(order);
                        pc_queue_order::record(total);
                        after
                    } else {
                        // Legacy opt-in path retains its torn-read policy.
                        let producer = plans.iter().map(|(_, fence)| *fence).max().unwrap_or(0);
                        if producer != 0 {
                            queue.Wait(&self.fence, producer)?;
                        }
                        queue.ExecuteCommandLists(&lists);
                        queue.Signal(fence, sent)?;
                        behind
                    };
                    #[cfg(feature = "diagnostics")]
                    panel::submitted();
                    audit.mark_signalled();
                    // Relay fetch works on shadow buffers, not known RT serials.
                    crate::rt_alias::runtime::submitted(&self.device, queue, fence, sent, []);
                    meanwhile();
                    let completed = self.wait_fetch(fence, sent, event, super::fetch::WaitKind::RelayCopy)?;
                    return Ok((after, completed));
                }
                // In the order of the queue: the sends of title bytes so
                // far are ahead of this fetch, every later one behind it.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                let issue = pc_queue_order::lock_direct();
                let timed = crate::gpuprof::sending(&self.queue, crate::gpuprof::Kind::Fetch);
                self.queue.ExecuteCommandLists(&lists);
                #[cfg(feature = "diagnostics")]
                panel::submitted();
                crate::gpuprof::sent(&self.queue, timed);
                let after = *order;
                drop(issue);
                drop(order);
                self.card_sent();
                self.queue.Signal(fence, sent)?;
                audit.mark_signalled();
                crate::rt_alias::runtime::submitted(&self.device, &self.queue, fence, sent, []);
                meanwhile();
                let completed = self.wait_fetch(fence, sent, event, super::fetch::WaitKind::RelayDirect)?;
                Ok((after, completed))
            })()
        };
        let (after, completed) = match ran {
            Ok(result) => result,
            Err(e) => fail(format_args!(
                "what shaders wrote to the card's memory could not be fetched ({e}, SCARLETT_RELAY=1)"
            )),
        };
        audit.complete();
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        let written = owner.consume(ticket, fence, completed, |data| {
            merge::land(&pieces, check.as_ref(), data, after)
        });
        COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
        if let Some(f) = fetch.as_mut() {
            if let Some(check) = &check {
                check.done(&mut f.suspects);
            }
            f.had.fetched(
                ahead,
                pieces.iter().map(|(shadow, lo, hi, _)| {
                    (shadow.id(), shadow.span().0 as usize + lo, hi - lo)
                }),
            );
        }
        // Sends up to `after` are of no use to any later merge.
        crate::shadow::relay_fetched(after);
    }
}
