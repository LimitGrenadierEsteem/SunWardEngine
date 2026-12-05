//! completion.
use super::*;
impl Host {
    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    pub(in crate::host) fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    pub(in crate::host) fn card_done(&self, plan: CardPlan) {
        if let Some(looks) = plan.looks {
            looks.read();
        }
        let memory=plan.sends;
        let mut guard = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = guard.as_mut() else {
            if plan.lists.iter().any(|(_,list)|unsafe{list.1.GetType()}==D3D12_COMMAND_LIST_TYPE_COMPUTE) {
                fail(format_args!("missing PC compute upload owner"));
            }
            if let Some(memory)=memory {send::give_back(self, memory);}
            return;
        };
        for (check, list) in plan.lists {
            if check {
                work.check.push(list)
            } else if unsafe {list.1.GetType()}==D3D12_COMMAND_LIST_TYPE_COMPUTE {
                work.compute.as_mut().expect("PC compute owner").retire(self,list);
            } else {
                work.sync.push(list)
            }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
        }
        drop(guard);
        // Upload bytes may be recycled only after their actual producer
        // fence and the covering DIRECT submission have both completed.
        if let Some(memory)=memory {send::give_back(self, memory);}
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    pub(in crate::host) fn make_relay_fetch(&self) -> Option<RelayFetch> {
        // SAFETY: plain object creation.
        let copying = relay_copy().then(|| unsafe {
            (|| -> windows::core::Result<(Prelude, ID3D12CommandQueue)> {
                let allocator: ID3D12CommandAllocator = self
                    .device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_COPY,
                    &allocator,
                    None,
                )?;
                list.Close()?;
                let queue: ID3D12CommandQueue =
                    self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        // Normal priority is available on consumer devices.
                        Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
                        ..Default::default()
                    })?;
                Ok(((allocator, list), queue))
            })()
        });
        let (mut list, mut queue) = match copying {
            Some(Ok((list, queue))) => (list, Some(queue)),
            Some(Err(e)) => {
                tracing::warn!(error = %e, "no copy queue: what shaders wrote to the card's memory is fetched on the drawing queue");
                (self.make_prelude()?, None)
            }
            None => (self.make_prelude()?, None),
        };
        let mut handoff = None;
        let mut direct_fallback = None;
        if queue.is_some() && pc_queue_order::selected() == Some(true) {
            let marker = pc_queue_order::Handoff::new(&self.device).ok();
            let fallback = self.make_prelude().and_then(|pair| {
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0,D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some((pair,fence))
            });
            match (marker,fallback) {
                (Some(marker),Some(fallback)) => {
                    handoff=Some(marker);
                    direct_fallback=Some(fallback);
                }
                _ => {
                    tracing::warn!("ordered COPY objects unavailable; retain DIRECT readback");
                    list=self.make_prelude()?;
                    queue=None;
                }
            }
        }
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                queue,
                handoff,
                direct_fallback,
                fence,
                event,
                sent: 0,
                buffer: None,
                suspects: torn::Suspects::default(),
                had: crate::land::Had::default(),
            })
        }
    }
}
