//! Upload dirty CPU ranges and initialize/refresh their GPU hash pieces.
use super::hashes::Dirty;
use super::*;

impl Host {
    pub(super) fn record_card_upload(
        &self,
        work: &mut CardWork,
        dirty: &Dirty,
        whole: &ByCopy<()>,
        own: Option<&send::Own>,
    ) -> (Option<Prelude>, Option<upcheck::Looks>) {
        let mut looks = None;
        if !dirty.is_empty() {
            let use_compute = pc_compute_upload::eligible(dirty,own) && !work.compute_unavailable;
            if use_compute && work.compute.is_none() {
                match pc_compute_upload::ComputeUpload::new(self) {
                    Ok(queue)=>work.compute=Some(queue),
                    Err(e)=>{
                        tracing::warn!(error=%e,"PC compute upload queue unavailable; retain DIRECT");
                        work.compute_unavailable=true;
                    }
                }
            }
            let compute = if use_compute {
                work.compute.as_mut().and_then(|queue|queue.take(self))
            } else {None};
            let on_compute=compute.is_some();
            let Some(sync) = compute.or_else(||work.sync.pop()).or_else(|| self.make_prelude()) else {
                fail(format_args!(
                    "no host list to bring host copies in the card's memory up to date"
                ));
            };
            let _recording = crate::timeline::span("copies in the card's memory: the list");
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    if upcheck::on() {
                        looks = upcheck::record(self, list, dirty);
                    }
                    // Every copy first, then one barrier call, then every
                    // pass: a wait between each copy and its pass had the
                    // card do them one after the other.
                    let mut sent = Vec::new();
                    let mut transitioned = Vec::new();
                    if let Some(own) = own {
                        own.record(self, list, dirty, |shadow| {
                            looks.as_ref().is_some_and(|l| l.hold(shadow))
                        });
                    }
                    for (shadow, ranges) in dirty {
                        let Some((staging, before, _)) = shadow.card_sides() else {
                            continue;
                        };
                        if own.is_none() && !ranges.is_empty() {
                            let staging = staging.ok_or_else(|| {
                                windows::core::Error::from_hresult(windows::Win32::Foundation::E_OUTOFMEMORY)
                            })?;
                            for &(a, b) in ranges {
                                list.CopyBufferRegion(
                                    &shadow.buffer,
                                    a as u64,
                                    staging,
                                    a as u64,
                                    (b - a) as u64,
                                );
                            }
                        }
                        let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
                        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        crate::shadow::CARD_STATS[1]
                            .fetch_add(ranges.len() as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        traffic::moved(traffic::UP, shadow.span(), ranges.iter().copied());
                        if own.is_none() && before.is_some() && !ranges.is_empty() {
                            let raw = shadow.buffer.as_raw();
                            if !transitioned.contains(&raw) {
                                transitioned.push(raw);
                                sent.push(transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                ));
                            }
                        }
                    }
                    if !sent.is_empty() {
                        list.ResourceBarrier(&sent);
                    }
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(
                        3,
                        work.differs.0.GetGPUVirtualAddress(),
                    );
                    let joins = rehash_runs() || own.is_some();
                    let mut runs = Vec::<crate::shadow::CardSpan>::new();
                    for (shadow, ranges) in dirty {
                        let (Some((_, Some(before), _)), size) =
                            (shadow.card_sides(), shadow.card_hash_size())
                        else {
                            continue;
                        };
                        // No twin (it cost the card the copy's size again,
                        // 399 MB in run 75): `before` holds a 128-bit hash
                        // of each 64 KiB piece. The pieces just sent up are
                        // hashed again, all of them the first time; the
                        // compare after the lists hashes the declared
                        // pieces and flags those whose hash is another.
                        list.SetComputeRootShaderResourceView(
                            1,
                            shadow.buffer.GetGPUVirtualAddress(),
                        );
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        runs.clear();
                        if whole.contains_key(&(std::sync::Arc::as_ptr(shadow) as usize)) {
                            runs.push(shadow.card_run(0, usize::MAX));
                        } else if joins {
                            // card_dirty hands out sorted, nonoverlapping
                            // offsets. Join their piece geometry in one
                            // pass, never hash a gap and never sort again.
                            for &(a, b) in ranges {
                                crate::shadow::append_piece_run(&mut runs, shadow.card_run(a, b));
                            }
                        } else {
                            runs.extend(ranges.iter().map(|&(a, b)| shadow.card_run(a, b)));
                        }
                        CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                        CARD_PASSES[1].fetch_add(
                            runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(),
                            Ordering::Relaxed,
                        );
                        for run in &runs {
                            card_pass(list, run, size as u32, 0, 0);
                        }
                    }
                    list.Close()?;
                    if on_compute {
                        let bytes=dirty.iter().flat_map(|(_,ranges)|ranges)
                            .map(|&(a,b)|(b-a) as u64).sum();
                        let source=own.expect("owned compute upload").buffer();
                        let resources=std::iter::once(source)
                            .chain(std::iter::once(&work.differs.0))
                            .chain(dirty.iter().flat_map(|(shadow,_)| {
                                std::iter::once(&shadow.buffer).chain(
                                    shadow.card_sides().and_then(|(_,before,_)|before))
                            }));
                        work.compute.as_mut().expect("native compute owner")
                            .submit(self,&sync,bytes,resources)?;
                    } else {
                        let timed=crate::gpuprof::sending(&self.queue,crate::gpuprof::Kind::CardCopies);
                        {
                            let _issue=pc_queue_order::lock_direct();
                            self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                        }
                        crate::gpuprof::sent(&self.queue,timed);
                    }
                    #[cfg(feature = "diagnostics")]
                    panel::submitted();
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!(
                    "host copies in the card's memory could not be brought up to date ({e})"
                ));
            }
            return (Some(sync), looks);
        }
        (None, looks)
    }
}
