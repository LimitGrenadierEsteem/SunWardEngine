//! Record post-submission hash comparisons without redundant root binds.
use super::*;
impl Host {
    pub(super) fn record_card_compare(
        &self,
        work: &mut CardWork,
        plan: &mut CardPlan,
        flown: bool,
    ) {
        if plan.ranges.iter().any(|r| r.compared) {
            let Some(check) = work.check.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!(
                    "no host list for the compare of host copies in the card's memory"
                ));
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    // What the submission's shaders wrote, first.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(
                        3,
                        work.differs.0.GetGPUVirtualAddress(),
                    );
                    let mut bound = None::<(usize, u32)>;
                    let mut passes = 0u64;
                    for r in plan.ranges.iter().filter(|r| r.compared) {
                        let id = std::sync::Arc::as_ptr(&r.shadow) as usize;
                        let size = match bound {
                            Some((last, size)) if last == id => size,
                            _ => {
                                let Some((_, Some(before), _)) = r.shadow.card_sides() else {
                                    continue;
                                };
                                let size = r.shadow.card_hash_size() as u32;
                                list.SetComputeRootShaderResourceView(
                                    1,
                                    r.shadow.buffer.GetGPUVirtualAddress(),
                                );
                                list.SetComputeRootUnorderedAccessView(
                                    2,
                                    before.GetGPUVirtualAddress(),
                                );
                                bound = Some((id, size));
                                size
                            }
                        };
                        // (What is only looked at keeps its hashes: what
                        // changed there is the next declared range's to land.)
                        card_pass(
                            list,
                            &r.span,
                            size,
                            r.at,
                            if flown && !r.picked { 2 } else { 1 },
                        );
                        passes += 1;
                    }
                    CARD_PASSES[2].fetch_add(passes, Ordering::Relaxed);
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!(
                    "the compare of host copies in the card's memory could not be recorded ({e})"
                )),
            }
            plan.lists.push((true, check));
        }
    }
}
