//! indirect execution for State.
use super::*;

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        let profile = crate::prep_profile::counters();
        let _indirect = profile.span(PrepScope::RecordIndirect);
        profile.add(PrepCounter::IndirectAttempts, 1);
        profile.add(PrepCounter::IndirectRequestedMaxRecords, u64::from(max));
        profile.add(
            PrepCounter::IndirectCountBuffers,
            u64::from(count.is_some()),
        );
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            profile.add(PrepCounter::IndirectRejectedPipeline, 1);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            profile.add(PrepCounter::IndirectRejectedPipeline, 1);
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            profile.add(PrepCounter::IndirectRejectedPipeline, 1);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            profile.add(PrepCounter::IndirectRejectedPipeline, 1);
            return false;
        }
        // Zero commands are a no-op, not a zero-sized scratch allocation.
        if max == 0 {
            return true;
        }
        let Some(len) = crate::indirect::validate_layout((kind, stride, max), 0, None) else {
            why("invalid indirect layout");
            profile.add(PrepCounter::IndirectRejectedSource, 1);
            return false;
        };
        let lookup = profile.span(PrepScope::IndirectSourceLookup);
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            profile.add(PrepCounter::IndirectRejectedSource, 1);
            return false;
        };
        let Some(source_offset) = crate::indirect::source_offset(&args, arguments, len) else {
            why("invalid native argument range");
            profile.add(PrepCounter::IndirectRejectedSource, 1);
            return false;
        };
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4).and_then(|s| {
                let offset = crate::indirect::source_offset(&s, at, 4)?;
                Some((s, at, offset))
            }) {
                Some(s) => Some(s),
                None => {
                    why("count outside title buffers");
                    profile.add(PrepCounter::IndirectRejectedSource, 1);
                    return false;
                }
            },
            None => None,
        };
        drop(lookup);
        if kind == MESH && p.mesh_raster.is_some() {
            if mesh_test()==1 || !mesh_kept(self.pipeline) { profile.add(PrepCounter::IndirectRejectedMode,1); return false; }
            let native_count=counter.as_ref().map(|(s,_,off)|(&s.buffer,*off));
            if !crate::indirect::execution_fits(&args.buffer,source_offset,(kind,stride,max),native_count) {
                profile.add(PrepCounter::IndirectRejectedSource,1); return false;
            }
            args.refresh(list,arguments,len);
            if let Some((s,at,_))=&counter { s.refresh(list,*at,4); }
            self.window=None; self.discard_batch(PrepCounter::BatchCloseOrder);
            let Some(bounded)=crate::indirect::bound(list,(&args.buffer,source_offset),native_count,(kind,stride,max)) else {
                profile.add(PrepCounter::IndirectRejectedClamp,1);return false;
            };
            self.host_pipeline=0;self.host_roots[1]=0;
            if !self.mesh_raster_indirect(list,p,&bounded,native_count,stride,max) {
                profile.add(PrepCounter::IndirectRejectedBind,1);return false;
            }
            profile.add(PrepCounter::IndirectRecorded,1);
            profile.add(PrepCounter::IndirectRecordedMesh,1);
            profile.add(PrepCounter::IndirectRecordedMaxRecords,u64::from(max));
            DRAWN.fetch_add(1,Ordering::Relaxed);
            return true;
        }
        let acquire = profile.span(PrepScope::IndirectSignatureAcquire);
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            profile.add(PrepCounter::IndirectRejectedSignature, 1);
            return false;
        };
        drop(acquire);
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (SCARLETT_MESH_TEST=skip)");
            profile.add(PrepCounter::IndirectRejectedMode, 1);
            return false;
        }
        // Validate before adding a job to the batched GPU clamp, not only
        // before consuming its output. The native mirror may be smaller
        // than the guest span if the backing allocation has changed.
        let native_count = counter.as_ref().map(|(s, _, offset)| (&s.buffer, *offset));
        if !crate::indirect::execution_fits(
            &args.buffer,
            source_offset,
            (kind, stride, max),
            native_count,
        ) {
            why("native source argument or count span out of bounds");
            tracing::warn!(
                kind,
                stride,
                max,
                arguments,
                "indirect source rejected before batching"
            );
            profile.add(PrepCounter::IndirectRejectedSource, 1);
            return false;
        }
        let Some((bounded, at)) = self.prepare_indirect_arguments(
            list,
            p,
            (kind, stride, max),
            arguments,
            len,
            source_offset,
            &args,
            &counter,
            &why,
        ) else {
            return false;
        };

        let ran = {
            let _bind = profile.span(PrepScope::RecordIndirectBind);
            match kind {
                DRAW | INDEXED => self.prepare_resolved(list, kind == INDEXED, false, p),
                MESH => self.prepare_resolved(list, false, true, p),
                DISPATCH => self.bind(list, p, true),
                _ => false,
            }
        };
        if !ran {
            why("prepare failed");
            profile.add(PrepCounter::IndirectRejectedBind, 1);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(
                format!("indirect kind {kind} max {max} at {arguments:#x}"),
                kind == DISPATCH,
            )
        });
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(
            p.pso.as_raw() as usize,
            &p.name,
            kind,
            max,
            &self.user,
            || {
                Some(crate::host::indirects::Arguments {
                    guest: arguments,
                    count_guest: count,
                    stride,
                    source_shadow: args.id(),
                    source: crate::host::indirects::Location {
                        // SAFETY: the retained source of the clamp, whose span
                        // execution_fits checked before the batch/window choice.
                        buffer_va: unsafe { args.buffer.GetGPUVirtualAddress() },
                        offset: source_offset,
                    },
                    execution: crate::host::indirects::Location {
                        // SAFETY: the exact live scratch resource passed below;
                        // execution_fits has checked its native offset and span.
                        buffer_va: unsafe { bounded.GetGPUVirtualAddress() },
                        offset: at,
                    },
                    count_native: counter.as_ref().map(|(shadow, _, offset)| {
                        crate::host::indirects::Location {
                            // SAFETY: the same retained count buffer passed below.
                            buffer_va: unsafe { shadow.buffer.GetGPUVirtualAddress() },
                            offset: *offset,
                        }
                    }),
                })
            },
        );
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        let native = profile.span(PrepScope::IndirectNativeRecord);
        unsafe {
            list.list.ExecuteIndirect(
                &signature,
                max,
                &bounded,
                at,
                native_count.map(|(buffer, _)| buffer),
                native_count.map_or(0, |(_, offset)| offset),
            )
        };
        drop(native);
        let _finalize = profile.span(PrepScope::IndirectFinalize);
        // A native command was recorded; max is its ceiling, not GPU-admitted work.
        profile.add(PrepCounter::IndirectRecorded, 1);
        profile.add(PrepCounter::IndirectRecordedMaxRecords, u64::from(max));
        match kind {
            DRAW => profile.add(PrepCounter::IndirectRecordedDraw, 1),
            INDEXED => profile.add(PrepCounter::IndirectRecordedIndexed, 1),
            DISPATCH => profile.add(PrepCounter::IndirectRecordedDispatch, 1),
            MESH => profile.add(PrepCounter::IndirectRecordedMesh, 1),
            _ => {}
        }
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        if kind == DISPATCH {
            self.buffers_written(list, p);
        } else {
            self.drew(Some(p));
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        // The final gather is dispatched this way: its light from behind is
        // cleared here too (`crate::ambient`; the stand-in's own passes follow
        // direct dispatches only, as before).
        let role = p.stages.first().and_then(|s| s.shader.ambient);
        if kind == DISPATCH
            && role == Some(crate::ambient::Role::Gather)
            && crate::ambient::on(crate::ambient::Role::Gather)
            && self.ambient(list, p, crate::ambient::Role::Gather)
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
        true
    }

    /// Prepare bounded arguments on the owning recording thread.
    #[allow(clippy::too_many_arguments)]
    fn prepare_indirect_arguments(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        len: u64,
        source_offset: u64,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        counter: &Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
        why: &impl Fn(&str),
    ) -> Option<(ID3D12Resource, u64)> {
        const DISPATCH: u32 = 2;
        let profile = crate::prep_profile::counters();
        let count = counter.as_ref().map(|(_, at, _)| *at);
        let count_arg = counter.as_ref().map(|(s, _, offset)| (&s.buffer, *offset));
        let _setup = profile.span(PrepScope::RecordIndirectSetup);
        // Arguments written since the open batch or window was clamped, or
        // read in place: clamped alone, right before they run (`in_order`).
        self.check_batch_recording(list);
        let ordered = in_order();
        let in_place =
            ordered && (args.in_place() || counter.as_ref().is_some_and(|(s, _, _)| s.in_place()));
        let (alone, written) = if in_place {
            (true, false) // in_order_note counts alone without a history lookup.
        } else {
            let oldest = if ordered {
                self.batch
                    .as_ref()
                    .map(|b| b.opened)
                    .into_iter()
                    .chain(self.window.as_ref().map(|w| w.opened))
                    .min()
            } else {
                None
            };
            match oldest {
                Some(mark) => list.indirect_shader_write_status(arguments, len, mark),
                None => (false, list.shader_written_since(arguments, len, 0)),
            }
        };
        if alone {
            profile.add(PrepCounter::IndirectAlone, 1);
            self.discard_batch(PrepCounter::BatchCloseOrder);
            self.window = None;
            IN_ORDER_ALONE.fetch_add(1, Ordering::Relaxed);
        }
        in_order_note(alone, || written);
        // One record without a count: clamped in a batch (`batches`).
        let batch = if !alone
            && batches() > 0
            && max == 1
            && count.is_none()
            && stride <= crate::indirect::batch::SLOT
        {
            {
                let _refresh = profile.span(PrepScope::RecordIndirectRefresh);
                args.refresh(list, arguments, len);
            }
            self.batched(list, args, source_offset, kind)
        } else {
            None
        };
        if batch.is_some() {
            self.window = None;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = source_offset;
        let windowed = windows()
            && !alone
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = if batch.is_some() {
            None
        } else {
            self.window
                .as_ref()
                .filter(|w| same(w) && offset >= w.base)
                .filter(|w| {
                    (offset - w.base) % u64::from(w.step) == 0
                        && (offset - w.base) / u64::from(w.step) < u64::from(w.records)
                })
                .map(|w| (w.scratch.clone(), offset - w.base))
        };
        if batch.is_some() {
            profile.add(PrepCounter::IndirectBatchSelected, 1);
        } else if hit.is_some() {
            profile.add(PrepCounter::IndirectWindowSelected, 1);
        }
        let (bounded, at) = match batch.or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (
                                step as u32,
                                (if w.records == 1 { 16 } else { w.records * 2 })
                                    .min(fit)
                                    .max(1),
                            )
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                // Speculative look-ahead must also fit the exact allocation
                // selected at entry, not just its guest window. A bad ahead
                // extent falls back to the original validated record(s).
                let ahead_bytes = u64::from(step) * u64::from(records);
                let (step, records, refresh_bytes) =
                    if crate::indirect::source_offset(args, arguments, ahead_bytes.max(len))
                        == Some(offset)
                    {
                        (step, records, ahead_bytes.max(len))
                    } else {
                        (stride, max, len)
                    };
                {
                    let _refresh = profile.span(PrepScope::RecordIndirectRefresh);
                    args.refresh(list, arguments, refresh_bytes);
                    if let Some((s, at, _)) = counter {
                        s.refresh(list, *at, 4);
                    }
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let opened = list.shader_write_mark();
                let bounded = if windowed && records > 1 {
                    profile.add(PrepCounter::IndirectAheadSelected, 1);
                    crate::indirect::bound_ahead(
                        list,
                        (&args.buffer, offset),
                        (kind, step, records),
                    )
                } else {
                    profile.add(PrepCounter::IndirectBoundSelected, 1);
                    crate::indirect::bound(
                        list,
                        (&args.buffer, offset),
                        count_arg,
                        (kind, step, records),
                    )
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    profile.add(PrepCounter::IndirectRejectedClamp, 1);
                    return None;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                    opened,
                });
                (bounded, 0)
            }
        };
        if !crate::indirect::execution_fits(&bounded, at, (kind, stride, max), count_arg) {
            self.window = None;
            self.discard_batch(PrepCounter::BatchCloseOutput);
            tracing::warn!(
                kind,
                stride,
                max,
                at,
                arguments,
                "ExecuteIndirect rejected: native argument or count buffer out of bounds"
            );
            why("native argument or count span out of bounds");
            profile.add(PrepCounter::IndirectRejectedOutput, 1);
            return None;
        }
        Some((bounded, at))
    }
}
