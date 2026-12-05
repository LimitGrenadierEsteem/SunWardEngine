//! draw lifecycle for State.
use super::*;

impl State {
    pub(super) fn check_batch_recording(&mut self, list: &HostList) {
        if self
            .batch
            .as_ref()
            .is_some_and(|b| b.recording != list.recording_id())
        {
            self.discard_batch(PrepCounter::BatchCloseList);
        }
    }

    /// Count only real invalidations, not attempts to clear an empty slot.
    pub(super) fn discard_batch(&mut self, reason: PrepCounter) {
        if let Some(batch) = self.batch.take() {
            let profile = crate::prep_profile::counters();
            profile.add(reason, 1);
            profile.add(PrepCounter::BatchClosedCount, 1);
            profile.add(
                PrepCounter::BatchClosedUniqueJobs,
                u64::from(batch.table.len()),
            );
            if batch.table.len() == 0 {
                profile.add(PrepCounter::BatchCloseEmpty, 1);
            }
        }
    }

    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    pub(super) fn buffers_written(&mut self, list: &HostList, p: &HostPipeline) {
        // Only a translated, nonempty, read-only compute pipeline with no
        // special replacement pass can preserve an earlier clamp. Even then
        // reject any declared writes after its snapshot or a different list.
        if hazard_reuse()
            && in_order()
            && batches() == 1
            && self.batch.as_ref().is_some_and(|b| {
                b.recording == list.recording_id() && b.opened == list.shader_write_mark()
            })
            && !p.stages.is_empty()
            && p.stages.iter().all(|s| {
                !s.translated().stores
                    && s.shader.ambient.is_none()
                    && s.root_uavs.is_empty()
                    && s.translated()
                        .used
                        .iter()
                        .all(|u| u.kind != ResourceType::Uav)
            })
            && !crate::pipeline::is_builder(self.pipeline as This)
        {
            crate::prep_profile::counters().add(PrepCounter::BatchPreservedReadOnly, 1);
            return;
        }
        if batches() == 2 {
            if let Some(batch) = &mut self.batch {
                batch.wrote = true;
            }
        } else {
            self.discard_batch(PrepCounter::BatchCloseDispatch);
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    pub(super) fn drew(&mut self, p: Option<&HostPipeline>) {
        if self.batch.is_some()
            && p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores))
        {
            self.discard_batch(PrepCounter::BatchCloseDrawStore);
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.window = None;
        self.discard_batch(PrepCounter::BatchCloseCopy);
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.discard_batch(PrepCounter::BatchCloseSync);
        }
    }

    /// Where the clamped record of `kind` at `arguments` of the copy `args`
    /// is, from the open batch or a new one ([`batches`]). `None` if it
    /// cannot be clamped in one.
    pub(super) fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        offset: u64,
        kind: u32,
    ) -> Option<(ID3D12Resource, u64)> {
        let profile = crate::prep_profile::counters();
        const DISPATCH: u32 = 2;
        // Another host list, or this one after its reset ([`windows`]).
        self.check_batch_recording(list);
        // A draw after dispatches waits for them.
        if kind != DISPATCH {
            self.synced();
        }
        let id = args.id();
        remember_argument_copy(args);
        use crate::indirect::batch::{PlaceMiss, Table};
        if let Some(b) = &mut self.batch {
            let placement = {
                let _phase = profile.span(PrepScope::IndirectBatchPlace);
                b.table.place_checked(id, offset, kind)
            };
            let reason = match placement {
                Ok(at) => {
                    profile.add(PrepCounter::IndirectBatchHits, 1);
                    profile.add(PrepCounter::IndirectBatchJobs, 1);
                    return Some((b.scratch.clone(), at));
                }
                Err(PlaceMiss::Source) => PrepCounter::BatchCloseSourceMiss,
                Err(PlaceMiss::Full) => PrepCounter::BatchCloseFull,
                Err(PlaceMiss::Layout) => {
                    self.discard_batch(PrepCounter::BatchCloseLayout);
                    profile.add(PrepCounter::BatchLayoutFallback, 1);
                    return None;
                }
            };
            self.discard_batch(reason);
        } else {
            if !Table::layout_fits(offset, kind) {
                profile.add(PrepCounter::BatchLayoutFallback, 1);
                return None;
            }
            profile.add(PrepCounter::BatchOpenNoPrior, 1);
        }
        let opened = list.shader_write_mark();
        let recent = argument_copies(args);
        let (mut table, scratch) =
            crate::indirect::open_batch(list, (id, &args.buffer), recent.iter().flatten())?;
        profile.add(PrepCounter::IndirectBatchOpened, 1);
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        let at = {
            let _phase = profile.span(PrepScope::IndirectBatchPlace);
            table.place_checked(id, offset, kind).ok()?
        };
        profile.add(PrepCounter::IndirectBatchJobs, 1);
        self.batch = Some(Batch {
            recording: list.recording_id(),
            table,
            scratch: scratch.clone(),
            wrote: false,
            opened,
        });
        Some((scratch, at))
    }
}
