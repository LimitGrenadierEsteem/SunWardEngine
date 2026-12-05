//! pipeline binding for State.
use super::*;
mod heaps;
mod root_views;
mod stage;

impl State {
    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let l = &list.list;
        let profile = crate::prep_profile::counters();
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        self.bind_heaps(list, p);
        // Raw CPU descriptor copies must be observed before any texture pass,
        // table preparation, or immutable mapping capture in this recording.
        // The helper releases its full-round sync lock before uploads can
        // recursively submit internal command lists.
        if !p.binding.guest_mapping_params.is_empty() {
            self.sync_guest_records();
        }
        // Textures picked by index, after their latest records are visible.
        {
            let _detail = profile.span(PrepScope::BindEarlyTextures);
            let _phase = crate::slow_profile::scope("binding", "bind::early_textures", 0, "none");
            self.early_textures(list, p, compute);
        }
        let pipeline_phase = profile.span(PrepScope::BindPipelineState);
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let root = p.root.signature.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root.signature);
                } else {
                    l.SetGraphicsRootSignature(&p.root.signature);
                }
            }
            self.host_roots[usize::from(compute)] = root;
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root.signature);
        }
        // `SCARLETT_GPU_PROFILE`: a stamp where the pipeline changes.
        crate::gpuprof::draw(l, &p.pso, || crate::gpuprof::name(p));
        #[cfg(feature = "diagnostics")]
        if crate::skinlog::readers_on() {
            self.skin_readers(p, compute);
        }
        drop(pipeline_phase);
        // Every stage of this draw must observe the same completed mapping
        // epoch. Later stages can still materialize or replace descriptors.
        for stage in &p.stages {
            if !self.bind_stage(list, stage, compute) {
                return false;
            }
        }
        if !p.binding.guest_mapping_params.is_empty() {
            let _detail = profile.span(PrepScope::BindRootViews);
            // Buffer views are materialized even when no stage requests the
            // stride root. Virtual heaps complete this work synchronously.
            if self.heap_buffers(list).is_none() {
                crate::descriptor::pressure_drop(compute);
                once!("guest descriptor preparation unavailable; bindless draw dropped");
                return false;
            }
            let mapping = self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .map(|&h| crate::descriptor::heap(h as This))
                .find(|heap| !heap.samplers())
                .and_then(|heap| {
                    let host = heap.host()?;
                    host.retry_failed_guests(heap, list);
                    host.guest_mapping()
                });
            let Some(mapping) = mapping else {
                crate::descriptor::pressure_drop(compute);
                once!("guest descriptor mapping unavailable; bindless draw dropped");
                return false;
            };
            list.keep_guest_mapping(&mapping);
            for &param in &p.binding.guest_mapping_params {
                // SAFETY: all stages bind the same immutable bounded map,
                // retained with its native descriptors through list reset.
                unsafe {
                    if compute {
                        l.SetComputeRootShaderResourceView(param, mapping.gpu);
                    } else {
                        l.SetGraphicsRootShaderResourceView(param, mapping.gpu);
                    }
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }
}
