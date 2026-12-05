//! dispatch for State.
use super::*;

mod ambient;
#[cfg(feature = "diagnostics")]
mod diagnostics;
mod logging;
#[cfg(feature = "diagnostics")]
mod trace;

impl State {
    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            count_drop(DropReason::Policy);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        let builder = crate::pipeline::is_builder(self.pipeline as This);
        if builder && !crate::pipeline::builder_runs() {
            count_drop(DropReason::BuilderDisabled);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why(
                    "a stage of the ray-tracing structure builder, which is off".to_owned(),
                );
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            count_drop(DropReason::PipelineUnavailable);
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        if crate::pipeline::bvh_input_skipped(self.pipeline as This) {
            BVH_INPUT_SKIPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        #[cfg(feature = "diagnostics")]
        if crate::skinlog::skip(|| {
            p.stages
                .first()
                .map(|s| s.shader.hash.clone())
                .unwrap_or_default()
        }) {
            count_drop(DropReason::Policy);
            return;
        }
        if !self.bind(list, p, true) {
            count_drop(DropReason::Binding);
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if builder {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }

        logging::note(p, [x, y, z], flags, builder);
        #[cfg(feature = "diagnostics")]
        if builder {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !builder {
                once!(
                    pipeline = p.name,
                    "a dispatch counted in threads that is not the structure builder's"
                );
            }
            if let Some((param, word)) =
                compute_word(p, scarlett_shader::emit::USER_DISPATCH_THREADS_X)
            {
                // SAFETY: an open list; the root signature has the word.
                unsafe {
                    list.list
                        .SetComputeRoot32BitConstant(param, threads[0], word)
                };
            }
        }
        #[cfg(feature = "diagnostics")]
        if crate::skinlog::on() {
            self.skin_note(list, p, [x, y, z]);
        }
        #[cfg(feature = "diagnostics")]
        let dispatch_trace = trace::begin(self, list, p, [x, y, z], flags);
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        #[cfg(feature = "diagnostics")]
        dispatch_trace.end(list, [x, y, z], flags);
        self.buffers_written(list, p);
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on(role)
            && self.ambient(list, p, role)
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
    }

    /// A mesh draw under `SCARLETT_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    pub(super) fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT {
                left: 0,
                top: 0,
                right: 1,
                bottom: 1,
            };
            let n = self.scissors.len().max(1);
            // The native D3D12 limit is 16. Preserve the previous behavior
            // for any out-of-contract guest count without a stack overflow.
            if n <= 16 {
                crate::draw::scissors(list, &[one; 16][..n]);
            } else {
                crate::draw::scissors(list, &vec![one; n]);
            }
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }
}
