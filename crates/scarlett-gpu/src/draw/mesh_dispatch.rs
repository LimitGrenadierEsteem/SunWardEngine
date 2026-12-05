//! mesh dispatch for State.
use super::*;

impl State {
    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        if mesh_test() != 1 && mesh_kept(self.pipeline) {
            if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) && p.mesh_raster.is_some() {
                if self.mesh_raster_direct(list,p,x) { DRAWN.fetch_add(1,Ordering::Relaxed); }
                else { count_drop(DropReason::Binding); #[cfg(feature="diagnostics")] dropped(self.pipeline); }
                return;
            }
        }
        let result = if mesh_test() == 1 || !mesh_kept(self.pipeline) {
            Err(DropReason::MeshPolicy)
        } else {
            self.prepare_reason(list, false, true)
        }
        .and_then(|()| match list.list.cast::<ID3D12GraphicsCommandList6>() {
            Ok(l6) => {
                #[cfg(feature = "diagnostics")]
                list.note_op(|| self.op_text(format!("mesh {x}"), false));
                self.mesh_scissor(list, true);
                #[cfg(feature = "diagnostics")]
                if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) {
                    list.ran_indirect(
                        p.pso.as_raw() as usize,
                        &p.name,
                        crate::host::indirects::DIRECT,
                        x,
                        &self.user,
                        || None,
                    );
                }
                // (The host takes 65,535 groups in a dimension: more is
                // undefined there.)
                if x > 65_535 {
                    once!(x, "a mesh dispatch of more groups than the host takes: cut");
                }
                // SAFETY: an open list with everything set.
                unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
                self.drew(crate::pipeline::host_pipeline(self.pipeline as This));
                self.mesh_scissor(list, false);
                DRAWN.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(_) => Err(DropReason::MeshInterface),
        });
        if let Err(reason) = result {
            count_drop(reason);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    pub(super) fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> =
                    census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by(|a, b| b.1.cmp(&a.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self
                .scissors
                .first()
                .map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    pub(super) fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    pub(super) fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        if let Some(view) = host.mirror(index, handle, true) {
            readable(list, u.kind, &view);
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
            } else {
                host.slot_tabled(index);
            }
        }
    }
}
