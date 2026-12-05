//! Per-stage table, constant and root-view binding.
use super::*;
impl State {
    pub(super) fn bind_stage(
        &mut self,
        list: &HostList,
        stage: &crate::pipeline::host::Stage,
        compute: bool,
    ) -> bool {
        let l = &list.list;
        let profile = crate::prep_profile::counters();
        let t = stage.translated();
        STORES.set(t.stores);
        if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
            crate::picked::runs_in(list);
        }
        let made = {
            let _detail = profile.span(PrepScope::BindShaderTables);
            let _phase = crate::slow_profile::scope(
                "binding",
                "bind::tables",
                t.tables.groups.len() as u64,
                "groups",
            );
            if t.tables.groups.is_empty() && t.tables.direct.is_empty() {
                Few::default()
            } else {
                self.tables(list, &t.tables, compute)
            }
        };
        STORES.set(true);
        if made.iter().any(|m| m.1 == u32::MAX) {
            crate::descriptor::pressure_drop(compute);
            once!(compute, "draw rejected during descriptor table preparation; see binding reason");
            return false;
        }
        if stage.shader.ambient.is_some() {
            self.ambient_tables.clear();
            self.ambient_tables.extend(made.iter().copied());
        }
        // What the shader stores through root views and raw addresses is
        // copied back into title memory afterwards.
        let writes = (t.stores || !write_skip())
            && !crate::pipeline::builder_quarantined(self.pipeline as This);
        // Title memory by address: what the shader finds it by.
        let memory = if t
            .host
            .root_srvs
            .contains(&scarlett_shader::emit::SLOT_MEMORY)
        {
            // Only through a store by address: what it stores through
            // views is declared with them.
            let use_ = if crate::pipeline::is_builder(self.pipeline as This)
                || writes && t.stores_by_address
            {
                crate::memory::Use::Builds { back: writes }
            } else {
                crate::memory::Use::Reads
            };
            let _phase = crate::slow_profile::scope("binding", "bind::memory_ready", 0, "none");
            let Some(ready) = self.memory_ready(list, &t, compute, use_) else {
                once!(
                    "a shader that reads title memory by address without a view heap to hold its views: the draw is dropped"
                );
                return false;
            };
            Some(ready)
        } else {
            None
        };
        let mut root_extents = [RootExtent::default(); 256];
        let root_views = profile.span(PrepScope::BindRootViews);
        for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
            for &(slot, param) in views {
                if srv && t.private_mesh_raster && slot == scarlett_shader::emit::MESH_RASTER_SRV { continue; }
                if srv && slot == scarlett_shader::emit::GUEST_VIEW_MAPPING_SLOT {
                    continue;
                }
                if srv && slot == scarlett_shader::emit::SLOT_MEMORY {
                    // Ours: the directory of title memory by address.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the directory lives as
                        // long as the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootShaderResourceView(param, m.directory);
                            } else {
                                l.SetGraphicsRootShaderResourceView(param, m.directory);
                            }
                        }
                    }
                    continue;
                }
                if srv && slot == scarlett_shader::emit::SLOT_STRIDES {
                    // Ours, not the title's: the shader picks buffers
                    // from the view heap by an index it computes.
                    let _phase =
                        crate::slow_profile::scope("binding", "bind::heap_buffers", 0, "none");
                    match self.heap_buffers(list) {
                        // SAFETY: an open list; the table lives as long
                        // as the heap the list holds.
                        Some(gpu) => unsafe {
                            if compute {
                                l.SetComputeRootShaderResourceView(param, gpu);
                            } else {
                                l.SetGraphicsRootShaderResourceView(param, gpu);
                            }
                        },
                        None => {
                            once!("a shader picks buffers from a view heap that is not set");
                            return false;
                        }
                    }
                    continue;
                }
                if srv && slot == scarlett_shader::emit::SLOT_TABLE_STRIDES {
                    // Ours: the shader inspects typed view kinds for its
                    // descriptor tables only (already mirrored by `tables`),
                    // so bind the strides buffer without sweeping the heap.
                    match self.heap_strides(list) {
                        // SAFETY: an open list; the table lives as long
                        // as the heap the list holds.
                        Some(gpu) => unsafe {
                            if compute {
                                l.SetComputeRootShaderResourceView(param, gpu);
                            } else {
                                l.SetGraphicsRootShaderResourceView(param, gpu);
                            }
                        },
                        None => {
                            once!("a shader inspects table view kinds without a view heap set");
                            return false;
                        }
                    }
                    continue;
                }
                let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                else {
                    once!(slot, "a shader reads a root view the title did not set");
                    // A table left unset is undefined: a null view.
                    if tabled
                        && self
                            .root_srv_table(list, None, param, compute, false)
                            .is_none()
                    {
                        return false;
                    }
                    continue;
                };
                // The shader adds the bytes a raw view begins early by.
                let biased = srv && stage.has_view_bias(slot);
                if tabled {
                    let Some(extent) =
                        self.root_srv_table(list, Some(address), param, compute, biased)
                    else {
                        return false;
                    };
                    root_extents[usize::from(slot)] = extent;
                    continue;
                }
                let Some((gpu, extent)) = root_view(list, address, srv, biased) else {
                    return false;
                };
                root_extents[usize::from(slot)] = extent;
                // SAFETY: an open list; the address is in live memory.
                unsafe {
                    match (compute, srv) {
                        (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                        (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                        (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                        (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                    }
                }
            }
        }
        drop(root_views);
        let _uavs = profile.span(PrepScope::BindRootUavs);
        for &(slot, param) in &stage.root_uavs {
            if t.mesh_expansion.is_some() && slot == scarlett_shader::emit::MESH_EXPANSION_UAV { continue; }
            if slot == scarlett_shader::emit::SLOT_FAULTS {
                // Ours: where shaders note the pages they found empty.
                if let Some(m) = &memory {
                    // SAFETY: an open list; the buffer lives as long as
                    // the process and the list holds it.
                    unsafe {
                        if compute {
                            l.SetComputeRootUnorderedAccessView(param, m.faults);
                        } else {
                            l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                        }
                    }
                }
                continue;
            }
            let address = match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => Some(address),
                _ => {
                    once!(
                        slot,
                        "a shader writes through a root view the title did not set"
                    );
                    None
                }
            };
            let Some(extent) = self.root_uav(list, address, param, compute, writes) else {
                return false;
            };
            root_extents[usize::from(slot)] = extent;
        }
        drop(_uavs);
        if let Some((param, dwords)) = stage.user_data {
            let _detail = profile.span(PrepScope::BindUserConstants);
            // (A root signature holds 64 dwords.)
            let mut room = [0u32; 64];
            let mut more = Vec::new();
            let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                Some(values) => values,
                None => {
                    more.resize(dwords as usize, 0);
                    &mut more
                }
            };
            for u in &t.host.user_data {
                if let RootType::Other(kind) = u.root {
                    values[u.index as usize] = if kind == scarlett_shader::emit::USER_VIEW_BIAS {
                        root_extents[usize::from(u.slot)].word(u.dword)
                    } else {
                        self.host_word(compute, kind, u.slot, u.dword, memory.as_ref())
                    };
                    continue;
                }
                let fresh = if u.root == RootType::Table {
                    made.iter().find(|m| m.0 == u.slot)
                } else {
                    None
                };
                values[u.index as usize] = match fresh {
                    Some(&(_, offset)) => offset,
                    None => self.user_value(compute, u.slot, u.root, u.dword),
                };
            }
            #[cfg(feature = "diagnostics")]
            {
                self.user.clear();
                self.user.extend_from_slice(values);
            }
            // SAFETY: an open list; `values` covers the parameter.
            unsafe {
                if compute {
                    l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                } else {
                    l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                }
            }
        }
        true
    }
}
