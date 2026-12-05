//! native factory for HostPipeline.
use super::*;

fn resolve_shader(shader: &Shader) -> Result<&Translated, Refusal> {
    shader.translated().ok_or_else(|| {
        quiet(format!(
            "{} {} does not translate",
            shader.stage, shader.hash
        ))
    })
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<HostPipeline> {
        match Self::make(shaders, g) {
            Ok(p) => Some(p),
            Err(r) => {
                note_refusal(r, shaders, g);
                None
            }
        }
    }

    pub(super) fn make(
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
    ) -> Result<HostPipeline, Refusal> {
        if let Some(ms) = shaders.iter().find(|s| s.stage == "mesh") {
            if super::super::use_mesh_raster() {
                let t = resolve_shader(ms)?;
                let m = t.mesh_expansion.as_ref().ok_or_else(|| quiet("mesh expansion unavailable"))?;
                let g = g.ok_or_else(|| quiet("mesh graphics state unavailable"))?;
                let expansion = Self::make_inner(&[ms.clone()], None, true)?;
                let mut raster_shaders = vec![m.vertex.clone()];
                raster_shaders.extend(shaders.iter().filter(|s| s.stage=="pixel").cloned());
                let mut raster = Self::make_inner(&raster_shaders, Some(&g.mesh_raster_state()), false)?;
                let uav_param = expansion.stages[0].root_uavs.iter().find(|(s,_)| *s==scarlett_shader::emit::MESH_EXPANSION_UAV).map(|(_,p)|*p).ok_or_else(||quiet("missing private mesh UAV"))?;
                let srv_param = raster.stages[0].root_srvs.iter().find(|(s,_)| *s==scarlett_shader::emit::MESH_RASTER_SRV).map(|(_,p)|*p).ok_or_else(||quiet("missing private mesh SRV"))?;
                let group_word = expansion.stages[0].user_data.and_then(|(param,_)| t.host.user_data.iter().find(|u| u.root==scarlett_shader::RootType::Other(scarlett_shader::emit::USER_MESH_GROUP_BASE)).map(|u|(param,u.index)));
                raster.mesh = true;
                raster.name = format!("mesh-raster {shaders:?}");
                raster.mesh_raster = Some(Box::new(MeshRasterPipeline { expansion, layout:m.layout.clone(),uav_param,srv_param,group_word }));
                tracing::info!(?shaders, "PC mesh raster pipeline ready");
                return Ok(raster);
            }
        }
        Self::make_inner(shaders,g,false)
    }

    fn make_inner(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, mesh_compute: bool) -> Result<HostPipeline, Refusal> {
        let _profile = crate::slow_profile::scope(
            "pipeline",
            "HostPipeline::make",
            shaders.len() as u64,
            "shaders",
        );
        // For the report when the host device is removed: what this thread
        // has in the library from here on.
        {
            let _profile = crate::slow_profile::scope(
                "pipeline_stage",
                "diagnostic_label",
                shaders.len() as u64,
                "shaders",
            );
            super::super::library::label(format!("{shaders:?}"));
        }
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" || (mesh_compute && cs.stage == "mesh") => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return Err(quiet(
                "only vertex, mesh, pixel and compute stages are translated",
            ));
        }
        let mesh = if mesh_compute { None } else { find("mesh") };
        // Native compute uses one stage; graphics/mesh uses at most two.
        // Keep both the stage plan and resolved references on the stack.
        let (first, second) = if let Some(cs) = compute {
            ((cs, D3D12_SHADER_VISIBILITY_ALL), None)
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX),
                (None, None) => return Err(quiet("no vertex or mesh shader")),
            };
            (
                first,
                find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL)),
            )
        };
        let stage_storage = [first, second.unwrap_or(first)];
        let stages = &stage_storage[..1 + usize::from(second.is_some())];
        if mesh.is_some()
            && !host()
                .ok_or_else(|| quiet("no host D3D12 device"))?
                .mesh_shaders()
        {
            return Err(quiet(
                "the host GPU has no mesh shaders (or no shader model 6.6)",
            ));
        }
        let resolved_storage = {
            let _profile = crate::slow_profile::scope(
                "pipeline_stage",
                "shader_translation_resolve",
                stages.len() as u64,
                "shaders",
            );
            let first = resolve_shader(stages[0].0)?;
            let second = match stages.get(1) {
                Some((shader, _)) => resolve_shader(shader)?,
                None => first,
            };
            [first, second]
        };
        let resolved = &resolved_storage[..stages.len()];
        let host = host().ok_or_else(|| quiet("no host D3D12 device"))?;

        let aniso_point_mip_supported = host.capabilities().aniso_point_mip;

        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::with_capacity(16);
        // One contiguous allocation, with a proven upper bound. Never grow
        // this Vec after publishing pointers into it to root parameters.
        let range_capacity: usize = resolved
            .iter()
            .map(|t| t.host.root_srvs.len() + t.host.root_uavs.len())
            .sum();
        let mut ranges: Vec<D3D12_DESCRIPTOR_RANGE1> = Vec::with_capacity(range_capacity);
        let mut samplers = Vec::new();
        let mut bound = Vec::with_capacity(stages.len());
        let layout_profile = crate::slow_profile::scope(
            "pipeline_stage",
            "root_layout_build",
            stages.len() as u64,
            "shaders",
        );
        for (&(shader, visibility), translated) in stages.iter().zip(resolved) {
            let t = &translated.host;
            let mut stage = Stage {
                shader: shader.clone(),
                user_data: None,
                root_cbvs: Vec::new(),
                root_srvs: Vec::new(),
                root_uavs: Vec::new(),
                view_biases: ViewBiases::from_slots(t.user_data.iter().filter_map(|u| {
                    (u.root
                        == scarlett_shader::RootType::Other(scarlett_shader::emit::USER_VIEW_BIAS))
                    .then_some(u.slot)
                })),
            };
            let dwords = t.user_data_dwords();
            if dwords > 0 {
                stage.user_data = Some((params.len() as u32, dwords));
                params.push(D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Constants: D3D12_ROOT_CONSTANTS {
                            ShaderRegister: 0,
                            RegisterSpace: USER_DATA_SPACE,
                            Num32BitValues: dwords,
                        },
                    },
                    ShaderVisibility: visibility,
                });
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    // Ours, not the title's, stay root descriptors: the
                    // table of strides, the directory of title memory by
                    // address and its fault notes.
                    let ours = if uav {
                        slot == scarlett_shader::emit::SLOT_FAULTS || (mesh_compute && slot == scarlett_shader::emit::MESH_EXPANSION_UAV)
                    } else {
                        slot == scarlett_shader::emit::SLOT_STRIDES
                            || slot == scarlett_shader::emit::SLOT_TABLE_STRIDES
                            || slot == scarlett_shader::emit::SLOT_MEMORY
                            || slot == scarlett_shader::emit::GUEST_VIEW_MAPPING_SLOT
                            || (translated.private_mesh_raster && slot == scarlett_shader::emit::MESH_RASTER_SRV)
                    };
                    if (uav || kind == D3D12_ROOT_PARAMETER_TYPE_SRV)
                        && !ours
                        && bounded_root_srvs()
                    {
                        // A one-view table: the view's size bounds the
                        // reads (and a root UAV's writes), which a root
                        // descriptor leaves unbounded.
                        // (Our own table of strides stays a descriptor.)
                        assert!(
                            ranges.len() < ranges.capacity(),
                            "root range pointer stability"
                        );
                        ranges.push(D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            },
                            NumDescriptors: 1,
                            BaseShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE,
                            OffsetInDescriptorsFromTableStart: 0,
                        });
                        let range = ranges.as_ptr().wrapping_add(ranges.len() - 1);
                        out.push((slot, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    NumDescriptorRanges: 1,
                                    pDescriptorRanges: range,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                        continue;
                    }
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter_for_host(aniso_point_mip_supported) as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        drop(layout_profile);
        let binding = BindingPlan::from_stages(&bound);
        // SAFETY: all tables point to live ranges and each union arm matches its tag.
        let root_result = {
            let _profile = crate::slow_profile::scope(
                "pipeline_stage",
                "root_cache_resolve",
                params.len() as u64,
                "parameters",
            );
            unsafe { shared_root_signature(&host.device, &params, &samplers, compute.is_some()) }
        };
        let root = match root_result {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature refused");
                return Err(told(format!("host root signature refused: {e}")));
            }
        };
        let root_blob = root.blob.as_slice();
        // Hash translated shader bytes directly, without temporary DXIL vectors.
        let shader_bytes =
            |i: usize| -> &[u8] { resolved.get(i).copied().map_or(&[], |t| &t.host.dxil[..]) };
        let code = |i: usize| {
            resolved
                .get(i)
                .copied()
                .map_or(D3D12_SHADER_BYTECODE::default(), |t| {
                    D3D12_SHADER_BYTECODE {
                        pShaderBytecode: t.host.dxil.as_ptr().cast(),
                        BytecodeLength: t.host.dxil.len(),
                    }
                })
        };
        if compute.is_some() {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root.signature) },
                CS: code(0),
                ..Default::default()
            };
            let made = super::super::library::compute_pipeline(
                &host.device,
                &root_blob,
                shader_bytes(0),
                // SAFETY: the description points at live data.
                |library, name| unsafe { library.LoadComputePipeline(name, &desc) },
                // SAFETY: as above.
                || {
                    let _profile = crate::slow_profile::scope(
                        "driver",
                        "CreateComputePipelineState",
                        0,
                        "none",
                    );
                    unsafe { host.device.CreateComputePipelineState(&desc) }.inspect_err(|e| {
                        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
                        let mut memory: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
                        memory.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
                        let valid = unsafe { GlobalMemoryStatusEx(&mut memory) } != 0;
                        tracing::warn!(hresult = e.code().0 as u32, dxil_bytes = shader_bytes(0).len(),
                            root_bytes = root_blob.len(), memory_valid = valid,
                            physical_free_mib = memory.ullAvailPhys >> 20,
                            commit_free_mib = memory.ullAvailPageFile >> 20,
                            ?shaders, "direct compute PSO creation failed");
                    })
                },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                    host.log_messages();
                    return Err(told(format!("host pipeline refused: {e}")));
                }
            };
            tracing::info!(?shaders, "host pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Ok(HostPipeline {
                compute: true,
                mesh: false,
                mesh_raster: None,
                pso,
                root: super::root_cache::finish_root(root),
                stages: bound,
                binding,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
            });
        }
        let Some(g) = g else {
            return Err(quiet("graphics state not kept (plain description)"));
        };
        let depth_bounds = if g.depth_bounds {
            if host.depth_bounds() {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "a pipeline enables the depth bounds test, which the host GPU does not support: its draws pass at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        let state = {
            let _profile =
                crate::slow_profile::scope("pipeline_stage", "graphics_state_key", 0, "none");
            g.key_text()
        };
        if mesh.is_some() {
            // "triangles": the stream names its topology since it did not
            // load from the library without one (see `mesh_pipeline`); a
            // new name keeps such entries, stored before, from being
            // looked up again.
            let pso = match super::super::library::graphics_flight(
                &host.device,
                || {
                    super::graphics_identity::graphics_identity(
                        g,
                        root_blob,
                        &[shader_bytes(0), shader_bytes(1)],
                        true,
                        depth_bounds,
                    )
                },
                || {
                    let name = super::super::library::name(
                        "mesh triangles",
                        root_blob,
                        &[shader_bytes(0), shader_bytes(1)],
                        &state,
                    );
                    mesh_pipeline(
                        &host.device,
                        &root.signature,
                        code(0),
                        code(1),
                        g,
                        depth_bounds,
                        &name,
                    )
                },
            ) {
                Ok(pso) => pso,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline refused");
                    host.log_messages();
                    return Err(told(format!("host mesh pipeline refused: {e}")));
                }
            };
            tracing::info!(?shaders, "host mesh pipeline");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Ok(HostPipeline {
                compute: false,
                mesh: true,
                mesh_raster: None,
                pso,
                root: super::root_cache::finish_root(root),
                stages: bound,
                binding,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        let mandatory_gs = if let Some(ps)=resolved.get(1).filter(|_| !scarlett_shader::emit::host_barycentrics()) {
            scarlett_shader::emit::barycentric_bridge(&resolved[0].host.dxil,&ps.host.dxil)
                .map_err(|e|quiet(e.to_string()))?
        }else{None};
        let barycentric=mandatory_gs.is_some();
        if barycentric && g.topology!=D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE {
            return Err(quiet("software barycentrics require conventional triangles"));
        }
        if let Some(gs)=mandatory_gs{
            rect_gs=Some(gs);
        }else if g.topology.0 == RECTANGLES {
            let ps = resolved.get(1).copied();
            let vs = &resolved[0].host.dxil;
            let _profile = crate::slow_profile::scope(
                "pipeline_stage",
                "rectangle_geometry_shader",
                vs.len() as u64,
                "bytes",
            );
            match scarlett_shader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "no rectangle geometry stage"),
            }
        }
        let mut desc = {
            let _profile =
                crate::slow_profile::scope("pipeline_stage", "graphics_description", 0, "none");
            g.host_desc(&root.signature, code(0), code(1))
        };
        if let Some(gs) = &rect_gs {
            desc.GS = D3D12_SHADER_BYTECODE {
                pShaderBytecode: gs.as_ptr().cast(),
                BytecodeLength: gs.len(),
            };
        }
        // A pipeline with the geometry stage has a name of its own in the
        // library; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::super::library::name(
                if barycentric{"graphics barycentrics"}else{"graphics rectangles"},
                &root_blob,
                &[shader_bytes(0), shader_bytes(1), &gs[..]],
                &state,
            ),
            None => super::super::library::name(
                "graphics",
                &root_blob,
                &[shader_bytes(0), shader_bytes(1)],
                &state,
            ),
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, gs: Option<&Vec<u8>>| {
            let code = [
                shader_bytes(0),
                shader_bytes(1),
                gs.map_or(&[][..], Vec::as_slice),
            ];
            let stages = if gs.is_some() { &code[..] } else { &code[..2] };
            let digest = || {
                super::graphics_identity::graphics_identity(
                    g,
                    root_blob,
                    stages,
                    false,
                    depth_bounds,
                )
            };
            super::super::library::graphics_flight(&host.device, digest, || {
                // Only the flight leader needs the legacy disk-cache key.
                let name = name(gs);
                if depth_bounds {
                    return graphics_depth_bounds_pipeline(
                        &host.device,
                        &root.signature,
                        desc,
                        g.depth1(),
                        &name,
                    );
                }
                super::super::library::pipeline(
                    &name,
                    // SAFETY: the description points at live data.
                    |library, name| unsafe { library.LoadGraphicsPipeline(name, desc) },
                    // SAFETY: as above.
                    || {
                        let _profile = crate::slow_profile::scope(
                            "driver",
                            "CreateGraphicsPipelineState",
                            0,
                            "none",
                        );
                        unsafe { host.device.CreateGraphicsPipelineState(desc) }
                    },
                )
            })
        };
        let mut made = make(&desc, rect_gs.as_ref());
        if made.is_err() && rect_gs.is_some() && !barycentric {
            // The host refused the geometry stage: once more without it.
            tracing::warn!(
                ?shaders,
                "host pipeline refused with the rectangle geometry stage"
            );
            host.log_messages();
            desc.GS = D3D12_SHADER_BYTECODE::default();
            rect_gs = None;
            made = make(&desc, None);
        }
        let pso = match made {
            Ok(pso) => pso,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline refused");
                host.log_messages();
                return Err(told(format!("host pipeline refused: {e}")));
            }
        };
        tracing::info!(?shaders, "host pipeline");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::debug!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host graphics state"
        );
        Ok(HostPipeline {
            compute: false,
            mesh: false,
            mesh_raster: None,
            pso,
            root: super::root_cache::finish_root(root),
            stages: bound,
            binding,
            name: format!("{shaders:?}"),
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some() && !barycentric,
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0,
                        f.StencilDepthFailOp.0,
                        f.StencilPassOp.0,
                        f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
        })
    }
}
