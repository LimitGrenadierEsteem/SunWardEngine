use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use super::*;

/// Every pipeline refused for the same reason keeps that reason, for
/// its drop line, not just the first one.
#[test]
fn each_refused_pipeline_keeps_its_reason() {
    let a = vec![super::super::shader("geometry", b"refusal test a")];
    let b = vec![super::super::shader("hull", b"refusal test b")];
    assert!(HostPipeline::new(&a, None).is_none());
    assert!(HostPipeline::new(&b, None).is_none());
    for shaders in [&a, &b] {
        let why = refusal(shaders, None).expect("a refused pipeline has a reason");
        assert!(
            why.contains("only vertex, mesh, pixel and compute"),
            "{why}"
        );
    }
    let c = vec![super::super::shader("domain", b"refusal test c")];
    assert_eq!(refusal(&c, None), None);
}

/// A triangle mesh shader of our own and a pixel shader for it.
const MS: &str = "struct V { float4 p : SV_Position; };
        [outputtopology(\"triangle\")] [numthreads(1, 1, 1)]
        void main(out vertices V v[3], out indices uint3 t[1]) {
            SetMeshOutputCounts(3, 1);
            v[0].p = float4(0, 0, 0, 1);
            v[1].p = float4(1, 0, 0, 1);
            v[2].p = float4(0, 1, 0, 1);
            t[0] = uint3(0, 1, 2);
        }";
const PS: &str = "float4 main() : SV_Target { return 1; }";

/// The PC `dxc.exe` (`SCARLETT_PC_DXC`, else the newest Windows SDK's).
fn dxc() -> Option<PathBuf> {
    let dxc = match std::env::var_os("SCARLETT_PC_DXC") {
        Some(p) => PathBuf::from(p),
        None => {
            scarlett_shader::emit::validator::Validator::default_path()?.with_file_name("dxc.exe")
        }
    };
    dxc.exists().then_some(dxc)
}

fn compile(dxc: &Path, dir: &Path, src: &str, profile: &str) -> Vec<u8> {
    let (hlsl, out) = (
        dir.join(format!("{profile}.hlsl")),
        dir.join(format!("{profile}.dxil")),
    );
    std::fs::write(&hlsl, src).unwrap();
    let status = std::process::Command::new(dxc)
        .args(["-nologo", "-T", profile, "-E", "main", "-Fo"])
        .arg(&out)
        .arg(&hlsl)
        .status()
        .unwrap();
    assert!(status.success(), "dxc failed for {profile}");
    std::fs::read(out).unwrap()
}

fn code(bytes: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: bytes.as_ptr().cast(),
        BytecodeLength: bytes.len(),
    }
}

#[test]
#[ignore = "native graphics/mesh concurrent PSO test; enable SCARLETT_GRAPHICS_SINGLE_FLIGHT=1"]
fn native_graphics_and_mesh_flight() {
    use std::sync::{Barrier, atomic::AtomicUsize};
    use windows::core::Interface;
    let host = host().expect("native D3D12 device");
    let dxc = dxc().expect("DXC required for native PSO test");
    let dir = tempfile::tempdir().unwrap();
    let vs = compile(
        &dxc,
        dir.path(),
        "float4 main(uint id : SV_VertexID) : SV_Position { return float4(id == 1, id == 2, 0, 1); }",
        "vs_6_5",
    );
    let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
    let ms = host
        .mesh_shaders()
        .then(|| compile(&dxc, dir.path(), MS, "ms_6_5"));
    let (root, blob) = root_signature(&host.device, &[], &[], false).unwrap();
    for mesh in [false, true] {
        if mesh && ms.is_none() {
            println!("native mesh unsupported; not tested");
            continue;
        }
        let first = if mesh { ms.as_ref().unwrap() } else { &vs };
        let state = || {
            let mut g = GraphicsState::default();
            g.depth.DepthEnable = false.into();
            g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
            g.targets.NumRenderTargets = 1;
            g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            g
        };
        let digest = super::graphics_identity::graphics_identity(
            &state(),
            &blob,
            &[first, &ps],
            mesh,
            false,
        );
        let name = super::super::library::name(
            if mesh {
                "v111 mesh flight test"
            } else {
                "v111 graphics flight test"
            },
            &blob,
            &[first, &ps],
            &state().key_text(),
        );
        let prior = super::super::library::graphics_flight_stats();
        let start = Barrier::new(8);
        let count = AtomicUsize::new(0);
        let objects = std::thread::scope(|s| {
            let mut handles = Vec::new();
            for _ in 0..8 {
                let (root, ps, start, count, name) = (&root, &ps, &start, &count, &name);
                handles.push(s.spawn(move || {
                    start.wait();
                    super::super::library::graphics_flight(
                        &host.device,
                        || digest,
                        || {
                            count.fetch_add(1, Ordering::Relaxed);
                            let deadline =
                                std::time::Instant::now() + std::time::Duration::from_secs(5);
                            while super::super::library::graphics_flight_stats().1 < prior.1 + 7 {
                                assert!(
                                    std::time::Instant::now() < deadline,
                                    "waiters not registered"
                                );
                                std::thread::yield_now();
                            }
                            let g = state();
                            if mesh {
                                mesh_pipeline(
                                    &host.device,
                                    root,
                                    code(first),
                                    code(ps),
                                    &g,
                                    false,
                                    name,
                                )
                            } else {
                                let d = g.host_desc(root, code(first), code(ps));
                                unsafe {
                                    host.device
                                        .CreateGraphicsPipelineState::<ID3D12PipelineState>(&d)
                                }
                            }
                        },
                    )
                    .unwrap()
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert_eq!(count.load(Ordering::Relaxed), 1);
        assert!(objects.iter().all(|p| p.as_raw() == objects[0].as_raw()));
        println!(
            "native {}: requests=8 factory_calls=1",
            if mesh { "mesh" } else { "graphics" }
        );
    }
}

/// A mesh pipeline made once is loaded from the library the next time,
/// not compiled again (a stream without a topology never loads).
#[test]
fn a_mesh_pipeline_loads_from_the_library() {
    let Some(host) = host() else {
        return; // no host GPU here
    };
    if !host.mesh_shaders() {
        eprintln!("no host mesh shader support; skipped");
        return;
    }
    let Some(dxc) = dxc() else {
        eprintln!("no PC dxc.exe; skipped");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let ms = compile(&dxc, dir.path(), MS, "ms_6_5");
    let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
    let Ok((root, root_blob)) = root_signature(&host.device, &[], &[], false) else {
        // Windows 10's own D3D12 has no heaps directly indexed: the
        // Agility SDK goes in `deps\D3D12` (see `agility_opt_in`).
        eprintln!("no shader model 6.6 root signatures here; skipped");
        return;
    };
    let mut g = GraphicsState::default();
    // This pipeline has only a color target, with no depth buffer.
    g.depth.DepthEnable = false.into();
    g.targets.NumRenderTargets = 1;
    g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let name = super::super::library::name("mesh test", &root_blob, &[&ms, &ps], &g.describe());
    mesh_pipeline(&host.device, &root, code(&ms), code(&ps), &g, false, &name).expect("made");
    let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
    mesh_pipeline(&host.device, &root, code(&ms), code(&ps), &g, false, &name).expect("made again");
    assert!(
        super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
        "the mesh pipeline was compiled again instead of loaded from the library"
    );
}

fn targets(formats: &[DXGI_FORMAT]) -> D3D12_RT_FORMAT_ARRAY {
    let mut t = D3D12_RT_FORMAT_ARRAY {
        NumRenderTargets: formats.len() as u32,
        ..Default::default()
    };
    t.RTFormats[..formats.len()].copy_from_slice(formats);
    t
}

fn blending(independent: bool) -> D3D12_BLEND_DESC {
    let mut b = GraphicsState::default().blend;
    b.IndependentBlendEnable = independent.into();
    for t in &mut b.RenderTarget {
        t.BlendEnable = true.into();
        t.SrcBlend = D3D12_BLEND_SRC_ALPHA;
        t.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
    }
    b
}

/// The runtime's refusal reads as #168's log does. A device that reports
/// shader model 6.6 comes from a runtime that knows 6.6, so that runtime
/// serializes the directly indexed heaps. The converse does not hold: the
/// runtime knows the flags whatever the card supports.
#[test]
fn the_runtime_refuses_flags_it_does_not_know() {
    let unknown = D3D12_ROOT_SIGNATURE_FLAGS(0x80_0000);
    let why = runtime_refuses(unknown).expect("an unknown flag serialized");
    assert_eq!(
        why,
        "Unsupported bit-flag set (root signature flags 800000)."
    );
    assert_eq!(
        runtime_refuses(D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT),
        None
    );
    let Some(host) = crate::host::host() else {
        return;
    };
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_6,
    };
    // SAFETY: the query writes the structure of the given size.
    let sm66 = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_SHADER_MODEL,
            (&raw mut model).cast(),
            size_of_val(&model) as u32,
        )
    }
    .is_ok()
        && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
    let flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT | DIRECTLY_INDEXED;
    if sm66 {
        assert_eq!(runtime_refuses(flags), None);
    }
    if sm66 {
        assert!(root_signature(&host.device, &[], &[], false).is_ok());
        assert!(root_signature(&host.device, &[], &[], true).is_ok());
    }
}

#[test]
fn integer_targets_do_not_blend() {
    let t = targets(&[
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R8_UINT,
    ]);
    for independent in [false, true] {
        let host = host_blend(&blending(independent), &t);
        assert!(host.IndependentBlendEnable.as_bool());
        assert!(host.RenderTarget[0].BlendEnable.as_bool());
        assert!(host.RenderTarget[1].BlendEnable.as_bool());
        assert!(!host.RenderTarget[2].BlendEnable.as_bool());
        // The rest of the target's state is the title's.
        assert_eq!(host.RenderTarget[2].SrcBlend, D3D12_BLEND_SRC_ALPHA);
        assert_eq!(host.RenderTarget[0].DestBlend, D3D12_BLEND_INV_SRC_ALPHA);
    }
}

#[test]
fn blend_states_without_integer_blending_are_kept() {
    // No integer target.
    let b = blending(false);
    let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R11G11B10_FLOAT]);
    assert_eq!(host_blend(&b, &t), b);
    // An integer target that does not blend.
    let mut b = blending(true);
    b.RenderTarget[1].BlendEnable = false.into();
    let t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32_UINT]);
    assert_eq!(host_blend(&b, &t), b);
    // Integer formats past the targets in use.
    let mut t = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM]);
    t.RTFormats[1] = DXGI_FORMAT_R8_UINT;
    assert_eq!(host_blend(&blending(false), &t), blending(false));
}

/// Two states that differ only in the blend D3D12 does not read give
/// the host one description: through the runtime's own descriptions
/// (`host_desc`, `mesh_pipeline`), the second state's pipeline loads
/// from the library entry made for the first. With the debug layer
/// (`SCARLETT_D3D12_DEBUG=1` in a diagnostics build) it has nothing to
/// say about them, and does about one D3D12 refuses.
#[test]
fn unread_blend_makes_one_library_entry() {
    let Some(host) = host() else {
        return; // no host GPU here
    };
    let Some(dxc) = dxc() else {
        eprintln!("no PC dxc.exe; skipped");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let vs = compile(&dxc, dir.path(), VS, "vs_6_5");
    let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
    let Ok((root, root_blob)) = root_signature(&host.device, &[], &[], false) else {
        // Windows 10's own D3D12 has no heaps directly indexed: the
        // Agility SDK goes in `deps\D3D12` (see `agility_opt_in`).
        eprintln!("no shader model 6.6 root signatures here; skipped");
        return;
    };
    // Blending on two targets alike: as one description, or as the
    // register image's copy in every target with masks of 0 past them.
    let state = |copy: bool, bounds: bool| {
        let mut g = GraphicsState::default();
        g.depth.DepthEnable = false.into();
        g.depth_bounds = bounds;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.targets = targets(&[DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT]);
        g.blend = blending(copy);
        if copy {
            for t in &mut g.blend.RenderTarget[2..] {
                t.RenderTargetWriteMask = 0;
            }
        }
        g
    };
    let (a, b) = (state(true, false), state(false, false));
    assert_ne!(a.describe(), b.describe());
    assert_eq!(a.key_text(), b.key_text());
    let debug = cfg!(feature = "diagnostics") && std::env::var_os("SCARLETT_D3D12_DEBUG").is_some();
    if debug {
        let mut refused = b.host_desc(&root, code(&vs), code(&ps));
        refused.BlendState.RenderTarget[0].LogicOpEnable = true.into();
        // SAFETY: the description points at live data.
        let made = unsafe {
            host.device
                .CreateGraphicsPipelineState::<ID3D12PipelineState>(&refused)
        };
        assert!(made.is_err());
        assert!(host.log_messages().is_some(), "the debug layer is not on");
    }
    type Make<'a> = dyn Fn(&GraphicsState, &str) -> windows::core::Result<ID3D12PipelineState> + 'a;
    let loads_again = |what: &str, make: &Make, a: &GraphicsState, b: &GraphicsState| {
        let name = |g: &GraphicsState| {
            super::super::library::name(what, &root_blob, &[&vs, &ps], &g.key_text())
        };
        assert_eq!(name(a), name(b));
        make(a, &name(a)).expect("made");
        let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
        make(b, &name(b)).expect("made for the other state");
        assert!(
            super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
            "{what}: the other state's pipeline was compiled again instead of loaded from the library"
        );
    };
    let graphics = |g: &GraphicsState, name: &str| {
        let d = g.host_desc(&root, code(&vs), code(&ps));
        super::super::library::pipeline(
            name,
            // SAFETY: the description points at live data.
            |library, name| unsafe { library.LoadGraphicsPipeline(name, &d) },
            // SAFETY: as above.
            || unsafe { host.device.CreateGraphicsPipelineState(&d) },
        )
    };
    loads_again("unread blend test", &graphics, &a, &b);
    if host.depth_bounds() {
        let bounds = |g: &GraphicsState, name: &str| {
            let d = g.host_desc(&root, code(&vs), code(&ps));
            graphics_depth_bounds_pipeline(&host.device, &root, &d, g.depth1(), name)
        };
        let (a, b) = (state(true, true), state(false, true));
        loads_again("unread blend bounds test", &bounds, &a, &b);
    }
    if host.mesh_shaders() {
        let ms = compile(&dxc, dir.path(), MS, "ms_6_5");
        let mesh = |g: &GraphicsState, name: &str| {
            mesh_pipeline(
                &host.device,
                &root,
                code(&ms),
                code(&ps),
                g,
                g.depth_bounds,
                name,
            )
        };
        loads_again("unread blend mesh test", &mesh, &a, &b);
        if host.depth_bounds() {
            let (a, b) = (state(true, true), state(false, true));
            loads_again("unread blend mesh bounds test", &mesh, &a, &b);
        }
    } else {
        eprintln!("no host mesh shader support; mesh part skipped");
    }
    if debug {
        assert_eq!(host.log_messages(), None);
    }
}

const VS: &str = "float4 main(uint i : SV_VertexID) : SV_Position {
        float2 p = float2((i << 1) & 2, i & 2);
        return float4(p * 2.0 - 1.0, 0.5, 1.0);
    }";

/// A graphics pipeline with `DepthBoundsTestEnable` loads back from the
/// pipeline library and culls or passes fragments according to
/// `OMSetDepthBounds` (including across a command-list cut).
#[test]
fn depth_bounds_pipeline_loads_and_filters_draws() {
    let Some(host) = host() else {
        return;
    };
    if !host.depth_bounds() {
        eprintln!("no host depth bounds support; skipped");
        return;
    }
    let Some(dxc) = dxc() else {
        eprintln!("no PC dxc.exe; skipped");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let vs = compile(&dxc, dir.path(), VS, "vs_6_5");
    let ps = compile(&dxc, dir.path(), PS, "ps_6_5");
    let Ok((root, root_blob)) = root_signature(&host.device, &[], &[], false) else {
        // Windows 10's own D3D12 has no heaps directly indexed: the
        // Agility SDK goes in `deps\D3D12` (see `agility_opt_in`).
        eprintln!("no shader model 6.6 root signatures here; skipped");
        return;
    };

    let mut g = GraphicsState::default();
    // Subobject 21 (`DEPTH_STENCIL1`) with `DepthBoundsTestEnable = true`,
    // depth test itself off so only depth bounds gates the draw.
    #[repr(C, align(8))]
    struct Sub21(u32, D3D12_DEPTH_STENCIL_DESC1);
    let sub = Sub21(
        21,
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: false.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
            DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
            DepthBoundsTestEnable: true.into(),
            ..Default::default()
        },
    );
    // SAFETY: `sub` is a complete subobject 21.
    unsafe { g.read(21, (&raw const sub).cast()) };
    assert!(g.depth_bounds);
    assert!(g.describe().contains("depth-bounds"));
    g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
    g.targets.NumRenderTargets = 1;
    g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    g.depth_format = DXGI_FORMAT_D32_FLOAT;

    let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // SAFETY: borrowed pointer, never released by the descriptor.
        pRootSignature: unsafe { std::mem::transmute_copy(&root) },
        VS: code(&vs),
        PS: code(&ps),
        BlendState: g.blend,
        SampleMask: g.sample_mask,
        RasterizerState: g.rasterizer,
        DepthStencilState: g.depth,
        IBStripCutValue: g.strip_cut,
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        RTVFormats: g.targets.RTFormats,
        DSVFormat: g.depth_format,
        SampleDesc: g.samples,
        ..Default::default()
    };
    let name = super::super::library::name(
        "graphics depth-bounds test",
        &root_blob,
        &[&vs, &ps],
        &g.describe(),
    );
    let pso = graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
        .expect("depth-bounds PSO made");
    let loaded = super::super::library::LOADED.load(Ordering::Relaxed);
    graphics_depth_bounds_pipeline(&host.device, &root, &desc, g.depth1(), &name)
        .expect("depth-bounds PSO made again");
    assert!(
        super::super::library::LOADED.load(Ordering::Relaxed) > loaded,
        "the depth-bounds pipeline was compiled again instead of loaded from the library"
    );

    // Execute two draws against a depth buffer cleared to 0.5:
    // 1) bounds [0.6, 1.0] -> rejected (target stays 0)
    // 2) bounds [0.4, 0.6] replayed onto a fresh HostList -> passes (target becomes 255)
    let make_tex = |format, flags, state, clear: D3D12_CLEAR_VALUE| {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let rd = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 4,
            Height: 4,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: valid heap and resource descriptions.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &rd,
                    state,
                    Some(&clear),
                    &mut out,
                )
                .unwrap();
        }
        out.unwrap()
    };
    let color = make_tex(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_CLEAR_VALUE {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
        },
    );
    let depth = make_tex(
        DXGI_FORMAT_D32_FLOAT,
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        D3D12_RESOURCE_STATE_DEPTH_WRITE,
        D3D12_CLEAR_VALUE {
            Format: DXGI_FORMAT_D32_FLOAT,
            Anonymous: D3D12_CLEAR_VALUE_0 {
                DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                    Depth: 0.5,
                    Stencil: 0,
                },
            },
        },
    );
    let readback = {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let rd = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 1024,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: valid readback buffer description.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &rd,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut out,
                )
                .unwrap();
        }
        out.unwrap()
    };

    let run_draw = |min: f32, max: f32| -> u8 {
        let mut state = crate::draw::State::default();
        let first_list = host.new_list().unwrap();
        state.set_depth_bounds(&first_list, min, max);
        first_list.close();
        // Replay onto a second host list, exercising `State::replay`.
        let list = host.new_list().unwrap();
        state.replay(&list);
        let rtv = host.rtv(Some(&color), None);
        let dsv = host.dsv(&depth, None);
        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 4.0,
            Height: 4.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let rect = windows::Win32::Foundation::RECT {
            left: 0,
            top: 0,
            right: 4,
            bottom: 4,
        };
        // SAFETY: open command list, live resources and views.
        unsafe {
            list.list.ClearRenderTargetView(rtv, &[0.0; 4], None);
            list.list
                .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.5, 0, None);
            list.list
                .OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
            list.list.RSSetViewports(&[vp]);
            list.list.RSSetScissorRects(&[rect]);
            list.list.SetGraphicsRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.IASetPrimitiveTopology(
                windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
            );
            list.list.DrawInstanced(3, 1, 0, 0);
            list.list.ResourceBarrier(&[crate::host::transition(
                &color,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            Width: 4,
                            Height: 4,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&color),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.list.ResourceBarrier(&[crate::host::transition(
                &color,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
        }
        list.close();
        host.execute(&[&list]);
        let mut ptr = std::ptr::null_mut();
        // SAFETY: `execute` waited for the GPU; readback holds 1024 bytes.
        unsafe {
            readback.Map(0, None, Some(&mut ptr)).unwrap();
            let pixel = *ptr.cast::<u8>();
            readback.Unmap(0, None);
            pixel
        }
    };

    assert_eq!(
        run_draw(0.6, 1.0),
        0,
        "depth 0.5 outside [0.6, 1.0] must be rejected"
    );
    assert_eq!(
        run_draw(0.4, 0.6),
        255,
        "depth 0.5 inside [0.4, 0.6] must pass"
    );
}

fn element(format: DXGI_FORMAT, offset: u32) -> D3D12_INPUT_ELEMENT_DESC {
    D3D12_INPUT_ELEMENT_DESC {
        SemanticName: PCSTR(c"TEXCOORD".as_ptr().cast()),
        SemanticIndex: 0,
        Format: format,
        InputSlot: 0,
        AlignedByteOffset: offset,
        InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
        InstanceDataStepRate: 0,
    }
}

fn offsets(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Vec<u32> {
    let state = GraphicsState {
        inputs: inputs.to_vec(),
        ..GraphicsState::default()
    };
    state.elements().iter().map(|e| e.offset).collect()
}

/// An appended element after one of 1 or 2 bytes started right after
/// it; D3D12 aligns it to min(4, its size), so the rectangle expansion
/// read its vertices from the wrong bytes.
#[test]
fn appended_elements_are_aligned() {
    const APPEND: u32 = D3D12_APPEND_ALIGNED_ELEMENT;
    // RG8 (2 bytes) then RG32 float: 4, not 2.
    let a = [
        element(DXGI_FORMAT_R8G8_UNORM, 0),
        element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
    ];
    assert_eq!(offsets(&a), [0, 4]);
    // R8 then R16 float: 2, not 1; then R8 packs right after it.
    let b = [
        element(DXGI_FORMAT_R8_UNORM, 0),
        element(DXGI_FORMAT_R16_FLOAT, APPEND),
        element(DXGI_FORMAT_R8_UNORM, APPEND),
    ];
    assert_eq!(offsets(&b), [0, 2, 4]);
    // Already aligned layouts are unchanged.
    let c = [
        element(DXGI_FORMAT_R8G8B8A8_UNORM, 0),
        element(DXGI_FORMAT_R32G32_FLOAT, APPEND),
        element(DXGI_FORMAT_R32G32B32_FLOAT, APPEND),
    ];
    assert_eq!(offsets(&c), [0, 4, 12]);
}

/// An explicit offset near 4 GiB overflowed the next appended offset
/// (a panic in debug builds).
#[test]
fn a_huge_explicit_offset_does_not_overflow() {
    let inputs = [
        element(DXGI_FORMAT_R32G32B32A32_FLOAT, u32::MAX - 8),
        element(DXGI_FORMAT_R32_FLOAT, D3D12_APPEND_ALIGNED_ELEMENT),
    ];
    let _ = offsets(&inputs);
}

#[test]
#[cfg(feature="diagnostics")]
#[ignore="native GTX/forced raster integration; fresh process with Agility SDK"]
fn native_mesh_raster_direct_and_indirect() {
    use crate::pipeline::{Shader,Translated,MeshTranslated};
    use windows::core::Interface;
    use windows::core::PCSTR;
    use scarlett_shader::emit::{HostShader,MESH_EXPANSION_UAV,MESH_RASTER_SRV};
    let version = std::env::var("SUNWARD_TEST_SDK_VERSION").unwrap().parse().unwrap();
    let path=std::ffi::CString::new(std::env::var("SUNWARD_TEST_SDK_RELATIVE").unwrap()).unwrap();
    unsafe {
        let mut config:Option<ID3D12SDKConfiguration1>=None;
        D3D12GetInterface(&CLSID_D3D12SDKConfiguration,&mut config).unwrap();
        let factory:ID3D12DeviceFactory=config.unwrap().CreateDeviceFactory(version,PCSTR(path.as_ptr().cast())).unwrap();
        factory.ApplyToGlobalState().unwrap();
    }
    scarlett_core::logging::init("info");
    let h=host().expect("native D3D12");
    assert_eq!(crate::resource::pc_native_profile::enable(),0);
    assert!(crate::pipeline::use_mesh_raster(),"requires no mesh support or force option");
    let dxc=dxc().expect("DXC required");
    let dir=tempfile::tempdir().unwrap();
    let ps=compile(&dxc,dir.path(),"float4 main():SV_Target {return float4(1,0.5,0.25,1);}","ps_6_6");
    let shader=|stage,host:HostShader,mesh_expansion,private_mesh_raster| {
        let hash=blake3::hash(&host.dxil).to_hex()[..16].to_owned();
        let tables=crate::draw::TablePlan::new(&[],&host.root_indexed_views);
        Arc::new(Shader{stage,hash,container:Vec::new(),ambient:None,bvh_input:false,
            prewarm_queued:Default::default(),translated:std::sync::OnceLock::from(Some(Translated{
            host,threads:None,used:vec![],tables,stores:false,stores_by_address:false,picks:Default::default(),
            mesh_expansion,private_mesh_raster}))})
    };
    let pixel=shader("pixel",HostShader{stage:scarlett_shader::HwStage::Ps,dxil:ps,user_data:vec![],
        samplers:vec![],static_samplers:vec![],root_cbvs:vec![],root_srvs:vec![],root_uavs:vec![],root_indexed_views:vec![]},None,false);
    let make_pipeline=|culled| {
        let f=scarlett_shader::emit::mesh_expansion_fixture(culled).unwrap();
        assert_eq!(f.compute.root_uavs,vec![MESH_EXPANSION_UAV]);
        let v=f.layout.raster_vertex_shader().unwrap();
        assert_eq!(v.root_srvs,vec![MESH_RASTER_SRV]);
        let vertex=shader("vertex",v,None,true);
        let mesh=shader("mesh",f.compute,Some(MeshTranslated{layout:f.layout,vertex}),false);
        let mut g=GraphicsState::default();
        g.depth.DepthEnable=false.into();
        g.depth.StencilEnable=false.into();
        g.rasterizer.CullMode=D3D12_CULL_MODE_NONE;
        g.targets.NumRenderTargets=1;
        g.targets.RTFormats[0]=DXGI_FORMAT_R8G8B8A8_UNORM;
        g.topology=D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let ss=[mesh,pixel.clone()];
        let p=HostPipeline::new(&ss,Some(&g)).unwrap_or_else(||panic!("pipeline: {:?}",refusal(&ss,Some(&g))));
        assert!(p.mesh && !p.compute && p.mesh_raster.is_some());
        p
    };
    let lit=make_pipeline(false);
    let culled=make_pipeline(true);
    let device=&h.device;
    let color_desc=D3D12_RESOURCE_DESC{Dimension:D3D12_RESOURCE_DIMENSION_TEXTURE2D,Width:4,Height:4,DepthOrArraySize:1,MipLevels:1,
        Format:DXGI_FORMAT_R8G8B8A8_UNORM,SampleDesc:DXGI_SAMPLE_DESC{Count:1,Quality:0},Flags:D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,..Default::default()};
    let make=|kind,desc:&D3D12_RESOURCE_DESC,state| {
        let mut out:Option<ID3D12Resource>=None;
        unsafe{device.CreateCommittedResource(&D3D12_HEAP_PROPERTIES{Type:kind,..Default::default()},D3D12_HEAP_FLAG_NONE,desc,state,None,&mut out).unwrap()};
        out.unwrap()
    };
    let color=make(D3D12_HEAP_TYPE_DEFAULT,&color_desc,D3D12_RESOURCE_STATE_RENDER_TARGET);
    let readback=make(D3D12_HEAP_TYPE_READBACK,&D3D12_RESOURCE_DESC{Dimension:D3D12_RESOURCE_DIMENSION_BUFFER,Width:1024,Height:1,DepthOrArraySize:1,MipLevels:1,SampleDesc:DXGI_SAMPLE_DESC{Count:1,Quality:0},Layout:D3D12_TEXTURE_LAYOUT_ROW_MAJOR,..Default::default()},D3D12_RESOURCE_STATE_COPY_DEST);
    let rtv=h.rtv(Some(&color),None);
    let (source,ptr)=h.upload_buffer(32).unwrap();
    let (counter,cptr)=h.upload_buffer(4).unwrap();
    let words=[2u32,1,1,0,3,1,1,0];
    unsafe{std::ptr::copy_nonoverlapping(words.as_ptr(),ptr.cast::<u32>(),words.len())};
    let run=|p:&HostPipeline,indirect:bool,count:u32,expect_lit:bool| {
        unsafe{cptr.cast::<u32>().write(count)};
        let mut s=crate::draw::State::default();
        let list=h.new_list().unwrap();
        let l=&list.list;
        unsafe {
            l.ClearRenderTargetView(rtv,&[0.0;4],None);
            l.OMSetRenderTargets(1,Some(&rtv),false,None);
            l.RSSetViewports(&[D3D12_VIEWPORT{Width:4.0,Height:4.0,MinDepth:0.0,MaxDepth:1.0,..Default::default()}]);
            l.RSSetScissorRects(&[windows::Win32::Foundation::RECT{left:0,top:0,right:4,bottom:4}]);
        }
        if indirect {
            let b=crate::indirect::bound(&list,(&source,0),Some((&counter,0)),(10,16,2)).expect("native indirect clamp");
            assert!(s.mesh_raster_indirect(&list,p,&b,Some((&counter,0)),16,2));
        } else {
            assert!(s.mesh_raster_direct(&list,p,2));
        }
        unsafe {
            l.ResourceBarrier(&[crate::host::transition(&color,D3D12_RESOURCE_STATE_RENDER_TARGET,D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let dst=D3D12_TEXTURE_COPY_LOCATION{pResource:std::mem::transmute_copy(&readback),Type:D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous:D3D12_TEXTURE_COPY_LOCATION_0{PlacedFootprint:D3D12_PLACED_SUBRESOURCE_FOOTPRINT{Offset:0,
                    Footprint:D3D12_SUBRESOURCE_FOOTPRINT{Format:DXGI_FORMAT_R8G8B8A8_UNORM,Width:4,Height:4,Depth:1,RowPitch:256}}}};
            let src=D3D12_TEXTURE_COPY_LOCATION{pResource:std::mem::transmute_copy(&color),Type:D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous:D3D12_TEXTURE_COPY_LOCATION_0{SubresourceIndex:0}};
            l.CopyTextureRegion(&dst,0,0,0,&src,None);
            l.ResourceBarrier(&[crate::host::transition(&color,D3D12_RESOURCE_STATE_COPY_SOURCE,D3D12_RESOURCE_STATE_RENDER_TARGET)]);
        }
        list.close();h.execute(&[&list]);
        assert!(unsafe{device.GetDeviceRemovedReason()}.is_ok());
        let range=D3D12_RANGE{Begin:0,End:1024};
        let mapping=unsafe{crate::memory::read_mapping::ReadMapping::new(&readback,Some(&range))}.expect("completed color readback");
        let bytes=unsafe{std::slice::from_raw_parts(mapping.ptr().cast::<u8>(),1024)};
        let actual=(0..4).flat_map(|y|(0..4).map(move|x|y*256+x*4)).filter(|&i|bytes[i]==255 && bytes[i+3]==255).count();
        assert_eq!(actual,if expect_lit{16}else{0},"indirect={indirect}, count={count}");
        drop(mapping);
    };
    run(&lit,false,0,true);
    run(&culled,false,0,false);
    run(&lit,true,0,false);
    run(&lit,true,1,true);
    run(&lit,true,2,true);
    run(&culled,true,2,false);
    let reused=crate::draw::State::mesh_reused_tiles();
    if std::env::var_os("SCARLETT_MESH_RASTER_SCRATCH_MIB").is_some_and(|v|v=="1"){
        if std::env::var_os("SCARLETT_MESH_REUSE_BINDINGS").is_some_and(|v|v=="0"){
            assert_eq!(reused,0);
        }else{assert!(reused>0,"multi-tile fixture must actually exercise reuse");}
    }
    println!("PASS49_MESH_TILE_BINDINGS reused={reused}");
    println!("PC_MESH_RASTER_INTEGRATION PASS: real host PSOs, direct/indirect execution, count 0/1/2, culling, final target readback");
}
