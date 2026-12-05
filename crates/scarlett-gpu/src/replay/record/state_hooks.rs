//! state hooks.
use super::*;

pub(super) fn rect(r: &RECT) -> [i32; 4] {
    [r.left, r.top, r.right, r.bottom]
}

pub(super) unsafe fn rects(n: u32, all: *const RECT) -> Vec<[i32; 4]> {
    if all.is_null() || n == 0 {
        return Vec::new();
    }
    // SAFETY: `n` rectangles.
    unsafe { std::slice::from_raw_parts(all, n as usize) }
        .iter()
        .map(rect)
        .collect()
}

pub(super) unsafe extern "system" fn topology(this: Ptr, kind: D3D_PRIMITIVE_TOPOLOGY) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.IASetPrimitiveTopology)(this, kind);
        note(this, |_| Cmd::Topology { kind: kind.0 });
    }
}

pub(super) unsafe extern "system" fn viewports(this: Ptr, n: u32, all: *const D3D12_VIEWPORT) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.RSSetViewports)(this, n, all);
        note(this, |_| Cmd::Viewports {
            all: (0..n as usize)
                .map(|i| all.add(i).cast::<[f32; 6]>().read())
                .collect(),
        });
    }
}

pub(super) unsafe extern "system" fn scissors(this: Ptr, n: u32, all: *const RECT) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.RSSetScissorRects)(this, n, all);
        note(this, |_| Cmd::Scissors { all: rects(n, all) });
    }
}

pub(super) unsafe extern "system" fn blend_factor(this: Ptr, factor: *const f32) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.OMSetBlendFactor)(this, factor);
        note(this, |_| Cmd::BlendFactor {
            factor: factor.cast::<[f32; 4]>().as_ref().copied(),
        });
    }
}

pub(super) unsafe extern "system" fn stencil_ref(this: Ptr, value: u32) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.OMSetStencilRef)(this, value);
        note(this, |_| Cmd::StencilRef { value });
    }
}

pub(super) unsafe extern "system" fn depth_bounds(this: Ptr, min: f32, max: f32) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList1_Vtbl.OMSetDepthBounds)(this, min, max);
        note(this, |_| Cmd::DepthBounds { min, max });
    }
}

pub(super) unsafe extern "system" fn set_pipeline(this: Ptr, pso: Ptr) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.SetPipelineState)(this, pso);
        note(this, |r| Cmd::Pipeline {
            pso: r.object(pso, "a pipeline"),
        });
    }
}

pub(super) unsafe extern "system" fn barrier(
    this: Ptr,
    n: u32,
    all: *const D3D12_RESOURCE_BARRIER,
) {
    // SAFETY: as above; a barrier's type says which of its parts holds.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.ResourceBarrier)(this, n, all);
        note_change(this, |r| {
            let all = std::slice::from_raw_parts(all, n as usize)
                .iter()
                .map(|b| match b.Type {
                    D3D12_RESOURCE_BARRIER_TYPE_ALIASING => {
                        let a = &b.Anonymous.Aliasing;
                        Barrier::Alias {
                            flags: b.Flags.0,
                            before: r
                                .resource(std::mem::transmute_copy::<_, Ptr>(&a.pResourceBefore)),
                            after: r
                                .resource(std::mem::transmute_copy::<_, Ptr>(&a.pResourceAfter)),
                        }
                    }
                    D3D12_RESOURCE_BARRIER_TYPE_UAV => Barrier::Uav {
                        flags: b.Flags.0,
                        res: r.resource(std::mem::transmute_copy::<_, Ptr>(
                            &b.Anonymous.UAV.pResource,
                        )),
                    },
                    _ => {
                        let t = &b.Anonymous.Transition;
                        Barrier::Transition {
                            flags: b.Flags.0,
                            res: r.resource(std::mem::transmute_copy::<_, Ptr>(&t.pResource)),
                            sub: t.Subresource,
                            before: t.StateBefore.0,
                            after: t.StateAfter.0,
                        }
                    }
                })
                .collect();
            Cmd::Barriers { all }
        });
    }
}

pub(super) unsafe extern "system" fn set_heaps(this: Ptr, n: u32, all: *const Ptr) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.SetDescriptorHeaps)(this, n, all);
        note(this, |r| Cmd::Heaps {
            heaps: (0..n as usize)
                .map(|i| r.object(*all.add(i), "a descriptor heap"))
                .collect(),
        });
    }
}
