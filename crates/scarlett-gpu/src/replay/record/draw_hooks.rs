//! draw hooks.
use super::*;

pub(super) unsafe extern "system" fn index_buffer(this: Ptr, view: *const D3D12_INDEX_BUFFER_VIEW) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.IASetIndexBuffer)(this, view);
        note(this, |r| Cmd::IndexBuffer {
            view: view
                .as_ref()
                .map(|v| (address(r, v.BufferLocation), v.SizeInBytes, v.Format.0)),
        });
    }
}

pub(super) unsafe extern "system" fn vertex_buffers(
    this: Ptr,
    start: u32,
    n: u32,
    views: *const D3D12_VERTEX_BUFFER_VIEW,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.IASetVertexBuffers)(this, start, n, views);
        note(this, |r| Cmd::VertexBuffers {
            start,
            count: n,
            views: (!views.is_null()).then(|| {
                let all = std::slice::from_raw_parts(views, n as usize);
                all.iter()
                    .map(|v| (address(r, v.BufferLocation), v.SizeInBytes, v.StrideInBytes))
                    .collect()
            }),
        });
    }
}

pub(super) unsafe extern "system" fn targets(
    this: Ptr,
    n: u32,
    colors: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    range: BOOL,
    depth: *const D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.OMSetRenderTargets)(
            this, n, colors, range, depth,
        );
        note(this, |r| {
            let colors = (0..n as usize)
                .map(|i| {
                    if !range.as_bool() {
                        return r.view((*colors.add(i)).ptr);
                    }
                    let all = read(&r.descriptors);
                    all.cpu((*colors).ptr)
                        .map_or(Slot::EMPTY, |(h, first)| h.get(first + i as u32))
                })
                .collect();
            Cmd::Targets {
                colors,
                depth: depth.as_ref().map(|d| r.view(d.ptr)),
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn clear_depth(
    this: Ptr,
    view: D3D12_CPU_DESCRIPTOR_HANDLE,
    flags: D3D12_CLEAR_FLAGS,
    depth: f32,
    stencil: u8,
    n: u32,
    all: *const RECT,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.ClearDepthStencilView)(
            this, view, flags, depth, stencil, n, all,
        );
        note(this, |r| Cmd::ClearDepth {
            view: r.view(view.ptr),
            flags: flags.0,
            depth,
            stencil,
            rects: rects(n, all),
        });
    }
}

pub(super) unsafe extern "system" fn clear_target(
    this: Ptr,
    view: D3D12_CPU_DESCRIPTOR_HANDLE,
    color: *const f32,
    n: u32,
    all: *const RECT,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.ClearRenderTargetView)(this, view, color, n, all);
        note(this, |r| Cmd::ClearTarget {
            view: r.view(view.ptr),
            color: color.cast::<[f32; 4]>().read(),
            rects: rects(n, all),
        });
    }
}

pub(super) unsafe extern "system" fn discard(
    this: Ptr,
    res: Ptr,
    region: *const D3D12_DISCARD_REGION,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.DiscardResource)(this, res, region);
        note(this, |r| Cmd::Discard {
            res: r.resource(res),
            rects: region
                .as_ref()
                .map_or(Vec::new(), |d| rects(d.NumRects, d.pRects)),
            subs: region
                .as_ref()
                .map(|d| [d.FirstSubresource, d.NumSubresources]),
        });
    }
}
