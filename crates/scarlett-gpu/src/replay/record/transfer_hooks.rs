//! transfer hooks.
use super::*;

pub(super) unsafe extern "system" fn copy_buffer(
    this: Ptr,
    dst: Ptr,
    dst_at: u64,
    src: Ptr,
    src_at: u64,
    len: u64,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.CopyBufferRegion)(
            this, dst, dst_at, src, src_at, len,
        );
        note(this, |r| Cmd::CopyBuffer {
            dst: r.resource(dst),
            dst_at,
            src: r.resource(src),
            src_at,
            len,
        });
    }
}

pub(super) unsafe fn location(r: &Recorder, l: &D3D12_TEXTURE_COPY_LOCATION) -> Loc {
    // SAFETY: a copy's valid location.
    unsafe {
        let res = r.resource(std::mem::transmute_copy::<_, Ptr>(&l.pResource));
        if l.Type == D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX {
            return Loc::Sub {
                res,
                sub: l.Anonymous.SubresourceIndex,
            };
        }
        let p = l.Anonymous.PlacedFootprint;
        let f = p.Footprint;
        Loc::Placed {
            res,
            offset: p.Offset,
            format: f.Format.0,
            size: [f.Width, f.Height, f.Depth],
            pitch: f.RowPitch,
        }
    }
}

/// A command that changes states whether lists are recorded or not.
pub(super) unsafe fn note_change(this: Ptr, cmd: impl FnOnce(&Recorder) -> Cmd) {
    // SAFETY: a list with a shim.
    if let Some((r, state)) = unsafe { of(this) } {
        let cmd = cmd(r);
        let mut inner = lock(&state.inner);
        states::changes(&cmd, &mut inner.changes);
        if inner.whole {
            cmd.put(&mut inner.bytes);
        }
    }
}

pub(super) unsafe extern "system" fn copy_texture(
    this: Ptr,
    dst: *const D3D12_TEXTURE_COPY_LOCATION,
    x: u32,
    y: u32,
    z: u32,
    src: *const D3D12_TEXTURE_COPY_LOCATION,
    part: *const D3D12_BOX,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.CopyTextureRegion)(this, dst, x, y, z, src, part);
        note_change(this, |r| Cmd::CopyTexture {
            dst: location(r, &*dst),
            at: [x, y, z],
            src: location(r, &*src),
            part: part
                .as_ref()
                .map(|b| [b.left, b.top, b.front, b.right, b.bottom, b.back]),
        });
    }
}

pub(super) unsafe extern "system" fn copy_resource(this: Ptr, dst: Ptr, src: Ptr) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.CopyResource)(this, dst, src);
        note_change(this, |r| Cmd::CopyResource {
            dst: r.resource(dst),
            src: r.resource(src),
        });
    }
}

pub(super) unsafe extern "system" fn resolve(
    this: Ptr,
    dst: Ptr,
    dst_sub: u32,
    src: Ptr,
    src_sub: u32,
    format: DXGI_FORMAT,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.ResolveSubresource)(
            this, dst, dst_sub, src, src_sub, format,
        );
        note(this, |r| Cmd::Resolve {
            dst: r.resource(dst),
            dst_sub,
            src: r.resource(src),
            src_sub,
            format: format.0,
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn resolve_region(
    this: Ptr,
    dst: Ptr,
    dst_sub: u32,
    x: u32,
    y: u32,
    src: Ptr,
    src_sub: u32,
    part: *const RECT,
    format: DXGI_FORMAT,
    mode: D3D12_RESOLVE_MODE,
) {
    // SAFETY: as above.
    unsafe {
        own!(
            this,
            ID3D12GraphicsCommandList1_Vtbl.ResolveSubresourceRegion
        )(this, dst, dst_sub, x, y, src, src_sub, part, format, mode);
        note(this, |r| Cmd::ResolveRegion {
            dst: r.resource(dst),
            dst_sub,
            at: [x, y],
            src: r.resource(src),
            src_sub,
            part: part.as_ref().map(rect),
            format: format.0,
            mode: mode.0,
        });
    }
}
