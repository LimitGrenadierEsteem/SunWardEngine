//! descriptor hooks.
use super::*;

pub(super) unsafe extern "system" fn create_cbv(
    this: Ptr,
    desc: *const D3D12_CONSTANT_BUFFER_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12Device_Vtbl.CreateConstantBufferView)(this, desc, at);
        if let Some(r) = recorder().filter(|_| !ours()) {
            r.set_view(
                at.ptr,
                &Slot::new(
                    slot::CBV,
                    NONE,
                    NONE,
                    desc.cast(),
                    size_of::<D3D12_CONSTANT_BUFFER_VIEW_DESC>(),
                ),
            );
        }
    }
}

pub(super) unsafe extern "system" fn create_srv(
    this: Ptr,
    res: Ptr,
    desc: *const D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12Device_Vtbl.CreateShaderResourceView)(this, res, desc, at);
        if let Some(r) = recorder().filter(|_| !ours()) {
            let id = r.resource(res);
            r.set_view(
                at.ptr,
                &Slot::new(
                    slot::SRV,
                    id,
                    NONE,
                    desc.cast(),
                    size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>(),
                ),
            );
        }
    }
}

pub(super) unsafe extern "system" fn create_uav(
    this: Ptr,
    res: Ptr,
    counter: Ptr,
    desc: *const D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12Device_Vtbl.CreateUnorderedAccessView)(this, res, counter, desc, at);
        if let Some(r) = recorder().filter(|_| !ours()) {
            let (id, counter) = (r.resource(res), r.resource(counter));
            r.set_view(
                at.ptr,
                &Slot::new(
                    slot::UAV,
                    id,
                    counter,
                    desc.cast(),
                    size_of::<D3D12_UNORDERED_ACCESS_VIEW_DESC>(),
                ),
            );
        }
    }
}

pub(super) unsafe extern "system" fn create_rtv(
    this: Ptr,
    res: Ptr,
    desc: *const D3D12_RENDER_TARGET_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12Device_Vtbl.CreateRenderTargetView)(this, res, desc, at);
        if let Some(r) = recorder().filter(|_| !ours()) {
            let id = r.resource(res);
            r.set_view(
                at.ptr,
                &Slot::new(
                    slot::RTV,
                    id,
                    NONE,
                    desc.cast(),
                    size_of::<D3D12_RENDER_TARGET_VIEW_DESC>(),
                ),
            );
        }
    }
}

pub(super) unsafe extern "system" fn create_dsv(
    this: Ptr,
    res: Ptr,
    desc: *const D3D12_DEPTH_STENCIL_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12Device_Vtbl.CreateDepthStencilView)(this, res, desc, at);
        if let Some(r) = recorder().filter(|_| !ours()) {
            let id = r.resource(res);
            r.set_view(
                at.ptr,
                &Slot::new(
                    slot::DSV,
                    id,
                    NONE,
                    desc.cast(),
                    size_of::<D3D12_DEPTH_STENCIL_VIEW_DESC>(),
                ),
            );
        }
    }
}

pub(super) unsafe extern "system" fn create_sampler(
    this: Ptr,
    desc: *const D3D12_SAMPLER_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    const _: () = assert!(size_of::<D3D12_SAMPLER_DESC>() == 52);
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12Device_Vtbl.CreateSampler)(this, desc, at);
        if let Some(r) = recorder().filter(|_| !ours()) {
            r.set_view(
                at.ptr,
                &Slot::new(slot::SAMPLER, NONE, NONE, desc.cast(), 52),
            );
        }
    }
}

pub(super) unsafe extern "system" fn copy_descriptors_simple(
    this: Ptr,
    n: u32,
    to: D3D12_CPU_DESCRIPTOR_HANDLE,
    from: D3D12_CPU_DESCRIPTOR_HANDLE,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12Device_Vtbl.CopyDescriptorsSimple)(this, n, to, from, kind);
        if let Some(r) = recorder().filter(|_| !ours()) {
            r.copy_views(to.ptr, from.ptr, n);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe extern "system" fn copy_descriptors(
    this: Ptr,
    n_to: u32,
    to: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    to_sizes: *const u32,
    n_from: u32,
    from: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    from_sizes: *const u32,
    kind: D3D12_DESCRIPTOR_HEAP_TYPE,
) {
    // SAFETY: as above; the arrays have as many entries as the counts say,
    // and null sizes mean one descriptor each.
    unsafe {
        own!(this, ID3D12Device_Vtbl.CopyDescriptors)(
            this, n_to, to, to_sizes, n_from, from, from_sizes, kind,
        );
        let Some(r) = recorder().filter(|_| !ours()) else {
            return;
        };
        let step =
            own!(this, ID3D12Device_Vtbl.GetDescriptorHandleIncrementSize)(this, kind) as usize;
        let size = |sizes: *const u32, i: u32| {
            if sizes.is_null() {
                1
            } else {
                *sizes.add(i as usize)
            }
        };
        let (mut i, mut j, mut done_to, mut done_from) = (0, 0, 0, 0);
        while i < n_to && j < n_from {
            let n = (size(to_sizes, i) - done_to).min(size(from_sizes, j) - done_from);
            if n > 0 {
                let a = (*to.add(i as usize)).ptr + done_to as usize * step;
                let b = (*from.add(j as usize)).ptr + done_from as usize * step;
                r.copy_views(a, b, n);
            }
            done_to += n;
            done_from += n;
            if done_to >= size(to_sizes, i) {
                (i, done_to) = (i + 1, 0);
            }
            if done_from >= size(from_sizes, j) {
                (j, done_from) = (j + 1, 0);
            }
        }
    }
}
