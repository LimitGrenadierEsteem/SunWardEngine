//! root hooks.
use super::*;

pub(super) unsafe extern "system" fn root_compute(this: Ptr, root: Ptr) {
    // SAFETY: as above.
    unsafe {
        own!(this, ID3D12GraphicsCommandList_Vtbl.SetComputeRootSignature)(this, root);
        note(this, |r| Cmd::RootSignature {
            graphics: false,
            root: r.object(root, "a root signature"),
        });
    }
}

pub(super) unsafe extern "system" fn root_graphics(this: Ptr, root: Ptr) {
    // SAFETY: as above.
    unsafe {
        own!(
            this,
            ID3D12GraphicsCommandList_Vtbl.SetGraphicsRootSignature
        )(this, root);
        note(this, |r| Cmd::RootSignature {
            graphics: true,
            root: r.object(root, "a root signature"),
        });
    }
}

pub(super) fn table(r: &Recorder, graphics: bool, param: u32, at: u64) -> Cmd {
    let (heap, slot) = match read(&r.descriptors).gpu(at) {
        Some((h, i)) => (h.id, i),
        None => (NONE, 0),
    };
    if heap == NONE {
        r.problem("a descriptor table in no heap seen made");
    }
    Cmd::Table {
        graphics,
        param,
        heap,
        slot,
    }
}

pub(super) unsafe extern "system" fn table_compute(
    this: Ptr,
    param: u32,
    at: D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: as above.
    unsafe {
        own!(
            this,
            ID3D12GraphicsCommandList_Vtbl.SetComputeRootDescriptorTable
        )(this, param, at);
        note(this, |r| table(r, false, param, at.ptr));
    }
}

pub(super) unsafe extern "system" fn table_graphics(
    this: Ptr,
    param: u32,
    at: D3D12_GPU_DESCRIPTOR_HANDLE,
) {
    // SAFETY: as above.
    unsafe {
        own!(
            this,
            ID3D12GraphicsCommandList_Vtbl.SetGraphicsRootDescriptorTable
        )(this, param, at);
        note(this, |r| table(r, true, param, at.ptr));
    }
}

pub(super) unsafe extern "system" fn constant_compute(
    this: Ptr,
    param: u32,
    value: u32,
    offset: u32,
) {
    // SAFETY: as above.
    unsafe {
        own!(
            this,
            ID3D12GraphicsCommandList_Vtbl.SetComputeRoot32BitConstant
        )(this, param, value, offset);
        note(this, |_| Cmd::Constants {
            graphics: false,
            param,
            offset,
            values: vec![value],
        });
    }
}

pub(super) unsafe extern "system" fn constant_graphics(
    this: Ptr,
    param: u32,
    value: u32,
    offset: u32,
) {
    // SAFETY: as above.
    unsafe {
        own!(
            this,
            ID3D12GraphicsCommandList_Vtbl.SetGraphicsRoot32BitConstant
        )(this, param, value, offset);
        note(this, |_| Cmd::Constants {
            graphics: true,
            param,
            offset,
            values: vec![value],
        });
    }
}

pub(super) unsafe fn values(n: u32, data: *const c_void) -> Vec<u32> {
    // SAFETY: `n` values, of any alignment.
    (0..n as usize)
        .map(|i| unsafe { data.cast::<u32>().add(i).read_unaligned() })
        .collect()
}

pub(super) unsafe extern "system" fn constants_compute(
    this: Ptr,
    param: u32,
    n: u32,
    data: *const c_void,
    offset: u32,
) {
    // SAFETY: as above.
    unsafe {
        own!(
            this,
            ID3D12GraphicsCommandList_Vtbl.SetComputeRoot32BitConstants
        )(this, param, n, data, offset);
        note(this, |_| Cmd::Constants {
            graphics: false,
            param,
            offset,
            values: values(n, data),
        });
    }
}

pub(super) unsafe extern "system" fn constants_graphics(
    this: Ptr,
    param: u32,
    n: u32,
    data: *const c_void,
    offset: u32,
) {
    // SAFETY: as above.
    unsafe {
        own!(
            this,
            ID3D12GraphicsCommandList_Vtbl.SetGraphicsRoot32BitConstants
        )(this, param, n, data, offset);
        note(this, |_| Cmd::Constants {
            graphics: true,
            param,
            offset,
            values: values(n, data),
        });
    }
}

/// A root view's address, reported if it lies in no buffer.
pub(super) fn address(r: &Recorder, at: u64) -> Va {
    let va = r.va(at);
    if matches!(va, Va::Unknown { .. }) {
        r.problem("a GPU address in no buffer seen made");
    }
    va
}

macro_rules! root_views {
    ($($name:ident, $method:ident, $graphics:literal, $kind:ident;)*) => {$(
        pub(super) unsafe extern "system" fn $name(this: Ptr, param: u32, at: u64) {
            // SAFETY: as above.
            unsafe {
                own!(this, ID3D12GraphicsCommandList_Vtbl.$method)(this, param, at);
                note(this, |r| Cmd::RootView { graphics: $graphics, kind: slot::$kind, param, va: address(r, at) });
            }
        }
    )*};
}
root_views! {
    cbv_compute, SetComputeRootConstantBufferView, false, CBV;
    cbv_graphics, SetGraphicsRootConstantBufferView, true, CBV;
    srv_compute, SetComputeRootShaderResourceView, false, SRV;
    srv_graphics, SetGraphicsRootShaderResourceView, true, SRV;
    uav_compute, SetComputeRootUnorderedAccessView, false, UAV;
    uav_graphics, SetGraphicsRootUnorderedAccessView, true, UAV;
}
