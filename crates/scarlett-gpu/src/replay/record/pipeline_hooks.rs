//! pipeline hooks.
use super::*;

pub(super) unsafe extern "system" fn create_library(
    this: Ptr,
    blob: *const c_void,
    size: usize,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr = own!(this, ID3D12Device1_Vtbl.CreatePipelineLibrary)(this, blob, size, iid, out);
        if let Some((_, p)) = made(hr, out) {
            let mut all = vec![p];
            let newer = query(p, &ID3D12PipelineLibrary1::IID);
            all.extend(newer.as_ref().map(|q| q.as_raw()));
            for q in all {
                hook::install(q, std::ptr::null(), library_table);
            }
        }
        hr
    }
}

pub(super) unsafe extern "system" fn create_graphics(
    this: Ptr,
    desc: *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above; the description is valid, as it was accepted.
    unsafe {
        let hr = own!(this, ID3D12Device_Vtbl.CreateGraphicsPipelineState)(this, desc, iid, out);
        if let Some((r, p)) = made(hr, out) {
            r.pipeline(p, pso::graphics(&*desc, &mut Keeper(r)));
        }
        hr
    }
}

pub(super) unsafe extern "system" fn create_compute(
    this: Ptr,
    desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr = own!(this, ID3D12Device_Vtbl.CreateComputePipelineState)(this, desc, iid, out);
        if let Some((r, p)) = made(hr, out) {
            r.pipeline(p, pso::compute(&*desc, &mut Keeper(r)));
        }
        hr
    }
}

pub(super) unsafe extern "system" fn create_stream(
    this: Ptr,
    desc: *const D3D12_PIPELINE_STATE_STREAM_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr = own!(this, ID3D12Device2_Vtbl.CreatePipelineState)(this, desc, iid, out);
        if let Some((r, p)) = made(hr, out) {
            r.pipeline(p, pso::stream(&*desc, &mut Keeper(r)));
        }
        hr
    }
}

pub(super) unsafe extern "system" fn load_graphics(
    this: Ptr,
    name: PCWSTR,
    desc: *const D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr =
            own!(this, ID3D12PipelineLibrary_Vtbl.LoadGraphicsPipeline)(this, name, desc, iid, out);
        if let Some((r, p)) = made(hr, out) {
            r.pipeline(p, pso::graphics(&*desc, &mut Keeper(r)));
        }
        hr
    }
}

pub(super) unsafe extern "system" fn load_compute(
    this: Ptr,
    name: PCWSTR,
    desc: *const D3D12_COMPUTE_PIPELINE_STATE_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr =
            own!(this, ID3D12PipelineLibrary_Vtbl.LoadComputePipeline)(this, name, desc, iid, out);
        if let Some((r, p)) = made(hr, out) {
            r.pipeline(p, pso::compute(&*desc, &mut Keeper(r)));
        }
        hr
    }
}

pub(super) unsafe extern "system" fn load_stream(
    this: Ptr,
    name: PCWSTR,
    desc: *const D3D12_PIPELINE_STATE_STREAM_DESC,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr = own!(this, ID3D12PipelineLibrary1_Vtbl.LoadPipeline)(this, name, desc, iid, out);
        if let Some((r, p)) = made(hr, out) {
            r.pipeline(p, pso::stream(&*desc, &mut Keeper(r)));
        }
        hr
    }
}

pub(super) unsafe extern "system" fn create_root(
    this: Ptr,
    nodes: u32,
    blob: *const c_void,
    size: usize,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr =
            own!(this, ID3D12Device_Vtbl.CreateRootSignature)(this, nodes, blob, size, iid, out);
        if let Some((r, p)) = made(hr, out) {
            // D3D12 may answer with an object it made before.
            let known = r
                .ids
                .get(p as usize)
                .filter(|id| lock(&r.roots).contains_key(id));
            let bytes = std::slice::from_raw_parts(blob.cast::<u8>(), size).to_vec();
            let id = known.unwrap_or_else(|| r.id());
            lock(&r.roots).insert(id, Arc::new(bytes));
            r.ids.set(p as usize, id);
        }
        hr
    }
}

pub(super) unsafe extern "system" fn create_signature(
    this: Ptr,
    desc: *const D3D12_COMMAND_SIGNATURE_DESC,
    root: Ptr,
    iid: *const GUID,
    out: Out,
) -> HRESULT {
    // SAFETY: as above.
    unsafe {
        let hr = own!(this, ID3D12Device_Vtbl.CreateCommandSignature)(this, desc, root, iid, out);
        if let Some((r, p)) = made(hr, out) {
            let id = r.id();
            let d = &*desc;
            let args: Vec<[u32; 4]> = std::slice::from_raw_parts(
                d.pArgumentDescs.cast::<[u32; 4]>(),
                d.NumArgumentDescs as usize,
            )
            .to_vec();
            // Arguments that are GPU addresses lie in buffers; they are not
            // rewritten for a replay.
            let addresses = [
                D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW,
                D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW,
                D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW,
                D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW,
                D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW,
            ];
            if args
                .iter()
                .any(|a| addresses.iter().any(|t| t.0 as u32 == a[0]))
            {
                r.problem("a command signature with GPU addresses among its arguments: a replay reads the recorded addresses");
            }
            let root = if root.is_null() {
                NONE
            } else {
                r.object(root, "a root signature")
            };
            lock(&r.signatures).insert(
                id,
                wire::Signature {
                    id,
                    stride: d.ByteStride,
                    args,
                    root,
                },
            );
            r.ids.set(p as usize, id);
        }
        hr
    }
}
