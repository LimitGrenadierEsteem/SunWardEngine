//! root factory.
use super::*;

/// The heaps translated shaders index directly (shader model 6.6): every
/// host pipeline's root signature carries both flags.
pub(crate) const DIRECTLY_INDEXED: D3D12_ROOT_SIGNATURE_FLAGS = D3D12_ROOT_SIGNATURE_FLAGS(
    D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED.0
        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED.0,
);

/// The text of a D3D blob (the serializer's reason for a refusal).
pub(crate) fn blob_text(blob: &ID3DBlob) -> String {
    // SAFETY: the blob's own buffer, read before the blob is released.
    let text = unsafe {
        std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
    };
    String::from_utf8_lossy(text)
        .trim_end_matches(['\0', '\n'])
        .to_owned()
}

/// Why the D3D12 runtime in use refuses to serialize an empty root
/// signature with `flags`; `None` if it serializes it. It is the runtime
/// (`d3d12.dll`, or the Agility SDK's `D3D12Core.dll`), not the card or its
/// driver, that knows the flags: Windows 10's in-box runtime stops at shader
/// model 6.5 and refuses the directly indexed heap flags with "Unsupported
/// bit-flag set", so every host pipeline is refused there.
pub(crate) fn runtime_refuses(flags: D3D12_ROOT_SIGNATURE_FLAGS) -> Option<String> {
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                Flags: flags,
                ..Default::default()
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    let mut error: Option<ID3DBlob> = None;
    // SAFETY: an empty description; both blobs are owned here.
    let made = unsafe { D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) };
    match made {
        Ok(()) => None,
        Err(e) => Some(error.as_ref().map_or_else(|| e.to_string(), blob_text)),
    }
}

pub(crate) fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<(ID3D12RootSignature, Vec<u8>)> {
    let bytes = serialize_root(params, samplers, compute)?;
    // SAFETY: serialized bytes remain alive throughout the call.
    Ok((unsafe { device.CreateRootSignature(0, &bytes) }?, bytes))
}

/// SAFETY: active parameter union arms and table ranges must be valid.
pub(super) unsafe fn shared_root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<Arc<RootRecord>> {
    // SAFETY: inherited from caller.
    unsafe { super::root_cache::shared_root(device, params, samplers, compute) }
}

pub(super) fn serialize_root(
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> windows::core::Result<Vec<u8>> {
    let input = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: input | DIRECTLY_INDEXED,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                tracing::warn!("root signature: {}", blob_text(&error));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        Ok(bytes.to_vec())
    }
}
