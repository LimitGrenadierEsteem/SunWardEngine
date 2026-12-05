//! null views.
use super::*;

/// A real null buffer descriptor has a class and numeric type even
/// when the title supplies no resource and NumElements is zero. Match the
/// representation used for real native buffers, not a generic null texture.
pub(super) fn explicit_null_buffer(view: &View) -> bool {
    matches!(view, View::Shader(0, Some(d)) | View::Unordered(0, 0, Some(d)) if d[1] == 1)
}

/// The title creates resource descriptions before allocating their memory.
/// A zero-length buffer or an address-zero texture has no backing range
/// by definition. Preserve its descriptor kind, but never allocate at a
/// sentinel address or add it to the streaming/alias invalidation queues.
pub(crate) fn empty_placed_view(view: &View) -> Option<View> {
    let View::Placed(unordered, resource, desc) = view else { return None; };
    let words: [u32;10] = desc[..10].try_into().ok()?;
    let empty = match resource[0] {
        // Address zero is an unbacked placed resource, even when its
        // description already declares a nonzero future buffer size.
        // Do not classify nonzero, misaligned addresses as null.
        1 => words[1] == 1 && ((resource[4] == 0 && resource[5] == 0)
            || (desc[10] == 0 && desc[11] == 0)),
        2..=4 => desc[10] == 0 && desc[11] == 0
            && if *unordered { matches!(words[1],2|3|4|5|8) }
               else { (2..=10).contains(&words[1]) },
        _ => false,
    };
    if !empty { return None; }
    Some(if *unordered { View::Unordered(0,0,Some(words)) } else { View::Shader(0,Some(words)) })
}

pub(super) fn explicit_null_texture(view: &View) -> bool {
    matches!(view, View::Shader(0, Some(d)) if (2..=10).contains(&d[1]))
        || matches!(view, View::Unordered(0, 0, Some(d)) if matches!(d[1], 2|3|4|5|8))
}

/// Preserve the numeric format and dimensionality of a real explicit
/// null texture. Zero-filled title union fields are not legal mip/array
/// counts on D3D12; use a legal single subresource.
pub(super) fn make_explicit_null_texture(
    view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let device = &host()?.device;
    let (words, srv) = match view {
        View::Shader(0, Some(d)) if (2..=10).contains(&d[1]) => (d,true),
        View::Unordered(0, 0, Some(d)) if matches!(d[1],2|3|4|5|8) => (d,false),
        _ => return None,
    };
    let format = DXGI_FORMAT(crate::resource::pc_format(words[0]) as i32);
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
    let dimension = match (srv,words[1]) {
        (_,2|3) => D3D12_FORMAT_SUPPORT1_TEXTURE1D,
        (true,4..=7)|(false,4|5) => D3D12_FORMAT_SUPPORT1_TEXTURE2D,
        (true,8)|(false,8) => D3D12_FORMAT_SUPPORT1_TEXTURE3D,
        (true,9|10) => D3D12_FORMAT_SUPPORT1_TEXTURECUBE,
        _ => return None,
    };
    // Block-compressed textures can be sampled even where the adapter
    // does not advertise an unfiltered Load operation. Their null view
    // must keep its original supported typed format.
    let access = if srv { D3D12_FORMAT_SUPPORT1_SHADER_LOAD.0 | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0 }
        else { D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 };
    if unsafe { device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT,
        (&mut support as *mut D3D12_FEATURE_DATA_FORMAT_SUPPORT).cast(),
        std::mem::size_of_val(&support) as u32) }.is_err()
        || support.Support1.0 & dimension.0 != dimension.0
        || support.Support1.0 & access == 0 { return None; }
    if srv {
        let mut w=[0u32;10];
        w[0]=words[0];w[1]=words[1];w[2]=5768;
        match words[1] {
            6 => {},
            7 => w[5]=1,
            3|5|10 => {w[5]=1;w[7]=1;},
            _ => w[5]=1,
        }
        let desc=srv_desc(&w);
        unsafe { device.CreateShaderResourceView(None::<&ID3D12Resource>,Some(&desc),at); }
    } else {
        let mut desc=null_uav_desc(Some(words[1]));
        desc.Format=format;
        if words[1]==8 {
            desc.Anonymous.Texture3D=D3D12_TEX3D_UAV {WSize:1,..Default::default()};
        }
        unsafe { device.CreateUnorderedAccessView(None::<&ID3D12Resource>,None::<&ID3D12Resource>,Some(&desc),at); }
    }
    Some(None)
}

fn null_buffer_plan(view: &View) -> Option<NativePrimary> {
    if !explicit_null_buffer(view) {
        return None;
    }
    let kind = view_elements(view)?;
    let (stride, raw, format) = kind;
    let unit = if raw { 4 } else if stride != 0 { u64::from(stride) } else {
        crate::resource::element(format)?.0
    };
    // Only the descriptor's shape matters: it has no backing allocation.
    // Use one legal element for the D3D12 description, with a zero logical
    // extent in the immutable shader metadata.
    native_primary_for_access(0, unit, stride, raw, format, unit,
        matches!(view, View::Shader(..)))
}

pub(super) fn make_explicit_null_buffer(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    extent: &mut [u32; 2],
) -> Option<Kept> {
    let plan = null_buffer_plan(view)?;
    let device = &host()?.device;
    let srv = matches!(view, View::Shader(..));
    if !plan.raw && plan.stride == 0
        && !matches!(plan.format.0, 41..=43) {
        // The three R32 scalar formats are mandatory. Other typed formats
        // must be supported for the relevant buffer view on this adapter.
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: plan.format, ..Default::default()
        };
        let needed = D3D12_FORMAT_SUPPORT1_BUFFER.0 | if srv {
            D3D12_FORMAT_SUPPORT1_SHADER_LOAD.0
        } else {
            D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0
        };
        if unsafe { device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&mut support as *mut D3D12_FEATURE_DATA_FORMAT_SUPPORT).cast(),
            std::mem::size_of_val(&support) as u32,
        ) }.is_err() || support.Support1.0 & needed != needed {
            return None;
        }
    }
    let write = |at, p: NativePrimary| {
        // SAFETY: the caller owns this CPU descriptor slot. A null resource
        // with a valid description is an explicit D3D12 null descriptor.
        unsafe {
            if srv {
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: p.format, ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: p.first, NumElements: p.count,
                            StructureByteStride: p.stride,
                            Flags: if p.raw { D3D12_BUFFER_SRV_FLAG_RAW } else { D3D12_BUFFER_SRV_FLAG_NONE },
                        }
                    },
                };
                device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at);
            } else {
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: p.format, ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: p.first, NumElements: p.count,
                            StructureByteStride: p.stride, CounterOffsetInBytes: 0,
                            Flags: if p.raw { D3D12_BUFFER_UAV_FLAG_RAW } else { D3D12_BUFFER_UAV_FLAG_NONE },
                        }
                    },
                };
                device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&desc), at);
            }
        }
    };
    write(at, plan);
    if let Some(twin) = twin {
        write(twin, NativePrimary { format: DXGI_FORMAT_R32_TYPELESS,
            first: 0, count: 1, stride: 0, raw: true });
    }
    *extent = [native_srv_extent_flags(plan, view_elements(view)?), 0];
    Some(None)
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
pub(super) fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        View::Constant(..) => {
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC::default();
            // SAFETY: a slot of our heap; a zero location makes a null view.
            return unsafe { host.device.CreateConstantBufferView(Some(&desc), at) };
        }
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device.CreateUnorderedAccessView(
            None::<&ID3D12Resource>,
            None::<&ID3D12Resource>,
            Some(&desc),
            at,
        )
    };
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
pub(super) fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
pub(super) fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: 1,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
pub(super) fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
pub(super) fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
}
