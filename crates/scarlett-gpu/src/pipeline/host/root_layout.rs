//! Canonical identity of the version-1.1 root signature built by Sunward.
//! Hash only initialized semantic fields, never padding or host pointers.
use super::*;

pub(super) unsafe fn key(
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
) -> Option<[u8; 32]> {
    // All values are fixed-width words, so a sequence is unambiguous.
    // The factory uses version 1.1, node mask 0, and fixed bindless flags.
    let mut words = Vec::<u32>::with_capacity(4 + params.len() * 8 + samplers.len() * 13);
    words.extend([
        1,
        u32::from(compute),
        params.len().try_into().ok()?,
        samplers.len().try_into().ok()?,
    ]);
    for p in params {
        words.extend([p.ParameterType.0 as u32, p.ShaderVisibility.0 as u32]);
        // SAFETY: caller provides the active union arm indicated by ParameterType,
        // with live descriptor ranges for tables for the duration of this call.
        unsafe {
            match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                    let c = p.Anonymous.Constants;
                    words.extend([c.ShaderRegister, c.RegisterSpace, c.Num32BitValues]);
                }
                D3D12_ROOT_PARAMETER_TYPE_CBV
                | D3D12_ROOT_PARAMETER_TYPE_SRV
                | D3D12_ROOT_PARAMETER_TYPE_UAV => {
                    let d = p.Anonymous.Descriptor;
                    words.extend([d.ShaderRegister, d.RegisterSpace, d.Flags.0 as u32]);
                }
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                    let t = p.Anonymous.DescriptorTable;
                    words.push(t.NumDescriptorRanges);
                    if t.NumDescriptorRanges != 0 {
                        if t.pDescriptorRanges.is_null() {
                            return None;
                        }
                        for r in std::slice::from_raw_parts(
                            t.pDescriptorRanges,
                            t.NumDescriptorRanges as usize,
                        ) {
                            words.extend([
                                r.RangeType.0 as u32,
                                r.NumDescriptors,
                                r.BaseShaderRegister,
                                r.RegisterSpace,
                                r.Flags.0 as u32,
                                r.OffsetInDescriptorsFromTableStart,
                            ]);
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    for s in samplers {
        words.extend([
            s.Filter.0 as u32,
            s.AddressU.0 as u32,
            s.AddressV.0 as u32,
            s.AddressW.0 as u32,
            s.MipLODBias.to_bits(),
            s.MaxAnisotropy,
            s.ComparisonFunc.0 as u32,
            s.BorderColor.0 as u32,
            s.MinLOD.to_bits(),
            s.MaxLOD.to_bits(),
            s.ShaderRegister,
            s.RegisterSpace,
            s.ShaderVisibility.0 as u32,
        ]);
    }
    // SAFETY: u32 words have no padding, are initialized, and the byte slice
    // remains within the allocation. This identity is in-process only.
    let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 4) };
    Some(*blake3::hash(bytes).as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn table(r: &D3D12_DESCRIPTOR_RANGE1) -> D3D12_ROOT_PARAMETER1 {
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: r,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        }
    }
    #[test]
    fn layout_key_excludes_pointers_and_includes_table_and_sampler_fields() {
        let a = D3D12_DESCRIPTOR_RANGE1 {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: 1,
            BaseShaderRegister: 3,
            RegisterSpace: 5,
            Flags: D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE,
            OffsetInDescriptorsFromTableStart: 0,
        };
        let b = a;
        let mut c = a;
        c.BaseShaderRegister += 1;
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            MaxLOD: 16.,
            ..Default::default()
        };
        let mut other = sampler;
        other.MipLODBias = 1.;
        // SAFETY: all table ranges remain alive for the complete lookup.
        unsafe {
            let k = key(&[table(&a)], &[sampler], true).unwrap();
            assert_eq!(Some(k), key(&[table(&b)], &[sampler], true));
            assert_ne!(Some(k), key(&[table(&c)], &[sampler], true));
            assert_ne!(Some(k), key(&[table(&a)], &[other], true));
            assert_ne!(Some(k), key(&[table(&a)], &[sampler], false));
            assert_ne!(Some(k), key(&[table(&a)], &[], true));
        }
    }
    #[test]
    fn layout_key_preserves_parameter_order_visibility_and_constant_size() {
        let a = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 1,
                    Num32BitValues: 4,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_VERTEX,
        };
        let mut b = a;
        b.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        let mut c = a;
        c.Anonymous = D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: 1,
                Num32BitValues: 5,
            },
        };
        // SAFETY: all parameters hold their active, pointer-free union arm.
        unsafe {
            assert_ne!(key(&[a, b], &[], false), key(&[b, a], &[], false));
            assert_ne!(key(&[a], &[], false), key(&[b], &[], false));
            assert_ne!(key(&[a], &[], false), key(&[c], &[], false));
        }
    }
}
