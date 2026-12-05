//! Immutable typed nulls selected by the guest-mapping shader ABI.
use super::*;
use scarlett_shader::emit::{GuestNullFormat, GuestNullSpec};

enum NullDescriptor {
    Shader(D3D12_SHADER_RESOURCE_VIEW_DESC),
    Unordered(D3D12_UNORDERED_ACCESS_VIEW_DESC),
    Constant(D3D12_CONSTANT_BUFFER_VIEW_DESC),
}

/// A descriptor's native class, dimension and structured stride must match
/// its annotated shader handle even when its resource is null. A single
/// Texture2D SRV cannot safely substitute for raw buffers, UAVs or CBVs.
fn null_descriptor(spec: GuestNullSpec) -> Option<NullDescriptor> {
    let (format, stride, raw) = match spec.format {
        GuestNullFormat::Constant if spec.kind == 13 && !spec.uav => {
            return Some(NullDescriptor::Constant(
                D3D12_CONSTANT_BUFFER_VIEW_DESC::default(),
            ));
        }
        GuestNullFormat::Constant => return None,
        GuestNullFormat::Raw if spec.kind == 11 => (DXGI_FORMAT_R32_TYPELESS, 0, true),
        GuestNullFormat::Raw => return None,
        GuestNullFormat::Structured(stride)
            if spec.kind == 12 && (4..=2048).contains(&stride) && stride.is_multiple_of(4) =>
        {
            (DXGI_FORMAT_UNKNOWN, stride, false)
        }
        GuestNullFormat::Structured(_) => return None,
        GuestNullFormat::Float4 => (DXGI_FORMAT_R32G32B32A32_FLOAT, 0, false),
        GuestNullFormat::Uint32 => (DXGI_FORMAT_R32_UINT, 0, false),
        // SM 6.6 typed 64-bit atomic handles use this native representation.
        GuestNullFormat::Uint64 => (DXGI_FORMAT_R32G32_UINT, 0, false),
    };
    if spec.uav {
        let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ..Default::default()
        };
        desc.ViewDimension = match spec.kind {
            1 => {
                desc.Anonymous.Texture1D = D3D12_TEX1D_UAV::default();
                D3D12_UAV_DIMENSION_TEXTURE1D
            }
            2 => {
                desc.Anonymous.Texture2D = D3D12_TEX2D_UAV::default();
                D3D12_UAV_DIMENSION_TEXTURE2D
            }
            4 => {
                desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                    WSize: 1,
                    ..Default::default()
                };
                D3D12_UAV_DIMENSION_TEXTURE3D
            }
            6 => {
                desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                    ArraySize: 1,
                    ..Default::default()
                };
                D3D12_UAV_DIMENSION_TEXTURE1DARRAY
            }
            7 => {
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                    ArraySize: 1,
                    ..Default::default()
                };
                D3D12_UAV_DIMENSION_TEXTURE2DARRAY
            }
            10..=12 => {
                desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
                    NumElements: 1,
                    StructureByteStride: stride,
                    Flags: if raw {
                        D3D12_BUFFER_UAV_FLAG_RAW
                    } else {
                        D3D12_BUFFER_UAV_FLAG_NONE
                    },
                    ..Default::default()
                };
                D3D12_UAV_DIMENSION_BUFFER
            }
            _ => return None,
        };
        Some(NullDescriptor::Unordered(desc))
    } else {
        let mut desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            ..Default::default()
        };
        desc.ViewDimension = match spec.kind {
            1 => {
                desc.Anonymous.Texture1D = D3D12_TEX1D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                };
                D3D12_SRV_DIMENSION_TEXTURE1D
            }
            2 => {
                desc.Anonymous.Texture2D = D3D12_TEX2D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                };
                D3D12_SRV_DIMENSION_TEXTURE2D
            }
            4 => {
                desc.Anonymous.Texture3D = D3D12_TEX3D_SRV {
                    MipLevels: 1,
                    ..Default::default()
                };
                D3D12_SRV_DIMENSION_TEXTURE3D
            }
            5 => {
                desc.Anonymous.TextureCube = D3D12_TEXCUBE_SRV {
                    MipLevels: 1,
                    ..Default::default()
                };
                D3D12_SRV_DIMENSION_TEXTURECUBE
            }
            6 => {
                desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV {
                    MipLevels: 1,
                    ArraySize: 1,
                    ..Default::default()
                };
                D3D12_SRV_DIMENSION_TEXTURE1DARRAY
            }
            7 => {
                desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV {
                    MipLevels: 1,
                    ArraySize: 1,
                    ..Default::default()
                };
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY
            }
            10..=12 => {
                desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
                    NumElements: 1,
                    StructureByteStride: stride,
                    Flags: if raw {
                        D3D12_BUFFER_SRV_FLAG_RAW
                    } else {
                        D3D12_BUFFER_SRV_FLAG_NONE
                    },
                    ..Default::default()
                };
                D3D12_SRV_DIMENSION_BUFFER
            }
            _ => return None,
        };
        Some(NullDescriptor::Shader(desc))
    }
}

impl HostHeap {
    /// Called only during construction, before this heap can be bound.
    /// Runtime writers reject every bank slot; CPU handles remain available
    /// here so initialization does not pass through a writable-slot escape.
    pub(super) fn fill_null_bank(&self) -> Option<()> {
        if self.sampler || !self.is_virtualized() {
            return None;
        }
        let device = &host()?.device;
        for offset in 0..scarlett_shader::emit::GUEST_VIEW_NULL_BANK_COUNT {
            let index = self.null_slot.checked_sub(offset)?;
            if index < self.null_bank_start {
                return None;
            }
            let at = self.cpu(index)?;
            let spec = scarlett_shader::emit::guest_view_null_spec(offset)?;
            // SAFETY: this constructor owns the entire live native heap;
            // the index is inside its immutable bank and null resources are
            // valid with the explicit matching descriptor descriptions.
            unsafe {
                match null_descriptor(spec)? {
                    NullDescriptor::Shader(desc) => {
                        device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
                    }
                    NullDescriptor::Unordered(desc) => device.CreateUnorderedAccessView(
                        None::<&ID3D12Resource>,
                        None::<&ID3D12Resource>,
                        Some(&desc),
                        at,
                    ),
                    NullDescriptor::Constant(desc) => {
                        device.CreateConstantBufferView(Some(&desc), at)
                    }
                }
            }
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_shader_null_spec_has_a_matching_native_descriptor() {
        let mut classes = [0; 3];
        for offset in 0..scarlett_shader::emit::GUEST_VIEW_NULL_BANK_COUNT {
            let spec = scarlett_shader::emit::guest_view_null_spec(offset).unwrap();
            match null_descriptor(spec).expect("shader and native bank layouts agree") {
                NullDescriptor::Shader(desc) => {
                    assert!(!spec.uav);
                    assert_ne!(desc.ViewDimension, D3D12_SRV_DIMENSION_UNKNOWN);
                    classes[0] += 1;
                    if let GuestNullFormat::Structured(stride) = spec.format {
                        assert_eq!(desc.Format, DXGI_FORMAT_UNKNOWN);
                        assert_eq!(desc.ViewDimension, D3D12_SRV_DIMENSION_BUFFER);
                        assert_eq!(unsafe { desc.Anonymous.Buffer.StructureByteStride }, stride);
                    }
                }
                NullDescriptor::Unordered(desc) => {
                    assert!(spec.uav);
                    assert_ne!(desc.ViewDimension, D3D12_UAV_DIMENSION_UNKNOWN);
                    classes[1] += 1;
                    if let GuestNullFormat::Structured(stride) = spec.format {
                        assert_eq!(desc.Format, DXGI_FORMAT_UNKNOWN);
                        assert_eq!(desc.ViewDimension, D3D12_UAV_DIMENSION_BUFFER);
                        assert_eq!(unsafe { desc.Anonymous.Buffer.StructureByteStride }, stride);
                    }
                }
                NullDescriptor::Constant(desc) => {
                    assert!(!spec.uav);
                    assert_eq!(spec.kind, 13);
                    assert_eq!(desc.BufferLocation, 0);
                    classes[2] += 1;
                }
            }
        }
        assert_eq!(classes, [520, 529, 1]);
        assert!(
            scarlett_shader::emit::guest_view_null_spec(
                scarlett_shader::emit::GUEST_VIEW_NULL_BANK_COUNT
            )
            .is_none()
        );
    }
}
