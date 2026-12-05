//! PC hardware queries adapted to the pinned title's feature ABI.
//! Keep the established adapter ceiling and reserved guest extension word.
use std::ffi::c_void;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL,D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use super::{FeatureLevels, OPTIONS, E_INVALIDARG, E_NOTIMPL, HRESULT, S_OK, UNSUPPORTED};

fn ask<T>(device: &ID3D12Device, feature: D3D12_FEATURE, value: &mut T) -> HRESULT {
    // SAFETY: all callers pass the matching SDK-defined structure.
    match unsafe { device.CheckFeatureSupport(feature,(value as *mut T).cast(),size_of::<T>() as u32) } {
        Ok(()) => S_OK,
        Err(e) => e.code().0,
    }
}

fn effective_options(o: &D3D12_FEATURE_DATA_D3D12_OPTIONS) -> [u32;16] {
    let raw = [
        u32::from(o.DoublePrecisionFloatShaderOps.as_bool()),
        u32::from(o.OutputMergerLogicOp.as_bool()),
        o.MinPrecisionSupport.0 as u32,
        o.TiledResourcesTier.0 as u32,
        o.ResourceBindingTier.0 as u32,
        u32::from(o.PSSpecifiedStencilRefSupported.as_bool()),
        u32::from(o.TypedUAVLoadAdditionalFormats.as_bool()),
        u32::from(o.ROVsSupported.as_bool()),
        o.ConservativeRasterizationTier.0 as u32,
        o.MaxGPUVirtualAddressBitsPerResource,
        u32::from(o.StandardSwizzle64KBSupported.as_bool()),
        0,
        o.CrossNodeSharingTier.0 as u32,
        u32::from(o.CrossAdapterRowMajorTextureSupported.as_bool()),
        u32::from(o.VPAndRTArrayIndexFromAnyShaderFeedingRasterizerSupportedWithoutGSEmulation.as_bool()),
        o.ResourceHeapTier.0 as u32,
    ];
    // Precision is a bitmask. Other values are booleans, ordinal tiers or widths.
    std::array::from_fn(|i| if i==2 {raw[i]&OPTIONS[i]} else {raw[i].min(OPTIONS[i])})
}

pub(super) fn topology(device: &ID3D12Device) -> Result<[u32;3],HRESULT> {
    let mut a=D3D12_FEATURE_DATA_ARCHITECTURE::default();
    let hr=ask(device,D3D12_FEATURE_ARCHITECTURE,&mut a);
    if hr<0 {return Err(hr);}
    Ok([u32::from(a.TileBasedRenderer.as_bool()),u32::from(a.UMA.as_bool()),
        u32::from(a.CacheCoherentUMA.as_bool())])
}

/// Caller has checked pointer, feature and exact ABI size.
pub(super) fn query(device: &ID3D12Device,feature:u32,data:*mut c_void)->HRESULT {
    match feature {
        0 => {
            let mut native=D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            let hr=ask(device,D3D12_FEATURE_D3D12_OPTIONS,&mut native);
            if hr>=0 {unsafe {data.cast::<[u32;16]>().write_unaligned(effective_options(&native))};}
            hr
        }
        1 => {
            let mut q=unsafe {data.cast::<[u32;4]>().read_unaligned()};
            if q[0]!=0 {return E_INVALIDARG;}
            match topology(device) {
                Ok(a)=>{q[1..].copy_from_slice(&a);unsafe {data.cast::<[u32;4]>().write_unaligned(q)};S_OK}
                Err(hr)=>hr,
            }
        }
        2 => {
            let mut q=unsafe {data.cast::<FeatureLevels>().read_unaligned()};
            if q.requested.is_null() || q.count==0 || q.count>64 {return E_INVALIDARG;}
            let mut levels=[D3D_FEATURE_LEVEL_11_0;64];
            let mut len=0;
            for i in 0..q.count as usize {
                let v=unsafe {q.requested.add(i).read_unaligned()};
                if matches!(v,0x9100|0x9200|0x9300|0xa000|0xa100|0xb000|0xb100|0xc000|0xc100|0xc200) {
                    levels[len]=D3D_FEATURE_LEVEL(v as i32);len+=1;
                }
            }
            if len==0 {return UNSUPPORTED;}
            let mut native=D3D12_FEATURE_DATA_FEATURE_LEVELS {
                NumFeatureLevels:len as u32,pFeatureLevelsRequested:levels.as_ptr(),
                MaxSupportedFeatureLevel:D3D_FEATURE_LEVEL(0),
            };
            let hr=ask(device,D3D12_FEATURE_FEATURE_LEVELS,&mut native);
            if hr>=0 {q.highest=native.MaxSupportedFeatureLevel.0 as u32;
                unsafe {data.cast::<FeatureLevels>().write_unaligned(q)};}
            hr
        }
        3 => {
            let mut q=unsafe {data.cast::<[u32;3]>().read_unaligned()};
            let mut native=D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                Format:DXGI_FORMAT(crate::resource::pc_format(q[0]) as i32),..Default::default()
            };
            let hr=ask(device,D3D12_FEATURE_FORMAT_SUPPORT,&mut native);
            if hr>=0 {q[1]=native.Support1.0 as u32;q[2]=native.Support2.0 as u32;
                unsafe {data.cast::<[u32;3]>().write_unaligned(q)};}
            hr
        }
        4 => {
            let mut q=unsafe {data.cast::<[u32;4]>().read_unaligned()};
            let mut native=D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS {
                Format:DXGI_FORMAT(crate::resource::pc_format(q[0]) as i32),SampleCount:q[1],
                Flags:D3D12_MULTISAMPLE_QUALITY_LEVEL_FLAGS(q[2] as i32),NumQualityLevels:0,
            };
            let hr=ask(device,D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,&mut native);
            if hr>=0 {q[3]=native.NumQualityLevels;unsafe {data.cast::<[u32;4]>().write_unaligned(q)};}
            hr
        }
        _=>E_NOTIMPL,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_options_do_not_invent_support() {
        let o=D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        assert_eq!(effective_options(&o),[0;16]);
        let mut o=o;
        o.MaxGPUVirtualAddressBitsPerResource=48;
        o.ResourceBindingTier=D3D12_RESOURCE_BINDING_TIER_3;
        o.MinPrecisionSupport=D3D12_SHADER_MIN_PRECISION_SUPPORT(3);
        let q=effective_options(&o);
        assert_eq!((q[2],q[4],q[9],q[11]),(2,3,40,0));
    }
}
