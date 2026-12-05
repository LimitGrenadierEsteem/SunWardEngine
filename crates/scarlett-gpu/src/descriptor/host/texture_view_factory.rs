//! texture view factory.
use super::*;

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view of a typed texture in another format of its
/// family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong.
pub(super) fn fits(
    texture: &ID3D12Resource,
    mut format: Option<&mut DXGI_FORMAT>,
    unordered: bool,
) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless;
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if family(view) != family(own) {
        once!(view, own, "view format of another family");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        *format = d.Format;
    }
    true
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
pub(super) fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
pub(super) fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
pub(super) fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    make_twinned(view, at, None)
}

/// Bindless constants in the native metadata ABI are bounded RAW SRVs
/// of the original allocation. A D3D12 CBV's 256-byte alignment would
/// reject many title addresses; no aligned copy or guessed address is
/// needed. Table CBVs still use constant_at/scratch and the real CBV ABI.
pub(super) fn make_guest_view(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    extent: &mut [u32; 2],
) -> Option<Kept> {
    if crate::resource::pc_native_profile::enabled()
        && scarlett_shader::emit::native_view_extents()
        && let &View::Constant(address, size) = view
    {
        *extent = [0; 2];
        if size == 0 || address == 0 {
            // An unbacked CBV is an explicit null RAW view in this ABI.
            null_buffer_view(at);
            return Some(None);
        }
        if !super::buffer_view_factory::native_view_address(address, u64::from(size)) {
            constant_publication_refused(address, size, "invalid_address");
            return None;
        }
        let len = u64::from(size.min(64 << 10));
        // The size in a title CBV is a logical byte count, not the
        // physical RAW descriptor size. For example, 3453 bytes has a
        // one-byte final dword. The extent stays 3453 and the shader
        // checks its full requested access before reading. Only the
        // native descriptor's physical end is rounded, inside its owner.
        let shadow = crate::shadow::find(address, u64::from(size))
            .or_else(|| { constant_publication_refused(address,size,"backing"); None })?;
        let span = shadow.native_span(address, len)
            .or_else(|| { constant_publication_refused(address,size,"native_span"); None })?;
        let window = constant_raw_window(span.offset,len,shadow.width())
            .or_else(|| { constant_publication_refused(address,size,"physical_window"); None })?;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: window.first_dword, NumElements: window.dwords,
                    StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        unsafe { host()?.device.CreateShaderResourceView(&shadow.buffer, Some(&desc), at); }
        *extent = [(span.offset % 16) as u32, len as u32];
        return Some(Some(shadow.buffer.clone()));
    }
    make_twinned_extent(view, at, twin, extent)
}

fn constant_raw_window(offset:u64,len:u64,width:u64)->Option<RawViewWindow>{
    // Scalar constant loads are dword-aligned in the shader. Do not
    // manufacture unaligned reads or expose bytes after the logical end.
    offset.is_multiple_of(4).then(||RawViewWindow::plan(offset,len,width)).flatten()
}
fn constant_publication_refused(address:u64,size:u32,reason:&'static str){
    static COUNT:AtomicU64=AtomicU64::new(0);
    let count=COUNT.fetch_add(1,Ordering::Relaxed)+1;
    if count.is_power_of_two(){
        tracing::warn!(address=format_args!("{address:#x}"),size,reason,count,"native constant descriptor rejected");
    }
}
#[cfg(test)]
#[test]
fn odd_constant_extent_is_exact_and_physical_tail_is_bounded(){
    let w=constant_raw_window(4,3453,4096).unwrap();
    assert_eq!(w.logical_bytes,3453);
    assert_eq!(w.byte_bias,4);
    assert_eq!(u64::from(w.dwords)*4,3460);
    assert!(constant_raw_window(4,3453,3457).is_none());
    assert!(constant_raw_window(3,3453,4096).is_none());
}

/// [`make`]; `twin`: where the raw twin of a buffer view goes
/// ([`raw_twins`]; a constant buffer's is the same view again, other views
/// have none).
pub(super) fn make_twinned(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
) -> Option<Kept> {
    let mut extent = [0; 2];
    make_twinned_extent(view, at, twin, &mut extent)
}

pub(super) fn make_twinned_extent(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    twin: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    extent: &mut [u32; 2],
) -> Option<Kept> {
    *extent = [0; 2];
    let host = host()?;
    let device = &host.device;
    if let Some(empty) = empty_placed_view(view) {
        return make_twinned_extent(&empty, at, twin, extent);
    }
    if explicit_null_buffer(view) {
        return make_explicit_null_buffer(view, at, twin, extent);
    }
    if explicit_null_texture(view) {
        return make_explicit_null_texture(view, at);
    }
    match view {
        &View::Constant(address, size) => {
            let native = crate::resource::pc_native_profile::enabled();
            if size == 0 || (native && address == 0) {
                null_for(&View::Constant(0,0),at);
                if let Some(twin) = twin { null_for(&View::Constant(0,0),twin); }
                return Some(None);
            }
            if native && !super::buffer_view_factory::native_view_address(address, u64::from(size)) {
                constant_publication_refused(address, size, "invalid_address");
                return None;
            }
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let gpu = shadow.checked_gpu_range(address, u64::from(size.min(64 << 10)))?;
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant buffer not 256-byte aligned on the host"
                );
                return None;
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            let (base, width) = unsafe {
                (
                    shadow.buffer.GetGPUVirtualAddress(),
                    shadow.buffer.GetDesc().Width,
                )
            };
            if !cbv_span_ok(base, width, gpu, desc.SizeInBytes) {
                REFUSED_VIEWS.fetch_add(1, Ordering::Relaxed);
                once!(
                    gpu,
                    size,
                    width,
                    "rounded constant view outside native allocation"
                );
                return None;
            }
            // SAFETY: slots of our heap; the range lies in the host copy.
            unsafe {
                device.CreateConstantBufferView(Some(&desc), at);
                if let Some(twin) = twin {
                    device.CreateConstantBufferView(Some(&desc), twin);
                }
            }
            Some(Some(shadow.buffer.clone()))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                let texture = &copy.texture;
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() }.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::info!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits(texture, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                // Levels on demand (`crate::tiles`): a texture made level by
                // level is shown from the first level that is the title's
                // and has memory, if the title's view starts before it (a
                // level without memory reads zeros: a black texture). The
                // title's own view mostly starts there already.
                if let Some(first) = crate::resource::first_shown(resource)
                    && first > 0
                {
                    // SAFETY: a live resource.
                    let own = unsafe { texture.GetDesc() };
                    // The texture's own view (the title gave none): all of it.
                    let whole = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: own.Format,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: 5768,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV {
                                MostDetailedMip: 0,
                                MipLevels: u32::MAX,
                                PlaneSlice: 0,
                                ResourceMinLODClamp: 0.0,
                            },
                        },
                    };
                    crate::tiles::show_from(
                        desc.get_or_insert(whole),
                        first,
                        u32::from(own.MipLevels),
                    );
                }
                if copy.base > 0
                    && let Some(desc) = &mut desc
                {
                    // SAFETY: this is the exact native backing of the SRV.
                    let own_mips = u32::from(unsafe { texture.GetDesc() }.MipLevels);
                    from_base(desc, copy.base, own_mips);
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                crate::resource::audit_alias_descriptor(resource, &copy, at.ptr, "SRV");
                Some(Some(texture.clone()))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(Some(resource as usize), data as u64, len, srv_desc(desc), at, twin, extent)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(Some(resource as usize), data as u64, len, uav_desc(desc), at, twin, extent)
                    }
                    _ => None,
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::info!(
                        ?resource,
                        view = ?desc,
                        "unordered access view of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| {
                    let view = twin_uav(&twin.texture, desc.as_ref())?;
                    Some((twin, view))
                })
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    let view = twin_uav(&twin.texture, desc.as_ref())?;
                    Some((twin, view))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            let backing = texture;
            let texture = &backing.texture;
            if !fits(texture, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            crate::resource::audit_alias_descriptor(resource, &backing, at.ptr, "UAV");
            Some(Some(texture.clone()))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words);
            // SAFETY: a slot of our sampler heap.
            unsafe { device.CreateSampler(&desc, at) };
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                if *unordered || at != 0 {
                    // shortcut: unordered access to a texture the title placed
                    // itself is not mirrored; give it a resource as shader
                    // views of such textures get when a dispatch writes one.
                    // Each texture is said once (the first 64), with how many times
                    // such a view was asked for so far: what shaders write through
                    // them is lost.
                    static SAID: Mutex<std::collections::BTreeSet<u64>> =
                        Mutex::new(std::collections::BTreeSet::new());
                    static TIMES: std::sync::atomic::AtomicU64 =
                        std::sync::atomic::AtomicU64::new(0);
                    let times = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                    if (said.len() < 64 && said.insert(at)) || times.is_power_of_two() {
                        tracing::warn!(
                            address = format_args!("{at:#x}"),
                            unordered = *unordered,
                            times,
                            "placed texture view not mirrored (null): resource {resource:?}, view {:?}",
                            &desc[..10]
                        );
                    }
                }
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            // An empty title buffer: nothing to view, and no host copy to
            // look for (#70: such views were in flight at device removals).
            if len == 0 {
                return None;
            }
            if *unordered {
                buffer_uav(None, address, len, uav_desc(words), at, twin, extent)
            } else {
                buffer_srv(None, address, len, srv_desc(words), at, twin, extent)
            }
        }
    }
}

/// The view `desc` of a texture, of a host copy of its levels from `base`
/// on (`crate::resource::held_only`). What it shows of larger ones, if any,
/// is left out.
pub(super) fn from_base(desc: &mut D3D12_SHADER_RESOURCE_VIEW_DESC, base: u32, own_mips: u32) {
    let rebase = |most: &mut u32, levels: &mut u32, lod: &mut f32| {
        (*most, *levels, *lod) = rebase_mips(*most, *levels, *lod, base, own_mips);
    };
    match desc.ViewDimension {
        D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2D };
            rebase(
                &mut t.MostDetailedMip,
                &mut t.MipLevels,
                &mut t.ResourceMinLODClamp,
            );
        }
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
            // SAFETY: the member its dimension says.
            let t = unsafe { &mut desc.Anonymous.Texture2DArray };
            rebase(
                &mut t.MostDetailedMip,
                &mut t.MipLevels,
                &mut t.ResourceMinLODClamp,
            );
        }
        _ => {}
    }
}

/// Adapt the title's mip range to the actual native resource, including
/// the all-remaining-mips sentinel. From VIctory-NVIDIA e942896.
fn rebase_mips(most: u32, levels: u32, lod: f32, base: u32, own_mips: u32) -> (u32, u32, f32) {
    let lost = base.saturating_sub(most);
    let mut most = most.saturating_sub(base);
    if own_mips != 0 {
        most = most.min(own_mips - 1);
    }
    let mut levels = levels;
    if levels != u32::MAX {
        levels = levels.saturating_sub(lost).max(1);
        if own_mips != 0 {
            levels = levels.min(own_mips - most);
        }
    }
    (most, levels, (lod - base as f32).max(0.0))
}

#[cfg(test)]
mod mip_tests {
    use super::*;
    #[test]
    fn native_mip_ranges_stay_in_bounds() {
        for base in 0..=16 {
            for own in 1..=16 {
                for first in [0, 1, 7, 16, 31, u32::MAX] {
                    for count in [0, 1, 2, 7, 16, u32::MAX] {
                        let (m, n, lod) = rebase_mips(first, count, 8.5, base, own);
                        assert!(m < own);
                        if count == u32::MAX {
                            assert_eq!(n, u32::MAX);
                        } else {
                            assert!(n >= 1 && n <= own - m);
                        }
                        assert_eq!(lod, (8.5 - base as f32).max(0.0));
                    }
                }
            }
        }
        assert_eq!(rebase_mips(99, 99, 10.0, 3, 4), (3, 1, 7.0));
        assert_eq!(rebase_mips(1, 4, 0.0, 3, 10), (0, 2, 0.0));
    }
}
