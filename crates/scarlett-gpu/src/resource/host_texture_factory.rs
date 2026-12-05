//! host texture factory.
use super::*;

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags.
#[cfg(windows)]
pub(super) fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
) -> windows::core::Result<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    host_texture_as(desc, state, clear, false)
}

/// [`host_texture`]; `reserved`: without memory of its own, to be given
/// tiles level by level (`crate::tiles`).
#[cfg(windows)]
pub(super) fn host_texture_as(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    reserved: bool,
) -> windows::core::Result<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    use windows::Win32::Graphics::Direct3D12::*;
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_OUTOFMEMORY};
    if desc.dimension == BUFFER {
        return Err(windows::core::Error::from_hresult(E_INVALIDARG));
    }
    let host = crate::host::host().ok_or_else(|| windows::core::Error::from_hresult(E_FAIL))?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        if d.flags & UNORDERED != 0 {
            DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // A texture the title fills, whose every subresource is uploaded before
    // anything reads it: cut from a block (what the piece held before shows
    // in no texel). Not one asked for without memory (levels on demand,
    // `crate::tiles`): a texture from a block is a committed one, which
    // cannot be given levels, so every such texture was made whole again.
    if !reserved
        && fills(desc)
        && d.sample_count <= 1
        && clear_value.is_none()
        && texture_layout(desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor())
        // SAFETY: the description has the host layout, as below.
        && let Some(t) = unsafe {
            crate::pool::texture(
                &host.device,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32),
            )
        }
    {
        crate::host::name(&t, || {
            format!(
                "texture {}x{} f{} flags {:#x} (in a block)",
                d.width, d.height, d.format, d.flags
            )
        });
        return Ok(t);
    }
    // Guest flags and age do not prove transience.
    crate::rt_alias::guest_candidate(
        d.flags,
        d.dimension,
        d.sample_count,
        u32::from(d.depth_or_array_size),
        u32::from(d.mip_levels),
        reserved,
    );
    if reserved {
        d.layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE.0 as u32;
    }
    let create = || -> windows::core::Result<ID3D12Resource> {
        let mut texture: Option<ID3D12Resource> = None;
        let initial = D3D12_RESOURCE_STATES(crate::host::legal_for(
            d.flags, crate::host::texture_state(state),
        ) as i32);
        // A committed texture must pass the same cheap preflight as a
        // DEFAULT buffer, before creating an object that cannot be resident.
        // Pooled textures above and reserved resources do not allocate a new
        // committed heap here. resident_local still rechecks the real owner.
        if !reserved {
            let native_desc = unsafe { (&raw const d).cast::<D3D12_RESOURCE_DESC>().read_unaligned() };
            crate::host::local_preflight(host, &native_desc)?;
        }
        unsafe {
            if reserved {
                host.device.CreateReservedResource((&raw const d).cast(), initial, None, &mut texture)?;
            } else {
                host.device.CreateCommittedResource(
                    &heap, crate::host::not_resident(), (&raw const d).cast(), initial,
                    clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()), &mut texture,
                )?;
            }
        }
        let texture = texture.ok_or_else(|| windows::core::Error::from_hresult(E_FAIL))?;
        if !reserved {
            crate::host::resident_local(&host.device, &texture)?;
        }
        Ok(texture)
    };
    // A failed unpublished resource has already been dropped before the
    // retry. Only safe empty pool blocks can be reclaimed here.
    let texture = crate::host::with_local_reclaim(
        create,
        |e| !reserved && crate::resource::pc_native_profile::enabled() && e.code() == E_OUTOFMEMORY,
        crate::pool::trim_local_for_allocation,
    ).inspect_err(|e| {
        crate::residency::allocation_error(e);
        use std::sync::atomic::{AtomicU64,Ordering};
        static FAILURES:AtomicU64=AtomicU64::new(0);
        let failed=FAILURES.fetch_add(1,Ordering::Relaxed)+1;
        if failed<=16 || failed.is_power_of_two() || e.code()!=E_OUTOFMEMORY{
            tracing::warn!(error = %e, desc = ?d, reserved, failed, "native texture allocation or residency refused");
        }
    })?;
    if !reserved {
        crate::host::mapped(&host.device)?;
    }
    {
        let t = &texture;
        // Dedicated committed textures only; pooled and reserved objects
        // require backing-level accounting to avoid double charging.
        if !reserved && crate::allocation_registry::tracking_enabled() {
            let bytes = host_bytes(t);
            if bytes != 0 && bytes != u64::MAX {
                let pending = crate::allocation_registry::begin(
                    crate::allocation_registry::Class::Texture,
                    bytes,
                    std::panic::Location::caller(),
                );
                crate::lifetime_notice::watch_allocation(t, pending);
            }
        }
        crate::host::name(t, || {
            format!(
                "texture {}x{} f{} flags {:#x}",
                d.width, d.height, d.format, d.flags
            )
        });
    }
    Ok(texture)
}
