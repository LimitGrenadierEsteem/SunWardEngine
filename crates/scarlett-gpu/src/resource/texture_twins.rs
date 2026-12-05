//! texture twins.
use super::*;

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// when a side is used after the other was written
/// (`HostList::twin_use`).
/// shortcut: whole textures are copied, not the mips and slices written.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::pass_plane`). Unordered access views of a multisampled
/// texture stay null.
#[cfg(windows)]
pub(crate) struct Twin {
    /// The colour texture and the state it is in, as a host copy's.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// Which side lacks what the other was written last, after the lists
    /// submitted so far: bit 0 the depth texture, bit 1 the twin.
    pub(crate) behind: std::sync::atomic::AtomicU32,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
}

#[cfg(windows)]
impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
#[cfg(windows)]
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it), and how often a
/// depth plane was used in the list that had written its twin, before the
/// pass (which runs when the list closes).
#[cfg(windows)]
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The colour twin of title texture `this`, if it has one.
#[cfg(windows)]
pub(crate) fn twin(this: This) -> Option<std::sync::Arc<Twin>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).and_then(|made| made.1)
}

/// The twin's texture, owned while an unordered access view is recorded.
#[cfg(windows)]
pub(crate) fn twin_resource(this: This) -> Option<std::sync::Arc<HostTexture>> {
    twin(this).map(|twin| twin.colour.clone())
}

/// The owned texture of the twin of the depth plane of `this`.
#[cfg(windows)]
pub(crate) fn twin_plane_resource(this: This) -> Option<std::sync::Arc<HostTexture>> {
    twin(this)?.plane.clone()
}

#[cfg(windows)]
use crate::host::with_local_reclaim;

/// Create an unpublished DEFAULT resource. No caller can observe it before
/// the residency and mapping checks succeed. Never replace it with RAM.
#[cfg(windows)]
fn resident_twin(
    device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
    desc: &ResourceDesc,
) -> windows::core::Result<windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    use windows::Win32::Foundation::{E_FAIL, E_OUTOFMEMORY};
    use windows::Win32::Graphics::Direct3D12::*;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let create = || {
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: ResourceDesc has the checked native D3D12 layout; the
        // output is local and is dropped on every error path.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                crate::host::not_resident(),
                std::ptr::from_ref(desc).cast(),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut texture,
            )?;
        }
        let texture = texture.ok_or_else(|| windows::core::Error::from_hresult(E_FAIL))?;
        crate::host::resident_local(device, &texture)?;
        Ok(texture)
    };
    let texture = with_local_reclaim(
        create,
        |error: &windows::core::Error| {
            crate::residency::allocation_error(error);
            crate::resource::pc_native_profile::enabled() && error.code() == E_OUTOFMEMORY
        },
        crate::pool::trim_local_for_allocation,
    )?;
    // Mapping failures are not allocation retries.
    crate::host::mapped(device)?;
    Ok(texture)
}

#[cfg(all(windows, test))]
mod residency_tests {
    use super::with_local_reclaim;
    use std::cell::Cell;

    #[test]
    fn twin_retries_oom_only_after_actual_reclamation() {
        let attempts = Cell::new(0);
        let got = with_local_reclaim(
            || {
                let n = attempts.get();
                attempts.set(n + 1);
                if n == 0 { Err(1) } else { Ok(7) }
            },
            |e| *e == 1,
            || 65536,
        );
        assert_eq!(got, Ok(7));
        assert_eq!(attempts.get(), 2);
    }

    #[test]
    fn twin_failure_without_reclamation_never_publishes_resource() {
        let attempts = Cell::new(0);
        let got: Result<(), i32> = with_local_reclaim(
            || { attempts.set(attempts.get() + 1); Err(1) },
            |e| *e == 1,
            || 0,
        );
        assert_eq!(got, Err(1));
        assert_eq!(attempts.get(), 1);
        let got: Result<(), i32> = with_local_reclaim(
            || Err(2),
            |e| *e == 1,
            || panic!("non-OOM must not reclaim"),
        );
        assert_eq!(got, Err(2));
    }

    #[test]
    fn twin_retry_is_bounded_even_if_oom_persists() {
        let attempts = Cell::new(0);
        let got: Result<(), i32> = with_local_reclaim(
            || { attempts.set(attempts.get() + 1); Err(1) },
            |e| *e == 1,
            || 65536,
        );
        assert_eq!(got, Err(1));
        assert_eq!(attempts.get(), 2);
    }
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. `SCARLETT_DEPTH_TWINS=0` makes none (such views stay null),
/// `SCARLETT_DEPTH_TWINS=stencil` only those of formats with a stencil
/// plane, `SCARLETT_DEPTH_TWINS=nodepth` none for the depth planes of such
/// formats.
#[cfg(windows)]
pub(super) fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> windows::core::Result<Option<std::sync::Arc<Twin>>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Foundation::E_FAIL;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return Ok(None);
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("SCARLETT_DEPTH_TWINS").is_none_or(|v| v != "0")) {
        return Ok(None);
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    static STENCIL_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let stencil_only = *STENCIL_ONLY
        .get_or_init(|| std::env::var_os("SCARLETT_DEPTH_TWINS").is_some_and(|v| v == "stencil"));
    if !stencil && stencil_only {
        return Ok(None);
    }
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return Ok(None);
    }
    let host = crate::host::host().ok_or_else(|| windows::core::Error::from_hresult(E_FAIL))?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let texture = resident_twin(&host.device, &d).inspect_err(|e| {
        TWINS[1].fetch_add(1, Relaxed);
        tracing::error!(error = %e, desc = ?d, "depth twin allocation or residency failed");
    })?;
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return Err(windows::core::Error::from_hresult(E_FAIL));
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    static NO_PLANE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let no_plane = *NO_PLANE
        .get_or_init(|| std::env::var_os("SCARLETT_DEPTH_TWINS").is_some_and(|v| v == "nodepth"));
    let plane = if stencil && !no_plane {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let texture = resident_twin(&host.device, &d).inspect_err(|e| {
            TWINS[1].fetch_add(1, Relaxed);
            tracing::error!(error = %e, desc = ?d, "depth plane twin allocation or residency failed");
        })?;
        crate::host::name(&texture, || {
            format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
        });
        Some(std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS)))
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Ok(Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::new(texture, UNORDERED_ACCESS)),
        behind: std::sync::atomic::AtomicU32::new(0),
        through,
        plane,
    })))
}
