//! texture hosting.
use super::*;

/// Whether host copies are made on first use. On by default;
/// `SCARLETT_LAZY_TEXTURES=0` makes each when the title creates its texture,
/// as before.
#[cfg(windows)]
pub(super) fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_LAZY_TEXTURES").is_none_or(|v| v != "0"))
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
#[cfg(windows)]
pub(super) fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[cfg(windows)]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be): a descriptor slot written with a view of it waits
/// (`crate::descriptor::make_waiting`).
#[cfg(windows)]
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() || !lazy() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_none()
}

/// The host side of title texture `this`: made now if it is not there and
/// `make` says so. `None` for buffers and for textures the host refuses.
#[cfg(windows)]
pub(super) fn hosted(this: This, make: bool) -> Option<Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return None;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    if made.is_none() {
        if !make || r.host.refused.load(Relaxed) {
            return None;
        }
        // A speculative texture allocation failure starts an upload
        // cooldown, not a ban on mandatory render targets/depth/UAVs.
        // Those owners must still go through their real local admission.
        if crate::resource::pc_native_profile::enabled()
            && fills(&r.desc) && crate::residency::upload_refused() {
            return None;
        }
        // A reuse-funded pass cannot replace a backing that changed after
        // its eligibility check. Leave the texture due for a normal pass.
        if crate::residency::staging_reuse_only() {
            crate::residency::note_staging_deferred();
            return None;
        }
        let clear = r
            .host
            .clear
            .as_ref()
            .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
        // Levels on demand (`crate::tiles`): a texture the title places in
        // memory and fills, of a megabyte or more, that does not hold all
        // its levels now, is made without memory and given it level by
        // level. It does not hold them all if its memory is not all
        // mapped, if the next texture starts inside its span, or if a
        // view of it starts below level 0. Every other texture, and this
        // one if the card will not have it so, is made as before.
        const TEXTURE_2D: u32 = 3;
        let mut tiled = None;
        let mut texture = None;
        let shape_fits = fills(&r.desc)
            && r.desc.dimension == TEXTURE_2D
            && r.desc.depth_or_array_size == 1
            && r.desc.mip_levels > 1
            && r.desc.sample_count <= 1;
        if shape_fits && r.host.placed.load(Relaxed) && crate::tiles::wanted() {
            let bytes = footprint(&r.desc).map_or(0, |f| f.size);
            let start = r.data() as u64;
            // What the upload can read: a console layout, no XOR mode
            // (`crate::texture` `staging`).
            let readable =
                texture_layout(&r.desc).is_some_and(|t| !t.planes[0].layout.desc.swizzle.xor());
            let partly = readable
                && bytes >= crate::tiles::floor()
                && (!crate::texture::committed(r.data().cast_const(), bytes as usize)
                    || crate::descriptor::host::next_start(start, start.saturating_add(bytes))
                        .is_some()
                    || crate::descriptor::host::first_viewed(start).is_some_and(|first| first > 0));
            let reserved = if partly {
                match host_texture_as(&r.desc, r.host.state, clear, true) {
                    Ok(texture) => Some(texture),
                    Err(error) if crate::resource::pc_native_profile::enabled()
                        && error.code() == windows::Win32::Foundation::E_OUTOFMEMORY => return None,
                    Err(_) => None,
                }
            } else {
                None
            };
            let cut = reserved
                .as_ref()
                .zip(crate::host::host())
                .and_then(|(t, host)| {
                    crate::tiles::Tiled::make(&host.device, t, u32::from(r.desc.mip_levels))
                });
            // (Both or neither: a reserved texture the card will not cut
            // into tiles is dropped here, and the old kind is made below.)
            if cut.is_some() {
                tiled = cut;
                texture = reserved;
            }
        }
        // The levels views show ([`held_only`]), those of the slots shaders
        // pick by index among them.
        let mut base = 0;
        // A reserved texture already contains the full mip chain: never
        // assign it a nonzero base. From VIctory-NVIDIA e942896.
        if texture.is_none()
            && shape_fits
            && r.host.placed.load(Relaxed)
            && held_only()
            && alias_of(this).is_none()
        {
            let wanted = r.host.wanted.load(Relaxed);
            let viewed = crate::descriptor::host::first_viewed(r.data() as u64).unwrap_or(u32::MAX);
            let first = wanted.min(viewed);
            base = base_level(&r.desc, if first == u32::MAX { 0 } else { first });
        }
        let texture = match texture {
            Some(texture) => Ok(texture),
            None => host_texture(&r.desc.from_level(base), r.host.state, clear),
        };
        let texture = match texture {
            Ok(texture) => texture,
            Err(error) => {
                let retry = crate::resource::pc_native_profile::enabled()
                    && error.code() == windows::Win32::Foundation::E_OUTOFMEMORY;
                if retry {
                    // Preserve the resource identity and descriptor request.
                    // The next streaming pass retries after the budget cooldown.
                    crate::residency::allocation_error(&error);
                } else {
                    r.host.refused.store(true, Relaxed);
                }
                return None;
            }
        };
        let twin = match twin_texture(&r.desc, &texture) {
            Ok(twin) => twin,
            Err(error) => {
                tracing::error!(%error, resource = ?this, "texture backing not published: required twin unavailable");
                return None;
            }
        };
        // One line per depth texture with unordered access: its address is
        // the one target dumps and the captured frame's list of commands
        // name.
        if r.desc.flags & 6 == 6 {
            tracing::info!(
                resource = ?this,
                desc = ?r.desc,
                twin = twin.is_some(),
                "depth texture with unordered access"
            );
        }
        let state = crate::host::legal_state(&texture, crate::host::texture_state(r.host.state));
        let mut host = match tiled {
            Some(tiled) => HostTexture::new_tiled(texture, state, tiled),
            None => HostTexture::new(texture, state),
        };
        host.base = base;
        host.grown.store(r.host.grown.swap(false, Relaxed), Relaxed);
        if base > 0 {
            HELD[0].fetch_add(1, Relaxed);
            HELD[1].fetch_add(host.bytes, Relaxed);
            HELD[3].fetch_add(footprint(&r.desc).map_or(0, |f| f.size), Relaxed);
        }
        host.filled = fills(&r.desc);
        if host.filled {
            KINDS[0].fetch_add(1, Relaxed);
            KINDS[1].fetch_add(host.bytes, Relaxed);
        }
        if r.host.gone.load(Relaxed) {
            KINDS[4].fetch_add(1, Relaxed);
            KINDS[5].fetch_add(host.bytes, Relaxed);
        }
        KINDS[6].fetch_add(1, Relaxed);
        *made = Some((std::sync::Arc::new(host), twin));
        // Slots the title wrote with views of it while it had no host copy
        // are made before the next submission runs.
        crate::descriptor::texture_made(this as usize);
    }
    let now = crate::host::moment();
    if r.host.used.load(Relaxed) != now {
        r.host.used.store(now, Relaxed);
    }
    made.clone()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_made(this: This) -> Option<std::sync::Arc<HostTexture>> {
    made_copy(this)
}


#[cfg(all(test,windows,feature="diagnostics"))]
#[test]
#[ignore="native discrete GPU local residency and mandatory world target acceptance"]
fn native_world_targets_survive_optional_upload_cooldown() {
    use crate::resource::pc_native_profile::{Domain,domain,unified_memory};
    use windows::Win32::Foundation::E_OUTOFMEMORY;
    let version=std::env::var("SUNWARD_TEST_SDK_VERSION").unwrap().parse().unwrap();
    let path=std::ffi::CString::new(std::env::var("SUNWARD_TEST_SDK_RELATIVE").unwrap()).unwrap();
    crate::agility::configure(version,&path).unwrap();
    scarlett_core::logging::init("info");
    assert_eq!(crate::device::enable_pc_capabilities(),crate::object::S_OK);
    assert_eq!(crate::device::enable_pc_queue_profile(),crate::object::S_OK);
    assert_eq!(crate::device::enable_pc_native_resources(),crate::object::S_OK);
    assert_eq!(unified_memory(),Some(false));
    assert!(lazy(),"fixture requires lazy host copies");
    crate::host::pc_local_residency_probe().expect("real local admission, Evict, restore and readback");
    let host=crate::host::host().unwrap();
    let [budget,usage]=host.local_video_memory().unwrap();
    let projected=native_texture_pressure_usage(budget,usage).unwrap();
    assert!(projected>=usage);
    assert!(!room(Some([budget,budget,0,0])),"native reserve cannot be bypassed by legacy floor");
    let bytes=crate::upload::PendingReserve::new(4<<20).unwrap();
    struct Title(This);
    impl Drop for Title {
        fn drop(&mut self) {
            crate::object::slot::<extern "system" fn(This)->u32>(self.0,0x10)(self.0);
        }
    }
    let create=|offset, flags, format, width, height| {
        let d=ResourceDesc {dimension:3,alignment:0,width,height,
            depth_or_array_size:1,mip_levels:1,format,sample_count:1,sample_quality:0,layout:0,flags};
        let mut out=std::ptr::null();
        assert_eq!(create_at_address(std::ptr::null(),bytes.address() as u64+offset,&d,0,
            std::ptr::null(),&RESOURCE_IIDS[0],&mut out),S_OK);
        assert!(made_copy(out).is_none());
        Title(out)
    };
    let optional=create(0,0,28,64,64);
    let render_target=create(1<<20,1,28,64,64);
    // Exact format and dimensions of the first refused UAV in the Pass 47 log.
    let world_uav=create(2<<20,4,34,320,180);
    let oom=windows::core::Error::from_hresult(E_OUTOFMEMORY);
    crate::residency::allocation_error(&oom);
    assert!(crate::residency::upload_refused());
    assert!(host_copy(optional.0).is_none(),"speculative copy remains deferred");
    crate::residency::allocation_error(&oom);
    let rt=host_copy(render_target.0).expect("mandatory RT is not gated by streaming cooldown");
    assert_eq!(domain(&rt.texture),Domain::Local);
    assert!(crate::residency::upload_refused());
    crate::residency::allocation_error(&oom);
    let uav=host_copy(world_uav.0).expect("mandatory world UAV can still be admitted");
    assert_eq!(domain(&uav.texture),Domain::Local);
    assert!(crate::residency::upload_refused());
    let d=unsafe{uav.texture.GetDesc()};
    assert_eq!((d.Width,d.Height,d.Format.0),(320,180,34));
    assert!(unsafe{host.device.GetDeviceRemovedReason()}.is_ok());
    println!("PASS48_WORLD_HEADROOM_GPU real_budget={budget} real_usage={usage} projected_usage={projected} simulated_upload_oom=true optional_deferred=true mandatory_rt=true mandatory_uav=true local_readback=true");
}
