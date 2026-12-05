//! upload recording.
use super::*;

/// [`upload`] of the levels from `first` on, the ones a view shows: of a
/// texture the title placed there may be no memory of the larger ones, and
/// what lies there is another texture's. (After scarlett-amd 4436f8f1.)
pub(crate) fn upload_from(list: &HostList, resource: This, first: u32) {
    let first = if crate::resource::held_only() {
        first
    } else {
        0
    };
    let host_written = HOST_WRITTEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&(resource as usize)));
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    if host_written {
        return;
    }
    // Once a list for each first level; not again for one that the list's
    // upload of larger ones held too. A reuse attempt may defer, so only
    // commit its list-use markers after staging and eligibility succeed.
    let reuse_only = crate::residency::staging_reuse_only();
    let staged_before = if reuse_only {
        staged_from(resource)
    } else {
        u32::MAX
    };
    if !reuse_only {
        if !list.first_use(1 << 63 | (resource as usize) << 4 | first as usize & 15) {
            return;
        }
        if !list.first_use(resource as usize) && staged_from(resource) <= first {
            return;
        }
    }
    let Some(copy) = crate::resource::host_copy(resource) else {
        return;
    };
    // The current backing may differ from the pass's earlier snapshot.
    // Tiled copies can grow residency outside the upload pool.
    if crate::residency::staging_reuse_only() && copy.tiled.is_some() {
        crate::residency::note_staging_deferred();
        return;
    }
    let texture = &copy.texture;
    ahead::listed(&copy);
    let Some(staging) = staging(resource, &copy, first) else {
        return;
    };
    // Movie planes allocate per-list upload buffers. On-demand staging
    // can acquire tiles at submission; neither belongs to this reuse slice.
    if crate::residency::staging_reuse_only() && (staging.on_demand || staging.movie_plane()) {
        crate::residency::note_staging_deferred();
        return;
    }
    if reuse_only {
        if !list.first_use(1 << 63 | (resource as usize) << 4 | first as usize & 15) {
            return;
        }
        if !list.first_use(resource as usize) && staged_before <= first {
            return;
        }
    }
    use std::sync::atomic::Ordering::Relaxed;
    let baking = BAKING.get();
    if baking {
        staging.exact.store(true, Relaxed);
    }
    let picking = PICKING.get();
    if picking.is_none() {
        // A draw samples it through a table: kept and checked from here on.
        staging.once.store(false, Relaxed);
    }
    staging.used.store(crate::host::moment(), Relaxed);
    // Levels on demand: a view of the texture now starts at another
    // level, or another texture now starts inside its span, with no byte
    // of its memory changed. The levels are judged anew: detiled again at
    // this list's submission, and uploaded by this list.
    if staging.on_demand && staging.judgement() != staging.judged() {
        staging.forget();
        staging.dirty.store(true, Relaxed);
    }
    // Levels on demand: the last upload left a held level without tiles
    // (the card had no room, or no heap could be had), and nothing else
    // would record an upload again until the title writes the texture: the
    // level stayed empty, the texture blurred or black. Asked again about
    // once a second, and only when the card has room; the staging buffer
    // still holds the level's bytes.
    if staging.on_demand {
        let since = staging.waiting.load(Relaxed);
        if since != 0 && crate::host::long_ago(since, 1000, 2) {
            if crate::resource::room_lately() {
                staging.waiting.store(0, Relaxed);
                staging.dirty.store(true, Relaxed);
                crate::tiles::STATS[10].fetch_add(1, Relaxed);
            } else {
                staging.waiting.store(crate::host::moment().max(1), Relaxed);
            }
        }
    }
    // The video decoder cycles CPU-written linear plane buffers. Keep a
    // dedicated per-list upload buffer through the list's GPU fence so
    // concurrent frames never overwrite each other or stall on staging hashes.
    if staging.movie_plane() {
        let (at, len) = staging.memory();
        let footprint = staging.footprints[0].Footprint;
        let pitch = footprint.RowPitch as usize;
        let bytes = pitch * staging.rows[0] as usize;
        let plane = staging.clone();
        let Some(source) = list.plane_upload(bytes as u64, (at, len), move |dst| {
            fill_plane(&plane.layout, at, len, dst, bytes, pitch);
        }) else {
            once!("no upload buffer for a CPU-written movie plane");
            return;
        };
        record_upload(list, resource, texture, &staging, &source, 0);
        staging.uploaded.store(true, Relaxed);
        return;
    }
    // The host texture has the staging buffer's contents: only the check
    // at submission is left, and what it finds changed the next list that
    // samples the texture uploads (a frame late where every list of the
    // frame was recorded before that check). During a one-shot bake we
    // always record the copy so any change found at submission lands in
    // VRAM before the bake draw executes.
    if !baking && staging.uploaded.load(Relaxed) && !staging.dirty.load(Relaxed) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexSkipped, 1);
        if super::prelude_upload::enabled()
            && !reuse_only
            && picking.is_none()
            && !staging.on_demand
            && copy.flags() & 7 == 0
            && !copy.grown.load(Relaxed)
            && crate::resource::alias_of(resource).is_none()
        {
            list.defer_texture_prelude(staging, copy);
        } else {
            list.defer_texture(staging);
        }
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::TexUploads, 1);
    if no_wait() && fill_unlocked() {
        let there = match picking {
            Some(there) if there != u64::MAX => there,
            _ => mapped_bytes(staging.memory, staging.read),
        };
        staging.expected.store(there, Relaxed);
    }
    record_upload(
        list,
        resource,
        texture,
        &staging,
        &staging.buffer,
        staging.base,
    );
    // When the list is submitted, its copy takes what the staging buffer
    // holds by then: noted before the check below, which sets `dirty`
    // again if it detiles (the next list then uploads once more).
    {
        let staging = staging.clone();
        list.defer_host(move || {
            staging.uploaded.store(true, Relaxed);
            staging.dirty.store(false, Relaxed);
        });
    }
    // A host copy that took the place of one with fewer levels: the slots
    // that show that one are made again once this upload has run.
    if staging.first == staging.level0 && copy.grown.swap(false, Relaxed) {
        let start = staging.memory as u64;
        list.defer_host(move || crate::descriptor::host::levels_changed_after(start));
    }
    let noted = staging.clone();
    // Levels on demand (`crate::tiles`): after the check below, in the
    // order of this list's steps, and before the list is executed, the
    // levels the staging buffer holds as the title's are given the card's
    // memory if they have none. The list copies every level, so each one
    // given here is written whole by it (the rest are copies into no
    // memory, which the card drops).
    let on_demand = if staging.on_demand {
        crate::resource::host_tiled(resource)
    } else {
        None
    };
    let Some(on_demand) = on_demand else {
        // Once per submission however many of its lists sample the texture.
        list.defer_texture(staging);
        // Then what the list's copy puts in the host copy is known.
        list.defer_host(move || noted.note_held());
        return;
    };
    list.defer_texture(staging.clone());
    list.defer_host(move || {
        let waiting = on_demand.uploaded(staging.detiled.load(Relaxed), staging.memory as u64);
        staging.waiting.store(
            if waiting {
                crate::host::moment().max(1)
            } else {
                0
            },
            Relaxed,
        );
        // A texture picked by index has no staging buffer after this
        // upload: its slots are made due again by the texture pass.
        if waiting {
            crate::descriptor::host::levels_waiting(staging.memory as u64);
        }
    });
}

pub(super) fn record_upload(
    list: &HostList,
    resource: This,
    texture: &ID3D12Resource,
    staging: &Arc<Staging>,
    source: &ID3D12Resource,
    base: u64,
) {
    use std::sync::atomic::Ordering::Relaxed;
    const COPY_DEST: u32 = 0x400;
    if let Some(piece) = &staging._piece {
        if !crate::pool::exact_staging_reuse_enabled()
            || (source == &staging.buffer && base == staging.base)
        {
            piece.note_graphics_recording();
            if crate::pool::exact_staging_reuse_enabled() {
                list.retain_staging_recording(staging);
            }
        }
    }
    // A texture cut from a block may lie where another did: what the card
    // holds of that one is done with before the first upload into this one.
    if crate::pool::on() && !staging.uploaded.load(Relaxed) {
        let aliasing = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    // SAFETY: a borrowed pointer the barrier never releases.
                    pResourceAfter: unsafe { std::mem::transmute_copy(texture) },
                }),
            },
        };
        // SAFETY: an open list and a live texture.
        unsafe { list.list.ResourceBarrier(&[aliasing]) };
    }
    crate::list::ensure_state(list, resource, COPY_DEST);
    // The staging/plane upload buffer lives until the list is reset.
    record_regions(
        &list.list,
        texture,
        staging,
        source,
        base,
        |i, footprint| {
            #[cfg(feature = "diagnostics")]
            {
                let f = footprint.Footprint;
                // SAFETY: live resources.
                let (gpu, d) = unsafe { (source.GetGPUVirtualAddress(), texture.GetDesc()) };
                let len = u64::from(f.RowPitch) * u64::from(staging.rows[i]) * u64::from(f.Depth);
                list.note_read(
                || {
                    format!(
                        "texture upload {resource:?} ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        staging.footprints.len(),
                        staging.size,
                        base + footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + base + footprint.Offset, len),
            );
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = (i, footprint);
        },
    );
}

/// Shared footprint-to-subresource recording. The caller owns the source
/// and destination for the full execution, and establishes COPY_DEST.
pub(super) fn record_regions(
    command: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    staging: &Staging,
    source: &ID3D12Resource,
    base: u64,
    mut note: impl FnMut(usize, &D3D12_PLACED_SUBRESOURCE_FOOTPRINT),
) {
    for (i, footprint) in staging.footprints.iter().enumerate() {
        note(i, footprint);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: staging.first - staging.level0 + i as u32,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(source) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: base + footprint.Offset,
                    ..*footprint
                },
            },
        };
        // SAFETY: an open list; both locations name live resources.
        unsafe { command.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
}

pub(super) fn fill_plane(
    layout: &scarlett_formats::texture::Layout,
    at: usize,
    len: usize,
    dst: usize,
    bytes: usize,
    pitch: usize,
) {
    // SAFETY: the list owns this full upload allocation until its GPU work completes.
    let out = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, bytes) };
    let mip = &layout.mips[0];
    if mip.offset == 0
        && mip.pitch as usize * layout.desc.element_bytes as usize == pitch
        && bytes <= len
    {
        // Pin only the source read. The upload destination is independent of
        // title mappings, so no mapping lock is needed after the bytes land.
        let _pin = crate::watch::title_memory_reading();
        if crate::host::read_into(at as *const _, out) {
            return;
        }
    }
    with_read(len, |read| {
        // Copy a stable CPU snapshot while the view cannot be remapped.
        // Detiling is CPU-only and deliberately runs after releasing MAPPING.
        {
            let _pin = crate::watch::title_memory_reading();
            profiled_copy(read.as_mut_ptr(), at as *const u8, len, false);
        }
        if let Err(error) = layout.detile(read, 0, 0, out, pitch, bytes) {
            out.fill(0);
            once!("could not copy the linear plane into the list's upload buffer: {error:?}");
        }
    });
}
