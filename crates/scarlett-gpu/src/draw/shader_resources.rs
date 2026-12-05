//! Resolve shader resource reads, writes and texture state transitions.
use super::*;

pub(super) fn readable(list: &HostList, kind: ResourceType, view: &View) {
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    let first = match (&placed, view) {
        (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
        _ => 0,
    };
    readable_resolved(list, kind, view, first);
}

// Repeated texture-read messages are not slow-operation events. Sampling
// before looking up the resource avoids both a registry lookup and a
// synchronous tracing writer acquisition for the other 1023 reads.
#[cfg(feature = "diagnostics")]
fn texture_read_sample(sequence: u64) -> bool {
    sequence <= 8 || sequence % 1024 == 0
}

#[cfg(feature = "diagnostics")]
fn texture_read_log_sample() -> Option<u64> {
    static FULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    thread_local! {
        static READS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }
    READS.with(|reads| {
        let n = reads.get().wrapping_add(1);
        reads.set(n);
        let full = *FULL.get_or_init(|| {
            std::env::var_os("SCARLETT_TEXTURE_READ_TRACE").is_some_and(|v| v == "1")
        });
        (full || texture_read_sample(n)).then_some(n)
    })
}

#[cfg(all(test, feature = "diagnostics"))]
#[test]
fn texture_read_trace_is_bounded_after_warmup() {
    assert_eq!((1..=8192).filter(|&n| texture_read_sample(n)).count(), 16);
    assert!(!texture_read_sample(9));
    assert!(texture_read_sample(1024));
}

pub(super) fn readable_resolved(list: &HostList, kind: ResourceType, view: &View, first: u32) {
    // Explicit null SRV/UAVs name no resource to refresh or transition.
    if matches!(view, View::Shader(0, _) | View::Unordered(0, 0, _)) || crate::descriptor::host::empty_placed_view(view).is_some() {
        return;
    }
    const UNORDERED_ACCESS: u32 = 0x8;
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                shadow.shader_writes(list, address, len, 0);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let source = crate::resource::alias_of(*resource as This);
            // Alias eligibility may have changed since the reuse candidate
            // was checked. Its scratch UAV is outside the staging pool.
            if source.is_some() && crate::residency::staging_reuse_only() {
                crate::residency::note_staging_deferred();
                return;
            }
            let aliased =
                source.is_some_and(|source| crate::texture::alias(list, *resource as This, source));
            if !aliased
                && let Some(t) = crate::resource::host_copy(*resource as This)
                && t.flags() & 0x7 == 0
            {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                crate::texture::upload_from(list, *resource as This, first);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            crate::list::ensure_state(list, *resource as This, state);
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(read_sequence) = texture_read_log_sample()
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.texture.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        read_sequence,
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
}
