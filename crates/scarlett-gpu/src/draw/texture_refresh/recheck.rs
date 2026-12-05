//! Recheck unchanged uploads against the current write token.
use super::*;

/// None means this candidate was stale, or its unchanged upload was
/// rescheduled/completed. Otherwise return the next recheck and mapped bytes.
pub(super) fn pending(
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    handle: Option<u64>,
    write: u64,
    frame: u64,
) -> Option<(u64, u64)> {
    let Some((checked, last_mapped)) = host.texture_slot_upload_state(index, write) else {
        return None;
    };
    let mut again_in = RECHECK_FRAMES[0];
    if let Some((at, len, print, looks, uploaded)) = checked {
        if crate::texture::fingerprint(at, len) == print {
            HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
            match RECHECK_FRAMES.get(usize::from(looks) + 1) {
                Some(wait) => host.texture_slot_recheck(
                    index,
                    write,
                    frame + wait,
                    (at, len),
                    print,
                    looks + 1,
                    uploaded,
                ),
                None => host.texture_slot_done(index, write, None),
            }
            return None;
        }
        if recheck_soon() {
            again_in = 1;
        }
        let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
        if n < 200 || n.is_multiple_of(1000) {
            // Whether its pages are the title's at other addresses
            // too: what is written there is told of there alone.
            let elsewhere =
                crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
            let first = handle
                .and_then(crate::descriptor::view)
                .map_or(0, |view| match view {
                    View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                    _ => 0,
                });
            tracing::warn!(
                first_level = first,
                blocks_shown_elsewhere = elsewhere.len(),
                slot = index,
                address = format_args!("{at:#x}"),
                bytes = len,
                frames_after_upload = frame.saturating_sub(uploaded),
                looks,
                changed = n + 1,
                "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
            );
        }
    }
    Some((again_in, last_mapped))
}
