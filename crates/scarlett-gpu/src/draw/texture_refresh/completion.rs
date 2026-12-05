//! Shared bookkeeping for unchanged and newly uploaded heap texture slots.
use super::*;

pub(super) fn publish_bake(
    sync: Option<&mut BakeSync>,
    key: Option<u64>,
    handle: Option<u64>,
    index: u32,
    resource: This,
) -> bool {
    if let (Some(sync), Some(key), Some(handle)) = (sync, key, handle) {
        if let Some(copy) = crate::resource::host_copy(resource) {
            sync.retain_texture(copy);
        }
        sync.publish.push((index, handle, key));
        true
    } else {
        false
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn finish_slot(
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    write: u64,
    frame: u64,
    again_in: u64,
    again: Option<(u64, u64)>,
    memory: Option<(u64, u64)>,
) {
    match memory {
        Some((at, len)) => {
            let print = crate::texture::fingerprint(at, len);
            host.texture_slot_recheck(index, write, frame + again_in, (at, len), print, 0, frame);
        }
        None => host.texture_slot_done(index, write, again),
    }
}
