//! Probe title mappings without changing the order of descriptor publication.
use super::*;

pub(super) enum Mapping {
    Ready {
        partly: Option<u64>,
        there: Option<u64>,
    },
    Deferred,
    Skipped,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn probe(
    handle: Option<u64>,
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    write: u64,
    frame: u64,
    most: u64,
    last_mapped: u64,
    optional: bool,
) -> Mapping {
    let mut partly = None;
    let mut there = None;
    if let Some(View::Placed(false, resource, desc)) = handle.and_then(crate::descriptor::view) {
        let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
        let first = crate::resource::first_mip(&desc);
        let len = crate::resource::placed_bytes_from(&resource, first).unwrap_or(1);
        let mapped = if crate::texture::mapping_probe::enabled() && optional {
            let Some(mapped) =
                crate::texture::mapping_probe::lookup(address as usize, len as usize)
            else {
                // A miss is neither an unmap nor a completed upload.
                // Preserve the current descriptor and leave the slot due.
                host.texture_slot_probe_pending(index, write, frame);
                return Mapping::Deferred;
            };
            mapped
        } else {
            let _phase =
                crate::slow_profile::scope("texture_heap", "slot_mapping_probe", len, "bytes");
            crate::texture::mapped_bytes(address as *const u8, len as usize)
        };
        if mapped == 0 {
            HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
            // Streamed out: what the slot showed is let go.
            host.texture_slot_gone(index);
            host.texture_slot_later(index, write, frame, most);
            return Mapping::Skipped;
        }
        host.texture_slot_here(index);
        there = Some(mapped);
        if mapped < len {
            if mapped <= last_mapped {
                HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                host.texture_slot_later(index, write, frame, most);
                return Mapping::Skipped;
            }
            if !crate::texture::committed(address as *const u8, 1) {
                HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
            }
            partly = Some(mapped);
        }
    }

    Mapping::Ready { partly, there }
}
