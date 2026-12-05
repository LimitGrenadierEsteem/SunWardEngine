//! placed registry.
use super::*;

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// The resource is kept for the run (views and lists name its address);
/// its host texture is let go when nothing names it any more
/// ([`let_go_idle`]) and made again on the next use.
#[cfg(windows)]
pub(super) static PLACED_TEXTURES: std::sync::Mutex<
    std::collections::BTreeMap<(u64, [u32; 14]), usize>,
> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// The placed textures asked for with filler words set, as asked
/// (address and description): for [`PLACED_TWINS`].
#[cfg(windows)]
pub(super) static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Ranges of title memory freed or unmapped since the last sweep
/// ([`placed_freed`]), for [`forget_placed`].
#[cfg(windows)]
pub(super) static PLACED_FREED: std::sync::Mutex<Vec<(u64, u64)>> =
    std::sync::Mutex::new(Vec::new());

/// Placed textures [`forget_placed`] took out of [`PLACED_TEXTURES`] whose
/// host copy is still to go, by resource.
#[cfg(windows)]
pub(super) static PLACED_LEFT: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Since the start: placed textures forgotten because their memory went,
/// and of them those whose host copy went soon after (not after the
/// sweep's idle time).
#[cfg(windows)]
pub(crate) static PLACED_FORGOTTEN: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Title memory `[at, at + len)` was freed, decommitted or unmapped: the
/// placed textures that start there are kept for [`forget_placed`] (the
/// first page of a texture holds its smallest levels, which are mapped
/// first and unmapped last: a texture whose first page goes is gone). Only
/// the range is noted: this is called with the runtime's mapping locks
/// held, and locks one mutex of its own and calls nothing.
#[cfg(windows)]
pub(crate) fn placed_freed(at: u64, len: u64) {
    /// Ranges kept until a sweep takes them; past that they are joined.
    const MOST: usize = 1 << 14;
    if len == 0 {
        return;
    }
    note_range(
        &mut PLACED_FREED.lock().unwrap_or_else(|e| e.into_inner()),
        at,
        at.saturating_add(len),
        MOST,
    );
}

/// Adds `[at, end)` to `ranges`: onto the last if it goes on from there,
/// else as one more, and with `most` already there all as one.
pub(super) fn note_range(ranges: &mut Vec<(u64, u64)>, at: u64, end: u64, most: usize) {
    if let Some(last) = ranges.last_mut()
        && last.1 == at
    {
        last.1 = end;
        return;
    }
    match ranges.len() {
        n if n >= most => {
            // Kept whole: one range from the lowest to the highest. That
            // forgets more textures than went, which only makes them again.
            let low = ranges.iter().map(|r| r.0).min().unwrap_or(at).min(at);
            let high = ranges.iter().map(|r| r.1).max().unwrap_or(end).max(end);
            ranges.clear();
            ranges.push((low, high));
        }
        _ => ranges.push((at, end)),
    }
}

/// The keys of `map` whose address lies in one of `ranges`.
pub(super) fn placed_in<V>(
    map: &std::collections::BTreeMap<(u64, [u32; 14]), V>,
    ranges: &[(u64, u64)],
) -> Vec<(u64, [u32; 14])> {
    let mut keys = Vec::new();
    for &(at, end) in ranges {
        if end > at {
            keys.extend(
                map.range((at, [0; 14])..(end, [0; 14]))
                    .map(|(key, _)| *key),
            );
        }
    }
    keys
}

/// From the sweep: the placed textures whose memory went
/// ([`placed_freed`]) leave [`PLACED_TEXTURES`] (it only grew: one entry per
/// address and description ever viewed), so that the next view there makes
/// a texture of what is there then; and their host copies go as soon as no
/// list and no slot holds them, not after the sweep's idle minutes.
///
/// The title resource itself is not freed: slots and lists made earlier
/// name it, and it is small; with no host copy it holds nothing of the
/// card's or of the PC's memory to speak of.
#[cfg(windows)]
pub(super) fn forget_placed() {
    use std::sync::atomic::Ordering::Relaxed;
    let ranges = std::mem::take(&mut *PLACED_FREED.lock().unwrap_or_else(|e| e.into_inner()));
    if !ranges.is_empty() {
        let forgotten: Vec<usize> = {
            let mut map = PLACED_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
            let keys = placed_in(&map, &ranges);
            keys.into_iter()
                .filter_map(|key| map.remove(&key))
                .collect()
        };
        {
            let mut raw = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
            let keys: Vec<(u64, [u32; 14])> = ranges
                .iter()
                .filter(|r| r.1 > r.0)
                .flat_map(|&(at, end)| {
                    raw.range((at, [0; 14])..(end, [0; 14]))
                        .copied()
                        .collect::<Vec<_>>()
                })
                .collect();
            for key in keys {
                raw.remove(&key);
            }
        }
        PLACED_FORGOTTEN[0].fetch_add(forgotten.len() as u64, Relaxed);
        PLACED_LEFT
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend(forgotten);
    }
    // Their host copies, by the sweep's ownership rules (`let_go_idle`)
    // with a second of idle time. An accessor owns its copy during handoff.
    let left = std::mem::take(&mut *PLACED_LEFT.lock().unwrap_or_else(|e| e.into_inner()));
    if left.is_empty() {
        return;
    }
    const IDLE_MS: u64 = 1000;
    const IDLE_FRAMES: u64 = 4;
    let mut keep = Vec::new();
    for at in left {
        // SAFETY: placed textures are never freed (`PLACED_TEXTURES`).
        let r = unsafe { &*(at as *const Resource) };
        if !fills(&r.desc) || crate::texture::host_wrote(at) {
            // The general sweep's to judge (or never let go): not ours.
            continue;
        }
        let gone = {
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            match made.as_ref() {
                // None now: nothing to let go.
                None => None,
                Some((host, _))
                    if crate::host::long_ago(r.host.used.load(Relaxed), IDLE_MS, IDLE_FRAMES)
                        && std::sync::Arc::strong_count(host) == 1
                        && crate::host::references(&host.texture) == 1 =>
                {
                    crate::texture::unstage(at as This);
                    r.host.wanted.store(u32::MAX, Relaxed);
                    made.take()
                }
                Some(_) => {
                    keep.push(at);
                    None
                }
            }
        };
        if let Some((host, _)) = gone {
            r.host.gone.store(true, Relaxed);
            KINDS[2].fetch_add(1, Relaxed);
            KINDS[3].fetch_add(host.bytes, Relaxed);
            PLACED_FORGOTTEN[1].fetch_add(1, Relaxed);
            crate::host::retire(host);
        }
    }
    // Still held by a list or a slot: looked at again next time. (A slot
    // may show it for long; the general sweep takes it from there too.)
    const LEFT_MOST: usize = 1 << 16;
    keep.truncate(LEFT_MOST);
    PLACED_LEFT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .extend(keep);
}
