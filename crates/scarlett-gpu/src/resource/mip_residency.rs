//! mip residency.
use super::*;

/// Whether a texture the title places in memory is read, kept and uploaded
/// from the first level its views show on (`SCARLETT_HELD_LEVELS=0`: whole,
/// as before). Such a title describes every level of a texture and views it
/// from the first one it holds; the memory of the larger ones is the next
/// texture's, or nothing. Of two recorded world frames the levels some slot
/// shows are 1.2 and 1.6 GB of the 6.3 and 6.7 GB of such host copies, and
/// most of what was found "changed" and uploaded again was other textures'
/// bytes.
#[cfg(windows)]
pub(crate) fn held_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_HELD_LEVELS").is_none_or(|v| v != "0") && !crate::tiles::wanted()
    })
}

/// The first level a placed texture's view shows: of views of one 2D
/// texture (the others show whole textures). After scarlett-amd 4436f8f1.
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D_VIEW: u32 = 4;
    match *view {
        [_, TEXTURE_2D_VIEW, _, _, first, ..] => first.min(15),
        _ => 0,
    }
}

/// The level from which on a texture of layout `layout` is read for a view
/// that starts at `first`: the smallest levels share a block and are read
/// together; 0 where the larger ones lie between the smaller ones.
pub(crate) fn read_from(layout: &scarlett_formats::texture::Layout, first: u32) -> u32 {
    if layout.slices != 1 || layout.mips.is_empty() {
        return 0;
    }
    let first = first
        .min(layout.first_tail_mip)
        .min(layout.mips.len() as u32 - 1);
    if layout.bytes_from(first) < layout.size {
        first
    } else {
        0
    }
}

/// A fixed opt-in texture size cap. Unset or 0 preserves title quality.
/// Restrict the cap to ordinary held-only textures; tail/layout rules may
/// require a larger native mip than requested.
#[cfg(windows)]
fn texture_cap() -> Option<u64> {
    static MAX: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("SCARLETT_TEXTURE_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v != 0)
    })
}

#[cfg(any(windows, test))]
fn cap_skip(width: u64, height: u64, levels: u32, cap: Option<u64>) -> u32 {
    let Some(max) = cap.filter(|&v| v != 0) else {
        return 0;
    };
    let mut skip = 0;
    while skip + 1 < levels
        && (width.checked_shr(skip).unwrap_or(0) > max
            || height.checked_shr(skip).unwrap_or(0) > max)
    {
        skip += 1;
    }
    skip
}

/// The level a host copy begins at for views that start at `first`: one the
/// host can have as a texture's level 0 ([`read_from`]; block-compressed
/// formats in whole blocks).
#[cfg(windows)]
pub(super) fn base_level(desc: &ResourceDesc, first: u32) -> u32 {
    const TEXTURE_2D: u32 = 3;
    let first = first.max(cap_skip(
        desc.width,
        u64::from(desc.height),
        u32::from(desc.mip_levels),
        texture_cap(),
    ));
    if first == 0
        || !fills(desc)
        || desc.dimension != TEXTURE_2D
        || desc.depth_or_array_size != 1
        || desc.mip_levels <= 1
        || desc.sample_count > 1
    {
        return 0;
    }
    let Some(t) = texture_layout(desc).filter(|t| t.planes.len() == 1) else {
        return 0;
    };
    let layout = &t.planes[0].layout;
    if layout.desc.swizzle.xor() {
        return 0;
    }
    let block = u64::from(layout.desc.block.max(1));
    let mut base = read_from(layout, first).min(u32::from(desc.mip_levels) - 1);
    let whole = |side: u64| side != 0 && side.is_multiple_of(block);
    while base > 0 && !(whole(desc.width >> base) && whole(u64::from(desc.height) >> base)) {
        base -= 1;
    }
    base
}

/// The bytes of title memory a placed texture with the resource description
/// `desc` is read from for a view that starts at level `first`; `None` as
/// [`placed_bytes`]. Remembered: asked for every slot that is looked at.
#[cfg(windows)]
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    if first == 0 || !held_only() {
        return placed_bytes(desc);
    }
    type Known = std::collections::HashMap<([u32; 14], u32), Option<u64>>;
    thread_local! {
        static KNOWN: std::cell::RefCell<Known> = std::cell::RefCell::default();
    }
    KNOWN.with(|known| {
        *known.borrow_mut().entry((*desc, first)).or_insert_with(|| {
            let whole = placed_bytes(desc)?;
            // SAFETY: 56 bytes in the description's layout.
            let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
            let Some(t) = texture_layout(&d).filter(|t| t.planes.len() == 1) else {
                return Some(whole);
            };
            let layout = &t.planes[0].layout;
            Some(layout.bytes_from(read_from(layout, first)).min(whole))
        })
    })
}

/// Host copies replaced by ones with more levels: when, and the copy.
/// Recording callers independently own the exact copy they obtained.
#[cfg(windows)]
pub(super) static REPLACED: std::sync::Mutex<Vec<(u64, Made)>> = std::sync::Mutex::new(Vec::new());

/// Since the start: host copies made with a first level other than the
/// title's, and their bytes; host copies replaced by one with more levels;
/// bytes of title memory such copies' textures take whole.
#[cfg(windows)]
pub(crate) static HELD: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// A view of the placed texture `this` that starts at level `first` is made
/// or brought up to date: a host copy without that level is replaced by one
/// with it (made and filled at the next use; the slots that show the old
/// one go on showing it until that is done).
#[cfg(windows)]
pub(crate) fn want_level(this: This, first: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() || !held_only() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER || !r.host.placed.load(Relaxed) {
        return;
    }
    let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
    let Some((host, _)) = made.as_ref() else {
        r.host.wanted.fetch_min(first, Relaxed);
        return;
    };
    if host.base == 0 || host.base <= base_level(&r.desc, first) {
        return;
    }
    r.host.wanted.store(first, Relaxed);
    // Under the lock, as in `let_go_idle`.
    crate::texture::unstage(this);
    r.host.grown.store(true, Relaxed);
    HELD[2].fetch_add(1, Relaxed);
    if let Some(old) = made.take() {
        REPLACED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((crate::host::moment(), old));
    }
}

#[cfg(test)]
#[test]
fn optional_texture_cap_never_skips_the_last_level() {
    assert_eq!(cap_skip(4096, 2048, 13, None), 0);
    assert_eq!(cap_skip(4096, 2048, 13, Some(0)), 0);
    assert_eq!(cap_skip(4096, 2048, 13, Some(1024)), 2);
    assert_eq!(cap_skip(4096, 2048, 13, Some(512)), 3);
    assert_eq!(cap_skip(128, 8192, 14, Some(256)), 5);
    assert_eq!(cap_skip(4096, 2048, 1, Some(1)), 0);
    assert_eq!(cap_skip(4096, 2048, 2, Some(1)), 1);
    assert_eq!(cap_skip(u64::MAX, u64::MAX, 128, Some(1)), 63);
    assert_eq!(cap_skip(1, 1, 0, Some(1)), 0);
}
