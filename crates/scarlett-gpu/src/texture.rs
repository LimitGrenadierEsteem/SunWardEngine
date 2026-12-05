//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory was written since the last detiling
//! ([`crate::watch`]), in write-watched memory; in physical-page views,
//! which cannot be watched, a content hash of the whole memory at every
//! submission that samples it.
//!
//! shortcut: a change detiles the whole texture, not the pages written.
//! Only textures read through descriptor tables are brought up to date
//! (directly indexed views are not known per draw); plane 0 is uploaded
//! (every mip and array slice), depth and stencil planes are not.

pub(crate) mod ahead;
mod chunk_fingerprint;
pub(crate) mod mapping_probe;
pub(crate) mod prepared;
mod probe_policy;
mod watched_content;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: the staging buffer laid out as the host
/// texture's subresources, and what was last detiled.
pub(crate) struct Staging {
    /// A buffer of its own, or the block [`Staging::piece`] is part of.
    buffer: ID3D12Resource,
    /// Where in `buffer` it begins (the footprints count from there).
    base: u64,
    /// Back in the pool with the last list that names it.
    _piece: Option<crate::pool::StagingPiece>,
    /// Its bytes.
    #[cfg(feature = "diagnostics")]
    size: u64,
    data: *mut u8,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: scarlett_formats::texture::Layout,
    /// Mips per array slice, of the title's texture.
    mips: u32,
    /// The first of them that is read and uploaded
    /// (`crate::resource::held_only`), the one the host copy begins at, and
    /// the bytes of title memory read.
    first: u32,
    level0: u32,
    read: usize,
    /// Which host copy it uploads into, and what that is told to hold.
    serial: u64,
    holds: Arc<crate::resource::Holds>,
    /// Made by the pass over textures picked by index, for one upload
    /// ([`once`]): read when the list is submitted, and never looked at again.
    once: std::sync::atomic::AtomicBool,
    /// The staging buffer's bytes (counted in `STAGED` while it lives).
    bytes: u64,
    memory: *const u8,
    last: Mutex<Last>,
    /// Whether the staging buffer was detiled since a submitted list last
    /// uploaded it, and whether one has uploaded it at all: a list records
    /// the upload only then. (Every list that sampled a title texture
    /// uploaded all of it again, changed or not: 5,411 subresource copies
    /// of 1,120 textures in one frame of run 18.)
    dirty: std::sync::atomic::AtomicBool,
    uploaded: std::sync::atomic::AtomicBool,
    /// When a list last recorded a use of it (`crate::host::moment`).
    used: std::sync::atomic::AtomicU64,
    /// How many bytes of the texture's memory were mapped when a list last
    /// recorded an upload of it ([`fill_unlocked`]; 0: not asked).
    expected: std::sync::atomic::AtomicU64,
    /// Levels on demand (`crate::tiles`): the texture's host copy was made
    /// without memory of its own when the staging buffer was made.
    on_demand: bool,
    /// For such a texture: the levels that were the title's at the last
    /// detiling (a bit a level; the staging buffer holds zeros for the
    /// others), and what that was judged by ([`Staging::judgement`]).
    detiled: std::sync::atomic::AtomicU32,
    judged: [std::sync::atomic::AtomicU64; 2],
    /// For such a texture: when an upload last left a held level without
    /// tiles (`crate::host::moment`, never 0; 0: none did). The upload is
    /// recorded again about a second later if the card has room by then
    /// ([`upload`]).
    waiting: std::sync::atomic::AtomicU64,
    /// Recorded for a one-shot decoration bake (`BAKING`): submission-time
    /// refresh must wait for title memory to stop remapping
    /// (`title_memory_reading`) instead of taking `no_wait()` /
    /// `refresh_unlocked()` or the 30-frame partial-read throttle.
    exact: std::sync::atomic::AtomicBool,
}

/// What a texture's staging buffer holds: the hash of the memory detiled
/// (memory not watched), or the write-watch asking it was detiled after.
#[derive(Default)]
struct Last {
    hash: Option<Digest>,
    asked: u64,
    watched_generation: Option<(u64, u64)>,
    watched_content: watched_content::WatchedContent,
    chunk_fingerprint: Option<chunk_fingerprint::Fingerprint>,
    /// The frame a partly mapped texture was last read in.
    partial: Option<u64>,
    /// Until this frame a guarded texture is hashed at every check: its
    /// first checks, and after the hash found a change the guard had not
    /// seen ([`hot_textures`]). 0: not checked under the guard yet.
    hot_until: u64,
}

/// Frames a guarded texture is hashed at every check from its first check,
/// and after the hash found a change the guard did not see.
const HOT_FRAMES: u64 = 64;

/// Whether a guarded texture whose memory the hash found changed although
/// the guard saw no write is hashed at every check for a while
/// ([`HOT_FRAMES`]), not every eighth frame. A title that writes such a
/// texture through another view of its pages (the guard sees none of it)
/// every frame, a video's frames in a ring of three, showed each one up
/// to eight frames late and in turns: the boot logo video and the loading
/// animation flickered between old and new pictures (fx-flicker run 1441:
/// the presented picture cycled through three, a new one every eight
/// frames). A texture also starts hot, for the ones written that way from
/// the start (the six-star screen of the first seconds, which the hash
/// never caught changing). `SCARLETT_TEXTURE_HOT=0`: every eighth frame
/// only, as before.
fn hot_textures() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_HOT").is_none_or(|v| v != "0"))
}

// SAFETY: the staging mapping is written only at submission, under
// `last`'s lock; the title memory is only read.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: Mutex<Option<HashMap<usize, Arc<Staging>>>> = Mutex::new(None);

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
struct Through {
    buffer: ID3D12Resource,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

// SAFETY: a device-local buffer only lists record copies with.
unsafe impl Send for Through {}
// SAFETY: as above.
unsafe impl Sync for Through {}

/// The copy buffers of [`alias`], by the placed view's texture.
static THROUGH: Mutex<Option<HashMap<usize, Arc<Through>>>> = Mutex::new(None);
mod alias_upload;
pub(crate) use alias_upload::*;

/// Whether a texture refresh that finds the runtime remapping title memory
/// goes on without waiting for it (`SCARLETT_TEXTURE_NO_WAIT=1`; off by
/// default).
///
/// A texture whose memory is all mapped is read in place, under a lock
/// the runtime takes alone while it changes a mapping
/// (`crate::watch::title_memory_reading`), so that no page goes away under
/// the read. While the world streams in the runtime remaps all the time,
/// and each of the frame's 150-360 refreshes waited for it: runs 99-101
/// have 4, 15 and 16 frame lines with over 300 ms of "textures", up to
/// 3,708 ms, and on every one of them the wait for this lock is the whole
/// of it (1,345 of 1,381 ms; 3,630 of 3,708; the write-watch askings 3-12
/// ms, the texture's own lock 0).
///
/// With the switch the refresh asks for the lock without waiting. If the
/// runtime has it, the texture is read through the kernel instead, which
/// needs no lock: it fails if a page is not there, and then the texture is
/// left as it is and read at its next refresh, a frame later. A read
/// through the kernel costs about 0.6 ms a megabyte against 0.3 in place.
///
/// What changes for the picture: a texture that arrives while the runtime
/// is remapping may show a frame later. A staging buffer that holds nothing
/// yet is filled with what is there all the same ([`fill_unlocked`]): a list
/// has recorded the upload from it by then.
fn no_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_NO_WAIT").is_some_and(|v| v == "1"))
}

/// Whether a refresh that does not wait ([`no_wait`]) and finds a page
/// missing fills a staging buffer that was never filled from the pages that
/// are there (`SCARLETT_TEXTURE_FILL=0`: it was left as it was made).
///
/// Left for the next refresh, it was uploaded as it was: the upload is
/// recorded before the refresh, and a texture picked by index has no next
/// refresh (its staging buffer goes with the upload). A texture the title
/// holds only the smaller levels of is never all there, so whenever the
/// runtime was remapping at that moment, its levels became zeros on the
/// card, good ones too: of 16,135 textures a recorded frame's slots show,
/// 2,382 had zeros in the first level shown; 137 of that frame's 787 repeated
/// uploads put zeros over a filled level (run pic1-1; 68,700 refreshes left
/// in the 150 s of world of run play1).
fn fill_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_FILL").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line, with [`no_wait`]: refreshes that read
/// through the kernel because title memory was being remapped, and those
/// left for the next refresh because a page was not there; staging buffers
/// filled from the pages there ([`fill_unlocked`]), and of them those that
/// got less than was mapped (their slots are looked at again).
pub(crate) static UNLOCKED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];
mod refresh_profile;
pub(crate) use refresh_profile::*;

mod page_probe_profile;
pub(crate) use page_probe_profile::*;

fn profiled_copy(dst: *mut u8, src: *const u8, size: usize, flag: bool) {
    let _span = tex_span(4, size as u64);
    crate::host::copy_mapped(dst, src, size, flag);
}

/// `f`'s result, its time added to [`REFRESH_WAITS`]' place `slot`.
fn waited<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let _span = tex_span(slot + 1, 0);
    let started = std::time::Instant::now();
    let out = f();
    REFRESH_WAITS[slot].fetch_add(
        started.elapsed().as_micros() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    out
}

thread_local! {
    /// Room to read a texture's memory into: one buffer per submitting
    /// thread. Each texture kept its own, a second copy in memory of every
    /// write-watched or partly mapped texture ever sampled, for the run.
    static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Calls `f` with `size` bytes of this thread's read buffer (their
/// contents are whatever the last texture left).
fn with_read<R>(size: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        let result = f(&mut read[..size]);
        // No staging ownership is affected: this is per-thread temporary CPU data.
        // Retain small buffers, return large ones under physical memory pressure.
        if scratch_trim_on() && read.capacity() > (32 << 20) && crate::residency::pressured() {
            let _span = tex_span(27, read.capacity() as u64);
            *read = Vec::new();
        }
        result
    })
}

/// Whether a texture all of whose memory is mapped is read through the
/// kernel's copy instead of in place (`SCARLETT_TEXTURE_COPY=1`; off by
/// default). Round 3 of the memory work read every such texture that way
/// to be safe from pages taken away under the read; it cost 0.6 ms per MB
/// against 0.3 in place (90-105 ms a frame while the world streams in, runs
/// 72 and 73, against 20-40), and both runs with it lost the graphics
/// device, for a reason not found. The read in place is safe now for
/// another reason (`crate::watch::title_memory_reading`); this switch is
/// left to tell whether the copy was what lost the device.
// The dirty page envelope is clipped to rows, rounding outwards. Padding
// may cause a conservative extra row to be copied, never a missed row.
fn dirty_rows(
    offset: usize,
    pitch: usize,
    rows: usize,
    lo: usize,
    hi: usize,
) -> Option<(usize, usize)> {
    if pitch == 0 || lo > hi {
        return None;
    }
    let end = offset.checked_add(pitch.checked_mul(rows)?)?;
    if hi <= offset || lo >= end || lo == hi {
        return Some((0, 0));
    }
    Some((
        (lo.max(offset) - offset) / pitch,
        (hi.min(end) - offset).div_ceil(pitch),
    ))
}

#[cfg(test)]
#[test]
fn dirty_row_envelope_is_conservative() {
    assert_eq!(dirty_rows(64, 256, 10, 0, 64), Some((0, 0)));
    assert_eq!(dirty_rows(64, 256, 10, 65, 321), Some((0, 2)));
    assert_eq!(dirty_rows(64, 256, 10, 320, 576), Some((1, 2)));
    assert_eq!(dirty_rows(64, 256, 10, 2550, 9999), Some((9, 10)));
    assert_eq!(dirty_rows(64, 256, 10, 2624, 3000), Some((0, 0)));
    assert_eq!(dirty_rows(usize::MAX, 256, 10, 0, 2), None);
}

#[cfg(test)]
#[test]
fn dirty_row_projection_matches_full_copy() {
    let mut seed = 29u64;
    for (offset, pitch, row_bytes, rows) in [
        (0usize, 256usize, 191usize, 513usize),
        (47, 1024, 1000, 257),
        (512, 128, 128, 1111),
    ] {
        let mut src = vec![0x39u8; offset + rows * pitch];
        let dst_pitch = row_bytes.next_multiple_of(256);
        let mut dst = vec![0xAAu8; rows * dst_pitch];
        let full = |src: &[u8], dst: &mut [u8]| {
            for row in 0..rows {
                let at = offset + row * pitch;
                dst[row * dst_pitch..row * dst_pitch + row_bytes]
                    .copy_from_slice(&src[at..at + row_bytes]);
            }
        };
        full(&src, &mut dst);
        for _ in 0..100 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let lo = (seed as usize) % src.len();
            let hi = (lo + 1 + ((seed >> 32) as usize) % 65536).min(src.len());
            src[lo..hi].fill((seed >> 24) as u8);
            let (a, b) = dirty_rows(offset, pitch, rows, lo, hi).unwrap();
            for row in a..b {
                let at = offset + row * pitch;
                dst[row * dst_pitch..row * dst_pitch + row_bytes]
                    .copy_from_slice(&src[at..at + row_bytes]);
            }
            let mut reference = vec![0xAAu8; rows * dst_pitch];
            full(&src, &mut reference);
            assert_eq!(dst, reference);
        }
    }
}

fn alias_refresh_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_ALIAS_REFRESH").is_some_and(|v| v == "1"))
}

fn scratch_trim_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_SCRATCH_TRIM").is_some_and(|v| v == "1"))
}

fn through_copy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_COPY").is_some_and(|v| v == "1"))
}

/// Calls `f` with the `size` bytes of title memory at `memory`, read
/// through the kernel into this thread's read buffer; pages that are not
/// there read as zeros. The bytes are those a read in place would see.
fn with_title<R>(memory: *const u8, size: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_read(size, |read| {
        profiled_copy(read.as_mut_ptr(), memory, size, false);
        f(read)
    })
}
mod staging_lifetime;
pub(crate) use staging_lifetime::*;

mod write_tracking;
pub(crate) use write_tracking::*;

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// Records, once per list, the copy of `resource`'s staging buffer into
/// its host copy, and the detiling that refreshes the staging buffer at
/// submission if the memory changed. Leaves the texture in the copy
/// destination state.
pub(crate) fn upload(list: &HostList, resource: This, _texture: &ID3D12Resource) {
    scarlett_core::profile_scope!("upload", 0);
    upload_from(list, resource, 0);
}

thread_local! {
    /// The thread records uploads for a draw that bakes from them.
    pub(crate) static BAKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };

}

mod picking;
pub(crate) use picking::{PICKING, with_picking};

/// Whether a staging buffer made for one upload of a texture picked by index
/// is filled without asking the write watch and the guards
/// (`SCARLETT_TEXTURE_ONCE=0`: with, as before). What they say is for the next
/// refresh, and there is none: the buffer goes with the upload. Asking guards
/// the texture's blocks (a change of protection, under the lock every other
/// refresh wants), and the title's next write there faults to open them.
fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_ONCE").is_none_or(|v| v != "0"))
}

mod fingerprint;
pub(crate) use fingerprint::{Digest, digest};
mod upload_recording;
pub(crate) use upload_recording::*;
mod prelude_upload;
pub(crate) use prelude_upload::enabled as prelude_upload_enabled;

mod card_writes;
pub(crate) use card_writes::*;

mod staging_refresh;
pub(crate) use staging_refresh::StagingRecording;

/// Lets go of a title texture's staging buffer (lists that recorded an
/// upload from it hold it until they have run); the next upload makes one
/// anew.
pub(crate) fn unstage(resource: This) {
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = map.as_mut() {
        map.remove(&(resource as usize));
    }
}

/// Where a staged title texture's memory is: address and bytes.
pub(crate) fn staged_memory(resource: This) -> Option<(u64, u64)> {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let (at, len) = map.as_ref()?.get(&(resource as usize))?.memory();
    Some((at as u64, len as u64))
}

/// A fingerprint of the title memory `[at, at + len)`, never 0: of all of
/// it up to 48 KiB, else of 16 KiB at its start, its middle and its end
/// (a texture streams in whole mips; the small ones lie first). Read
/// through the kernel, so pages not there count as zeros.
fn fingerprint_fold(len: usize, mut take: impl FnMut(usize, usize) -> Digest) -> u64 {
    const WINDOW: usize = 16 << 10;
    let mut print = 0u128;
    let mut add = |from, bytes| {
        print = print.rotate_left(37) ^ take(from, bytes).0;
    };
    if len <= 3 * WINDOW {
        add(0, len);
    } else {
        add(0, WINDOW);
        add((len / 2) & !0xfff, WINDOW);
        add(len - WINDOW, WINDOW);
    }
    ((print as u64) ^ ((print >> 64) as u64)) | 1
}

pub(crate) fn fingerprint(at: u64, len: u64) -> u64 {
    let _span = tex_span(9, len.min(48 << 10));
    const WINDOW: usize = 16 << 10;
    thread_local! {
        static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = len as usize;
    static ALIAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ALIAS
        .get_or_init(|| std::env::var_os("SCARLETT_FINGERPRINT_ALIAS").is_some_and(|v| v == "1"));
    #[cfg(feature = "diagnostics")]
    let on = on && crate::copystat::mode() == 0;
    if on && len != 0 && !through_copy() {
        if let Some(_mapped) = crate::watch::title_memory_reading_now()
            && let Some((base, _, _)) = crate::inplace::beside_existing(at as usize, len)
        {
            let _alias = tex_span(36, (len.min(3 * WINDOW)) as u64);
            return fingerprint_fold(len, |from, bytes| {
                // Same section mapping contract as alias refresh.
                // Never infer unchanged content from physical identity.
                let sample =
                    unsafe { std::slice::from_raw_parts((base + from) as *const u8, bytes) };
                digest(sample)
            });
        }
        texture_sample(37, len.min(3 * WINDOW) as u64, std::time::Duration::ZERO);
    }
    READ.with(|read| {
        let mut read = read.borrow_mut();
        read.resize(3 * WINDOW, 0);
        fingerprint_fold(len, |from: usize, bytes: usize| {
            // copy_mapped fills unreadable host destination bytes with zeros.
            // Diagnostic no-copy mode deliberately does not touch them.
            #[cfg(feature = "diagnostics")]
            if crate::copystat::mode() == 2 {
                read[..bytes].fill(0);
            }
            profiled_copy(
                read.as_mut_ptr(),
                (at as usize + from) as *const u8,
                bytes,
                false,
            );
            digest(&read[..bytes])
        })
    })
}

#[cfg(test)]
#[test]
fn fingerprint_samples_match_legacy() {
    for len in [0, 1, 16384, 49151, 49152, 49153, 65536, 102400, 1048576] {
        let b: Vec<u8> = (0..len).map(|i| (i * 37 + i / 4096) as u8).collect();
        let mut old = 0u128;
        let mut take = |at: usize, n: usize| {
            old = old.rotate_left(37) ^ digest(&b[at..at + n]).0;
        };
        if len <= 49152 {
            take(0, len);
        } else {
            take(0, 16384);
            take((len / 2) & !0xfff, 16384);
            take(len - 16384, 16384);
        }
        assert_eq!(
            fingerprint_fold(len, |at, n| digest(&b[at..at + n])),
            ((old as u64) ^ ((old >> 64) as u64)) | 1
        );
    }
}

/// Whether a title texture has a staging buffer: a list recorded its
/// upload, and the lists that sample it check it at submission.
/// For the frame listing: whether a list has uploaded `resource`'s staging
/// buffer, and whether it was detiled since. None: it has none.
#[cfg(feature = "diagnostics")]
pub(crate) fn staged_state(resource: This) -> Option<(bool, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let staging = map.as_ref()?.get(&(resource as usize))?;
    Some((staging.uploaded.load(Relaxed), staging.dirty.load(Relaxed)))
}

/// The first level a title texture's staging buffer holds; `u32::MAX`
/// without one.
fn staged_from(resource: This) -> u32 {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()
        .and_then(|map| map.get(&(resource as usize)))
        .map_or(u32::MAX, |s| s.first)
}

/// Whether the levels from `first` on of `resource`'s host copy were filled
/// from the bytes title memory holds now: an upload would bring nothing new.
/// (Of 787 repeated uploads of a frame that streams 398 were equal in every
/// byte, and a texture uploaded again costs a staging buffer, a detiling and
/// a copy more than this look.) `SCARLETT_TEXTURE_SAME=0`: not asked.
pub(crate) fn unchanged(resource: This, first: u32) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_SAME").is_none_or(|v| v != "0")) {
        return false;
    }
    let Some(copy) = crate::resource::made_copy(resource) else {
        return false;
    };
    let Some((from, held)) = *copy.holds.lock().unwrap_or_else(|e| e.into_inner()) else {
        return false;
    };
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else {
        return false;
    };
    let Some(layout) = crate::resource::texture_layout(&desc) else {
        return false;
    };
    let layout = &layout.planes[0].layout;
    if from > crate::resource::read_from(layout, first).max(copy.base) {
        return false;
    }
    let size = layout.bytes_from(from) as usize;
    with_read(size, |read| {
        if crate::host::read_there(memory, read) == 0 {
            return false;
        }
        digest(read) == held
    })
}

/// Where the levels from `first` on of a title texture are: address and
/// bytes.
pub(crate) fn title_span(resource: This, first: u32) -> Option<(u64, u64)> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let layout = crate::resource::texture_layout(&desc)?;
    let layout = &layout.planes[0].layout;
    Some((
        memory as u64,
        layout.bytes_from(crate::resource::read_from(layout, first)),
    ))
}

/// Never create a staging allocation for speculative bake prefetch.
pub(crate) fn prefetch_existing_staging(resource: This) {
    let owner = STAGING
        .try_lock()
        .ok()
        .and_then(|map| map.as_ref()?.get(&(resource as usize)).cloned());
    if let Some(owner) = owner {
        prepared::enqueue(&owner);
    }
}

pub(crate) fn is_staged(resource: This) -> bool {
    let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    map.as_ref()
        .is_some_and(|map| map.contains_key(&(resource as usize)))
}

/// The bytes of a title texture's memory, and whether all of it is mapped,
/// if the texture has been staged for upload.
/// (Whether it is mapped is asked only if `ask`; else it counts as mapped.)
pub(crate) fn staged(resource: This, ask: bool) -> Option<(u64, bool)> {
    let s = {
        let map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
        map.as_ref()?.get(&(resource as usize))?.clone()
    };
    Some((s.read as u64, !ask || committed(s.memory, s.read)))
}
mod memory_probe;
pub(crate) use memory_probe::*;

/// The staging state of a title texture, made on first use.
fn staging(
    resource: This,
    copy: &crate::resource::HostTexture,
    first: u32,
) -> Option<Arc<Staging>> {
    staging_with_credit(resource, copy, first, |_| true)
}

// A speculative ahead job reserves its exact credit before fresh allocation
// or reuse. Ordinary graphics uploads keep their existing admission policy.
fn staging_with_credit(
    resource: This,
    copy: &crate::resource::HostTexture,
    first: u32,
    mut reserve: impl FnMut(u64) -> bool,
) -> Option<Arc<Staging>> {
    scarlett_core::profile_scope!("staging_with_credit", 0);
    let texture = &copy.texture;
    // Asked before the table is locked: the sweep lets go of a staging
    // buffer with its texture's host side locked, in that order.
    let on_demand = crate::resource::host_tiled(resource).is_some();
    let mut map = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(HashMap::new);
    if let Some(s) = map.get(&(resource as usize))
        && s.first <= first.max(copy.base)
        && s.serial == copy.serial
    {
        // Cached staging also spends the slice: a large existing upload
        // must not bypass the bound by avoiding a new pool lookup.
        if !reserve(s.bytes.max(s.read as u64)) {
            return None;
        }
        if !crate::residency::claim_staging_reuse(s.bytes.next_multiple_of(512)) {
            crate::residency::note_staging_deferred();
            return None;
        }
        return Some(s.clone());
    }
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let level0 = copy.base;
    let mips = level0 + u32::from(d.MipLevels);
    let first = crate::resource::read_from(&layout, first)
        .max(level0)
        .min(mips - 1);
    let read = layout.bytes_from(first) as usize;
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        mips - first
    } else {
        (mips - first) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            first - level0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    if !reserve(total.max(read as u64)) {
        return None;
    }
    let (piece, buffer, base, data) = match crate::pool::staging(host, total) {
        Ok(Some((piece, buffer, base, data))) => (Some(piece), buffer, base, data),
        Err(_) => {
            crate::residency::note_staging_deferred();
            return None;
        }
        Ok(None) => {
            let speculative = PICKING.get().is_some() && !BAKING.get();
            if crate::residency::upload_refused()
                || (speculative && !crate::residency::allow_speculative_allocation(total))
            {
                crate::residency::note_staging_deferred();
                return None;
            }
            let Some(_credit) = crate::residency::reserve_fresh_staging(host, total, speculative)
            else {
                crate::residency::note_staging_deferred();
                return None;
            };
            let Some((buffer, data)) = host.upload_buffer(total) else {
                crate::residency::note_staging_deferred();
                return None;
            };
            crate::host::name(&buffer, || {
                format!(
                    "staging of {resource:?} {}x{}x{} f{}",
                    d.Width, d.Height, d.DepthOrArraySize, d.Format.0
                )
            });
            (None, buffer, 0, data)
        }
    };
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    STAGED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    STAGED[1].fetch_add(total, std::sync::atomic::Ordering::Relaxed);
    let s = Arc::new(Staging {
        buffer,
        base,
        _piece: piece,
        #[cfg(feature = "diagnostics")]
        size: total,
        data,
        footprints,
        rows,
        layout,
        mips,
        first,
        level0,
        read,
        serial: copy.serial,
        holds: copy.holds.clone(),
        once: std::sync::atomic::AtomicBool::new(once() && !on_demand && PICKING.get().is_some()),
        bytes: total,
        memory,
        last: Mutex::default(),
        dirty: std::sync::atomic::AtomicBool::new(true),
        uploaded: std::sync::atomic::AtomicBool::new(false),
        used: std::sync::atomic::AtomicU64::new(crate::host::moment()),
        expected: std::sync::atomic::AtomicU64::new(0),
        on_demand,
        detiled: std::sync::atomic::AtomicU32::new(0),
        judged: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
        waiting: std::sync::atomic::AtomicU64::new(0),
        exact: std::sync::atomic::AtomicBool::new(BAKING.get()),
    });
    map.insert(resource as usize, s.clone());
    Some(s)
}

#[cfg(test)]
mod title_memory_tests;

/// How long this PC's card takes to make the allocations a staged texture needs, for
/// `cargo test -p scarlett-gpu allocation_costs -- --ignored --nocapture`.
#[cfg(test)]
mod allocation_costs;
