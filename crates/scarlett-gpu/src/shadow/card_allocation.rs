//! card allocation.
use super::*;
mod budgets;
pub(super) mod reservation;
pub(super) use budgets::resolve_card_limits;
use budgets::window_memory_limits;
#[cfg(test)]
pub(super) use budgets::{
    default_card_limits_mb, default_window_memory_budgets, resolve_window_memory_budgets,
};
use reservation::{Reservation, local_mirror_fits, sampled_mirror_fits};

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `SCARLETT_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
fn cards_policy(value: Option<&str>, discrete: bool) -> bool {
    value.is_none_or(|value| value != "0") && (discrete || value.is_some())
}

pub(crate) fn cards() -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let value = OVERRIDE.get_or_init(|| std::env::var("SCARLETT_CARD_BUFFERS").ok());
    cards_policy(value.as_deref(), crate::resource::pc_native_profile::unified_memory() == Some(false))
}

#[cfg(test)]
mod card_policy_tests {
    use super::cards_policy;

    #[test]
    fn explicit_card_buffer_off_overrides_the_discrete_adapter_default() {
        assert!(cards_policy(None, true));
        assert!(!cards_policy(Some("0"), true));
        assert!(!cards_policy(None, false));
        assert!(cards_policy(Some("1"), false));
        assert!(cards_policy(Some("drop"), true));
    }
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `SCARLETT_CARD_BUFFERS_MIN_MB` and `SCARLETT_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 4 MiB / 2048 MiB on 16 GB cards, 1 MiB / up to 8192 MiB
/// on `>= 20 GiB` budgets), and explicit env vars always override.
pub(super) fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let env_mb = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
        };
        let vram_budget = crate::host::host()
            .and_then(|h| h.local_video_memory())
            .map(|[budget, _]| budget);
        let (mut min_bytes, max_bytes) = resolve_card_limits(
            vram_budget,
            env_mb("SCARLETT_CARD_BUFFERS_MIN_MB"),
            env_mb("SCARLETT_CARD_BUFFERS_MB"),
        );
        // `SCARLETT_CARD_BUFFERS_MIN_KB` (after fxceless c36971b2) says the
        // least size in KiB, so that it can go under 1 MiB: 64 is every title
        // buffer. Copies under 1 MiB are nearly all there are and few bytes;
        // in the PC's memory every load, store and atomic a shader does on
        // them crosses the bus.
        if let Some(kib) = std::env::var("SCARLETT_CARD_BUFFERS_MIN_KB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            && kib > 0
        {
            min_bytes = kib << 10;
        }
        if card_all() {
            min_bytes = 0;
        }
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            "card buffer limits"
        );
        (min_bytes, max_bytes)
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
pub(super) static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`SCARLETT_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`SCARLETT_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
pub(super) fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
pub(super) static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    const SEEN: u64 = 1 << 30;
    card_limits().1.min(SEEN).saturating_sub(
        CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed),
    )
}

/// The copies in the card's memory.
pub(super) static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Logical span of every live copied shadow, including copies retained by
/// command lists and descriptor passes. Excludes in-place guest mappings.
/// Not a measure of actual resident or committed bytes.
pub(crate) fn live_copy_totals() -> [u64; 2] {
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
    ]
}

/// Logical spans of GPU-card mirrors, card-backed windows and CPU-mapped
/// card windows. These are not measurements of resident physical RAM.
pub(crate) fn mirror_breakdown() -> [u64; 4] {
    [
        CARD_BYTES[0].load(Ordering::Relaxed),
        WINDOW_CARD_BYTES.load(Ordering::Relaxed),
        WINDOW_MAPPED_BYTES.load(Ordering::Relaxed),
        CARD_BYTES[1].load(Ordering::Relaxed),
    ]
}
pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|w| w.strong_count() > 0)
        .count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// One authoritative GPU backing on a discrete PC. The existing CPU-side
/// transfer mapping is retained until the dirty-range/landing ABI no longer
/// requires it; it must never be published as an alternative shader backing.
/// The caller publishes this fully initialized owner under its own registry
/// lock. Failed allocations leave neither a published resource nor a charge.
pub(super) fn native_local_shadow(
    start: u64,
    len: u64,
    size: u64,
    window: bool,
    address_local: Option<AddressLocalReservation>,
) -> Option<Arc<Shadow>> {
    native_local_with_source(start, len, size, window, address_local, u64::MAX, || {
        let snapshot = CpuSnapshot::new(usize::try_from(size).ok()?)?;
        let data = snapshot.data();
        Some((CardSource::Snapshot { _bytes: snapshot }, data))
    })
}

/// A local GPU copy for a loose window, admitted only from the adaptive
/// window budget and while at least one fifth of the sampled VRAM budget
/// remains. When this returns None the caller must use the shared-memory
/// path; it must not retry an unbounded DEFAULT allocation.
pub(crate) fn native_local_window_shadow(
    start: u64,
    len: u64,
    size: u64,
) -> Option<Arc<Shadow>> {
    if !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let video_memory = host.local_video_memory();
    let local_budget = video_memory.map(|[budget, _]| budget);
    let most = window_card_most(local_budget, host.unified_memory());
    if most == 0
        || !sampled_mirror_fits(
            video_memory,
            size,
            80,
            crate::resource::pc_native_profile::enabled(),
        )
    {
        return None;
    }
    native_local_with_source(start, len, size, true, None, most, || {
        let snapshot = CpuSnapshot::new(usize::try_from(size).ok()?)?;
        let data = snapshot.data();
        Some((CardSource::Snapshot { _bytes: snapshot }, data))
    })
}

/// The private directory owns a sparse CPU table and one local GPU buffer;
/// it is deliberately not backed by a guest address or a CPU snapshot.
pub(crate) fn native_directory(len: u64) -> Option<Arc<Shadow>> {
    let reservation = AddressLocalReservation::new(len, u64::MAX)?;
    native_local_with_source(0, len, len, true, Some(reservation), u64::MAX, || {
        let directory = Directory::new(usize::try_from(len).ok()?)?;
        Some((CardSource::Directory(Mutex::new(directory)), std::ptr::null_mut()))
    })
}

/// Runtime-owned address arena: one local DEFAULT buffer. Its private
/// page input journal uses offsets, never a dense CPU reservation.
pub(crate) fn native_arena(len: u64) -> Option<Arc<Shadow>> {
    let reservation = AddressLocalReservation::new(len, u64::MAX)?;
    native_local_with_source(0, len, len, true, Some(reservation), u64::MAX, || {
        let arena = Arena::new(usize::try_from(len).ok()?)?;
        Some((CardSource::Arena(Mutex::new(arena)), std::ptr::null_mut()))
    })
}

fn native_local_with_source(
    start: u64,
    len: u64,
    size: u64,
    window: bool,
    address_local: Option<AddressLocalReservation>,
    max_window_bytes: u64,
    make_source: impl FnOnce() -> Option<(CardSource, *mut u8)>,
) -> Option<Arc<Shadow>> {
    use crate::resource::pc_native_profile::{Domain, domain, unified_memory};
    if unified_memory() != Some(false) || len == 0 || size < len {
        return None;
    }
    start.checked_add(len)?;
    let host = host()?;
    if !host.card_ready() {
        tracing::error!(start, len, "native GPU buffer transfer machinery unavailable");
        return None;
    }
    let counter = if window { &WINDOW_CARD_BYTES } else { &CARD_BYTES[0] };
    let reservation = Reservation::acquire(
        counter,
        size,
        if window { max_window_bytes } else { u64::MAX },
    )?;
    let buffer = host.uav_buffer(size)?;
    if domain(&buffer) != Domain::Local {
        tracing::error!(start, len, "DEFAULT buffer has unexpected native memory domain");
        return None;
    }
    let (source, data) = make_source()?;
    crate::host::name(&buffer, || format!("native buffer {start:#x}+{len:#x}"));
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = window;
    // Transfer the reservation to Shadow::drop only after construction.
    reservation.finish(Some(()))?;
    shadow.card = Some(Card {
        source,
        before: Default::default(),
        ordered_copy_proven: Default::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(),
        address_local,
        address_shared: 0,
        size,
    });
    Some(Arc::new(shadow))
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
pub(super) fn card_for(size: u64) -> Option<ID3D12Resource> {
    let there = card_room_for(size);
    if there.is_some() || !card_all() || size >= 1 << 30 {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// Whether every title buffer's copy has two sides, however small
/// (`SCARLETT_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
pub(super) fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_CARD_ALL").is_some_and(|v| v == "1"))
}

/// Buffers of this size or more may use [`card_big_room`].
pub(super) const BIG_COPY: u64 = 16 << 20;

/// Card copies made with [`card_big_room`] past [`card_limits`]' cap.
pub(super) static BIG_PAST_CAP: AtomicU64 = AtomicU64::new(0);

/// Bytes of card copies beyond [`card_limits`]' second number that only
/// title buffers of 16 MiB or more may take (`SCARLETT_CARD_BIG_ROOM=<MB>`,
/// or `SCARLETT_CARD_BIG_ROOM`; `1` means 256 MB; 256 MB by default, `0` off).
///
/// Copies are made first come, first served. With small copies allowed
/// (`SCARLETT_CARD_BUFFERS_MIN_KB=64`) the 891 copies of the world load took
/// the 512 MB before the upscaler's buffers were made (frame 4147), and its
/// 24 MB tensor at 0xaee5f0000 stayed in the PC's memory: its three 3x3
/// convolutions read it over the bus, 31-41 ms each against 0.2-0.9 ms in
/// the card's memory (shader-heavy9.md). A copy made through this room is
/// an ordinary card copy (CPU side, sends, the compare and fetch of what
/// shaders wrote), and the budget rule (four fifths of the card) still holds.
pub(super) fn card_big_room() -> u64 {
    static ROOM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *ROOM.get_or_init(|| {
        let v = std::env::var("SCARLETT_CARD_BIG_ROOM").ok();
        let mb = match v.as_deref().map(str::trim) {
            // On (256 MB) by default since 0.5.0 (REL050-ON); `=0` turns it off.
            Some("0") => 0,
            None | Some("" | "1") => 256,
            Some(s) => s.parse::<u64>().unwrap_or(0),
        };
        if mb > 0 {
            tracing::info!(
                big_room_mb = mb,
                least_mb = BIG_COPY >> 20,
                "room for big card copies past the cap"
            );
        }
        mb << 20
    })
}

/// [`card_for`] in the card's own memory.
pub(super) fn card_room_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    // Only the local segment determines whether a local mirror is admitted.
    // Unknown headroom is not permission to allocate an optional mirror.
    let [budget, used] = host.local_video_memory()?;
    if !local_mirror_fits(budget, used, size, hundredths) {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    let big_room = card_big_room();
    let most_here = if big_room > 0 && size >= BIG_COPY {
        most.saturating_add(big_room)
    } else {
        most
    };
    let Some(reservation) = Reservation::acquire(&CARD_BYTES[0], size, most_here) else {
        // Said: this refusal used to be silent, and it is what kept the
        // upscaler's 24 MB tensor (0xaee5f0000 in CFBASE-PROF) in the PC's
        // memory once 891 small copies (CARD_BUFFERS_MIN_KB=64) had taken
        // the 512 MB.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the copies made hold {} MB of at most {} MB (big copies' room {} MB, \
                 SCARLETT_CARD_BIG_ROOM); {} buffers turned down so far, frame {}",
                size >> 10,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most_here >> 20,
                big_room >> 20,
                n,
                crate::frame::current()
            );
        }
        return None;
    };
    if most_here > most && CARD_BYTES[0].load(Ordering::Relaxed) > most {
        BIG_PAST_CAP.fetch_add(1, Ordering::Relaxed);
        tracing::info!(
            "card copy of a big title buffer made past the copies' cap (SCARLETT_CARD_BIG_ROOM): {} KiB ({} MB), \
             copies now {} MB of {} MB + {} MB for big ones, frame {}",
            size >> 10,
            size >> 20,
            CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
            most >> 20,
            big_room >> 20,
            crate::frame::current()
        );
    }
    reservation.finish(host.uav_buffer(size))
}

pub(super) fn window_card_most(local_vram_budget: Option<u64>, unified_memory: bool) -> u64 {
    window_memory_limits(local_vram_budget, unified_memory).1
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
pub(super) static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn legacy_window_mirror_allowed(unified: Option<bool>) -> bool {
    // Native discrete windows already attempted the bounded DEFAULT path.
    // Never allocate a second legacy backing (even with WINDOWS_OWN=1).
    unified != Some(false)
}

#[test]
fn discrete_native_windows_cannot_reenter_legacy_two_sided_allocation() {
    assert!(!legacy_window_mirror_allowed(Some(false)));
    assert!(legacy_window_mirror_allowed(Some(true)));
    assert!(legacy_window_mirror_allowed(None));
}

pub(super) fn window_card_for(size: u64) -> Option<ID3D12Resource> {
    if !legacy_window_mirror_allowed(crate::resource::pc_native_profile::unified_memory()) {
        return None;
    }
    let there = window_room_for(size);
    if there.is_some() || !windows_own() || !cards() {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// The adaptive budget for loose windows placed in CPU-mapped GPU_UPLOAD
/// memory (`D3D12_HEAP_TYPE_GPU_UPLOAD`). `SCARLETT_WINDOWS_BAR_MB` overrides
/// the automatic value and `=0` disables this path. This avoids a separate
/// staging copy when the driver supports the heap; the CPU only writes these
/// windows, because GPU reads through the bus would be slow.
///
/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_room_for`], which this comes before.
pub(super) fn window_mapped_most(local_vram_budget: Option<u64>, unified_memory: bool) -> u64 {
    window_memory_limits(local_vram_budget, unified_memory).0
}

/// Bytes alive of windows in card memory the CPU maps.
pub(super) static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer for a window of `size` bytes in card memory the CPU maps, if it is
/// to be there ([`window_mapped_most`]).
pub(super) fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let host = host()?;
    if !host.mapped_card_memory() {
        return None;
    }
    let video_memory = host.local_video_memory();
    let local_budget = video_memory.map(|[budget, _]| budget);
    let most = window_mapped_most(local_budget, host.unified_memory());
    if most == 0 {
        return None;
    }
    if !sampled_mirror_fits(
        video_memory,
        size,
        80,
        crate::resource::pc_native_profile::enabled(),
    ) {
        return None;
    }
    let reservation = Reservation::acquire(&WINDOW_MAPPED_BYTES, size, most)?;
    reservation.finish(host.mapped_card_buffer(size, true))
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`SCARLETT_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
pub(super) fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// [`window_card_for`] in the card's own memory.
pub(super) fn window_room_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let video_memory = host.local_video_memory();
    let local_budget = video_memory.map(|[budget, _]| budget);
    let most = window_card_most(local_budget, host.unified_memory());
    if most == 0 {
        return None;
    }
    if !sampled_mirror_fits(
        video_memory,
        size,
        80,
        crate::resource::pc_native_profile::enabled(),
    ) {
        return None;
    }
    let reservation = Reservation::acquire(&WINDOW_CARD_BYTES, size, most)?;
    reservation.finish(host.uav_buffer(size))
}
