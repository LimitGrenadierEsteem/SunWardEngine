//! residency budget.
use super::*;

/// Unconditional host-texture floor for a given local VRAM budget (`None` when
/// the adapter does not report one): up to 2 GiB, capped at a quarter of the
/// reported budget so 4–6 GiB cards do not bypass the budget check early.
#[cfg(any(windows, test))]
pub(super) fn texture_floor_bytes(vram_budget: Option<u64>) -> u64 {
    const MAX_FLOOR: u64 = 2 << 30;
    match vram_budget {
        Some(budget) => MAX_FLOOR.min(budget / 4),
        None => MAX_FLOOR,
    }
}

/// Native world entry needs a reserve for allocations which do not exist
/// during the streaming/menu phase. Use the actual LOCAL budget, not the
/// console's unified-memory model, and do not count free slices of already
/// resident heaps as additional DXGI headroom. Pass 53 exceeded the
/// previous 4 GiB envelope during the first world frame; use a 5 GiB
/// envelope plus a distinct buffer/scratch margin, scaled to the adapter.
#[cfg(windows)]
fn native_prefetch_reserve(budget: u64, targets: u64, target_envelope: u64) -> (u64, u64) {
    let targets_pending = target_envelope.min(budget / 2).saturating_sub(targets);
    // Buffers, geometry scratch and driver growth continue after the target
    // envelope has been allocated. Leave at least a proportional margin.
    let buffers = (budget / 10).min(1280 << 20);
    (targets_pending, buffers)
}

#[cfg(windows)]
fn native_projected_usage(budget: u64, used: u64, targets: u64, envelope: u64) -> u64 {
    let (pending, buffers) = native_prefetch_reserve(budget, targets, envelope);
    used.saturating_add(pending).saturating_add(buffers)
}

/// Shared with idle eviction and pool maintenance. This is a conservative
/// admission projection, never a claim that those future bytes are resident.
#[cfg(windows)]
pub(crate) fn native_texture_pressure_usage(budget: u64, used: u64) -> Option<u64> {
    use std::sync::atomic::Ordering::Relaxed;
    if crate::resource::pc_native_profile::unified_memory() != Some(false) { return None; }
    let targets = HOST_TEXTURES[1].load(Relaxed).saturating_sub(KINDS[1].load(Relaxed));
    static ENVELOPE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let envelope = *ENVELOPE.get_or_init(|| {
        std::env::var("SCARLETT_CARD_ROOM_FOR_TARGETS_MB").ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            // A user limit can increase the reserve, but never defeat native
            // prefetch safety. Required allocations remain on the old path.
            .map_or(5120, |mb| mb.clamp(5120,8192)) << 20
    });
    Some(native_projected_usage(budget,used,targets,envelope))
}

#[cfg(windows)]
fn native_prefetch_room(budget: u64, projected: u64, percent: u64) -> bool {
    budget != 0 && projected < budget / 100 * percent.min(90)
}

#[cfg(all(test,windows))]
#[test]
fn native_prefetch_protects_world_entry_and_releases_consumed_reserve() {
    const M:u64=1<<20;
    // Last run: 7469 MiB was already local before scene entry; 10338 MiB
    // budget, then a 3+ GiB mandatory burst. Never keep admitting here.
    let budget=10338*M;
    let used=7469*M;
    let projected=native_projected_usage(budget,used,650*M,4096*M);
    assert!(!native_prefetch_room(budget,projected,90));
    assert!(!native_prefetch_room(budget,projected,97));
    let before=native_projected_usage(budget,4500*M,650*M,4096*M);
    assert!(native_prefetch_room(budget,before,90));
    let after=native_projected_usage(budget,6500*M,2650*M,4096*M);
    assert_eq!(before,after,"targets consume the earmarked reserve, not a second reservation");
    let full=native_projected_usage(budget,7900*M,4096*M,4096*M);
    assert!(native_prefetch_room(budget,full,90));
    assert!(!native_prefetch_room(budget,native_projected_usage(budget,10000*M,4096*M,4096*M),90));
    assert!(!native_prefetch_room(0,0,90));
    assert!(!native_prefetch_room(budget,u64::MAX,90));
    let (pending,buffers)=native_prefetch_reserve(4096*M,0,4096*M);
    assert_eq!((pending,buffers),(2048*M,(4096*M)/10));
}

#[cfg(all(test,windows))]
#[test]
fn pass53_world_burst_keeps_a_distinct_native_reserve() {
    const M:u64=1<<20;
    // 6,723 MiB resident before world entry, 10,715 MiB by the first
    // heavy present; more allocations followed. Stop speculative fills
    // well before that point, without shrinking or refusing required RTs.
    let budget=10338*M;
    let envelope=5120*M;
    let before=native_projected_usage(budget,6723*M,650*M,envelope);
    assert!(!native_prefetch_room(budget,before,90));
    let safe=native_projected_usage(budget,3500*M,650*M,envelope);
    assert!(native_prefetch_room(budget,safe,90));
    assert_eq!(native_projected_usage(budget,4500*M,1650*M,envelope),safe);
    // Retain a scratch/buffer margin after the target reserve is consumed.
    assert!(!native_prefetch_room(budget,native_projected_usage(budget,8500*M,envelope,envelope),90));
}

/// Whether more host copies of textures the title fills may be made for
/// shaders that pick textures by index (`draw.rs` `heap_textures`): always
/// up to [`texture_floor_bytes`] bytes of them, beyond that while the card's
/// memory in use by this process is under nine tenths of the budget the system
/// gives it ([`room_percent`] says another share; `SCARLETT_TEXTURE_BUDGET_MB`
/// sets a limit on those copies' bytes instead). Past the budget the system moves the card's memory into the PC's,
/// which ended runs 20 and 24.
#[cfg(windows)]
pub(crate) fn room(memory: Option<[u64; 4]>) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    const WITHOUT_BUDGET: u64 = 4 << 30;
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        let mb = std::env::var("SCARLETT_TEXTURE_BUDGET_MB").ok()?;
        mb.trim().parse::<u64>().ok().map(|mb| mb << 20)
    });
    // (With the tiles of the copies made level by level, whose own bytes
    // count as none: `crate::tiles`.)
    let filled = KINDS[1].load(Relaxed) + crate::tiles::given_total();
    if crate::resource::pc_native_profile::unified_memory() == Some(false) {
        let Some([budget, used, ..]) = memory else { return false; };
        let Some(projected) = native_texture_pressure_usage(budget, used) else { return false; };
        let room = native_prefetch_room(budget,projected,room_percent());
        static BLOCKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if BLOCKED.swap(!room,Relaxed) != !room {
            tracing::info!(budget,usage=used,projected_usage=projected,room,
                "native world-entry texture headroom changed");
        }
        // Neither the unconditional legacy texture floor nor an explicit
        // texture MB setting can override the native reserve.
        return room && limit.is_none_or(|limit| filled < limit);
    }
    if let Some(limit) = limit {
        return filled < limit;
    }
    let floor = texture_floor_bytes(memory.map(|[budget, ..]| budget));
    if filled < floor {
        return true;
    }
    match memory {
        // What is kept for card copies of title buffers not made yet
        // (`crate::shadow::card_room_kept`) and for the render targets a
        // world makes in its first frame ([`targets_room_kept`]) counts as
        // used.
        Some([budget, used, ..]) => {
            used.saturating_sub(crate::pool::texture_room())
                + crate::shadow::card_room_kept()
                + targets_room_kept()
                < budget / 100 * room_percent()
        }
        None => filled < WITHOUT_BUDGET,
    }
}

/// The bytes of the card's memory the texture queue leaves free for
/// render targets and other host copies the host itself writes that are
/// not made yet: `SCARLETT_CARD_ROOM_FOR_TARGETS_MB` (3,072; 0: none, as
/// before) less what such copies hold now.
///
/// Measured (runs 193, 197, 198): 652 MB of them before the world, 2,255
/// to 2,352 MB right after its first frame, 2,800 to 3,100 MB two minutes
/// on, none of them idle (run 198's census). They are made with no room
/// test, in the same frame as the card copies of title buffers (762 MB),
/// after the texture queue has filled the card to its line with textures
/// written while the world loaded (7.3 GB of them at the first world frame
/// of run 193, of which 2.3 GB were let go again within 13 seconds). The
/// card then stood at 99 to 100.5 % of its budget, buffer copies were
/// turned down for good (31 of 95 made: the frame 355 ms where 95 give
/// 238), and the queue was refused from the first world frame on. With
/// their room kept, the queue stops that much earlier while the world
/// loads and gets it back as the targets are made.
#[cfg(windows)]
pub(crate) fn targets_room_kept() -> u64 {
    use std::sync::atomic::Ordering::Relaxed;
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("SCARLETT_CARD_ROOM_FOR_TARGETS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(3072 << 20, |mb| mb.min(8192) << 20)
    });
    // Every host texture's bytes less those of the copies the title fills.
    let targets = HOST_TEXTURES[1]
        .load(Relaxed)
        .saturating_sub(KINDS[1].load(Relaxed));
    most.saturating_sub(targets)
}

/// [`room`] as it was at most a tenth of a second ago, for a question
/// asked of many textures a frame ([`room`] asks the system each time).
#[cfg(windows)]
pub(crate) fn room_lately() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    // The tenth of a second of the last asking, counted from 1, and its
    // answer in the lowest bit.
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tenth = crate::host::now_ms() / 100 + 1;
    let last = LAST.load(Relaxed);
    if last >> 1 == tenth {
        return last & 1 != 0;
    }
    let room = room(crate::host::host().and_then(|h| h.video_memory()));
    LAST.store((tenth << 1) | u64::from(room), Relaxed);
    room
}

/// The share of the card's budget, in percent, up to which host copies of
/// textures picked by index are made ([`room`]): 90 unless
/// `SCARLETT_TEXTURE_ROOM_PERCENT` says another (50 to 97). At 90 about a
/// tenth of the budget, 1,020 MB of 10,200, stays unused while thousands of
/// textures wait (runs 170-174); the card copies of title buffers from
/// 1 MiB up take 449 MB more of the card than before (941 against 492),
/// and 94 gives the textures about that much back.
#[cfg(windows)]
pub(super) fn room_percent() -> u64 {
    static PERCENT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PERCENT.get_or_init(|| {
        std::env::var("SCARLETT_TEXTURE_ROOM_PERCENT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or(90, |percent| percent.clamp(50, 97))
    })
}
