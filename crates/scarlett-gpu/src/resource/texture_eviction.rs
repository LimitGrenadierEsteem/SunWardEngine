//! texture eviction.
use super::*;

/// Lets go of the host copies of textures the title fills that nothing
/// names any more: placed textures were never released (one host texture
/// per address and description ever viewed: 18,639 of them, 2.5 GB, after
/// nine minutes of run 24), nor those of texture objects before the title
/// released them. A host copy goes when
/// - the title fills the texture ([`fills`]) and the host never copied
///   into it: its contents are in title memory;
/// - only the resource holds it: no list not yet reset names it (a list
///   holds the copies of the textures it uses, `HostList::transition`);
/// - only the host copy holds the host texture: no descriptor slot views
///   it (a slot keeps what it views, `HostHeap::kept`), so no shader can
///   read it through a slot made earlier, by a table or by an index;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next use makes the host copy anew and uploads the title's memory
/// again (its staging state goes with it). The title resource stays: its
/// address is what views and lists name.
/// [`host_resource`] owns the host copy through the caller's handoff to
/// a list or slot. A caller paused before recording therefore prevents this
/// sweep through the same Arc ownership check as a recorded list.
/// Called before a submission starts, by the thread that submits.
/// `SCARLETT_TEXTURE_SWEEP=0` lets nothing go.
#[cfg(windows)]
pub(crate) fn let_go_idle() {
    use std::sync::atomic::Ordering::Relaxed;
    const IDLE_FRAMES: u64 = 4;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    // Placed textures whose memory went.
    forget_placed();
    // Copies replaced by ones with more levels, as any let go.
    {
        let mut replaced = REPLACED.lock().unwrap_or_else(|e| e.into_inner());
        let (gone, keep): (Vec<_>, Vec<_>) = replaced
            .drain(..)
            .partition(|(at, _)| crate::host::long_ago(*at, 1000, IDLE_FRAMES));
        *replaced = keep;
        drop(replaced);
        for (_, made) in gone {
            crate::host::retire(made);
        }
    }
    let memory = crate::host::host().and_then(|h| h.video_memory());
    static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let keep = *KEEP.get_or_init(|| {
        !matches!(
            std::env::var("SCARLETT_TEXTURE_KEEP").as_deref(),
            Ok("0") | Ok("1")
        )
    });
    let (idle_ms, most) = match memory {
        Some([budget, used, ..]) if keep => {
            let used = native_texture_pressure_usage(budget, used).unwrap_or_else(||
                used.saturating_sub(crate::pool::texture_room())
                    .saturating_add(crate::shadow::card_room_kept())
                    .saturating_add(targets_room_kept()));
            crate::host::vram_keep(budget, used)
        }
        _ => (crate::host::vram_idle_ms(memory), u64::MAX),
    };
    // For the trail (`crate::host::trail`): how many went, their bytes,
    // and the first one.
    let (mut went, mut bytes, mut first) = (0u64, 0u64, None);
    let all = textures();
    // With a limit, the longest idle first.
    let mut by_age: Vec<(u64, usize)> = Vec::new();
    if most != u64::MAX {
        for &at in all.iter() {
            // SAFETY: as below.
            let r = unsafe { &*(at as *const Resource) };
            let used = r.host.used.load(Relaxed);
            if used != 0 && fills(&r.desc) && crate::host::long_ago(used, idle_ms, IDLE_FRAMES) {
                by_age.push((used & 0xffff_ffff, at));
            }
        }
        by_age.sort_unstable();
    }
    // Without one, while textures are kept for minutes, a part of them at
    // each look, the next one at the next: a play has over 100,000
    // (`SCARLETT_TEXTURE_SWEEP=whole`: all each time, as before).
    const PART: usize = 8192;
    static FROM: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let whole = *WHOLE
        .get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_SWEEP").is_some_and(|v| v == "whole"));
    let part = if most != u64::MAX {
        0
    } else if whole || idle_ms < 60_000 {
        usize::MAX
    } else {
        PART
    };
    let from = if part == PART { FROM.load(Relaxed) } else { 0 };
    let mut looked = 0;
    let began = std::time::Instant::now();
    for at in all
        .range(from..)
        .take(part)
        .copied()
        .chain(by_age.iter().map(|&(_, at)| at))
    {
        if bytes >= most {
            break;
        }
        looked += 1;
        if part == PART {
            FROM.store(if looked == PART { at + 1 } else { 0 }, Relaxed);
        }
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        // (Without its lock first: most were used lately or have none.)
        let used = r.host.used.load(Relaxed);
        if used == 0
            || !fills(&r.desc)
            || !crate::host::long_ago(used, idle_ms, IDLE_FRAMES)
            || crate::texture::host_wrote(at)
        {
            continue;
        }
        let gone = {
            let mut made = r.host.made.lock().unwrap_or_else(|e| e.into_inner());
            let idle = made.as_ref().is_some_and(|(host, _)| {
                crate::host::long_ago(r.host.used.load(Relaxed), idle_ms, IDLE_FRAMES)
                    && std::sync::Arc::strong_count(host) == 1
                    && crate::host::references(&host.texture) == 1
            });
            if idle {
                // Under the lock: the next use must not find the staging
                // state of the texture let go (it says "uploaded").
                crate::texture::unstage(at as This);
                r.host.wanted.store(u32::MAX, Relaxed);
                made.take()
            } else {
                None
            }
        };
        if let Some((host, _)) = gone {
            r.host.gone.store(true, Relaxed);
            KINDS[2].fetch_add(1, Relaxed);
            KINDS[3].fetch_add(host.bytes, Relaxed);
            went += 1;
            bytes += host.bytes;
            if first.is_none() {
                first = Some(at);
            }
            crate::host::retire(host);
        }
    }
    SWEPT_US[0].fetch_add(1, Relaxed);
    SWEPT_US[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    SWEPT_US[2].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
    if went > 0 {
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of textures the title fills let go ({} KiB), each held by its title texture alone (no list, no slot); the first: title texture {:#x}",
                bytes >> 10,
                first.unwrap_or(0)
            )
        });
    }
}

/// Since the start: looks of [`let_go_idle`], their microseconds, and the
/// longest one's.
#[cfg(windows)]
pub(crate) static SWEPT_US: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];
