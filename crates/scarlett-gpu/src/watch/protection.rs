//! protection.
use super::*;
mod batching;
use batching::{collect_batches, collect_dirty};

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
pub(super) fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `SCARLETT_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let known = !*ASK
        .get_or_init(|| std::env::var_os("SCARLETT_GUARD_ASK").is_some_and(|v| v == "1"))
        && (PROTECTED.any(first, first + 1) || {
            // A read-only check needs no exclusive guard, even in the
            // legacy protection path. Mutations still take the write lock.
            let g = guards_timed_shared();
            g.protected.contains(first) || g.absent.contains(first)
        });
    if !known && !is_view(start, end) {
        return None;
    }
    install();
    // The holes that an ordinary commit may have filled, with no word of the
    // runtime's. Windows is asked with the lock not held (the range is, no
    // other thread asks about it: `ASKING`); what the runtime tells meanwhile
    // takes the block out of the set, and it is looked at as any other.
    let unsure: Vec<usize> = {
        let of = |g: &Guards| -> Option<Vec<usize>> {
            if (first == last
                || (first / 64..last.div_ceil(64)).all(|word| {
                    let mask = in_word(word * 64, first, last);
                    g.clean.word(word) & mask == mask
                }))
                && !BESIDE.any(first, last)
            {
                return None;
            }
            Some(
                g.absent
                    .range(first..last)
                    .filter(|block| !g.held.contains(*block))
                    .collect(),
            )
        };
        // The guard is dropped before querying Windows or mutating state.
        // This is the same snapshot semantics as the old exclusive lookup.
        let unsure = of(&guards_timed_shared());
        match unsure {
            Some(unsure) => unsure,
            None => {
                // Nothing written, mapped or new since the range was last taken.
                #[cfg(feature = "diagnostics")]
                tally(3, 1);
                return Some(Vec::new());
            }
        }
    };
    let mut came: Vec<(usize, bool)> = Vec::new();
    let mut uncommitted_until = first;
    for block in unsure {
        // One question for the blocks of a region.
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block >= uncommitted_until {
            // The hole may have been given up, and its address be the
            // title's heap's, or code's, now: not ours to guard.
            came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
        }
    }
    let rest = rest();
    if port_guard() {
        // (Renderer port #6: known for a view from now on.)
        if !VIEWS.all(first, last) {
            VIEWS.set_range(first, last);
        }
        return Some(guard_shared(first, last, &came, rest));
    }
    static LEGACY_BATCH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let batch = *LEGACY_BATCH.get_or_init(|| {
        std::env::var("SCARLETT_GUARD_LEGACY_BATCH_BLOCKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v != 0)
            .map(|v| v.clamp(1, 4096))
            .unwrap_or(usize::MAX)
    });
    Some(guard_legacy_batched(
        first,
        last,
        &came,
        rest,
        adaptive_batch(batch),
    ))
}

fn batch_under_pressure(base: usize, enabled: bool, pressure: bool) -> usize {
    if enabled && pressure {
        base.min(256)
    } else {
        base
    }
}
fn adaptive_batch(base: usize) -> usize {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_GUARD_ADAPTIVE_BATCH").is_some_and(|v| v == "1")
    });
    batch_under_pressure(base, enabled, crate::residency::pressured())
}

/// Classify each bounded range under a fresh exclusive guard. Changes
/// to mappings, reservations and protection between batches are observed
/// before classifying the next range. The default retains legacy sizing.
fn guard_legacy_batched(
    first: usize,
    last: usize,
    came: &[(usize, bool)],
    rest: std::time::Duration,
    batch: usize,
) -> Vec<usize> {
    collect_batches(first, last, batch, |at, end, written| {
        guard_legacy_range(at, end, if at == first { came } else { &[] }, rest, written);
    })
}

fn guard_legacy_range(
    first: usize,
    last: usize,
    came: &[(usize, bool)],
    rest: std::time::Duration,
    written: &mut Vec<usize>,
) {
    let mut g = guards_timed();
    #[cfg(feature = "diagnostics")]
    tally(4, 1);
    for &(block, view) in came {
        if g.absent.remove(block) && !view {
            g.foreign.insert(block);
        }
    }
    // The range's blocks that are neither clean nor known to be holes. A
    // frame asks about some 10 GB of view memory, 150,000 blocks, nearly all
    // clean.
    let offset = written.len();
    collect_dirty(first, last, written, |word| {
        g.clean.word(word) & !BESIDE.word(word) | g.absent.word(word)
    });
    let written = &written[offset..];
    let mut run: Option<(usize, usize)> = None;
    for &block in written {
        if let Some((from, to)) = run
            && to != block
        {
            protect(&g, from, to);
            run = None;
            // Faults of the title's wait for the lock: each block is done on
            // its own, and looked at anew below.
            drop(g);
            g = guards_timed();
        }
        // Told as written by this, and read by the caller after.
        if BESIDE.take(block) {
            put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        }
        if g.protected.contains(block) {
            // Read-only by way of another view of its page, or not clean
            // because one could not be made so. (Or clean, and bytes were put
            // in beside the guard: it stays.)
            if let Some((from, to)) = run.take() {
                protect(&g, from, to);
            }
            if g.clean.contains(block) {
                continue;
            }
            if cover(&g, block, block + 1, None) {
                g.clean.insert(block);
            }
        } else if !g.foreign.contains(&block) && !g.left_alone(block) && !g.rests(block, rest) {
            run = Some((run.map_or(block, |r| r.0), block + 1));
        } else if let Some((from, to)) = run.take() {
            protect(&g, from, to);
        }
    }
    if let Some((from, to)) = run {
        protect(&g, from, to);
    }
    drop(g);
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(
        crate::faultbook::What::Asked,
        first,
        last,
        written.len() as u64,
    );
}

/// The rest of [`guard`] with renderer port #6: the lock shared, and a
/// block's claim held while its state changes. What a fault opens meanwhile
/// is opened before or after the block's state is looked at and changed,
/// never in between; a block whose claim another holds (a fault, a cover of
/// another range's) is left as it is, written: told so now, and looked at
/// again at the next asking.
pub(super) fn guard_shared(
    first: usize,
    last: usize,
    came: &[(usize, bool)],
    rest: std::time::Duration,
) -> Vec<usize> {
    if !came.is_empty() {
        // (Changes no block's protection: the sets of what is where.)
        let mut g = guards_timed();
        for &(block, view) in came {
            if g.absent.remove(block) && !view {
                g.foreign.insert(block);
            }
        }
    }
    port6_count(P6_GUARDS, 1);
    // Optional bounded shared-lock batches. Each subrange has the existing
    // conservative dirty reporting and claim rules; never drop required work.
    static BATCH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let batch = *BATCH.get_or_init(|| {
        std::env::var("SCARLETT_GUARD_BATCH_BLOCKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v != 0)
            .map(|v| v.clamp(1, 4096))
            .unwrap_or(usize::MAX)
    });
    static TRY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let try_claim =
        *TRY.get_or_init(|| std::env::var_os("SCARLETT_GUARD_TRY_CLAIM").is_some_and(|v| v == "1"));
    guard_shared_batched(first, last, rest, adaptive_batch(batch), try_claim)
}

fn guard_shared_batched(
    first: usize,
    last: usize,
    rest: std::time::Duration,
    batch: usize,
    try_claim: bool,
) -> Vec<usize> {
    collect_batches(first, last, batch, |at, end, written| {
        guard_shared_range(at, end, rest, try_claim, written);
    })
}

fn guard_shared_range(
    first: usize,
    last: usize,
    rest: std::time::Duration,
    try_claim: bool,
    written: &mut Vec<usize>,
) {
    let g = guards_timed_shared();
    #[cfg(feature = "diagnostics")]
    tally(4, 1);
    let offset = written.len();
    collect_dirty(first, last, written, |word| {
        g.clean.word(word) & !BESIDE.word(word) | g.absent.word(word)
    });
    let written = &written[offset..];
    let mut run: Option<(usize, usize)> = None;
    for &block in written {
        if let Some((from, to)) = run
            && to != block
        {
            protect_claimed(&g, from, to);
            run = None;
        }
        // Told as written by this, and read by the caller after.
        if BESIDE.take(block) {
            put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        }
        if g.protected.contains(block) {
            if let Some((from, to)) = run.take() {
                protect_claimed(&g, from, to);
            }
            if g.clean.contains(block) {
                continue;
            }
            // Already reported dirty for this refresh. If a fault or alias
            // operation owns the claim, leave protection/clean state untouched.
            // This mirrors protect_claimed's conservative contention path.
            let mut claims = if try_claim {
                let mut c = Claims::none();
                if !c.try_one(block) {
                    continue;
                }
                c
            } else {
                Claims::wait_for(&[block])
            };
            if g.protected.contains(block)
                && !g.clean.contains(block)
                && cover(&g, block, block + 1, Some(&mut claims))
            {
                g.clean.insert(block);
            }
        } else if !g.foreign.contains(&block) && !g.left_alone(block) && !g.rests(block, rest) {
            run = Some((run.map_or(block, |r| r.0), block + 1));
        } else if let Some((from, to)) = run.take() {
            protect_claimed(&g, from, to);
        }
    }
    if let Some((from, to)) = run {
        protect_claimed(&g, from, to);
    }
    drop(g);
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(
        crate::faultbook::What::Asked,
        first,
        last,
        written.len() as u64,
    );
}

/// [`protect`] of `[from, to)` with the lock shared: of the blocks whose
/// claims can be had now, each run, its other views' blocks only where their
/// claims can be had too.
pub(super) fn protect_claimed(g: &Guards, from: usize, to: usize) {
    static RECHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let recheck = *RECHECK
        .get_or_init(|| std::env::var_os("SCARLETT_GUARD_RECHECK_CLAIM").is_some_and(|v| v == "1"));
    static TRANSACTION: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if recheck
        && to - from == 1
        && view_guard()
        && *TRANSACTION.get_or_init(|| {
            std::env::var_os("SCARLETT_GUARD_ALIAS_TRANSACTION").is_some_and(|v| v == "1")
        })
        && protect_alias_transaction(g, from)
    {
        return;
    }
    protect_claimed_in(g, from, to, recheck)
}

/// A small known physical group can acquire all aliases before the first
/// protection syscall. Mapping is pinned with a nonblocking read lease
/// because GUARDS is already held; never wait for MAPPING in this order.
/// Unknown, large or contended groups keep the conservative legacy path.
fn protect_alias_transaction(g: &Guards, block: usize) -> bool {
    let Some(_mapping) = title_memory_reading_now() else {
        return false;
    };
    let epoch = mapping_generation();
    if epoch.0 & 1 != 0 {
        return false;
    }
    let Some(plan) = crate::inplace::protection_group_now(block * BLOCK) else {
        return false;
    };
    let Some(mut claims) = Claims::try_all(plan.blocks()) else {
        return false;
    };
    if epoch != mapping_generation()
        || crate::inplace::physical_identity_now(block * BLOCK, BLOCK)
            != Some((plan.incarnation, plan.offset))
    {
        return false;
    }
    if g.absent.contains(block)
        || g.foreign.contains(&block)
        || g.left_alone(block)
        || g.rests(block, rest())
    {
        return false;
    }
    // Avoid publishing a partially covered group if any alias is known
    // to be unavailable. Fall back before performing any syscall.
    if plan.blocks().iter().any(|&b| {
        g.left_alone(b) || g.foreign.contains(&b) || g.absent.contains(b) || g.rests(b, rest())
    }) {
        return false;
    }
    let _phase = crate::slow_profile::scope(
        "watch_transaction",
        "alias_protect",
        plan.blocks().len() as u64,
        "views",
    );
    if !g.protected.contains(block) {
        // Do not publish a clean primary before covering the aliases.
        protect_here_impl(g, block, block + 1, false);
    }
    if g.protected.contains(block) {
        g.aliased.insert(block);
        let mut covered = true;
        for &other in plan.blocks() {
            if other != block {
                covered &= protect_alias(g, other, Some(&mut claims));
            }
        }
        // Never infer that an already-protected dirty primary has been
        // copied merely from a read-only alias. Match the old recheck:
        // mark it clean only after all known views are covered.
        let stable = epoch == mapping_generation()
            && crate::inplace::protection_group_now(block * BLOCK).is_some_and(|now| {
                now.incarnation == plan.incarnation
                    && now.offset == plan.offset
                    && now.blocks() == plan.blocks()
            });
        if covered && stable {
            g.clean.insert(block);
        } else {
            g.clean.remove(block);
        }
    }
    true
}

fn protect_claimed_in(g: &Guards, from: usize, to: usize, recheck: bool) {
    let mut claims = Claims::none();
    let mut start = None;
    for block in from..to {
        let acquired = claims.try_one(block);
        // Initial dirty-range classification was done without the individual
        // claim. A competing refresh/fault can have changed protection since.
        let protected = acquired && recheck && g.protected.contains(block);
        let defer = acquired
            && recheck
            && !protected
            && (g.absent.contains(block)
                || g.foreign.contains(&block)
                || g.left_alone(block)
                || g.rests(block, rest()));
        if acquired && !protected && !defer {
            start.get_or_insert(block);
            continue;
        }
        if let Some(s) = start.take() {
            protect_run(g, s, block, &mut claims);
        }
        if protected {
            // Do not infer cleanliness from read-only status. An alias may
            // still be writable. Keep the original dirty result of the caller.
            if !g.clean.contains(block) && cover(g, block, block + 1, Some(&mut claims)) {
                g.clean.insert(block);
            }
            super::telemetry::protection_recheck(true);
        } else if defer {
            super::telemetry::protection_recheck(false);
        }
    }
    if let Some(s) = start {
        protect_run(g, s, to, &mut claims);
    }
}

pub(super) fn protect_run(g: &Guards, from: usize, to: usize, claims: &mut Claims) {
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Taken, from, to, 0);
    protect_here(g, from, to);
    cover(g, from, to, Some(claims));
}

mod native;
#[cfg(feature = "diagnostics")]
pub(crate) use native::ALIASES;
pub(crate) use native::MANY_VIEWS;
use native::protect_here_impl;
pub(super) use native::{cover, is_view, protect, protect_alias, protect_here, view_guard};

#[cfg(test)]
mod tests;
