//! Retire idle, freed and remapped host copies without releasing in-flight owners.
use super::*;

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let native = crate::resource::pc_native_profile::unified_memory() == Some(false);
    let pressure = crate::residency::shared_tight() || crate::residency::commit_tight()
        || (native && crate::pool::local_pressure());
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let idle_ms = if pressure { idle_ms.min(1000) } else { idle_ms };
        map.extract_if(.., |_, s| {
            Arc::strong_count(s) == 1
                && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                && crate::host::references(&s.buffer) == 1
                // Native local copies can still own GPU-to-CPU writebacks.
                // Do not reclaim one whose pending-write set is nonempty.
                && (!native || (s.pending.try_lock().is_ok_and(|p| p.is_empty())
                    && s.card.as_ref().is_none_or(|c| c.dirty.try_lock().is_ok_and(|p| p.is_empty()))))
        })
        .map(|(_, s)| s)
        .collect()
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!(
                "sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot",
                bytes >> 10
            )
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}
/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    if len == 0 { return 0; }
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        gone.extend(
            map.extract_if(window_candidates(at, end), |key, shadow| {
                shadow.place.is_some() && overlaps(*key, at, end)
            })
            .map(|(_, s)| s),
        );
    }
    {
        // A large registered owner may begin before hundreds of other entries.
        let mut map = buffers();
        for (&(start, _), entry) in map.range_mut(registered_candidates(at, end)) {
            if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                gone.extend(entry.shadow.take());
                crate::memory::note_registry_change(start, entry.end);
            }
        }
    }
    gone.sort_unstable_by_key(|s| s.id());
    gone.dedup_by_key(|s| s.id());
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// Whether a copy may go now: only the table holds it (no list not yet
/// reset, no pass over the heap, no submission comparing it) and only the
/// copy holds its host buffer (no descriptor slot views it). As
/// [`let_go_idle`] asks, without the idle time.
pub(super) fn unheld(shadow: &Arc<Shadow>) -> bool {
    Arc::strong_count(shadow) == 1 && crate::host::references(&shadow.buffer) == 1
}

/// Whether copies of memory the title frees go at once
/// ([`freed_let_go`]). Off by default: they wait for the idle sweep, as
/// before. `SCARLETT_FREED_COPIES=drop` turns it on; it is opt-in until a
/// run shows no reads into memory just released.
fn freed_drops() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| freed_drops_from(std::env::var("SCARLETT_FREED_COPIES").ok().as_deref()))
}

/// [`freed_drops`] for a value of `SCARLETT_FREED_COPIES`: only `drop`
/// turns it on.
fn freed_drops_from(value: Option<&str>) -> bool {
    value == Some("drop")
}

#[cfg(test)]
mod freed_copies_switch {
    use super::freed_drops_from;

    #[test]
    fn keep_is_the_default() {
        assert!(!freed_drops_from(None));
        assert!(!freed_drops_from(Some("keep")));
        assert!(!freed_drops_from(Some("")));
        assert!(!freed_drops_from(Some("1")));
    }

    #[test]
    fn drop_turns_it_on() {
        assert!(freed_drops_from(Some("drop")));
    }
}

/// Candidate keys for windows intersecting a guest address range.
fn window_candidates_with_span(at: u64, end: u64, max_span: u64) -> std::ops::Range<(u64, u64)> {
    (at.saturating_sub(max_span).min(end), 0)..(end, 0)
}

fn window_candidates(at: u64, end: u64) -> std::ops::Range<(u64, u64)> {
    window_candidates_with_span(at, end, max_loose_span())
}

/// A native GPU owner can contain data not currently present in CPU
/// memory. Freeing just a subrange does not authorize discarding the
/// still-live remainder of that allocation.
fn retire_range(native: bool, start: u64, stop: u64, at: u64, end: u64) -> bool {
    start < stop && at < end && start < end && at < stop
        && (!native || (at <= start && stop <= end))
}

fn only_registry_holds<T>(owner: &Arc<T>, count: usize) -> bool {
    count != 0 && Arc::strong_count(owner) == count
}

/// Caller holds BUFFERS's writer and has invalidated cached lookup
/// generations. Do not clone the Arc while counting table references.
fn take_registered_groups(
    map: &mut BTreeMap<(u64, usize), Entry>,
    at: u64,
    end: u64,
    native: bool,
) -> Vec<Arc<Shadow>> {
    let mut groups = BTreeMap::<u64, Vec<(u64, usize)>>::new();
    for (&key, entry) in map.range(registered_candidates(at, end)) {
        if retire_range(native, key.0, entry.end, at, end)
            && let Some(s) = &entry.shadow
        {
            groups.entry(s.id()).or_default().push(key);
        }
    }
    let mut gone = Vec::new();
    for keys in groups.into_values() {
        let Some(s) = map.get(&keys[0]).and_then(|e| e.shadow.as_ref()) else {
            continue;
        };
        // Any still-live table alias, descriptor, recording, transfer or
        // readback prevents this group from being discarded.
        let (base, size) = s.span();
        if !retire_range(native, base, base.saturating_add(size), at, end)
            || !only_registry_holds(s, keys.len())
            || crate::host::references(&s.buffer) != 1
            || !s.pending.try_lock().is_ok_and(|p| p.is_empty())
            || s.card.as_ref().is_some_and(|c| !c.dirty.try_lock().is_ok_and(|p| p.is_empty()))
        {
            continue;
        }
        let mut owner = None;
        for key in keys {
            let entry = map.get_mut(&key).expect("registered retirement key");
            let removed = entry.shadow.take();
            if owner.is_none() { owner = removed; }
            crate::memory::note_registry_change(key.0, entry.end);
        }
        gone.extend(owner);
    }
    gone
}

fn overlaps(key: (u64, u64), at: u64, end: u64) -> bool {
    key.0.saturating_add(key.1) > at && key.0 < end
}

fn touching<V>(
    map: &BTreeMap<(u64, u64), V>,
    at: u64,
    end: u64,
) -> impl Iterator<Item = (u64, u64)> + '_ {
    map.range(window_candidates(at, end))
        .map(|(key, _)| *key)
        .filter(move |&key| overlaps(key, at, end))
}

/// The title freed or decommitted `[at, at + len)`: the host copies of that
/// memory nothing holds go now, not after the idle sweep's minutes (issue
/// #311: they were gigabytes while the world streams). Windows outside
/// buffers leave the table; the copies of title buffers there leave their
/// entry. A copy a list or a slot still holds stays until the sweep finds
/// it idle, as before: the card may still read it. Those that go wait for
/// the submissions running now ([`crate::host::retire`]). Returns how many.
pub(crate) fn freed_let_go(at: u64, len: u64) -> u64 {
    if len == 0 || !freed_drops() {
        return 0;
    }
    let end = at.saturating_add(len);
    let native = crate::resource::pc_native_profile::enabled();
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    // (The recording threads share the lock: the writer's only when there
    // is a window there.)
    let there = touching(&*LOOSE.read().unwrap_or_else(|e| e.into_inner()), at, end)
        .next()
        .is_some();
    if there {
        // Under the lock `loose` hands copies out with: none is handed out
        // between the look and the removal.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        gone.extend(
            map.extract_if(window_candidates(at, end), |key, shadow| {
                retire_range(native, key.0, key.0.saturating_add(key.1), at, end)
                    && unheld(shadow)
                    && shadow.pending.try_lock().is_ok_and(|p| p.is_empty())
                    && shadow.card.as_ref().is_none_or(|c| c.dirty.try_lock().is_ok_and(|p| p.is_empty()))
            })
            .map(|(_, s)| s),
        );
    }
    // Taking the map for a change tells every thread's memory of answers
    // (`found`) to look again: only when there is a copy to take.
    let any = buffers_read()
        .range(registered_candidates(at, end))
        .any(|(key, entry)| retire_range(native, key.0, entry.end, at, end)
            && entry.shadow.is_some());
    if any {
        let mut map = buffers();
        gone.extend(take_registered_groups(&mut map, at, end, native));
    }
    gone.sort_unstable_by_key(|s| s.id());
    gone.dedup_by_key(|s| s.id());
    let n = gone.len() as u64;
    if n != 0 {
        FREED_GONE[0].fetch_add(n, Ordering::Relaxed);
        FREED_GONE[1].fetch_add(gone.iter().map(|s| s.len).sum::<u64>(), Ordering::Relaxed);
    }
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

#[cfg(test)]
mod freed_tests {
    use super::*;

    #[test]
    fn native_partial_release_cannot_discard_live_gpu_bytes() {
        assert!(!retire_range(true, 0x1000, 0x3000, 0x1000, 0x2000));
        assert!(!retire_range(true, 0x1000, 0x3000, 0x2000, 0x3000));
        assert!(retire_range(true, 0x1000, 0x3000, 0x1000, 0x3000));
        assert!(retire_range(true, 0x1000, 0x3000, 0, 0x4000));
        assert!(retire_range(false, 0x1000, 0x3000, 0x2000, 0x3000));
        assert!(!retire_range(true, 0x1000, 0x1000, 0, 0x4000));
        assert!(!retire_range(true, 0x1000, 0x3000, 0x2000, 0x2000));
    }

    #[test]
    fn alias_group_is_reclaimable_only_after_every_external_owner_leaves() {
        let first = Arc::new(1);
        let second = first.clone();
        let recording = first.clone();
        assert!(!only_registry_holds(&first, 2));
        drop(recording);
        assert!(only_registry_holds(&first, 2));
        assert!(!only_registry_holds(&first, 1));
        assert!(!only_registry_holds(&first, 0));
        drop(second);
        assert!(only_registry_holds(&first, 1));
    }

    #[test]
    fn multi_cell_window_is_a_remap_candidate() {
        let mut map = BTreeMap::new();
        map.insert((0, 4 * WINDOW), ());
        map.insert((WINDOW, WINDOW), ());
        let at = 3 * WINDOW;
        let end = at + 16;
        let found: Vec<_> = map.range(window_candidates_with_span(at, end, 4 * WINDOW))
            .map(|(k, _)| *k).filter(|k| overlaps(*k, at, end)).collect();
        assert_eq!(found, [(0, 4 * WINDOW)]);
    }

    #[test]
    fn touching_finds_the_windows_over_a_freed_range() {
        let mut map = BTreeMap::new();
        for key in [
            (0u64, WINDOW),
            (WINDOW, WINDOW),
            (2 * WINDOW, 0x1000),
            (3 * WINDOW, WINDOW),
        ] {
            map.insert(key, ());
        }
        assert_eq!(
            touching(&map, WINDOW + 8, WINDOW + 24).collect::<Vec<_>>(),
            [(WINDOW, WINDOW)]
        );
        assert_eq!(
            touching(&map, WINDOW - 1, WINDOW + 1).collect::<Vec<_>>(),
            [(0, WINDOW), (WINDOW, WINDOW)]
        );
        // Past a window's end: not that window.
        assert!(
            touching(&map, 2 * WINDOW + 0x1000, 2 * WINDOW + 0x2000)
                .next()
                .is_none()
        );
        assert_eq!(touching(&map, 0, 4 * WINDOW).count(), 4);
    }
}

/// Copies let go by [`freed_let_go`] since the start, and their bytes.
pub(crate) static FREED_GONE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(test)]
#[test]
fn candidate_extraction_matches_two_pass_removal() {
    for count in [0, 1, 16, 1024] {
        let map: BTreeMap<_, _> = (0..count)
            .map(|i| ((i * WINDOW / 4, WINDOW), i % 3 == 0))
            .collect();
        for (at, end) in [
            (0, 1),
            (0, WINDOW),
            (WINDOW - 1, 2 * WINDOW),
            (17 * WINDOW, 32 * WINDOW),
            (u64::MAX - 1, u64::MAX),
        ] {
            let mut old = map.clone();
            let mut new = map.clone();
            let keys: Vec<_> = old
                .range(window_candidates(at, end))
                .filter(|(key, eligible)| **eligible && overlaps(**key, at, end))
                .map(|(key, _)| *key)
                .collect();
            let expected: Vec<_> = keys
                .into_iter()
                .filter_map(|key| old.remove(&key).map(|v| (key, v)))
                .collect();
            let actual: Vec<_> = new
                .extract_if(window_candidates(at, end), |key, eligible| {
                    *eligible && overlaps(*key, at, end)
                })
                .collect();
            assert_eq!(actual, expected);
            assert_eq!(new, old);
        }
    }
}
