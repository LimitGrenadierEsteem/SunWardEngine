//! exact windows.
use super::*;

/// Alignment compatibility allocations, scoped to the native backing's
/// immutable identity. Reuse of a CPU address is not reuse of its owner.
/// Legacy views retain their address-only key until that ABI is retired.
type ExactKey = (u64, u64, u64);
#[allow(clippy::type_complexity)]
pub(super) static EXACT: Mutex<(u64, BTreeMap<ExactKey, (Arc<Shadow>, u64)>)> =
    Mutex::new((0, BTreeMap::new()));

/// Since the last frame line: askings for such copies, and copies made.
pub(super) static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub(super) static EXACT_RETIRED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn exact_sweep_policy(value: Option<&str>, native: bool, pressure: bool) -> bool {
    match value {
        Some("1") => true,
        Some(_) => false,
        None => native && pressure,
    }
}

pub(super) fn exact_idle_sweep_on(pressure: bool) -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let value = OVERRIDE.get_or_init(|| std::env::var("SCARLETT_EXACT_IDLE_SWEEP").ok());
    exact_sweep_policy(
        value.as_deref(),
        crate::resource::pc_native_profile::enabled(),
        pressure,
    )
}

pub(super) fn idle_exact_ms(pressure: bool) -> u64 {
    if pressure { 1000 } else { 10000 }
}

/// Sweep even when no new misaligned buffer view is requested. A copy must
/// be unused by both recorded lists and descriptors and have no pending writes.
/// Use the normal retirement queue; never shorten its submission threshold.
pub(crate) fn sweep_exact_idle() {
    let pressure = crate::residency::pressured()
        || crate::residency::shared_tight()
        || crate::residency::commit_tight();
    if !exact_idle_sweep_on(pressure) {
        return;
    }
    let idle_ms = idle_exact_ms(pressure);
    let gone = {
        let Ok(mut guard) = EXACT.try_lock() else {
            return;
        };
        let map = &mut guard.1;
        let keys: Vec<_> = map
            .iter()
            .filter(|(_, (s, _))| {
                unheld(s)
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, 4)
                    && s.pending.try_lock().is_ok_and(|p| p.is_empty())
            })
            .map(|(k, _)| *k)
            .collect();
        keys.into_iter()
            .filter_map(|k| map.remove(&k).map(|(s, _)| s))
            .collect::<Vec<_>>()
    };
    retire_exact_copies(gone);
}

pub(super) fn retire_exact_copies(gone: Vec<Arc<Shadow>>) {
    for s in gone {
        EXACT_RETIRED[0].fetch_add(1, Ordering::Relaxed);
        EXACT_RETIRED[1].fetch_add(s.len, Ordering::Relaxed);
        crate::host::retire(s);
    }
}

/// Census of table-held copies. Logical ranges only; distinct entries can
/// overlap and live objects outside these tables are not counted.
pub(crate) fn footprint_census() -> [u64; 10] {
    let (registered, registered_bytes) = {
        let map = buffers_read();
        let mut counted = std::collections::BTreeSet::new();
        map.values()
            .filter_map(|e| e.shadow.as_ref())
            .filter(|s| s.place.is_none() && counted.insert(s.id()))
            .fold((0u64, 0u64), |(n, b), s| (n + 1, b + s.len))
    };
    let (window_count, window_bytes, window_unique) = {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let copies = map.iter().filter(|(_, s)| s.place.is_none());
        let (n, b) = copies
            .clone()
            .fold((0u64, 0u64), |(n, b), (_, s)| (n + 1, b + s.len));
        let unique = cover(copies.map(|(k, _)| *k));
        (n, b, unique)
    };
    let (exact_count, exact_bytes, exact_unheld_bytes) = {
        let map = EXACT.lock().unwrap_or_else(|e| e.into_inner());
        map.1
            .values()
            .fold((0u64, 0u64, 0u64), |(n, b, idle), (s, _)| {
                (n + 1, b + s.len, idle + if unheld(s) { s.len } else { 0 })
            })
    };
    [
        registered,
        registered_bytes,
        window_count,
        window_bytes,
        window_unique,
        exact_count,
        exact_bytes,
        exact_unheld_bytes,
        EXACT_RETIRED[0].load(Ordering::Relaxed),
        EXACT_RETIRED[1].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
#[test]
pub(super) fn exact_idle_budget_respects_pressure() {
    assert_eq!(idle_exact_ms(false), 10000);
    assert_eq!(idle_exact_ms(true), 1000);
}

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream ScarlettPort 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(owner: &Shadow, address: u64, len: u64) -> Option<Arc<Shadow>> {
    // This compatibility cache is reachable only from the non-native
    // descriptor ABI. It must never create a second native PC owner.
    if crate::resource::pc_native_profile::enabled() {
        tracing::error!(owner = owner.id(), address, len, "legacy alignment copy refused by native PC profile");
        return None;
    }
    let key = exact_key(false, owner.id(), address, len);
    let mut gone = Vec::new();
    let result = exact_locked(key, &mut gone);
    // The map lock has been released, including on allocation failure.
    retire_exact_copies(gone);
    result
}

fn exact_key(native: bool, owner: u64, address: u64, len: u64) -> ExactKey {
    (if native { owner } else { 0 }, address, len)
}

#[cfg(test)]
#[test]
fn exact_compatibility_cannot_rebind_an_old_native_owner() {
    assert_ne!(exact_key(true, 1, 0x1004, 64), exact_key(true, 2, 0x1004, 64));
    assert_ne!(exact_key(true, 1, 0x1004, 64), exact_key(true, 1, 0x1004, 32));
    assert_eq!(exact_key(true, 1, 0x1004, 64), exact_key(true, 1, 0x1004, 64));
    assert_eq!(exact_key(false, 1, 0x1004, 64), exact_key(false, 2, 0x1004, 64));
}

fn exact_locked(
    key: ExactKey,
    gone: &mut Vec<Arc<Shadow>>,
) -> Option<Arc<Shadow>> {
    let (_, address, len) = key;
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    /// The largest, and no view the title made on purpose: off its dwords.
    const MOST: u64 = 64 << 20;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (tick, map) = &mut *guard;
    *tick += 1;
    let now = *tick;
    if let Some((shadow, used)) = map.get_mut(&key) {
        *used = now;
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(shadow.clone());
    }
    if map.len() >= MANY {
        // Keep the request-count eviction policy as well as the periodic
        // sweep. V6 always uses conservative deferred retirement for these
        // copies, even when periodic pressure-driven sweeping is disabled.
        if crate::resource::pc_native_profile::enabled() || exact_idle_sweep_on(false) {
            let keys: Vec<_> = map
                .iter()
                .filter(|(_, (s, used))| {
                    now.saturating_sub(*used) >= LATELY
                        && unheld(s)
                        && s.pending.try_lock().is_ok_and(|p| p.is_empty())
                })
                .map(|(k, _)| *k)
                .collect();
            gone.extend(
                keys.into_iter()
                    .filter_map(|k| map.remove(&k).map(|(s, _)| s)),
            );
        } else {
            map.retain(|_, (shadow, used)| {
                Arc::strong_count(shadow) > 1
                    || crate::host::references(&shadow.buffer) > 1
                    || *used + LATELY > now
            });
        }
    }
    if crate::resource::pc_native_profile::enabled() {
        return None;
    }
    let size = len.checked_next_multiple_of(256)?;
    let (buffer, data) = host()?.shared_buffer(size)?;
    crate::host::name(&buffer, || format!("legacy title view {address:#x}+{len:#x}"));
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    map.insert(key, (shadow.clone(), now));
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    OWN_MADE.fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.lock().unwrap_or_else(|e| e.into_inner()).1.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; SCARLETT_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
#[test]
fn native_exact_cache_sweep_is_pressure_driven() {
    assert!(exact_sweep_policy(None, true, true));
    assert!(!exact_sweep_policy(None, true, false));
    assert!(!exact_sweep_policy(None, false, true));
    assert!(!exact_sweep_policy(Some("0"), true, true));
    assert!(exact_sweep_policy(Some("1"), false, false));
}
