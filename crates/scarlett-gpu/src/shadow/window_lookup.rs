//! window lookup.
use super::*;

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(super) fn cover_reuse_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_SHADOW_COVER_REUSE").is_some_and(|v| v == "1"))
}
pub(super) static COVER_REUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub(crate) fn cover_reuse_stats() -> [u64; 2] {
    COVER_REUSED.each_ref().map(|s| s.load(Ordering::Relaxed))
}
// Sized IA and indirect input spans can use a smaller window without
// changing the ABI for unsized root views, descriptors or GPU writes.
fn compact_input_policy(override_value: Option<&str>, discrete: bool) -> bool {
    match override_value {
        Some("1") => true,
        Some(_) => false,
        None => discrete,
    }
}
pub(super) fn compact_input_windows() -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let value = OVERRIDE.get_or_init(|| std::env::var("SCARLETT_COMPACT_INPUT_WINDOWS").ok());
    // Hardware-dependent policy is resolved after adapter initialization.
    // find_any callers are only sized IA/indirect read inputs; descriptor
    // and unsized root identities continue to use their existing windows.
    compact_input_policy(value.as_deref(),
        crate::resource::pc_native_profile::unified_memory() == Some(false))
}
#[test]
fn compact_input_policy_preserves_explicit_and_legacy_behavior() {
    assert!(compact_input_policy(None,true));
    assert!(!compact_input_policy(None,false));
    assert!(!compact_input_policy(Some("0"),true));
    assert!(compact_input_policy(Some("1"),false));
}
pub(super) const INPUT_GRID: u64 = 256 << 10;
pub(super) static COMPACT_INPUT_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
pub(crate) fn compact_input_stats() -> (bool, [u64; 5]) {
    (
        compact_input_windows(),
        COMPACT_INPUT_STATS
            .each_ref()
            .map(|s| s.load(Ordering::Relaxed)),
    )
}
pub(super) fn compact_window(address: u64, end: u64, normal_grid: u64) -> Option<(u64, u64)> {
    if end <= address {
        return None;
    }
    let grid = normal_grid.min(INPUT_GRID);
    let start = address & !(grid - 1);
    let rounded = end.checked_next_multiple_of(grid)?;
    Some((start, rounded.checked_sub(start)?))
}
pub(super) fn compact_holder<V>(
    map: &BTreeMap<(u64, u64), V>,
    cell: u64,
    address: u64,
    end: u64,
) -> Option<(u64, u64)> {
    // Look at the current cell first; older windows are a bounded search.
    holder(
        map.range((cell, 0)..=(address, u64::MAX)).map(|(k, _)| *k),
        address,
        end,
    )
    .or_else(|| older_holder(map, cell, address, end))
}
#[cfg(test)]
#[test]
pub(super) fn compact_inputs_preserve_full_requested_range() {
    assert_eq!(
        compact_window(0x412345, 0x412349, WINDOW),
        Some((0x400000, INPUT_GRID))
    );
    assert_eq!(
        compact_window(0x43fff0, 0x440010, WINDOW),
        Some((0x400000, 2 * INPUT_GRID))
    );
    assert_eq!(
        compact_window(0x412345, 0x412349, 64 << 10),
        Some((0x410000, 64 << 10))
    );
    assert_eq!(compact_window(u64::MAX - 16, u64::MAX, WINDOW), None);
    assert_eq!(compact_window(4, 4, WINDOW), None);
    let mut map = BTreeMap::new();
    map.insert((0, 2 * WINDOW), ());
    map.insert((WINDOW, INPUT_GRID), ());
    assert_eq!(
        compact_holder(&map, WINDOW, WINDOW + 16, WINDOW + 32),
        Some((WINDOW, INPUT_GRID))
    );
    assert_eq!(
        compact_holder(&map, WINDOW, WINDOW + 16, WINDOW + INPUT_GRID + 1),
        Some((0, 2 * WINDOW))
    );
    assert_eq!(
        compact_holder(&map, WINDOW, WINDOW + 16, 2 * WINDOW + 1),
        None
    );
}
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() && !cover_reuse_on() && !compact_input_windows() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn native_owned_copy(
    owner: usize,
    start: u64,
    address: u64,
    len: u64,
) -> Option<Arc<Shadow>> {
    if len == 0 || address < start {
        return None;
    }
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let entry = map.get(&(start, owner))?;
    if end > entry.end {
        return None;
    }
    let copy = entry.shadow.as_ref()?;
    let (base, size) = copy.span();
    if address < base || end > base.checked_add(size)? {
        return None;
    }
    Some(copy.clone())
}

/// Resolve an unsized root and its logical length together. The native
/// backing may enclose several resource views; its allocation end is not
/// the end of the selected logical registration.
pub(crate) fn find_root(address: u64) -> Option<(Arc<Shadow>, u64)> {
    let end = address.checked_add(1)?;
    if crate::resource::pc_native_profile::enabled() {
        let quick = quick_find();
        if quick && let Some((shadow, logical_end)) = found(address, 1) {
            return Some((shadow, logical_end.checked_sub(address)?));
        }
        {
            let map = buffers_read();
            match containing(&map, address, end) {
                Some((_, entry)) if entry.shadow.is_some() => {
                    let shadow = entry.shadow.as_ref()?;
                    if quick { remember(address, 1, registry_generation(), entry.end, shadow); }
                    return Some((shadow.clone(), entry.end - address));
                }
                Some(_) => {}
                None => {
                    drop(map);
                    let shadow = loose(address, end, true, false)?;
                    let len = shadow.left(address);
                    return Some((shadow, len));
                }
            }
        }
        let mut map = buffers();
        if let Some((key, entry)) = containing(&map, address, end) {
            let key = *key;
            let logical_end = entry.end;
            let shadow = ensure_registered(key, &mut map)?;
            if quick { remember(address, 1, registry_generation(), logical_end, &shadow); }
            return Some((shadow, logical_end - address));
        }
        drop(map);
        let shadow = loose(address, end, true, false)?;
        let len = shadow.left(address);
        return Some((shadow, len));
    }
    let shadow = find(address, 1)?;
    let len = shadow.left(address);
    Some((shadow, len))
}

/// The copy of the registered title buffer, if already made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    containing(&buffers_read(), address, end).and_then(|(_, e)| e.shadow.clone())
}

pub(super) fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let quick = quick_find();
    if quick && let Some((shadow, _)) = found(address, len) {
        return Some(shadow);
    }
    let end = address.checked_add(len.max(1))?;
    {
        let map = buffers_read();
        match containing(&map, address, end) {
            // The copy is made already (nearly always).
            Some((
                _,
                Entry {
                    shadow: Some(shadow),
                    end: logical_end,
                    ..
                },
            )) => {
                if quick {
                    // (Nobody changes the map while this lock is held.)
                    remember(address, len, registry_generation(), *logical_end, shadow);
                }
                return Some(shadow.clone());
            }
            Some(_) => {}
            None => {
                drop(map);
                return loose(address, end, len <= 1, any);
            }
        }
    }
    let mut map = buffers();
    let key = containing(&map, address, end).map(|(k, _)| *k);
    let Some(key) = key else {
        drop(map);
        return loose(address, end, len <= 1, any);
    };
    ensure_registered(key, &mut map)
}

/// Resolve a live registered owner, not whichever allocation happens to
/// overlap its CPU address. No loose-window fallback on a failed allocation.
pub(crate) fn find_registered(owner: usize, base: u64, len: u64) -> Option<Arc<Shadow>> {
    if len == 0 {
        return None;
    }
    let end = base.checked_add(len)?;
    let key = (base, owner);
    {
        let map = buffers_read();
        let entry = map.get(&key)?;
        if end > entry.end {
            return None;
        }
        if let Some(shadow) = &entry.shadow {
            return Some(shadow.clone());
        }
    }
    let mut map = buffers();
    if end > map.get(&key)?.end {
        return None;
    }
    ensure_registered(key, &mut map)
}

fn ensure_registered(key: (u64, usize), map: &mut BTreeMap<(u64, usize), Entry>) -> Option<Arc<Shadow>> {
    let current = map.get(&key)?;
    if let Some(shadow) = &current.shadow { return Some(shadow.clone()); }
    if crate::resource::pc_native_profile::unified_memory() == Some(false) {
        let (parent, existing) = placed_parent(map, key.0, current).unwrap_or((key, None));
        let owner = map.get(&parent)?;
        let end = owner.end;
        let len = end.checked_sub(parent.0)?;
        let size = len.checked_next_multiple_of(1 << 16)?;
        // Preserve the logical bounds of each registration. Only publish
        // this backing for proven subviews of the same retained heap.
        let peers: Vec<_> = if owner.placement.is_some() {
            map.range((parent.0, 0)..(end, 0))
                .filter(|(k, other)| placed_contains(parent.0, owner, k.0, other))
                .filter(|(_, other)| other.shadow.as_ref().is_none_or(|s|
                    existing.as_ref().is_some_and(|e| Arc::ptr_eq(s, e))))
                .map(|(k, _)| *k).collect()
        } else { vec![key] };
        if !peers.contains(&key) { return None; }
        let shadow = match existing {
            Some(shadow) => shadow,
            None => {
                let shadow = native_local_shadow(parent.0, len, size, false, None)?;
                publish_address_copy(&shadow);
                shadow
            }
        };
        for k in peers {
            let entry = map.get_mut(&k)?;
            entry.shadow = Some(shadow.clone());
            crate::memory::note_registry_change(k.0, entry.end);
        }
        return Some(shadow);
    }
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        let size = len.checked_next_multiple_of(1 << 16)?;
        // In place, if asked for and the memory can be opened
        // (`crate::inplace::place_for`): the buffer is the title's own
        // memory. Not the big ones `cards` puts in the card's memory: those
        // are read too often to stay in the PC's.
        let big = cards() && (size >= card_limits().0 || card_all());
        if !big && let Some(placed) = crate::inplace::place_for(key.0, len, false) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            crate::memory::note_registry_change(key.0, entry.end);
            return entry.shadow.clone();
        }
        let (buffer, data) = host()?.shared_buffer(size)?;
        crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
        // A big one, with `cards`: shaders get a buffer in the card's own
        // memory, and the one just made is the CPU's side.
        let (buffer, card) = match card_for(size) {
            Some(on_card) => {
                crate::host::name(&on_card, || {
                    format!("title buffer {:#x}+{len:#x} on the card", key.0)
                });
                tracing::info!(
                    start = format_args!("{:#x}", key.0),
                    len,
                    "a buffer's host copy is in the card's memory"
                );
                let card = Card {
                    source: CardSource::Legacy(buffer),
                    before: Default::default(),
                    ordered_copy_proven: Default::default(),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                    touched: Default::default(),
                    address_local: None,
                    address_shared: 0,
                    size,
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
        shadow.card = card;
        let shadow = Arc::new(shadow);
        if shadow.card.is_some() {
            CARDED
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(Arc::downgrade(&shadow));
        }
        entry.shadow = Some(shadow);
        crate::memory::note_registry_change(key.0, entry.end);
    }
    entry.shadow.clone()
}
