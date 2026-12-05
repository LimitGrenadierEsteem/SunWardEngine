//! loose windows.
use super::*;

/// Copies of title memory outside buffers, by (start, length).
pub(super) static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> =
    std::sync::RwLock::new(BTreeMap::new());

// Monotonic upper bound on the extent of every published loose window.
// Publication is serialized by LOOSE's write lock; all readers of the
// bound hold that same map lock. Oversized windows must not be missed by
// address reuse or remapping/retirement.
static MAX_LOOSE_SPAN: AtomicU64 = AtomicU64::new(WINDOW);

pub(super) fn max_loose_span() -> u64 {
    MAX_LOOSE_SPAN.load(Ordering::Relaxed)
}

fn publish_window(
    map: &mut BTreeMap<(u64, u64), Arc<Shadow>>,
    start: u64,
    len: u64,
    shadow: &Arc<Shadow>,
) {
    MAX_LOOSE_SPAN.fetch_max(len, Ordering::Relaxed);
    map.insert((start, len), shadow.clone());
}

pub(super) fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    // All subsequent grid sizes divide WINDOW. Reject rounding overflow before lookup.
    end.checked_next_multiple_of(WINDOW)?;
    let (cell, _) = window_of(address, end, WINDOW);
    let normal_grid = if unsized_ask { WINDOW } else { window() };
    let normal = window_of(address, end, normal_grid);
    let compact = any && !unsized_ask && compact_input_windows();
    let named = if compact {
        compact_window(address, end, normal_grid)?
    } else {
        normal
    };
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        // (Read first: the lines are shared by all recording threads.)
        let now = crate::host::moment();
        if shadow.used.load(Ordering::Relaxed) != now {
            shadow.used.store(now, Ordering::Relaxed);
        }
        if shadow.asked[0].load(Ordering::Relaxed) > address {
            shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        }
        if shadow.asked[1].load(Ordering::Relaxed) < end {
            shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        }
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    // The window that serves the ask, by what `map` holds (the same choice
    // under the shared lock and under the writer's).
    let pick = |map: &BTreeMap<(u64, u64), Arc<Shadow>>| {
        if compact {
            compact_holder(map, cell, address, end).unwrap_or(named)
        } else if unsized_ask && tails() {
            let there = map
                .range((cell, 0)..=(address, u64::MAX))
                .map(|(key, _)| *key);
            longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
        } else if any && fine() && !unsized_ask {
            let there = map
                .range((cell, 0)..=(address, u64::MAX))
                .map(|(key, _)| *key);
            holder(there, address, end).unwrap_or(named)
        } else {
            named
        }
    };
    // The window is there already (nearly always): readers share the lock.
    // With tails or a finer grid this was the writer's lock for every ask,
    // and the recording threads took turns at it (timeline run 2026-11-26
    // 21:5x: 107 ms of waits a recording at this lock, inside the indirect
    // draws' preparing, the slowest frames 70-180 ms).
    {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(shadow) = map.get(&pick(&map)) {
            if compact {
                COMPACT_INPUT_STATS[0].fetch_add(1, Ordering::Relaxed);
            }
            note(shadow);
            return Some(shadow.clone());
        }
        if any
            && !unsized_ask
            && cover_reuse_on()
            && let Some(key) = older_holder(&map, cell, address, end)
            && let Some(shadow) = map.get(&key)
        {
            note(shadow);
            COVER_REUSED[0].fetch_add(1, Ordering::Relaxed);
            // Requested logical window, not a measurement of released RAM.
            COVER_REUSED[1].fetch_add(named.1, Ordering::Relaxed);
            return Some(shadow.clone());
        }
    }
    let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    let (start, len) = if compact {
        compact_holder(&map, cell, address, end).unwrap_or(named)
    } else if unsized_ask && tails() {
        let there = map
            .range((cell, 0)..=(address, u64::MAX))
            .map(|(key, _)| *key);
        longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
    } else if any && fine() && !unsized_ask {
        // The windows that begin in the ask's cell at or below the ask (one
        // that begins in a cell below and reaches this far is passed over:
        // the ask then makes its own).
        let there = map
            .range((cell, 0)..=(address, u64::MAX))
            .map(|(key, _)| *key);
        holder(there, address, end).unwrap_or(named)
    } else {
        named
    };
    if let Some(shadow) = map.get(&(start, len)) {
        if compact {
            COMPACT_INPUT_STATS[0].fetch_add(1, Ordering::Relaxed);
        }
        note(shadow);
        return Some(shadow.clone());
    }
    if any
        && !unsized_ask
        && cover_reuse_on()
        && let Some(key) = older_holder(&map, cell, address, end)
        && let Some(shadow) = map.get(&key)
    {
        // find_any binds the returned copy and refreshes that same copy
        // before use. No alias key or extra ownership is inserted.
        note(shadow);
        COVER_REUSED[0].fetch_add(1, Ordering::Relaxed);
        COVER_REUSED[1].fetch_add(len, Ordering::Relaxed);
        return Some(shadow.clone());
    }
    if compact {
        COMPACT_INPUT_STATS[1].fetch_add(1, Ordering::Relaxed);
        COMPACT_INPUT_STATS[2].fetch_add(normal.1, Ordering::Relaxed);
        COMPACT_INPUT_STATS[3].fetch_add(len, Ordering::Relaxed);
    }
    if crate::resource::pc_native_profile::unified_memory() == Some(false)
        && let Some(shadow) = native_local_window_shadow(start, len, len)
    {
        publish_address_copy(&shadow);
        note(&shadow);
        publish_window(&mut map, start, len, &shadow);
        return Some(shadow);
    }
    // Local DEFAULT mirrors are intentionally bounded. When the sampled
    // VRAM budget or the window cap is exhausted, continue below through
    // GPU_UPLOAD/shared-memory fallback instead of failing world streaming.

    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy.
    if let Some(placed) = crate::inplace::place_for(start, len, true) {
        let shadow = Arc::new(Shadow::placed(placed, start, len, true));
        note(&shadow);
        publish_window(&mut map, start, len, &shadow);
        return Some(shadow);
    }
    // One buffer in the card's memory, filled by the CPU through the bus.
    if let Some((buffer, data)) = window_mapped_for(len) {
        crate::host::name(&buffer, || {
            format!("title memory {start:#x}+{len:#x} mapped on the card")
        });
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.mapped = true;
        let shadow = Arc::new(shadow);
        note(&shadow);
        publish_window(&mut map, start, len, &shadow);
        return Some(shadow);
    }
    let Some((buffer, data)) = host()?.shared_buffer(len) else {
        if compact {
            COMPACT_INPUT_STATS[4].fetch_add(1, Ordering::Relaxed);
        }
        return None;
    };
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the one just made is the CPU's side.
    let (buffer, card) = match window_card_for(len) {
        Some(on_card) => {
            crate::host::name(&on_card, || {
                format!("title memory {start:#x}+{len:#x} on the card")
            });
            let card = Card {
                source: CardSource::Legacy(buffer),
                before: Default::default(),
                ordered_copy_proven: Default::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                address_local: None,
                address_shared: 0,
                size: len,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        CARDED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::downgrade(&shadow));
    }
    note(&shadow);
    publish_window(&mut map, start, len, &shadow);
    Some(shadow)
}
