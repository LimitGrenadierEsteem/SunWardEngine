//! address backing.
use super::*;

pub(super) static ADDRESS_LOCAL_LIVE: AtomicU64 = AtomicU64::new(0);
pub(super) static ADDRESS_SHARED_LIVE: AtomicU64 = AtomicU64::new(0);

pub(super) fn reserve_address_bytes(counter: &AtomicU64, len: u64, limit: u64) -> bool {
    counter
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
            used.checked_add(len).filter(|&next| next <= limit)
        })
        .is_ok()
}
pub(super) struct AddressLocalReservation(u64);
impl AddressLocalReservation {
    pub(super) fn new(len: u64, limit: u64) -> Option<Self> {
        reserve_address_bytes(&ADDRESS_LOCAL_LIVE, len, limit).then(|| Self(len))
    }
}
impl Drop for AddressLocalReservation {
    fn drop(&mut self) {
        ADDRESS_LOCAL_LIVE.fetch_sub(self.0, Ordering::AcqRel);
    }
}
pub(crate) fn address_backing_bytes() -> [u64; 2] {
    [
        ADDRESS_LOCAL_LIVE.load(Ordering::Relaxed),
        ADDRESS_SHARED_LIVE.load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
#[test]
pub(super) fn address_budget_counts_successful_live_reservations_only() {
    let bytes = AtomicU64::new(0);
    assert!(reserve_address_bytes(&bytes, 64, 128));
    assert!(!reserve_address_bytes(&bytes, 80, 128));
    assert_eq!(bytes.load(Ordering::Relaxed), 64);
    assert!(!reserve_address_bytes(&bytes, u64::MAX, u64::MAX));
    bytes.fetch_sub(64, Ordering::Relaxed);
    assert!(reserve_address_bytes(&bytes, 128, 128));
    assert_eq!(bytes.load(Ordering::Relaxed), 128);
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    let shadow = by_address_unpublished(start, len)?;
    publish_address_copy(&shadow);
    Some(shadow)
}

/// The caller owns an unpublished reservation; no other thread can obtain
/// this shadow from the card registry until publication succeeds.
pub(crate) fn by_address_unpublished(start: u64, len: u64) -> Option<Arc<Shadow>> {
    if crate::resource::pc_native_profile::unified_memory() == Some(false) {
        let reservation = AddressLocalReservation::new(len, u64::MAX)?;
        let shadow = native_local_shadow(start, len, len, true, Some(reservation))?;
        shadow.changes_only.store(true, Ordering::Relaxed);
        return Some(shadow);
    }
    let host = host()?;
    if !host.card_ready() || !cards() {
        return None;
    }
    // Only legacy titles/UMA use the earlier address-copy policy.
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("SCARLETT_MEMORY_CARD_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096).saturating_mul(1 << 20)
    });
    let room = !host.unified_memory() && host.video_memory()
        .is_none_or(|[budget, used, ..]| used.saturating_add(len) < budget / 100 * 97);
    let on_card = if room {
        AddressLocalReservation::new(len, most)
            .and_then(|reservation| host.uav_buffer(len).map(|buffer| (buffer, reservation)))
    } else {
        None
    };
    let (buffer, address_local, address_shared) = match on_card {
        Some((buffer, reservation)) => (buffer, Some(reservation), 0),
        None => (host.shared_buffer(len)?.0, None, len),
    };
    // Allocate staging only after the actual shader resource has succeeded.
    let (staging, data) = host.shared_buffer(len)?;
    ADDRESS_SHARED_LIVE.fetch_add(address_shared, Ordering::Relaxed);
    crate::host::name(&staging, || {
        format!("title memory {start:#x}+{len:#x} by address, the CPU's side")
    });
    crate::host::name(&buffer, || {
        format!("title memory {start:#x}+{len:#x} by address")
    });
    // (Counted down with the windows' on the card when it goes.)
    WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        source: CardSource::Legacy(staging),
        before: Default::default(),
        ordered_copy_proven: Default::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(),
        address_local,
        address_shared,
        size: len,
    });
    Some(Arc::new(shadow))
}

pub(crate) fn publish_address_copy(shadow: &Arc<Shadow>) {
    CARDED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Arc::downgrade(shadow));
}
