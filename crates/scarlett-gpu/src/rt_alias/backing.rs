//! Private physical RT backing identity, independent of COM pointer reuse.
use super::registry::Error;
use std::{
    collections::BTreeMap,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
};
static LIVE: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());
static NEXT: AtomicU64 = AtomicU64::new(1);
pub(super) struct Backing {
    id: u64,
    bytes: u64,
}
impl Backing {
    pub fn new(bytes: u64) -> Result<Self, Error> {
        if bytes == 0 {
            return Err(Error::Invalid);
        }
        let id = NEXT
            .fetch_update(Relaxed, Relaxed, |v| v.checked_add(1))
            .map_err(|_| Error::Overflow)?;
        LIVE.lock().map_err(|_| Error::Poisoned)?.insert(id, bytes);
        Ok(Self { id, bytes })
    }
    pub fn identity(&self) -> (u64, u64) {
        (self.id, self.bytes)
    }
}
impl Drop for Backing {
    fn drop(&mut self) {
        if let Ok(mut live) = LIVE.lock() {
            live.remove(&self.id);
        }
    }
}
#[cfg(feature = "diagnostics")]
pub(super) fn report() {
    let Ok(live) = LIVE.try_lock() else {
        return;
    };
    tracing::info!(
        count = live.len(),
        bytes = live.values().fold(0u64, |sum, b| sum.saturating_add(*b)),
        "private backing identity registry (allocated, not resident bytes)"
    );
}
#[cfg(test)]
pub(super) fn contains(id: u64) -> bool {
    LIVE.lock().unwrap().contains_key(&id)
}
