//! Lifetime accounting for the COM allocation registry. Logical/requested
//! bytes, not WDDM physical residency. No change to allocation admission.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_ALLOCATION_LIFETIME").is_some_and(|v| v == "1"))
}
pub(super) fn now_ms() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}
pub(super) const BINS: usize = 8;
pub(super) fn age_bin(ms: u64) -> usize {
    match ms {
        0..=15 => 0,
        16..=63 => 1,
        64..=255 => 2,
        256..=999 => 3,
        1000..=4999 => 4,
        5000..=29999 => 5,
        30000..=119999 => 6,
        _ => 7,
    }
}
pub(super) struct Stats {
    pub allocated: AtomicU64,
    pub released: AtomicU64,
    pub live: AtomicU64,
    pub peak: AtomicU64,
    pub created: AtomicU64,
    pub destroyed: AtomicU64,
    pub rollback: AtomicU64,
    pub max_age_ms: AtomicU64,
    pub age: [AtomicU64; BINS],
}
impl Stats {
    pub const fn new() -> Self {
        Self {
            allocated: AtomicU64::new(0),
            released: AtomicU64::new(0),
            live: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            created: AtomicU64::new(0),
            destroyed: AtomicU64::new(0),
            rollback: AtomicU64::new(0),
            max_age_ms: AtomicU64::new(0),
            age: [const { AtomicU64::new(0) }; BINS],
        }
    }
    pub fn commit(&self, bytes: u64) {
        self.created.fetch_add(1, Relaxed);
        self.allocated.fetch_add(bytes, Relaxed);
        let live = self.live.fetch_add(bytes, Relaxed).saturating_add(bytes);
        self.peak.fetch_max(live, Relaxed);
    }
    pub fn release(&self, bytes: u64, age_ms: u64) {
        self.destroyed.fetch_add(1, Relaxed);
        self.released.fetch_add(bytes, Relaxed);
        self.live.fetch_sub(bytes, Relaxed);
        self.max_age_ms.fetch_max(age_ms, Relaxed);
        self.age[age_bin(age_ms)].fetch_add(1, Relaxed);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lifetime_bytes_and_peak_survive_overlapping_resources() {
        let s = Stats::new();
        s.commit(64);
        s.commit(128);
        s.release(64, 20);
        s.commit(32);
        s.release(128, 30000);
        assert_eq!(s.live.load(Relaxed), 32);
        assert_eq!(s.peak.load(Relaxed), 192);
        assert_eq!(s.allocated.load(Relaxed), 224);
        assert_eq!(s.released.load(Relaxed), 192);
        assert_eq!(s.created.load(Relaxed), 3);
        assert_eq!(s.destroyed.load(Relaxed), 2);
        assert_eq!(s.age[1].load(Relaxed), 1);
        assert_eq!(s.age[6].load(Relaxed), 1);
    }
}
