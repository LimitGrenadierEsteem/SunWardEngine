//! Bounded negative hints for speculative grouped GetWriteWatch queries.
//! Never cache success, never bypass mandatory individual queries.
use std::cell::RefCell;
use std::time::{Duration, Instant};

const SLOTS: usize = 64;
const TTL: Duration = Duration::from_millis(250);
type Epoch = (u64, u64);

#[derive(Clone, Copy)]
struct Entry {
    first: usize,
    last: usize,
    epoch: Epoch,
    expires: Instant,
}

struct Cache([Option<Entry>; SLOTS]);

impl Cache {
    const fn new() -> Self {
        Self([None; SLOTS])
    }
    fn index(first: usize, last: usize) -> usize {
        let hash = (first as u64 ^ (last as u64).rotate_left(17)).wrapping_mul(0x9e3779b97f4a7c15);
        (hash >> 58) as usize
    }
    fn hit(&self, first: usize, last: usize, epoch: Epoch, now: Instant) -> bool {
        epoch.0 % 2 == 0
            && self.0[Self::index(first, last)].is_some_and(|e| {
                (e.first, e.last, e.epoch) == (first, last, epoch) && now < e.expires
            })
    }
    fn remember(&mut self, first: usize, last: usize, before: Epoch, after: Epoch, now: Instant) {
        if before == after && before.0 % 2 == 0 {
            self.0[Self::index(first, last)] = Some(Entry {
                first,
                last,
                epoch: before,
                expires: now + TTL,
            });
        }
    }
}

thread_local! {
    static CACHE: RefCell<Cache> = const { RefCell::new(Cache::new()) };
}

pub(super) fn speculative<T>(
    first: usize,
    last: usize,
    query: impl FnOnce() -> Option<T>,
) -> Option<T> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| {
        std::env::var_os("SCARLETT_WRITEWATCH_REFUSED_CACHE").is_some_and(|v| v == "1")
    }) {
        super::telemetry::opt(1);
        let result = query();
        if result.is_none() {
            super::telemetry::opt(2);
        }
        return result;
    }
    let before = super::mapping_generation();
    let now = Instant::now();
    if CACHE.with(|c| c.borrow().hit(first, last, before, now))
        && super::mapping_generation() == before
    {
        super::telemetry::opt(0);
        return None;
    }
    super::telemetry::opt(1);
    let result = query();
    if result.is_none() {
        super::telemetry::opt(2);
        let after = super::mapping_generation();
        CACHE.with(|c| {
            c.borrow_mut()
                .remember(first, last, before, after, Instant::now())
        });
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_range_epoch_and_expiry_are_required() {
        let mut c = Cache::new();
        let now = Instant::now();
        c.remember(1, 8, (2, 4), (2, 4), now);
        assert!(c.hit(1, 8, (2, 4), now));
        assert!(!c.hit(1, 9, (2, 4), now));
        assert!(!c.hit(1, 8, (4, 4), now));
        assert!(!c.hit(1, 8, (2, 5), now));
        assert!(!c.hit(1, 8, (2, 4), now + TTL));
    }
    #[test]
    fn unstable_mapping_never_creates_negative_hint() {
        let mut c = Cache::new();
        let now = Instant::now();
        c.remember(1, 8, (3, 4), (3, 4), now);
        assert!(!c.hit(1, 8, (3, 4), now));
        c.remember(1, 8, (2, 4), (2, 5), now);
        assert!(!c.hit(1, 8, (2, 5), now));
    }
}
