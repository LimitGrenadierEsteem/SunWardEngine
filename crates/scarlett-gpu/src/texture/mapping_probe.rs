//! Bounded speculative mapping queries. Results are advisory, not memory leases.
use std::sync::{
    Mutex, OnceLock,
    mpsc::{self, SyncSender},
};
use std::time::{Duration, Instant};

type Epoch = (u64, u64);
const SLOTS: usize = 512;
const QUEUE: usize = 64;
const TTL: Duration = Duration::from_millis(100);
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Key {
    at: usize,
    len: usize,
    epoch: Epoch,
}
#[derive(Clone, Copy)]
enum State {
    Pending,
    Ready(u64, Instant),
}
#[derive(Clone, Copy)]
struct Entry {
    key: Key,
    state: State,
}
struct Cache([Option<Entry>; SLOTS]);
impl Cache {
    const fn new() -> Self {
        Self([None; SLOTS])
    }
    fn index(k: Key) -> usize {
        let h = (k.at as u64 ^ (k.len as u64).rotate_left(21)).wrapping_mul(0x9e3779b97f4a7c15);
        (h >> 55) as usize
    }
    fn get(&self, k: Key, now: Instant) -> Option<State> {
        let e = self.0[Self::index(k)]?;
        if e.key != k {
            return None;
        }
        match e.state {
            State::Ready(_, expires) if now >= expires => None,
            other => Some(other),
        }
    }
    fn set(&mut self, k: Key, state: State) {
        self.0[Self::index(k)] = Some(Entry { key: k, state });
    }
    fn finish(&mut self, k: Key, result: Option<u64>, now: Instant) {
        let i = Self::index(k);
        if self.0[i].is_some_and(|e| e.key == k && matches!(e.state, State::Pending)) {
            self.0[i] = result.map(|n| Entry {
                key: k,
                state: State::Ready(n, now + TTL),
            });
        }
    }
}
static CACHE: Mutex<Cache> = Mutex::new(Cache::new());
static WORKER: OnceLock<Option<SyncSender<Key>>> = OnceLock::new();
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
static COUNTERS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static PRESSURE_BACKOFF: AtomicBool = AtomicBool::new(false);

// Cached headroom only: never query the OS from the admission path.
fn next_backoff(was: bool, headroom: Option<u64>) -> bool {
    const MIB: u64 = 1 << 20;
    match headroom {
        Some(n) if was => n < 1536 * MIB,
        Some(n) => n <= 1024 * MIB,
        None => was,
    }
}
fn under_pressure() -> bool {
    let next = next_backoff(PRESSURE_BACKOFF.load(Relaxed), crate::residency::headroom());
    PRESSURE_BACKOFF.store(next, Relaxed);
    next
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_ASYNC_PROBE").is_some_and(|v| v == "1"))
}
fn worker() -> Option<&'static SyncSender<Key>> {
    WORKER
        .get_or_init(|| {
            let (tx, rx) = mpsc::sync_channel::<Key>(QUEUE);
            std::thread::Builder::new()
                .name("Sunward mapping probe".into())
                .spawn(move || {
                    while let Ok(k) = rx.recv() {
                        let started = Instant::now();
                        let result =
                            if k.epoch == crate::watch::mapping_generation() && !under_pressure() {
                                let bytes = super::mapped_bytes(k.at as *const u8, k.len);
                                (k.epoch == crate::watch::mapping_generation()).then_some(bytes)
                            } else {
                                None
                            };
                        COUNTERS[5].fetch_add(1, Relaxed);
                        COUNTERS[6].fetch_max(started.elapsed().as_micros() as u64, Relaxed);
                        CACHE.lock().unwrap_or_else(|e| e.into_inner()).finish(
                            k,
                            result,
                            Instant::now(),
                        );
                    }
                })
                .ok()?;
            Some(tx)
        })
        .as_ref()
}
/// Some means a positive advisory byte count, None means defer. In particular,
/// an unknown or zero background result must not remove the existing descriptor.
pub(crate) fn lookup(at: usize, len: usize) -> Option<u64> {
    if len == 0 || at.checked_add(len).is_none() {
        return None;
    }
    let epoch = crate::watch::mapping_generation();
    if epoch.0 % 2 != 0 {
        COUNTERS[1].fetch_add(1, Relaxed);
        return None;
    }
    match crate::inplace::try_shown_bytes(at, len) {
        Ok(Some(n)) if epoch == crate::watch::mapping_generation() => {
            COUNTERS[0].fetch_add(1, Relaxed);
            return Some(n);
        }
        Ok(None) => {}
        _ => {
            COUNTERS[1].fetch_add(1, Relaxed);
            return None;
        }
    }
    let k = Key { at, len, epoch };
    let Ok(mut cache) = CACHE.try_lock() else {
        COUNTERS[1].fetch_add(1, Relaxed);
        return None;
    };
    match cache.get(k, Instant::now()) {
        Some(State::Ready(n, _)) => {
            COUNTERS[2].fetch_add(1, Relaxed);
            return (n > 0 && epoch == crate::watch::mapping_generation()).then_some(n);
        }
        Some(State::Pending) => {
            COUNTERS[3].fetch_add(1, Relaxed);
            return None;
        }
        None => {}
    }
    if under_pressure() {
        COUNTERS[7].fetch_add(1, Relaxed);
        return None;
    }
    if worker().is_some_and(|tx| tx.try_send(k).is_ok()) {
        cache.set(k, State::Pending);
        COUNTERS[4].fetch_add(1, Relaxed);
    } else {
        COUNTERS[1].fetch_add(1, Relaxed);
    }
    None
}
pub(crate) fn stats() -> [u64; 8] {
    COUNTERS.each_ref().map(|n| n.swap(0, Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn memory_pressure_has_hysteresis() {
        let mib = 1u64 << 20;
        assert!(next_backoff(false, Some(1024 * mib)));
        assert!(!next_backoff(false, Some(1200 * mib)));
        assert!(next_backoff(true, Some(1200 * mib)));
        assert!(!next_backoff(true, Some(1536 * mib)));
        assert!(next_backoff(true, None));
    }
    #[test]
    fn epoch_and_expiry_prevent_stale_admission() {
        let mut c = Cache::new();
        let now = Instant::now();
        let k = Key {
            at: 4096,
            len: 8192,
            epoch: (2, 1),
        };
        c.set(k, State::Pending);
        c.finish(k, Some(4096), now);
        assert!(matches!(c.get(k, now), Some(State::Ready(4096, _))));
        assert!(c.get(Key { epoch: (4, 1), ..k }, now).is_none());
        assert!(c.get(Key { epoch: (2, 2), ..k }, now).is_none());
        assert!(c.get(k, now + TTL).is_none());
    }
    #[test]
    fn completion_does_not_replace_new_generation() {
        let mut c = Cache::new();
        let now = Instant::now();
        let k = Key {
            at: 4096,
            len: 8192,
            epoch: (2, 1),
        };
        let next = Key { epoch: (4, 1), ..k };
        c.set(k, State::Pending);
        c.set(next, State::Pending);
        c.finish(k, Some(8192), now);
        assert!(matches!(c.get(next, now), Some(State::Pending)));
        c.finish(next, None, now);
        assert!(c.get(next, now).is_none());
    }
}
