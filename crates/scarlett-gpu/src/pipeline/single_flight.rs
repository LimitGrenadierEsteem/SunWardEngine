//! In-flight-only deduplication. No permanent ownership of GPU objects.
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

const SHARDS: usize = 16;
fn shard_index<K: Hash>(key: &K) -> usize {
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    key.hash(&mut hash);
    hash.finish() as usize % SHARDS
}
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub(super) struct SingleFlight<K, V> {
    entries: [Mutex<HashMap<K, Arc<OnceLock<V>>>>; SHARDS],
    joined: AtomicU64,
    leaders: AtomicU64,
}

impl<K: Eq + Hash + Copy, V: Clone> SingleFlight<K, V> {
    pub(super) fn new() -> Self {
        Self {
            entries: std::array::from_fn(|_| Mutex::new(HashMap::new())),
            joined: AtomicU64::new(0),
            leaders: AtomicU64::new(0),
        }
    }
    pub(super) fn run(&self, key: K, create: impl FnOnce() -> V) -> V {
        let shard = shard_index(&key);
        let cell = {
            let _registry =
                crate::slow_profile::scope("pipeline_flight", "registry_acquire", 0, "none");
            let mut entries = self.entries[shard]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            match entries.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    self.joined.fetch_add(1, Ordering::Relaxed);
                    Arc::clone(e.get())
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    Arc::clone(e.insert(Arc::new(OnceLock::new())))
                }
            }
        };
        let lease = Lease {
            owner: self,
            key,
            shard,
            cell: Some(cell),
        };
        let _profile = crate::slow_profile::scope("pipeline_flight", "resolve", 0, "none");
        let cell = lease.cell.as_ref().expect("live lease");
        if let Some(value) = cell.get() {
            return value.clone();
        }
        let began = std::time::Instant::now();
        let mut leader = false;
        let value = cell
            .get_or_init(|| {
                leader = true;
                self.leaders.fetch_add(1, Ordering::Relaxed);
                let _profile =
                    crate::slow_profile::scope("pipeline_flight", "leader_create", 0, "none");
                create()
            })
            .clone();
        if !leader {
            crate::slow_profile::record(
                "pipeline_flight",
                "follower_wait",
                began.elapsed(),
                0,
                "none",
            );
        }
        value
    }
    pub(super) fn stats(&self) -> (u64, u64) {
        (
            self.leaders.load(Ordering::Relaxed),
            self.joined.load(Ordering::Relaxed),
        )
    }
}
struct Lease<'a, K: Eq + Hash + Copy, V> {
    owner: &'a SingleFlight<K, V>,
    key: K,
    shard: usize,
    cell: Option<Arc<OnceLock<V>>>,
}
impl<K: Eq + Hash + Copy, V> Drop for Lease<'_, K, V> {
    fn drop(&mut self) {
        let mut entries = self.owner.entries[self.shard]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Each lease owns one Arc. Release it while still under the registry
        // lock, so concurrent destructors cannot both leave a stale entry.
        let cell = self.cell.take().expect("live lease");
        if Arc::strong_count(&cell) == 2 {
            entries.remove(&self.key);
            // The final value may release a GPU object; do so outside the lock.
            drop(entries);
        }
        drop(cell);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn concurrent_equal_keys_create_once_and_retire() {
        let flight = SingleFlight::<u32, u32>::new();
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|s| {
            let f = &flight;
            let b = &start;
            // Keep the leader in flight until every waiter has registered.
            for _ in 0..8 {
                s.spawn(move || {
                    b.wait();
                    assert_eq!(
                        f.run(7, || {
                            let deadline =
                                std::time::Instant::now() + std::time::Duration::from_secs(5);
                            while f.stats().1 < 7 {
                                assert!(std::time::Instant::now() < deadline);
                                std::thread::yield_now();
                            }
                            123
                        }),
                        123
                    );
                });
            }
        });
        assert_eq!(flight.stats(), (1, 7));
        assert!(
            flight
                .entries
                .iter()
                .all(|shard| shard.lock().unwrap().is_empty())
        );
        assert_eq!(flight.run(7, || 456), 456);
    }
    #[test]
    fn failures_are_not_cached_and_unwind_retires() {
        let flight = SingleFlight::<u32, Result<u32, u32>>::new();
        assert_eq!(flight.run(1, || Err(9)), Err(9));
        assert_eq!(flight.run(1, || Ok(7)), Ok(7));
        let _ = std::panic::catch_unwind(|| flight.run(2, || panic!("injected")));
        assert!(
            flight
                .entries
                .iter()
                .all(|shard| shard.lock().unwrap().is_empty())
        );
        assert_eq!(flight.run(2, || Ok(8)), Ok(8));
    }
    #[test]
    fn different_registry_shards_progress_independently() {
        let f = SingleFlight::<u32, u32>::new();
        let first = 0u32;
        let other = (1..1024)
            .find(|key| shard_index(key) != shard_index(&first))
            .unwrap();
        std::thread::scope(|s| {
            let held = f.entries[shard_index(&first)].lock().unwrap();
            let (send, receive) = std::sync::mpsc::channel();
            let flight = &f;
            let worker = s.spawn(move || {
                send.send(flight.run(other, || 9)).unwrap();
            });
            let result = receive.recv_timeout(std::time::Duration::from_secs(2));
            drop(held);
            worker.join().unwrap();
            assert_eq!(result.unwrap(), 9);
        });
    }

    #[test]
    fn different_keys_do_not_serialize_creation() {
        let flight = SingleFlight::<u32, u32>::new();
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|s| {
            for k in [1, 2] {
                let f = &flight;
                let b = &barrier;
                s.spawn(move || {
                    assert_eq!(
                        f.run(k, || {
                            b.wait();
                            k
                        }),
                        k
                    )
                });
            }
        });
        assert_eq!(flight.stats(), (2, 0));
    }
}
