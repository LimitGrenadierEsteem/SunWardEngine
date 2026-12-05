//! Recording-local parallel scratch reservations.
use super::*;
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize};

#[repr(align(64))]
struct Cursor(AtomicU64);

struct Entry {
    chunk: Chunk,
    size: u64,
    used: Cursor,
}

impl Entry {
    // Serialized reference mode: the state mutex excludes other reservations.
    fn reserve_serial(&self, len: u64) -> Option<u64> {
        let at = self.used.0.load(Ordering::Relaxed);
        let end = at.checked_add(len)?;
        if end > self.size {
            return None;
        }
        self.used.0.store(end, Ordering::Relaxed);
        Some(at)
    }

    // Reserve up to wanted bytes, accepting a shorter aligned tail if it fits minimum.
    fn reserve(
        &self,
        minimum: u64,
        wanted: u64,
        profile: crate::prep_profile::Counters,
    ) -> Option<(u64, u64)> {
        use crate::prep_profile::Counter as PC;
        let mut at = self.used.0.load(Ordering::Relaxed);
        loop {
            let len = wanted.min(self.size.checked_sub(at)?);
            if len < minimum {
                return None;
            }
            let end = at.checked_add(len)?;
            match self
                .used
                .0
                .compare_exchange_weak(at, end, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return Some((at, len)),
                Err(actual) => {
                    profile.add(PC::ScratchCasRetries, 1);
                    at = actual;
                }
            }
        }
    }
}

#[derive(Default)]
struct State {
    // One strong Arc per entry; published pointers remain stable as the vector grows.
    chunks: Vec<Arc<Entry>>,
    current: usize,
}

impl State {
    fn release(&mut self) {
        give_chunks(
            std::mem::take(&mut self.chunks)
                .into_iter()
                .map(|entry| {
                    let Entry { chunk, size, .. } = Arc::try_unwrap(entry)
                        .ok()
                        .expect("unique recording ownership");
                    (chunk, size)
                })
                .collect(),
        );
        self.current = 0;
    }
}
impl Drop for State {
    fn drop(&mut self) {
        self.release();
    }
}

const RESETTING: usize = 1 << (usize::BITS - 1);
const TLS_MIN: u64 = 16 << 10;
const TLS_MAX: u64 = 64 << 10;
const TLS_REQUEST_MAX: u64 = 4 << 10;
const TLS_COMPACT_MIN: u64 = 4 << 10;
const TLS_COMPACT_MAX: u64 = 16 << 10;

// Process-unique recording identities, not addresses or per-arena counters.
// Refuse wraparound rather than ever revalidate an obsolete TLS pointer.
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);
fn next_generation() -> u64 {
    NEXT_GENERATION
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
        .expect("scratch generation exhausted")
}

#[derive(Clone, Copy)]
struct LocalRange {
    generation: u64,
    entry: *const Entry,
    start: u64,
    next: u64,
    end: u64,
    target: u64,
}

thread_local! {
    static LOCAL: Cell<Option<LocalRange>> = const { Cell::new(None) };
}

fn tls_scratch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TLS_SCRATCH").is_some_and(|v| v == "1"))
}

fn compact_scratch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TLS_SCRATCH_COMPACT").is_some_and(|v| v == "1"))
}

// Experimental physical chunk size; keep the existing 4 MiB by default.
// Large requests still receive a chunk large enough to hold them.
fn configured_chunk_size() -> u64 {
    static SIZE: OnceLock<u64> = OnceLock::new();
    *SIZE.get_or_init(|| {
        std::env::var("SCARLETT_TLS_SCRATCH_CHUNK_KIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|v| matches!(v, 256 | 512 | 1024 | 2048 | 4096))
            .map_or(SCRATCH_CHUNK, |v| v << 10)
    })
}

/// Reset requires the existing recording/fence lifecycle. The reader gate
/// protects the metadata only, not subsequent writes through returned pointers.
pub(super) struct ScratchArena {
    state: Mutex<State>,
    active: AtomicPtr<Entry>,
    generation: AtomicU64,
    readers: AtomicUsize,
}

impl Default for ScratchArena {
    fn default() -> Self {
        Self {
            state: Mutex::default(),
            active: AtomicPtr::default(),
            generation: AtomicU64::new(next_generation()),
            readers: AtomicUsize::new(0),
        }
    }
}

struct Reader<'a>(&'a ScratchArena);
impl Drop for Reader<'_> {
    fn drop(&mut self) {
        self.0.readers.fetch_sub(1, Ordering::Release);
    }
}
struct Reset<'a>(&'a ScratchArena);
impl Drop for Reset<'_> {
    fn drop(&mut self) {
        self.0.readers.store(0, Ordering::Release);
    }
}

fn parallel_scratch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Opt in until hardware A/B and fence/replay acceptance.
    *ON.get_or_init(|| std::env::var_os("SCARLETT_PARALLEL_SCRATCH").is_some_and(|v| v == "1"))
}

impl ScratchArena {
    fn enter(&self) -> Option<Reader<'_>> {
        let mut state = self.readers.load(Ordering::Acquire);
        loop {
            if state >= RESETTING - 1 {
                return None;
            }
            match self.readers.compare_exchange_weak(
                state,
                state + 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(Reader(self)),
                Err(actual) => state = actual,
            }
        }
    }

    pub(super) fn reserve<T>(
        &self,
        len: u64,
        profile: crate::prep_profile::Counters,
        finish: impl FnOnce(&ID3D12Resource, u64, u64, *mut u8) -> T,
    ) -> Option<T> {
        use crate::prep_profile::Counter as PC;
        if len == 0 || len > SCRATCH_CHUNK || len % 256 != 0 {
            return None;
        }
        let parallel = parallel_scratch();
        let _reader = if parallel { Some(self.enter()?) } else { None };
        let complete = |entry: &Entry, at| {
            let c = &entry.chunk;
            finish(&c.buffer, c.gpu, at, (c.data + at as usize) as *mut u8)
        };

        if parallel && tls_scratch() && len <= TLS_REQUEST_MAX {
            // Gate is held before loading the generation and through the
            // callback. TLS holds no strong resource reference. A stale
            // pointer is never dereferenced, even if an arena address recurs.
            let generation = self.generation.load(Ordering::Relaxed);
            let compact = compact_scratch();
            let min = if compact { TLS_COMPACT_MIN } else { TLS_MIN };
            let max = if compact { TLS_COMPACT_MAX } else { TLS_MAX };
            let mut target = min;
            let cached = LOCAL.try_with(|cell| {
                let mut local = cell.get()?;
                if local.generation != generation {
                    profile.add(PC::ScratchTlsGenerationMisses, 1);
                } else if local.end - local.next >= len {
                    let at = local.next;
                    local.next += len;
                    cell.set(Some(local));
                    return Some((local.entry, at));
                } else {
                    // Grow only after substantial use of a full reservation.
                    // A partial tail at the end of a chunk is not demand evidence.
                    let full = local.end - local.start >= local.target;
                    let utilized = local.next - local.start >= local.target * 3 / 4;
                    target = if !compact || (full && utilized) {
                        (local.target * 2).min(max)
                    } else {
                        local.target.max(min).min(max)
                    };
                }
                let tail = local.end - local.next;
                // Only dereference metadata of the current generation under
                // the reader gate. Never reclaim a stale generation's tail.
                let reclaimed = compact && tail != 0 && local.generation == generation
                    && self.active.load(Ordering::Acquire).cast_const() == local.entry
                    // SAFETY: matching generation is protected by the gate.
                    && unsafe { &*local.entry }.used.0.compare_exchange(
                        local.end, local.next, Ordering::Relaxed, Ordering::Relaxed).is_ok();
                if reclaimed {
                    profile.add(PC::ScratchTlsTailReclaimedBytes, tail);
                } else {
                    if compact && tail != 0 && local.generation == generation {
                        profile.add(PC::ScratchTlsTailReclaimMisses, 1);
                    }
                    profile.add(PC::ScratchTlsDiscardedBytes, tail);
                }
                cell.set(None);
                None
            });
            if let Ok(Some((ptr, at))) = cached {
                profile.add(PC::ScratchTlsHits, 1);
                profile.add(PC::ScratchTlsServedBytes, len);
                profile.add(PC::ScratchFastPath, 1);
                profile.add(PC::ScratchReused, 1);
                // SAFETY: generation matched under the reader gate;
                // State retains this entry through the entire recording.
                return Some(complete(unsafe { &*ptr }, at));
            }
            if cached.is_ok() {
                let range =
                    self.reserve_bulk(len, target, true, profile, |entry, at, actual| {
                        (std::ptr::from_ref(entry), at, actual)
                    })?;
                let (ptr, at, actual) = range;
                let local = LocalRange {
                    generation,
                    entry: ptr,
                    start: at,
                    next: at + len,
                    end: at + actual,
                    target,
                };
                let _ = LOCAL.try_with(|cell| cell.set(Some(local)));
                profile.add(PC::ScratchTlsRefills, 1);
                if compact {
                    profile.add(PC::ScratchTlsCompactRefills, 1);
                }
                profile.add(PC::ScratchTlsReservedBytes, actual);
                profile.add(PC::ScratchTlsServedBytes, len);
                // SAFETY: reserve_bulk returned an entry owned by this
                // recording; the gate prevents its reclamation here.
                return Some(complete(unsafe { &*ptr }, at));
            }
        }
        self.reserve_bulk(len, len, parallel, profile, |entry, at, _| {
            complete(entry, at)
        })
    }

    /// Internal bulk API. Caller holds the reader gate in parallel mode.
    /// No reservation is published beyond the recording's lifetime.
    fn reserve_bulk<T>(
        &self,
        minimum: u64,
        wanted: u64,
        parallel: bool,
        profile: crate::prep_profile::Counters,
        complete: impl FnOnce(&Entry, u64, u64) -> T,
    ) -> Option<T> {
        use crate::prep_profile::{Counter as PC, Scope as PS};
        debug_assert!(minimum > 0 && minimum <= wanted && wanted <= SCRATCH_CHUNK);
        debug_assert!(minimum % 256 == 0 && wanted % 256 == 0);
        if parallel {
            let ptr = self.active.load(Ordering::Acquire);
            if !ptr.is_null() {
                // SAFETY: the published Arc remains owned by State until
                // reset closes the reader gate and waits for every reader.
                let entry = unsafe { &*ptr };
                if let Some((at, actual)) = entry.reserve(minimum, wanted, profile) {
                    profile.add(PC::ScratchFastPath, 1);
                    profile.add(PC::ScratchReused, 1);
                    return Some(complete(entry, at, actual));
                }
            }
        }

        profile.add(PC::ScratchSlowPath, 1);
        let mut state = {
            let _wait = profile.span(PS::ScratchLockWait);
            match self.state.try_lock() {
                Ok(guard) => guard,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    profile.add(PC::ScratchLockContended, 1);
                    self.state.lock().unwrap_or_else(|e| e.into_inner())
                }
            }
        };
        while state.current < state.chunks.len() {
            let entry = &state.chunks[state.current];
            let range = if parallel {
                entry.reserve(minimum, wanted, profile)
            } else {
                entry.reserve_serial(minimum).map(|at| (at, minimum))
            };
            if let Some((at, actual)) = range {
                self.active
                    .store(Arc::as_ptr(entry).cast_mut(), Ordering::Release);
                profile.add(PC::ScratchReused, 1);
                return Some(complete(entry, at, actual));
            }
            state.current += 1;
        }
        let size = if scratch_pool() && state.chunks.is_empty() && minimum <= SCRATCH_FIRST {
            SCRATCH_FIRST
        } else if parallel && tls_scratch() {
            configured_chunk_size()
                .max(minimum.next_power_of_two())
                .min(SCRATCH_CHUNK)
        } else {
            SCRATCH_CHUNK
        };
        let chunk = {
            let _acquire = profile.span(PS::ScratchChunkAcquire);
            take_chunk(host()?, size)?
        };
        profile.add(PC::ScratchChunkAcquired, 1);
        profile.add(PC::ScratchReservedBytes, size);
        let entry = Arc::new(Entry {
            chunk,
            size,
            used: Cursor(AtomicU64::new(0)),
        });
        let actual = wanted.min(size);
        let at = entry
            .reserve_serial(actual)
            .expect("new chunk fits request");
        state.chunks.push(entry);
        let entry = state.chunks.last().unwrap();
        self.active
            .store(Arc::as_ptr(entry).cast_mut(), Ordering::Release);
        Some(complete(entry, at, actual))
    }

    pub(super) fn kept(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .chunks
            .iter()
            .map(|c| c.size)
            .sum()
    }

    pub(super) fn append_resources(&self, resources: &mut Vec<ID3D12Resource>) {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        resources.extend(state.chunks.iter().map(|c| c.chunk.buffer.clone()));
    }

    pub(super) fn reset(&self) {
        let prev = self.readers.fetch_or(RESETTING, Ordering::AcqRel);
        assert_eq!(prev & RESETTING, 0, "concurrent scratch reset");
        let _reset = Reset(self);
        while self.readers.load(Ordering::Acquire) != RESETTING {
            std::thread::yield_now();
        }
        self.active.store(std::ptr::null_mut(), Ordering::Release);
        self.generation.store(next_generation(), Ordering::Relaxed);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if scratch_pool() {
            state.release();
        } else {
            for entry in &state.chunks {
                entry.used.0.store(0, Ordering::Relaxed);
            }
            state.current = 0;
        }
    }
}

// The tests use the arena independently of HostList's non-Sync COM state.
#[cfg(all(test, feature = "diagnostics"))]
mod tls_tests {
    use super::*;
    fn reserve(arena: &ScratchArena, len: u64) -> u64 {
        arena
            .reserve(len, crate::prep_profile::counters(), |_, _, at, _| at)
            .expect("scratch range")
    }

    #[test]
    #[ignore = "fresh WARP process with parallel and TLS scratch enabled"]
    fn warp_tls_generation_invalidation() {
        let _turn = crate::indirect::tests::warp_turn();
        assert!(made_host().is_none());
        assert_eq!(std::env::var("SCARLETT_D3D12_WARP").as_deref(), Ok("1"));
        assert!(parallel_scratch() && tls_scratch());
        let _host = host().expect("WARP device");
        let a = ScratchArena::default();
        let b = ScratchArena::default();
        let first = a.generation.load(Ordering::Relaxed);
        assert_ne!(first, b.generation.load(Ordering::Relaxed));
        assert_eq!(reserve(&a, 256), 0);
        assert_eq!(reserve(&a, 256), 256);
        assert_eq!(
            LOCAL.with(|c| c.get().unwrap().end - c.get().unwrap().next),
            TLS_MIN - 512
        );
        // No GPU commands or pointer writes are outstanding in this fixture.
        a.reset();
        let next = a.generation.load(Ordering::Relaxed);
        assert_ne!(first, next);
        assert_eq!(LOCAL.with(|c| c.get().unwrap().generation), first);
        assert_eq!(reserve(&a, 256), 0);
        assert_eq!(LOCAL.with(|c| c.get().unwrap().generation), next);
        assert_eq!(reserve(&b, 256), 0);
        assert_eq!(reserve(&a, 256), TLS_MIN);
        drop(a);
        let c = ScratchArena::default();
        assert_eq!(reserve(&c, 256), 0);
        assert_eq!(
            LOCAL.with(|v| v.get().unwrap().generation),
            c.generation.load(Ordering::Relaxed)
        );
        assert_eq!(reserve(&c, 8 << 10), TLS_MIN);
        assert_eq!(reserve(&c, 256), 256);
        for _ in 0..62 {
            reserve(&c, 256);
        }
        assert_eq!(reserve(&c, 256), TLS_MIN + (8 << 10));
        assert_eq!(LOCAL.with(|v| v.get().unwrap().target), TLS_MIN * 2);
    }

    #[test]
    #[ignore = "fresh D3D12 process with compact TLS scratch enabled"]
    fn compact_tls_reclaims_only_frontier() {
        let _turn = crate::indirect::tests::warp_turn();
        assert!(made_host().is_none());
        assert!(parallel_scratch() && tls_scratch() && compact_scratch());
        let _host = host().expect("D3D12 device");
        let a = ScratchArena::default();
        assert_eq!(reserve(&a, 3072), 0);
        // 1 KiB remains. A 2 KiB request cannot fit it, but no other
        // reservation follows: the compact policy may reclaim that tail.
        assert_eq!(reserve(&a, 2048), 3072);
        let local = LOCAL.with(|v| v.get().unwrap());
        assert_eq!(local.start, 3072);
        assert_eq!(local.target, 8192);
        // A non-TLS allocation advances the shared frontier.
        let after = reserve(&a, 8192);
        assert_eq!(after, local.end);
        assert_eq!(reserve(&a, 4096), 5120);
        let old = LOCAL.with(|v| v.get().unwrap());
        // Remaining 2 KiB cannot fit 4 KiB. Rewind must fail, because
        // the non-TLS allocation owns the following range.
        assert_eq!(reserve(&a, 4096), after + 8192);
        assert!(LOCAL.with(|v| v.get().unwrap().start) >= old.end);
        let generation = a.generation.load(Ordering::Relaxed);
        a.reset();
        assert_ne!(a.generation.load(Ordering::Relaxed), generation);
        assert_eq!(reserve(&a, 256), 0);
        assert_eq!(LOCAL.with(|v| v.get().unwrap().target), TLS_COMPACT_MIN);
    }

    #[test]
    #[ignore = "fresh WARP process with parallel and TLS scratch enabled"]
    fn warp_tls_persistent_worker_after_reset() {
        let _turn = crate::indirect::tests::warp_turn();
        assert!(made_host().is_none());
        assert_eq!(std::env::var("SCARLETT_D3D12_WARP").as_deref(), Ok("1"));
        assert!(parallel_scratch() && tls_scratch());
        let _host = host().expect("WARP device");
        let arena = ScratchArena::default();
        std::thread::scope(|scope| {
            let (send, commands) = std::sync::mpsc::channel::<()>();
            let (results, receive) = std::sync::mpsc::channel();
            let arena = &arena;
            let worker = scope.spawn(move || {
                while commands.recv().is_ok() {
                    let at = reserve(arena, 256);
                    let generation = LOCAL.with(|c| c.get().unwrap().generation);
                    if results.send((at, generation)).is_err() {
                        break;
                    }
                }
            });
            send.send(()).unwrap();
            let (at, first) = receive.recv().unwrap();
            assert_eq!(at, 0);
            arena.reset();
            send.send(()).unwrap();
            let (at, second) = receive.recv().unwrap();
            assert_eq!(at, 0);
            assert_ne!(first, second);
            assert_eq!(second, arena.generation.load(Ordering::Relaxed));
            drop(send);
            worker.join().unwrap();
        });
    }
}
