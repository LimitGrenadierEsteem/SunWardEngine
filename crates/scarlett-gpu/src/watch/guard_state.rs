//! guard state.
use super::*;

/// Whether a write fault opens the view that was written and leaves the
/// page's other views read-only, not clean any more
/// (`SCARLETT_OPEN_ONE_VIEW=0`: opens them all, as before).
///
/// The others were opened (a change of protection each, under the guards'
/// lock, with other faults waiting) and made read-only again when the page
/// was next taken, though the title writes through one of them: 586 faults a
/// frame opened 880 blocks (run faults-1). A write through one left as it was
/// faults, and opens it.
pub(super) fn open_one_view() -> bool {
    crate::toggled!("SCARLETT_OPEN_ONE_VIEW")
}

/// How long a block the title has just opened by a write is left open by
/// those that take it (`SCARLETT_GUARD_REST=<microseconds>`, 3,000 unless
/// given; `0`: not at all, as before).
///
/// 220 of a frame's 586 faults came within 3 ms after a refresh had taken the
/// block and made it read-only, while the title was still writing it, and
/// what a refresh takes is asked about again by the next within a millisecond
/// (run faults-1): made read-only, written, opened, up to a dozen times a
/// frame. A block that rests counts as written at each asking, so nothing is
/// missed; it is read-only at the first asking after its rest, which the
/// title's later writes are seen by.
pub(super) fn rest() -> std::time::Duration {
    #[cfg(test)]
    {
        REST_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        if !crate::toggled!("SCARLETT_GUARD_REST") {
            return std::time::Duration::ZERO;
        }
        let us = *US.get_or_init(|| {
            std::env::var("SCARLETT_GUARD_REST")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .filter(|us| *us > 1)
                .unwrap_or(3000)
        });
        std::time::Duration::from_micros(us)
    }
}

#[cfg(test)]
thread_local! {
    /// [`rest`], for what this thread asks.
    pub(super) static REST_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

const OPENED_SHARDS: usize = 16;
type OpenedMap = std::collections::HashMap<usize, Opened, std::hash::BuildHasherDefault<PageHash>>;
fn opened_shard(block: usize) -> usize {
    (block ^ (block >> 10)) & (OPENED_SHARDS - 1)
}

pub(super) struct Guards {
    /// Blocks we made read-only.
    pub(super) protected: Blocks,
    /// Of those, the ones not written since a copy took them.
    pub(super) clean: Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    pub(super) absent: Blocks,
    /// Of those, the ones in placeholders ([`known_holes`]).
    pub(super) held: Blocks,
    /// Blocks that were absent and turned out to be other memory than views
    /// when something was there again: never guarded, copied every time.
    pub(super) foreign: BTreeSet<usize>,
    /// Blocks (first, past the last) the kernel writes now
    /// ([`kernel_writing`]), and blocks the runtime has unmapped in a change
    /// not yet done ([`title_memory_unmapping`]). Not in the sets above, and
    /// left as they are by [`guard`], which reports them written.
    pub(super) changing: Vec<(usize, usize)>,
    /// Blocks whose page is shown at other addresses too and that were made
    /// read-only together with those (which are in it as well): what opens
    /// one opens them all. (A write's range can be huge, `fread`'s, so only
    /// these are looked up.)
    pub(super) aliased: Blocks,
    /// Blocks opened by a write fault, and when ([`rest`]); and how hot each
    /// is ([`hot_rest`]). Behind a lock of its own: faults note in it holding
    /// [`GUARDS`] shared.
    pub(super) opened: [Mutex<OpenedMap>; OPENED_SHARDS],
}

/// When a write fault opened a block, and how often it had been written again
/// soon after it was taken ([`hot_rest`]).
#[derive(Clone, Copy)]
pub(super) struct Opened {
    pub(super) at: std::time::Instant,
    pub(super) hot: u8,
}

/// How long a block the title writes again soon after each time it is taken
/// rests at most (renderer port #6, `SCARLETT_GUARD_HOT=<ms>`; unset or 0:
/// off, [`rest`] for all). A block opened by a fault within its rest and
/// 50 ms more after it last was rests twice as long the next time, up to
/// this; one that stayed clean longer rests [`rest`] again. Such a block is
/// told as written at every asking while it rests (as a resting block always
/// was), so what is missed is nothing; what it costs is a look at its bytes
/// at every refresh of a copy over it instead of a protection change and a
/// fault each time.
pub(super) fn hot_rest() -> std::time::Duration {
    #[cfg(test)]
    if HOT_IN_TEST.get() != 0 {
        return std::time::Duration::from_millis(HOT_IN_TEST.get());
    }
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("SCARLETT_GUARD_HOT") == Some(false) {
        return std::time::Duration::ZERO;
    }
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("SCARLETT_GUARD_HOT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
            .min(1000)
    });
    if ms == 0 || !port_guard() {
        return std::time::Duration::ZERO;
    }
    std::time::Duration::from_millis(ms)
}

impl Opened {
    /// How long a block opened so rests.
    pub(super) fn rest(&self, rest: std::time::Duration) -> std::time::Duration {
        if self.hot == 0 || rest.is_zero() {
            return rest;
        }
        let most = hot_rest();
        if most.is_zero() {
            return rest;
        }
        rest.saturating_mul(1 << self.hot.min(16))
            .min(most.max(rest))
    }
}

impl Guards {
    pub(super) fn left_alone(&self, block: usize) -> bool {
        reservations::contains(block)
            || self
                .changing
                .iter()
                .any(|&(first, last)| (first..last).contains(&block))
    }

    /// Whether `block` is left open for now: the title has just written it.
    pub(super) fn rests(&self, block: usize, rest: std::time::Duration) -> bool {
        if rest.is_zero() {
            return false;
        }
        let opened = self.opened[opened_shard(block)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        opened.get(&block).is_some_and(|o| {
            let elapsed = o.at.elapsed();
            let longer = o.rest(rest);
            if elapsed >= rest && elapsed < longer {
                port6_count(P6_RESTED_HOT, 1);
            }
            elapsed < longer
        })
    }

    /// A write fault opened `block`.
    pub(super) fn opened(&self, block: usize) {
        const MANY: usize = (1 << 13) / OPENED_SHARDS;
        let rest = rest();
        let mut opened = self.opened[opened_shard(block)]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if opened.len() >= MANY {
            let keep = std::time::Duration::from_millis(50)
                .max(hot_rest() + std::time::Duration::from_millis(50));
            opened.retain(|_, o| o.at.elapsed() < keep);
            if opened.len() >= MANY {
                opened.clear();
            }
        }
        put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        let now = std::time::Instant::now();
        let hot = match opened.get(&block) {
            // Written again within its rest and a little more: hotter.
            Some(o)
                if !hot_rest().is_zero()
                    && now.duration_since(o.at)
                        < o.rest(rest) + std::time::Duration::from_millis(50) =>
            {
                port6_count(P6_HOT, 1);
                o.hot.saturating_add(1).min(16)
            }
            _ => 0,
        };
        opened.insert(block, Opened { at: now, hot });
    }
}

/// Read by many threads at once with renderer port #6 ([`port_guard`]), held
/// alone otherwise and by what changes more than single blocks' states.
pub(super) static GUARDS: RwLock<Guards> = RwLock::new(Guards {
    protected: Blocks::new(),
    clean: Blocks::new(),
    absent: Blocks::new(),
    held: Blocks::new(),
    foreign: BTreeSet::new(),
    changing: Vec::new(),
    aliased: Blocks::new(),
    opened: [const { Mutex::new(OpenedMap::with_hasher(std::hash::BuildHasherDefault::new())) };
        OPENED_SHARDS],
});

// A bounded, best-effort snapshot of currently registered GUARDS holders.
// Slots are observations, never a synchronization or ownership authority.
#[cfg(feature = "diagnostics")]
static ACTIVE_OWNERS: [std::sync::atomic::AtomicU64; 128] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 128];
#[cfg(feature = "diagnostics")]
static OWNER_OVERFLOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
pub(super) fn owner_snapshot() -> ([u64; 8], usize, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let mut owners = [0; 8];
    let mut count = 0;
    for slot in &ACTIVE_OWNERS {
        let value = slot.load(Relaxed);
        if value != 0 {
            if count < owners.len() {
                owners[count] = value;
            }
            count += 1;
        }
    }
    (owners, count, OWNER_OVERFLOW.load(Relaxed))
}
struct ActiveOwner {
    #[cfg(feature = "diagnostics")]
    slot: Option<usize>,
}
impl ActiveOwner {
    fn new(site: Option<usize>, shared: bool) -> Self {
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            let slot = site.and_then(|site| {
                let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
                let value = (u64::from(tid) << 8) | ((site as u64) << 1) | u64::from(shared);
                let start = tid as usize % ACTIVE_OWNERS.len();
                for i in 0..ACTIVE_OWNERS.len() {
                    let at = (start + i) % ACTIVE_OWNERS.len();
                    if ACTIVE_OWNERS[at]
                        .compare_exchange(0, value, Relaxed, Relaxed)
                        .is_ok()
                    {
                        return Some(at);
                    }
                }
                OWNER_OVERFLOW.fetch_add(1, Relaxed);
                None
            });
            Self { slot }
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            let _ = (site, shared);
            Self {}
        }
    }
    fn clear(&mut self) {
        #[cfg(feature = "diagnostics")]
        if let Some(slot) = self.slot.take() {
            ACTIVE_OWNERS[slot].store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }
}
#[cfg(all(test, feature = "diagnostics"))]
#[test]
fn active_guard_owner_records_and_clears_slot() {
    let mut owner = ActiveOwner::new(Some(2), true);
    let at = owner.slot.expect("available owner slot");
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let value = (u64::from(tid) << 8) | (2 << 1) | 1;
    assert_eq!(
        ACTIVE_OWNERS[at].load(std::sync::atomic::Ordering::Relaxed),
        value
    );
    let (owners, count, _) = owner_snapshot();
    assert!(count > 0 && owners.contains(&value));
    owner.clear();
    assert_eq!(
        ACTIVE_OWNERS[at].load(std::sync::atomic::Ordering::Relaxed),
        0
    );
}
/// Holds the original guard; only diagnostic counters run after release.
pub(super) struct GuardHold<G>(
    Option<G>,
    Option<(usize, bool, std::time::Instant)>,
    ActiveOwner,
);
impl<G: std::ops::Deref<Target = Guards>> std::ops::Deref for GuardHold<G> {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        self.0.as_ref().unwrap()
    }
}
impl<G: std::ops::DerefMut<Target = Guards>> std::ops::DerefMut for GuardHold<G> {
    fn deref_mut(&mut self) -> &mut Guards {
        self.0.as_mut().unwrap()
    }
}
impl<G> Drop for GuardHold<G> {
    fn drop(&mut self) {
        #[cfg(feature = "diagnostics")]
        let sample = self
            .1
            .map(|(site, shared, start)| (site, shared, start.elapsed().as_nanos() as u64));
        self.2.clear();
        drop(self.0.take());
        #[cfg(feature = "diagnostics")]
        if let Some((site, shared, ns)) = sample {
            super::telemetry::guard_held(site, shared, ns);
        }
    }
}
pub(super) type WriteGuard = GuardHold<std::sync::RwLockWriteGuard<'static, Guards>>;
pub(super) type ReadGuard = GuardHold<std::sync::RwLockReadGuard<'static, Guards>>;

/// The guards, alone.
#[track_caller]
pub(super) fn guards() -> WriteGuard {
    let site = super::telemetry::guard_hold_site(std::panic::Location::caller().file());
    let g = if let Ok(g) = GUARDS.try_write() {
        g
    } else {
        super::telemetry::guard_waited(false, || GUARDS.write().unwrap_or_else(|e| e.into_inner()))
    };
    GuardHold(
        Some(g),
        site.map(|s| (s, false, std::time::Instant::now())),
        ActiveOwner::new(site, false),
    )
}

/// The guards, shared (renderer port #6): what changes a block's state holds
/// its claim ([`Claims`]).
#[track_caller]
pub(super) fn guards_shared() -> ReadGuard {
    let site = super::telemetry::guard_hold_site(std::panic::Location::caller().file());
    let g = if let Ok(g) = GUARDS.try_read() {
        g
    } else {
        super::telemetry::guard_waited(true, || GUARDS.read().unwrap_or_else(|e| e.into_inner()))
    };
    GuardHold(
        Some(g),
        site.map(|s| (s, true, std::time::Instant::now())),
        ActiveOwner::new(site, true),
    )
}
