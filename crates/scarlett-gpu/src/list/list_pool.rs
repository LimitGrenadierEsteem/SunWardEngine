//! list pool.
use super::*;
#[cfg(windows)]
mod storage;
#[cfg(windows)]
use storage::IdlePool;

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
#[cfg(windows)]
pub(crate) struct Detached {
    pub(super) host: crate::host::HostList,
    pub(super) _uploads: Vec<Upload>,
    pub(super) _state: crate::draw::State,
}

#[cfg(windows)]
impl Detached {
    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }

    /// Releases this list's dynamic descriptor slots once its GPU submission
    /// has completed, without waiting for the full `bury_lag` allocator delay.
    pub(crate) fn release_tables(&mut self) {
        self._state.retire_detached_tables();
        self.host.release_completed_guest_mappings();
    }
}

/// A host list that has run and waits to be used again, and the bytes of
/// upload memory it keeps.
#[cfg(windows)]
struct Idle(crate::host::HostList);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
#[cfg(windows)]
static IDLE: std::sync::Mutex<IdlePool<Idle>> = std::sync::Mutex::new(IdlePool::new());

/// The most host lists kept idle (128 were too few: flights land several at
/// a time, so lists were thrown away and others made in the same frame, with
/// their preludes and buffers, 12 % of the submitting thread in the opening,
/// profile cpu-1), and the most upload memory they may keep
/// between them (a list keeps scratch chunks over a reset only while lists
/// do not share them, `SCARLETT_SCRATCH_POOL=0`).
#[cfg(windows)]
pub(super) const IDLE_MOST: (usize, u64) = (512, 256 << 20);

/// The most host lists kept idle while the PC's memory or Windows' commit
/// is short ([`crate::residency::pressured`], [`crate::residency::commit_tight`]):
/// each keeps its allocators and buffers, which [`IDLE_MOST`]'s bytes do not
/// count (some 0.7 MB of commit a list, run 69: up to 350 MB for 512).
#[cfg(windows)]
pub(super) const IDLE_TIGHT: usize = 32;

/// How many host lists may stay idle now.
#[cfg(windows)]
pub(super) fn idle_most() -> usize {
    idle_most_for(crate::residency::pressured() || crate::residency::commit_tight())
}

#[cfg(windows)]
pub(super) fn idle_most_for(tight: bool) -> usize {
    if tight { IDLE_TIGHT } else { IDLE_MOST.0 }
}

/// Host lists kept idle now, for the memory line.
#[cfg(windows)]
pub(crate) fn idle_lists() -> usize {
    IDLE.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Under memory pressure: the idle host lists past [`IDLE_TIGHT`] go (they
/// have run and were reset; nothing names them).
#[cfg(windows)]
pub(crate) fn trim_idle() {
    let gone = IDLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .trim_to(IDLE_TIGHT);
    // Drop completed native lists outside the pool lock.
    drop(gone);
}

/// Emergency driver reserve: only already completed and reset idle lists.
#[cfg(windows)]
pub(crate) fn trim_idle_for_close() -> usize {
    let gone = {
        let Ok(mut idle) = IDLE.try_lock() else {
            return 0;
        };
        idle.trim_to(8)
    };
    let n = gone.len();
    drop(gone);
    n
}

/// Opt-in age trimming for fence-completed idle lists only. The pool is
/// LIFO, so the oldest entries are the excess from previous load spikes.
#[cfg(windows)]
fn idle_age() -> Option<std::time::Duration> {
    static AGE: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *AGE.get_or_init(|| {
        std::env::var("SCARLETT_LIST_POOL_IDLE_S")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&v| v != 0)
            .map(|v| std::time::Duration::from_secs(v.clamp(5, 3600)))
    })
}
#[cfg(windows)]
pub(crate) fn trim_idle_age() {
    let Some(age) = idle_age() else {
        return;
    };
    let gone = {
        let Ok(mut idle) = IDLE.try_lock() else {
            return;
        };
        idle.trim_expired(std::time::Instant::now(), age, IDLE_TIGHT)
    };
    if !gone.is_empty() {
        tracing::info!(
            lists = gone.len(),
            scratch_bytes = gone.iter().map(|x| x.bytes).sum::<u64>(),
            "expired idle host lists trimmed"
        );
    }
    drop(gone);
}
/// Whether host lists that have run are used again (on by default;
/// `SCARLETT_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
pub(super) fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_LIST_POOL").is_none_or(|v| v != "0"))
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one.
#[cfg(windows)]
pub(super) fn fresh_list() -> Option<crate::host::HostList> {
    let taken = IDLE.lock().unwrap_or_else(|e| e.into_inner()).take();
    match taken {
        Some(Idle(list)) => Some(list),
        None => crate::host::host().and_then(|h| h.new_list().ok()),
    }
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are reset and
/// kept for [`fresh_list`].
#[cfg(windows)]
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    if !pools() {
        return;
    }
    let executed = super::submission_index::Executed::new(lists.len(), ran);
    let mut items = lists.into_iter().enumerate().peekable();
    // Bound speculative resets; the final admission rechecks both limits
    // under the pool lock. Native reset and destruction stay outside it.
    const BATCH: usize = 8;
    let mut ready = Vec::new();
    while items.peek().is_some() {
        let most = idle_most();
        let room = most.saturating_sub(IDLE.lock().unwrap_or_else(|e| e.into_inner()).len());
        for (
            i,
            Detached {
                host,
                _uploads,
                _state,
            },
        ) in items.by_ref().take(BATCH)
        {
            drop(_state);
            drop(_uploads);
            if !executed.contains(i) || ready.len() >= room {
                continue;
            }
            host.reset();
            let bytes = host.scratch_kept();
            if bytes <= IDLE_MOST.1 {
                ready.push((Some(Idle(host)), bytes));
            }
        }
        if !ready.is_empty() {
            // The pressure limit may have changed during Reset.
            let most = idle_most();
            IDLE.lock().unwrap_or_else(|e| e.into_inner()).admit(
                &mut ready,
                most,
                IDLE_MOST.1,
                std::time::Instant::now(),
            );
            // Only rejected owners remain here. Never release COM in IDLE.
            ready.clear();
        }
    }
}

#[cfg(all(windows, test, feature = "diagnostics"))]
mod tests;
