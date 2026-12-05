//! Staging allocation ownership, recording evidence and safe return policy.
use super::*;

/// Part of a block of mapped upload memory, back in the pool when dropped.
pub(crate) struct StagingPiece(
    Piece,
    #[allow(dead_code)] Option<std::sync::Arc<crate::native_memory::Owner>>,
    std::sync::atomic::AtomicU8,
    Option<lifetime::Sample>,
);

const AHEAD_CONFIRMED: u8 = 1;
const GRAPHICS_RECORDED: u8 = 2;
const GRAPHICS_VERIFIED: u8 = 4;
const GRAPHICS_UNVERIFIED: u8 = 8;
fn exact_graphics_confirmed(bits: u8) -> bool {
    bits & (GRAPHICS_RECORDED | GRAPHICS_VERIFIED | GRAPHICS_UNVERIFIED)
        == (GRAPHICS_RECORDED | GRAPHICS_VERIFIED)
}
pub(crate) fn exact_staging_reuse_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_EXACT_STAGING_FENCE_REUSE").is_some_and(|v| v == "1")
    })
}
static EXACT_RETURNS: AtomicU64 = AtomicU64::new(0);
pub(crate) fn exact_staging_returns() -> u64 {
    EXACT_RETURNS.load(Ordering::Relaxed)
}
#[test]
fn exact_reuse_rejects_unverified_recordings() {
    assert!(!exact_graphics_confirmed(GRAPHICS_RECORDED));
    assert!(exact_graphics_confirmed(
        GRAPHICS_RECORDED | GRAPHICS_VERIFIED
    ));
    assert!(exact_graphics_confirmed(
        AHEAD_CONFIRMED | GRAPHICS_RECORDED | GRAPHICS_VERIFIED
    ));
    assert!(!exact_graphics_confirmed(
        GRAPHICS_RECORDED | GRAPHICS_VERIFIED | GRAPHICS_UNVERIFIED
    ));
    assert!(!exact_graphics_confirmed(AHEAD_CONFIRMED));
}
fn ahead_only_confirmed(bits: u8) -> bool {
    bits == AHEAD_CONFIRMED
}
pub(crate) fn ahead_fence_reuse_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_AHEAD_FENCE_REUSE").is_some_and(|v| v == "1"))
}
pub(crate) fn mixed_staging_reuse_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_MIXED_STAGING_FENCE_REUSE").is_some_and(|v| v == "1")
    })
}
fn graphics_recorded(bits: u8) -> bool {
    bits & GRAPHICS_RECORDED != 0
}
static GRAPHICS_FENCED_RETURNS: AtomicU64 = AtomicU64::new(0);
pub(crate) fn graphics_fenced_returns() -> u64 {
    GRAPHICS_FENCED_RETURNS.load(Ordering::Relaxed)
}
#[cfg(test)]
#[test]
fn mixed_staging_requires_graphics_recording() {
    assert!(!graphics_recorded(0));
    assert!(!graphics_recorded(AHEAD_CONFIRMED));
    assert!(graphics_recorded(GRAPHICS_RECORDED));
    assert!(graphics_recorded(GRAPHICS_RECORDED | AHEAD_CONFIRMED));
}
static AHEAD_FENCED_RETURNS: AtomicU64 = AtomicU64::new(0);
pub(crate) fn ahead_fenced_returns() -> u64 {
    AHEAD_FENCED_RETURNS.load(Ordering::Relaxed)
}
impl StagingPiece {
    pub(super) fn new(
        piece: Piece,
        owner: Option<std::sync::Arc<crate::native_memory::Owner>>,
        speculative: bool,
    ) -> Self {
        Self(
            piece,
            owner,
            std::sync::atomic::AtomicU8::new(0),
            lifetime::Sample::new(speculative),
        )
    }

    #[cfg(test)]
    pub(super) fn allocation_id(&self) -> u64 {
        self.0.allocation
    }

    pub(crate) fn note_fence_event(
        &self,
        key: crate::allocation_registry::FenceKey,
        phase: StagingFencePhase,
        observed: Option<u64>,
    ) {
        attribution::event(self.0.allocation, key, phase, observed);
    }
    pub(crate) fn note_graphics_recording(&self) {
        self.2.fetch_or(GRAPHICS_RECORDED, Ordering::AcqRel);
    }
    #[cfg(test)]
    pub(crate) fn exact_confirmed(&self) -> bool {
        exact_graphics_confirmed(self.2.load(Ordering::Acquire))
    }
    pub(crate) fn note_graphics_result(&self, verified: bool) {
        self.2.fetch_or(
            if verified {
                GRAPHICS_VERIFIED
            } else {
                GRAPHICS_UNVERIFIED
            },
            Ordering::AcqRel,
        );
    }
    pub(crate) fn note_completed_ahead(&self) {
        self.2.fetch_or(AHEAD_CONFIRMED, Ordering::AcqRel);
    }
}
#[cfg(test)]
#[test]
fn ahead_reuse_requires_confirmed_copy_and_no_graphics() {
    assert!(!ahead_only_confirmed(0));
    assert!(ahead_only_confirmed(AHEAD_CONFIRMED));
    assert!(!ahead_only_confirmed(GRAPHICS_RECORDED));
    assert!(!ahead_only_confirmed(AHEAD_CONFIRMED | GRAPHICS_RECORDED));
}

pub(crate) fn fence_reuse_enabled() -> bool {
    static FENCE_REUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FENCE_REUSE
        .get_or_init(|| std::env::var_os("SCARLETT_STAGING_FENCE_REUSE").is_some_and(|v| v == "1"))
        && !crate::texture::ahead::on()
}
static STAGING_RETURNS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];
pub(crate) fn staging_returns() -> [u64; 2] {
    [
        STAGING_RETURNS[0].load(Ordering::Relaxed),
        STAGING_RETURNS[1].load(Ordering::Relaxed),
    ]
}
// Cumulative returned bytes by policy (not resident memory):
// timed, ahead-proven, exact-proven, conservative fence.
static STAGING_RETURN_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static STAGING_TIMED_BITS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
pub(crate) fn staging_ownership_stats() -> [u64; 4] {
    let pool = lock(&STAGING);
    [
        pool.next_allocation,
        pool.ownership.as_ref().map_or(0, |o| o.len()) as u64,
        pool.ownership_queued,
        pool.ownership_rejected,
    ]
}
pub(crate) fn staging_attribution_stats() -> [u64; 4] {
    if !attribution::enabled() {
        return [0; 4];
    }
    let events = attribution::stats();
    [
        lock(&STAGING).retired.len() as u64,
        events[0],
        events[1],
        events[2],
    ]
}
pub(crate) fn staging_ownership_validation() -> [u64; 6] {
    if !attribution::enabled() {
        return [0; 6];
    }
    let snapshot = attribution::validate(&lock(&STAGING));
    if snapshot[5] != 0 {
        tracing::error!(?snapshot, "staging ownership invariant mismatch");
    }
    snapshot
}
pub(crate) fn staging_fault_context(va: Option<u64>) -> String {
    attribution::fault_context(va)
}
pub(crate) fn staging_return_bytes() -> [u64; 4] {
    STAGING_RETURN_BYTES
        .each_ref()
        .map(|n| n.load(Ordering::Relaxed))
}
pub(crate) fn staging_timed_bits() -> [u64; 16] {
    STAGING_TIMED_BITS
        .each_ref()
        .map(|n| n.load(Ordering::Relaxed))
}
// Keep the fence eligibility ordering independent of allocation bookkeeping.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReturnPolicy {
    Timed,
    Ahead,
    Exact,
    Mixed,
    Fenced,
}

fn return_policy(bits: u8, ahead: bool, exact: bool, mixed: bool, fence: bool) -> ReturnPolicy {
    if ahead && ahead_only_confirmed(bits) {
        ReturnPolicy::Ahead
    } else if exact && exact_graphics_confirmed(bits) {
        ReturnPolicy::Exact
    } else if !exact && mixed && graphics_recorded(bits) {
        ReturnPolicy::Mixed
    } else if fence && !exact {
        ReturnPolicy::Fenced
    } else {
        ReturnPolicy::Timed
    }
}

impl Drop for StagingPiece {
    fn drop(&mut self) {
        let enabled = fence_reuse_enabled();
        if let Some(sample) = &self.3 {
            sample.returned(now(), self.0.len);
        }
        let mut pool = lock(&STAGING);
        let bits = self.2.load(Ordering::Acquire);
        let exact = exact_staging_reuse_enabled();
        let policy = return_policy(
            bits,
            ahead_fence_reuse_enabled(),
            exact,
            !exact && mixed_staging_reuse_enabled(),
            enabled,
        );
        // Ahead and exact ownership have independently verified completion.
        // Mixed and conservative returns must still wait for the host fence.
        let returned = match policy {
            ReturnPolicy::Timed => pool.give(self.0, now()),
            ReturnPolicy::Ahead | ReturnPolicy::Exact => pool.give_fenced(self.0, 0),
            ReturnPolicy::Mixed | ReturnPolicy::Fenced => {
                pool.give_fenced(self.0, crate::host::submissions().0)
            }
        };
        if !returned {
            return;
        }
        let class = match policy {
            ReturnPolicy::Timed => {
                STAGING_TIMED_BITS[usize::from(bits & 15)].fetch_add(self.0.len, Ordering::Relaxed);
                0
            }
            ReturnPolicy::Ahead => {
                AHEAD_FENCED_RETURNS.fetch_add(1, Ordering::Relaxed);
                1
            }
            ReturnPolicy::Exact => {
                EXACT_RETURNS.fetch_add(1, Ordering::Relaxed);
                2
            }
            ReturnPolicy::Mixed => {
                GRAPHICS_FENCED_RETURNS.fetch_add(1, Ordering::Relaxed);
                3
            }
            ReturnPolicy::Fenced => 3,
        };
        STAGING_RETURNS[usize::from(class != 0)].fetch_add(1, Ordering::Relaxed);
        STAGING_RETURN_BYTES[class].fetch_add(self.0.len, Ordering::Relaxed);
    }
}

#[test]
fn return_policy_matches_previous_precedence_for_all_recording_flags() {
    for bits in 0..16 {
        for flags in 0..16 {
            let ahead = flags & 1 != 0;
            let exact = flags & 2 != 0;
            let mixed = flags & 4 != 0;
            let fence = flags & 8 != 0;
            let old = if ahead && bits == AHEAD_CONFIRMED {
                ReturnPolicy::Ahead
            } else if exact
                && bits & (GRAPHICS_RECORDED | GRAPHICS_VERIFIED | GRAPHICS_UNVERIFIED)
                    == GRAPHICS_RECORDED | GRAPHICS_VERIFIED
            {
                ReturnPolicy::Exact
            } else if !exact && mixed && bits & GRAPHICS_RECORDED != 0 {
                ReturnPolicy::Mixed
            } else if fence && !exact {
                ReturnPolicy::Fenced
            } else {
                ReturnPolicy::Timed
            };
            assert_eq!(return_policy(bits, ahead, exact, mixed, fence), old);
        }
    }
}
