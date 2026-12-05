//! Scoped budget for reuse of existing staging allocations.
use super::*;

// A measured A/B option: reuse already committed upload ranges under shared
// pressure. This never authorizes fresh staging or creation of a host texture.
const STAGING_REUSE_SLICE: u64 = 4 * MIB;

fn staging_reuse_budget_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_STAGING_REUSE_BUDGET").is_some_and(|v| v == "1")
        // placed_known uses the normalized key; raw filler keys may name a
        // different backing. Keep that diagnostic mode on the ordinary path.
        && std::env::var_os("SCARLETT_PLACED_FILLER").is_none_or(|v| v != "1")
    })
}

fn staging_reuse_slice(base: u64, free: u64, commit: u64, physical: u64, refused: bool) -> u64 {
    if refused {
        return 0;
    }
    // Preserve the adaptive commit reserve, plus physical room for touching
    // the reused pages. At 600 MiB free this still permits a 4 MiB slice.
    let commit_room = if commit == u64::MAX {
        u64::MAX
    } else {
        commit.saturating_sub(GIB) / 8
    };
    let physical_room = if physical == u64::MAX {
        u64::MAX
    } else {
        physical.saturating_sub(512 * MIB)
    };
    base.min(free)
        .min(STAGING_REUSE_SLICE)
        .min(commit_room)
        .min(physical_room)
}

pub(crate) fn staging_reuse_budget(base: u64) -> u64 {
    if !staging_reuse_budget_enabled() || !shared_tight() {
        return 0;
    }
    let commit = sample_commit(crate::host::coarse_ms());
    staging_reuse_slice(
        base,
        crate::pool::staging_capacity()[1],
        commit,
        AVAILABLE_PHYSICAL.load(Ordering::Relaxed),
        upload_refused(),
    )
}

thread_local! {
    static STAGING_REUSE_LEFT: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn staging_reuse_only() -> bool {
    STAGING_REUSE_LEFT.get().is_some()
}

pub(crate) fn staging_reuse_exhausted() -> bool {
    STAGING_REUSE_LEFT.get().is_some_and(|left| left < 512)
}

pub(crate) fn claim_staging_reuse(bytes: u64) -> bool {
    match STAGING_REUSE_LEFT.get() {
        None => true,
        Some(left) => match left.checked_sub(bytes) {
            Some(left) => {
                STAGING_REUSE_LEFT.set(Some(left));
                true
            }
            None => false,
        },
    }
}

/// Return a reservation when no pooled allocation was produced.
pub(crate) fn refund_staging_reuse(bytes: u64) {
    if let Some(left) = STAGING_REUSE_LEFT.get() {
        STAGING_REUSE_LEFT.set(Some(
            left.checked_add(bytes)
                .expect("staging reuse quota overflow"),
        ));
    }
}

pub(crate) struct StagingReuseScope(Option<u64>);
impl Drop for StagingReuseScope {
    fn drop(&mut self) {
        // Nested scopes must not refund bytes consumed inside them.
        STAGING_REUSE_LEFT.set(
            self.0
                .map(|old| old.min(STAGING_REUSE_LEFT.get().unwrap_or(old))),
        );
    }
}

pub(crate) fn staging_reuse_scope(bytes: u64) -> StagingReuseScope {
    let previous = STAGING_REUSE_LEFT.get();
    let next = match (previous, bytes) {
        (Some(left), 0) => Some(left),
        (Some(left), bytes) => Some(left.min(bytes)),
        (None, 0) => None,
        (None, bytes) => Some(bytes),
    };
    STAGING_REUSE_LEFT.set(next);
    StagingReuseScope(previous)
}

#[cfg(test)]
#[test]
fn staging_reuse_budget_preserves_existing_reserves_and_bounds() {
    let budget = |base, free, commit, physical, refused| {
        staging_reuse_slice(base, free, commit, physical, refused)
    };
    assert_eq!(
        budget(64 * MIB, 88 * MIB, 4 * GIB, 600 * MIB, false),
        4 * MIB
    );
    assert_eq!(
        budget(2 * MIB, 88 * MIB, 4 * GIB, 600 * MIB, false),
        2 * MIB
    );
    assert_eq!(budget(64 * MIB, MIB, 4 * GIB, 600 * MIB, false), MIB);
    assert_eq!(budget(0, 88 * MIB, 4 * GIB, 600 * MIB, false), 0);
    assert_eq!(budget(64 * MIB, 0, 4 * GIB, 600 * MIB, false), 0);
    assert_eq!(budget(64 * MIB, 88 * MIB, GIB, 600 * MIB, false), 0);
    assert_eq!(
        budget(64 * MIB, 88 * MIB, GIB + 8 * MIB, 600 * MIB, false),
        MIB
    );
    assert_eq!(budget(64 * MIB, 88 * MIB, 4 * GIB, 512 * MIB, false), 0);
    assert_eq!(budget(64 * MIB, 88 * MIB, 4 * GIB, 513 * MIB, false), MIB);
    assert_eq!(budget(64 * MIB, 88 * MIB, 4 * GIB, 600 * MIB, true), 0);
    assert_eq!(
        budget(u64::MAX, u64::MAX, u64::MAX, u64::MAX, false),
        4 * MIB
    );
}

#[cfg(test)]
#[test]
fn staging_reuse_budget_scope_blocks_growth_and_restores_nested_state() {
    assert!(!staging_reuse_only());
    {
        let _reuse = staging_reuse_scope(4 * MIB);
        assert!(staging_reuse_only());
        assert!(!staging_reuse_exhausted());
        assert!(!allow_speculative_allocation(512));
        assert!(!claim_staging_reuse(4 * MIB + 512));
        assert!(claim_staging_reuse(MIB));
        {
            let _nested = staging_reuse_scope(0);
            assert!(staging_reuse_only());
            assert!(!allow_speculative_allocation(512));
            assert!(claim_staging_reuse(MIB));
        }
        assert!(staging_reuse_only());
        assert!(!claim_staging_reuse(2 * MIB + 512));
        assert!(claim_staging_reuse(2 * MIB));
        assert!(!claim_staging_reuse(512));
        assert!(staging_reuse_exhausted());
    }
    assert!(!staging_reuse_only());
    assert!(!staging_reuse_exhausted());
    assert!(claim_staging_reuse(u64::MAX));
}
