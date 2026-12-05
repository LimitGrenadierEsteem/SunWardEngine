//! arena policy.
use super::*;

// Smaller arenas under pressure preserve page granularity and the total
// page limit. No page is omitted merely to make a benchmark faster.
pub(super) fn arena_size(adaptive: bool, pressure: bool, headroom: u64) -> u64 {
    if !adaptive || !pressure {
        return ARENA;
    }
    (headroom / 4)
        .clamp(8 << 20, ARENA)
        .next_multiple_of(PAGE)
        .min(ARENA)
}
pub(super) fn spare_target(adaptive: bool, pressure: bool) -> usize {
    if adaptive && pressure { 0 } else { SPARE }
}
pub(super) fn arena_pressure() -> bool {
    crate::residency::shared_tight()
        || crate::residency::pressured()
        || crate::residency::critical_commit()
}
pub(super) fn adaptive_arenas() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::residency::adaptive_submit_enabled()
            && std::env::var_os("SCARLETT_MEMORY_DUMP").is_none()
    })
}
pub(super) static ARENA_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];
pub(crate) fn arena_stats() -> [u64; 3] {
    ARENA_STATS
        .each_ref()
        .map(|v| v.load(std::sync::atomic::Ordering::Relaxed))
}
#[cfg(test)]
#[test]
pub(super) fn adaptive_arena_policy_preserves_page_alignment() {
    assert_eq!(arena_size(false, true, 0), ARENA);
    assert_eq!(arena_size(true, false, 0), ARENA);
    assert_eq!(arena_size(true, true, 0), 8 << 20);
    assert_eq!(arena_size(true, true, 64 << 20), 16 << 20);
    assert_eq!(arena_size(true, true, u64::MAX), ARENA);
    for free in [0, 1, 17 << 20, (65 << 20) + 17, 256 << 20] {
        let size = arena_size(true, true, free);
        assert!(size >= 8 << 20 && size <= ARENA && size % PAGE == 0);
    }
    assert_eq!(spare_target(true, true), 0);
    assert_eq!(spare_target(false, true), SPARE);
    assert_eq!(spare_target(true, false), SPARE);
}
