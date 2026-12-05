//! Adaptive budgets and cached, rate-limited diagnostic reporting.
/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP) or `<= 12 GiB` (8–12 GB cards, whose WDDM
///   budget is below 12 GiB): `(16, 512)` MiB, matching the 12 GB baseline.
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(4, 2048)` MiB.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
pub(in crate::shadow) fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        (16, 512)
    } else if budget_mb < TWENTY_GIB_MB {
        (4, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `SCARLETT_CARD_BUFFERS_MIN_MB` /
/// `SCARLETT_CARD_BUFFERS_MB`.
pub(in crate::shadow) fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    let min_bytes = min_mb_override
        .unwrap_or(default_min_mb)
        .saturating_mul(MIB)
        .max(MIB);
    let max_bytes = max_mb_override
        .unwrap_or(default_max_mb)
        .saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// The adaptive budget for copies of loose windows in device-local memory.
/// It scales with the DXGI local-memory budget; `SCARLETT_CARD_WINDOWS_MB`
/// overrides the automatic value and `=0` disables this path.
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
pub(in crate::shadow) fn default_window_memory_budgets(
    local_vram_budget: Option<u64>,
    unified_memory: bool,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let Some(budget) = local_vram_budget else {
        return (0, 0);
    };
    let budget_mb = budget >> 20;
    if budget_mb < 4 * 1024 {
        return (0, 0);
    }
    let mapped_mb = (budget_mb / 128).clamp(32, 256);
    let mirrored_mb = if unified_memory {
        0
    } else {
        (budget_mb / 64).clamp(64, 512)
    };
    (mapped_mb * MIB, mirrored_mb * MIB)
}

pub(in crate::shadow) fn resolve_window_memory_budgets(
    local_vram_budget: Option<u64>,
    unified_memory: bool,
    mapped_override_mb: Option<u64>,
    mirrored_override_mb: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (mapped, mirrored) = default_window_memory_budgets(local_vram_budget, unified_memory);
    (
        mapped_override_mb
            .map(|mb| mb.saturating_mul(MIB))
            .unwrap_or(mapped),
        mirrored_override_mb
            .map(|mb| mb.saturating_mul(MIB))
            .unwrap_or(mirrored),
    )
}

pub(super) fn window_memory_limits(
    local_vram_budget: Option<u64>,
    unified_memory: bool,
) -> (u64, u64) {
    static OVERRIDES: std::sync::OnceLock<(Option<u64>, Option<u64>)> = std::sync::OnceLock::new();
    let (mapped_override, mirrored_override) = *OVERRIDES.get_or_init(|| {
        let read = |name: &str| {
            std::env::var(name)
                .ok()
                .map(|value| value.trim().parse::<u64>().unwrap_or(0))
        };
        (
            read("SCARLETT_WINDOWS_BAR_MB"),
            read("SCARLETT_CARD_WINDOWS_MB"),
        )
    });
    let key = BudgetKey {
        mib: local_vram_budget.map(|b| b >> 20),
        unified: unified_memory,
    };
    LAST.with(|cell| {
        if let Some((previous, limits)) = cell.get()
            && previous == key
        {
            return limits;
        }
        let limits = resolve_window_memory_budgets(
            local_vram_budget,
            unified_memory,
            mapped_override,
            mirrored_override,
        );
        cell.set(Some((key, limits)));
        report(key, limits);
        limits
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct BudgetKey {
    mib: Option<u64>,
    unified: bool,
}
thread_local! {
    static LAST:std::cell::Cell<Option<(BudgetKey,(u64,u64))>>=const{std::cell::Cell::new(None)};
}

fn report(key: BudgetKey, limits: (u64, u64)) {
    static REPORTED: std::sync::Mutex<Option<(BudgetKey, (u64, u64))>> =
        std::sync::Mutex::new(None);
    let current = (key, limits);
    let changed = {
        let mut previous = REPORTED.lock().unwrap_or_else(|e| e.into_inner());
        if *previous == Some(current) {
            false
        } else {
            *previous = Some(current);
            true
        }
    };
    // Report only changes observed by a caller; never log under the mutex.
    if changed {
        tracing::info!(
            local_vram_budget_mb = key.mib,
            unified_memory = key.unified,
            mapped_window_budget_mb = limits.0 >> 20,
            mirrored_window_budget_mb = limits.1 >> 20,
            "adaptive title-memory window budgets"
        );
    }
}

#[cfg(test)]
#[test]
fn budget_cache_keys_preserve_unknown_uma_and_mib_boundaries() {
    for mib in [0, 1, 4095, 4096, 8191, 8192, 12288, 16384, 24576] {
        let at = mib << 20;
        for unified in [false, true] {
            let expected = default_window_memory_budgets(Some(at), unified);
            assert_eq!(
                expected,
                default_window_memory_budgets(Some(at + (1 << 20) - 1), unified)
            );
        }
    }
    assert_eq!(default_window_memory_budgets(None, false), (0, 0));
    assert_ne!(
        default_window_memory_budgets(Some(8192 << 20), false),
        default_window_memory_budgets(Some(8192 << 20), true)
    );
}
