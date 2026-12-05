//! Shader dependency tasks executed by the existing PSO pool; no extra threads.
use super::Shader;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
static PARK_US: AtomicU64 = AtomicU64::new(0);
static PARK_MAX_US: AtomicU64 = AtomicU64::new(0);
static UNPARKED: AtomicU64 = AtomicU64::new(0);
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| std::env::var_os("SCARLETT_UNIFIED_TASK_GRAPH")
            .map_or_else(crate::resource::pc_native_profile::enabled, |v| v == "1"))
}
pub(super) fn parked(owner: bool) {
    STATS[usize::from(!owner)].fetch_add(1, Relaxed);
}
pub(super) fn unparked(elapsed: std::time::Duration) {
    let us = elapsed.as_micros().min(u64::MAX as u128) as u64;
    PARK_US.fetch_add(us, Relaxed);
    PARK_MAX_US.fetch_max(us, Relaxed);
    UNPARKED.fetch_add(1, Relaxed);
}
pub(super) fn translate(shader: &Shader) {
    let _phase = crate::slow_profile::scope(
        "shader_worker",
        "dependency_translate",
        shader.container.len() as u64,
        "bytes",
    );
    let ready = shader.translated().is_some();
    STATS[if ready { 2 } else { 3 }].fetch_add(1, Relaxed);
}
pub(super) fn report() {
    let [claimed, joined, ready, failed] = STATS.each_ref().map(|n| n.load(Relaxed));
    if claimed != 0 || joined != 0 {
        tracing::debug!(
            claimed,
            joined,
            ready,
            failed,
            unparked = UNPARKED.load(Relaxed),
            park_us = PARK_US.load(Relaxed),
            park_max_us = PARK_MAX_US.load(Relaxed),
            "unified shader dependency totals"
        );
    }
}
