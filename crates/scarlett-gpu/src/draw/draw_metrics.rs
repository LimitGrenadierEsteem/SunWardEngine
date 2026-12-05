//! draw metrics.
use super::*;

/// Draws recorded on the host GPU since the last frame line.
pub(super) static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
pub(super) static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The draws dropped since [`take_dropped`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum DropReason {
    Policy,
    PipelineUnavailable,
    PipelineKind,
    Binding,
    IndexBuffer,
    RectangleExpansion,
    IndexedRectangle,
    MeshPolicy,
    MeshInterface,
    BuilderDisabled,
}
const REASON_NAMES: [&str; 10] = [
    "policy",
    "pipeline_unavailable",
    "pipeline_kind",
    "binding",
    "index_buffer",
    "rectangle_expansion",
    "indexed_rectangle",
    "mesh_policy",
    "mesh_interface",
    "builder_disabled",
];
static DROP_REASONS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
pub(super) fn count_drop(reason: DropReason) {
    DROP_REASONS[reason as usize].fetch_add(1, Ordering::Relaxed);
    DROPPED.fetch_add(1, Ordering::Relaxed);
}
/// Cumulative reason totals; concurrent snapshots are not transactional.
pub(crate) fn drop_reason_line() {
    let counts = DROP_REASONS.each_ref().map(|n| n.load(Ordering::Relaxed));
    if counts.iter().any(|&n| n != 0) {
        tracing::info!(target:"scarlett_gpu::draw_drop",reasons=?REASON_NAMES,counts=?counts,
            "direct command drop reason totals");
    }
}
