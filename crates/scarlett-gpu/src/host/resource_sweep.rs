//! resource sweep.
use super::*;

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

fn sweep_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_SWEEP").is_none_or(|v| v != "0"))
}

/// Whether periodic maintenance needs an idle GPU. With sweeping and
/// in-place diagnostics disabled there is no work for a forced settle.
/// Keep both in-place reporting and the explicit probe on their old cadence.
pub(super) fn periodic_sweep_needed() -> bool {
    sweep_enabled() || crate::inplace::level() > 0 || crate::inplace::probe_level() > 0
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory, staging buffers,
/// host copies of textures the title fills).
/// `SCARLETT_SWEEP=0` keeps everything, as before.
pub(super) fn sweep() {
    // The in-place probe and census, if asked for (`SCARLETT_INPLACE_PROBE`).
    crate::inplace::tick();
    if !sweep_enabled() {
        return;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::book::check();
    crate::residency::refresh();
    crate::residency::update_gpu_budget(host().and_then(|h| h.video_memory_groups()));
    if crate::residency::pressured()
        || crate::residency::commit_tight()
        || crate::residency::shared_tight()
    {
        trim_spare_chunks();
        crate::list::trim_idle();
        crate::shadow::trim_snapshot_pool();
        let private_bytes = crate::texture::prepared::trim_idle_pressure();
        if private_bytes != 0 {
            tracing::info!(
                released_bytes = private_bytes,
                "idle private texture tickets reclaimed"
            );
        }
        // Empty pool blocks only; preserve existing fence/cooling rules.
        // Never wait for the staging lock in this sweep.
        if crate::residency::critical_commit() || crate::residency::pressured() {
            let released = crate::pool::trim_staging_for_shared();
            if released != 0 {
                tracing::info!(
                    released_bytes = released,
                    "emergency idle staging reclamation"
                );
            }
        }
    }
    super::scratch_pool::scratch_prewarm_tick();
    crate::list::trim_idle_age();
    log_commit(now);
    crate::pool::room(host().and_then(|h| h.video_memory()));
    crate::pipeline::trim_library();
    crate::shadow::let_go_idle();
    crate::shadow::sweep_exact_idle();
    crate::texture::let_go_idle();
    crate::resource::let_go_idle();
}

