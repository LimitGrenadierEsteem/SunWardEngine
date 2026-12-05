//! refresh profile.
use super::*;

/// Since the last frame-rate line, of texture refreshes on every thread, in
/// microseconds: waiting for the texture's own lock (another thread is
/// refreshing the same texture), asking the write watch and the guards,
/// waiting for title memory to hold still (the lock the runtime takes
/// alone while it remaps, `crate::watch::title_memory_reading`), and the
/// refreshes in all.
///
/// While the world streams in, the frame line's "textures" is seconds a
/// frame in some runs and tenths in others for the same megabytes (2,566
/// ms for 110 MB in run 93, 314 ms for 132 MB in run 91; before these
/// counters, runs 81, 83, 85 and 94 each had lines of 1.5-2.9 s), and the
/// submitting thread is not running while it lasts (run 93: 240-310 ms of
/// its own time a frame beside 1,100-1,800 ms of "textures"): it waits.
/// These say for what.
pub(crate) static REFRESH_WAITS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

// Opt-in texture pipeline telemetry. Durations include nested scopes and
// parallel workers; never sum stages as critical-path time.
pub(crate) const TEX_STAGES: [&str; 43] = [
    "refresh_total",
    "texture_mutex",
    "write_watch",
    "mapping_lock",
    "mapped_copy",
    "hash",
    "detile",
    "committed_query",
    "mapped_bytes",
    "fingerprint",
    "heap_pass",
    "retry_remap",
    "kernel_read",
    "kernel_read_partial",
    "descriptor_mirror",
    "record_upload",
    "queue_select",
    "working_set_query",
    "page_probe_batch",
    "ahead_prepare",
    "ahead_record",
    "ahead_fence",
    "ahead_drain",
    "ahead_list_wait",
    "ahead_job_latency",
    "alias_lookup",
    "alias_refresh",
    "scratch_release",
    "alias_fallback",
    "dirty_row_copy",
    "dirty_row_avoided",
    "dirty_tile_copy",
    "dirty_tile_avoided",
    "dirty_tile_output",
    "dirty_tile_full",
    "dirty_tile_unwatched",
    "fingerprint_alias",
    "fingerprint_alias_fallback",
    "checked_snapshot",
    "watched_content_avoided",
    "watched_hash_bypassed",
    "chunk_fingerprint_probe",
    "chunk_fingerprint_avoided_bytes",
];
pub(super) static TEX_STATS: [[std::sync::atomic::AtomicU64; 4]; TEX_STAGES.len()] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 4] }; TEX_STAGES.len()];

pub(crate) fn texture_profile() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| scarlett_core::logging::profile_enabled("SCARLETT_TEXTURE_PROFILE", false))
}
pub(crate) struct TexSpan {
    pub(super) stage: usize,
    pub(super) bytes: u64,
    pub(super) start: Option<std::time::Instant>,
}
pub(crate) fn tex_span(stage: usize, bytes: u64) -> TexSpan {
    TexSpan {
        stage,
        bytes,
        start: texture_profile().then(std::time::Instant::now),
    }
}
pub(crate) fn texture_sample(stage: usize, bytes: u64, elapsed: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    if !texture_profile() {
        return;
    }
    let us = elapsed.as_micros() as u64;
    let s = &TEX_STATS[stage];
    s[0].fetch_add(1, Relaxed);
    s[1].fetch_add(us, Relaxed);
    s[2].fetch_add(bytes, Relaxed);
    s[3].fetch_max(us, Relaxed);
    crate::slow_profile::record("texture", TEX_STAGES[stage], elapsed, bytes, "bytes");
}
impl Drop for TexSpan {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some(start) = self.start {
            let elapsed = start.elapsed();
            let us = elapsed.as_micros() as u64;
            crate::slow_profile::record(
                "texture",
                TEX_STAGES[self.stage],
                elapsed,
                self.bytes,
                "bytes",
            );
            let s = &TEX_STATS[self.stage];
            s[0].fetch_add(1, Relaxed);
            s[1].fetch_add(us, Relaxed);
            s[2].fetch_add(self.bytes, Relaxed);
            s[3].fetch_max(us, Relaxed);
        }
    }
}
pub(super) static SLOW_REFRESH_LOGS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub(crate) fn texture_profile_line(window_id: u64, frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if !texture_profile() {
        return;
    }
    prepared::report();
    if mapping_probe::enabled() {
        let [
            known,
            deferred,
            cache_hits,
            pending,
            queued,
            completed,
            max_us,
            pressure_deferred,
        ] = mapping_probe::stats();
        tracing::info!(target:"scarlett_gpu::texture_profile", window_id, known, deferred,
            cache_hits, pending, queued, completed, max_us, pressure_deferred, "mapping_probe");
    }
    let slow = SLOW_REFRESH_LOGS.swap(0, Relaxed);
    if slow > 16 {
        tracing::info!(target: "scarlett_gpu::texture_profile", window_id, suppressed = slow - 16, "slow_refresh_suppressed");
    }
    for (stage, s) in TEX_STATS.iter().enumerate() {
        let [calls, total_us, input_bytes, max_us] = s.each_ref().map(|a| a.swap(0, Relaxed));
        if calls != 0 {
            tracing::info!(target: "scarlett_gpu::texture_profile", window_id,
                stage = TEX_STAGES[stage], calls, total_us, input_bytes, max_us,
                frames, ms_per_frame = total_us as f64 / 1000.0 / frames,
                "texture_stage");
        }
    }
}
