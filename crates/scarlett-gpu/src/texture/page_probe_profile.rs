//! page probe profile.
use super::*;

// These are synchronous working-set queries and one-byte fallback reads, not
// page-in counts. The fallback uses host::read_into (safe copy or the kernel).
// Query and fallback-read time nest inside readable time and existing texture
// scopes. Workers can overlap, so the durations are not additive frame time.
// Accumulate per call, including early returns; no atomics on each page probe.
pub(super) static PAGE_PROBE_TOTAL: [std::sync::atomic::AtomicU64; 14] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 14];
pub(super) static PAGE_PROBE_MAX: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub(super) struct PageProbeSample {
    pub(super) start: std::time::Instant,
    pub(super) requested_pages: u64,
    pub(super) visited_pages: u64,
    pub(super) confirmed_resident_pages: u64,
    pub(super) query_calls: u64,
    pub(super) queried_pages: u64,
    pub(super) query_failures: u64,
    pub(super) fallback_reads: u64,
    pub(super) fallback_successes: u64,
    pub(super) fallback_failures: u64,
    pub(super) early_stops: u64,
    pub(super) query_ns: u64,
    pub(super) fallback_read_ns: u64,
    pub(super) max_query_ns: u64,
    pub(super) max_fallback_read_ns: u64,
}

impl PageProbeSample {
    pub(super) fn new(pages: usize) -> Self {
        Self {
            start: std::time::Instant::now(),
            requested_pages: pages as u64,
            visited_pages: 0,
            confirmed_resident_pages: 0,
            query_calls: 0,
            queried_pages: 0,
            query_failures: 0,
            fallback_reads: 0,
            fallback_successes: 0,
            fallback_failures: 0,
            early_stops: 0,
            query_ns: 0,
            fallback_read_ns: 0,
            max_query_ns: 0,
            max_fallback_read_ns: 0,
        }
    }
}

impl Drop for PageProbeSample {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        let readable_ns = self.start.elapsed().as_nanos() as u64;
        let totals = [
            1,
            self.requested_pages,
            self.visited_pages,
            self.confirmed_resident_pages,
            self.query_calls,
            self.queried_pages,
            self.query_failures,
            self.fallback_reads,
            self.fallback_successes,
            self.fallback_failures,
            self.early_stops,
            self.query_ns,
            self.fallback_read_ns,
            readable_ns,
        ];
        for (counter, value) in PAGE_PROBE_TOTAL.iter().zip(totals) {
            counter.fetch_add(value, Relaxed);
        }
        for (counter, value) in
            PAGE_PROBE_MAX
                .iter()
                .zip([self.max_query_ns, self.max_fallback_read_ns, readable_ns])
        {
            counter.fetch_max(value, Relaxed);
        }
    }
}

pub(crate) fn page_probe_profile_line(window_id: u64, frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if !crate::prep_profile::enabled() {
        return;
    }
    // Independent atomic drains are approximate window boundaries while workers
    // are active, matching texture_stage; do not infer exact per-window identities.
    let totals = PAGE_PROBE_TOTAL.each_ref().map(|v| v.swap(0, Relaxed));
    let maxima = PAGE_PROBE_MAX.each_ref().map(|v| v.swap(0, Relaxed));
    if totals.iter().chain(&maxima).all(|&value| value == 0) {
        return;
    }
    let [
        calls,
        requested_pages,
        visited_pages,
        confirmed_resident_pages,
        query_calls,
        queried_pages,
        query_failures,
        fallback_reads,
        fallback_successes,
        fallback_failures,
        early_stops,
        query_ns,
        fallback_read_ns,
        readable_ns,
    ] = totals;
    let [max_query_ns, max_fallback_read_ns, max_readable_ns] = maxima;
    tracing::info!(target: "scarlett_gpu::texture_profile", window_id, frames,
        calls, requested_pages, visited_pages, confirmed_resident_pages,
        query_calls, queried_pages, query_failures,
        fallback_reads, fallback_successes, fallback_failures, early_stops,
        query_ns, fallback_read_ns, readable_ns,
        max_query_ns, max_fallback_read_ns, max_readable_ns,
        query_ms_per_frame = query_ns as f64 / 1e6 / frames,
        fallback_read_ms_per_frame = fallback_read_ns as f64 / 1e6 / frames,
        readable_ms_per_frame = readable_ns as f64 / 1e6 / frames,
        "texture_page_probes");
}
