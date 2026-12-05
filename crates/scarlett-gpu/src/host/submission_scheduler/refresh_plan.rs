//! Capture and validate immutable refresh metadata before submission.
use super::*;
use crate::shadow::Shadow;
use std::sync::Arc;

// Metadata only: no guest bytes, Write Watch reset or GPU access here.
pub(super) struct RefreshSpanPlan {
    recordings: Vec<(usize, u64, u64, usize)>,
    spans: ByCopy<(Arc<Shadow>, usize, usize)>,
}
static REFRESH_PLAN_STATS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];
pub(in crate::host) fn refresh_plan_stats() -> [u64; 4] {
    REFRESH_PLAN_STATS
        .each_ref()
        .map(|n| n.swap(0, Ordering::Relaxed))
}
impl RefreshSpanPlan {
    pub(super) fn capture(runs: &[&HostList]) -> Option<Self> {
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| {
            std::env::var_os("SCARLETT_SUBMIT_REFRESH_PLAN").is_some_and(|v| v == "1")
        }) || !crate::watch::once()
            || runs.len() > 64
        {
            return None;
        }
        let started = std::time::Instant::now();
        let mut recordings = Vec::with_capacity(runs.len());
        let mut spans: ByCopy<(Arc<Shadow>, usize, usize)> = ByCopy::default();
        for &list in runs {
            if list.native_recording_open() {
                return None;
            }
            let epoch = list.epoch();
            let recording = list.recording_id();
            let deferred = list.deferred();
            for step in &deferred.copies {
                if let Step::Refresh(shadow, address, len) = step {
                    let end = address.checked_add(*len)?;
                    let span = spans
                        .entry(Arc::as_ptr(shadow) as usize)
                        .or_insert_with(|| (shadow.clone(), *address, end));
                    span.1 = span.1.min(*address);
                    span.2 = span.2.max(end);
                    if spans.len() > 4096 {
                        return None;
                    }
                }
            }
            if list.epoch() != epoch
                || list.recording_id() != recording
                || list.native_recording_open()
            {
                return None;
            }
            recordings.push((
                std::ptr::from_ref(list) as usize,
                recording,
                epoch,
                deferred.copies.len(),
            ));
        }
        REFRESH_PLAN_STATS[0].fetch_add(1, Ordering::Relaxed);
        REFRESH_PLAN_STATS[3].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Some(Self { recordings, spans })
    }
    pub(super) fn ranges(&self, runs: &[&HostList]) -> Option<Vec<(usize, usize)>> {
        if runs.len() != self.recordings.len()
            || !runs.iter().zip(&self.recordings).all(
                |(&list, &(identity, recording, epoch, count))| {
                    std::ptr::from_ref(list) as usize == identity
                        && list.recording_id() == recording
                        && list.epoch() == epoch
                        && !list.native_recording_open()
                        && list.deferred().copies.len() == count
                },
            )
        {
            REFRESH_PLAN_STATS[2].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        REFRESH_PLAN_STATS[1].fetch_add(1, Ordering::Relaxed);
        // Eligibility is mutable: resolve only under the submission lock.
        Some(
            self.spans
                .values()
                .filter(|(shadow, ..)| shadow.asked_ahead())
                .map(|(_, start, end)| (*start, *end))
                .collect(),
        )
    }
}
