//! Batch limits and ordered publication helpers.
// Bound command recording, not the total required work. One texture is indivisible;
// the byte threshold is logical source data, not padded D3D12 allocation size.
pub(in crate::draw) const BAKE_UPLOAD_BATCH_BYTES: u64 = 32 << 20;
pub(in crate::draw) const BAKE_UPLOAD_BATCH_TEXTURES: u64 = 256;

#[derive(Default)]
pub(in crate::draw) struct BakeUploadBatch {
    pub(in crate::draw) logical_bytes: u64,
    pub(in crate::draw) textures: u64,
}

impl BakeUploadBatch {
    pub(in crate::draw) fn record(&mut self, bytes: u64) -> bool {
        self.record_with(
            || {
                static GROW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let grow = *GROW.get_or_init(|| {
                    std::env::var_os("SCARLETT_BAKE_BATCH_GROWTH").is_some_and(|v| v == "1")
                }) && crate::residency::headroom().is_some_and(|v| v >= 256 << 20)
                    && !crate::residency::pressured()
                    && !crate::residency::shared_tight()
                    && !crate::residency::upload_refused()
                    && !crate::residency::commit_tight();
                grow
            },
            bytes,
        )
    }

    fn record_with(&mut self, growth: impl FnOnce() -> bool, bytes: u64) -> bool {
        self.logical_bytes = self.logical_bytes.saturating_add(bytes);
        self.textures = self.textures.saturating_add(1);
        if !self.reaches(1) {
            return false;
        }
        self.reaches(2) || !growth()
    }

    fn reaches(&self, factor: u64) -> bool {
        self.logical_bytes >= BAKE_UPLOAD_BATCH_BYTES * factor
            || self.textures >= BAKE_UPLOAD_BATCH_TEXTURES * factor
    }

    #[cfg(test)]
    fn record_with_growth(&mut self, bytes: u64, grow: bool) -> bool {
        self.record_with(|| grow, bytes)
    }
}

// Queue a promoted descriptor before a threshold can flush its upload.
// A promotion with no newly recorded copy must still survive to a final flush.
pub(in crate::draw) fn queue_bake_promotion<T>(
    pending: &mut Vec<T>,
    batch: &mut BakeUploadBatch,
    item: T,
    uploaded_bytes: Option<u64>,
) -> bool {
    pending.push(item);
    uploaded_bytes.is_some_and(|bytes| batch.record(bytes))
}

// Completion includes the GPU fence and list reset. Do not drain pending keys
// until that completes: a failed upload must never expose its descriptors.
pub(in crate::draw) fn complete_bake_batch<T>(
    pending: &mut Vec<T>,
    complete: impl FnOnce(),
    mut publish: impl FnMut(T),
) {
    complete();
    for item in pending.drain(..) {
        publish(item);
    }
}

pub(in crate::draw) fn bake_preparation_elapsed(
    wall: std::time::Duration,
    flushes: std::time::Duration,
) -> std::time::Duration {
    wall.saturating_sub(flushes)
}

#[cfg(test)]
#[test]
fn bake_growth_respects_base_limit_when_pressure_returns() {
    let mut batch = BakeUploadBatch::default();
    assert!(!batch.record_with_growth(32 << 20, true));
    assert!(batch.record_with_growth(1, false));
    let mut batch = BakeUploadBatch::default();
    assert!(batch.record_with_growth(64 << 20, true));
}

#[cfg(test)]
#[test]
fn growth_pressure_queries_only_when_they_can_affect_flush() {
    for size in [0, 4096, 1 << 20, 32 << 20, 64 << 20, u64::MAX] {
        let mut batch = BakeUploadBatch::default();
        let mut bytes = 0u64;
        let mut textures = 0u64;
        for i in 0..600 {
            let growth = i % 3 != 0;
            bytes = bytes.saturating_add(size);
            textures += 1;
            let factor = if growth { 2 } else { 1 };
            let expected = bytes >= BAKE_UPLOAD_BATCH_BYTES * factor
                || textures >= BAKE_UPLOAD_BATCH_TEXTURES * factor;
            let mut calls = 0;
            assert_eq!(
                batch.record_with(
                    || {
                        calls += 1;
                        growth
                    },
                    size
                ),
                expected
            );
            let base = bytes >= BAKE_UPLOAD_BATCH_BYTES || textures >= BAKE_UPLOAD_BATCH_TEXTURES;
            let max =
                bytes >= 2 * BAKE_UPLOAD_BATCH_BYTES || textures >= 2 * BAKE_UPLOAD_BATCH_TEXTURES;
            assert_eq!(calls, usize::from(base && !max));
            if expected {
                batch = Default::default();
                bytes = 0;
                textures = 0;
            }
        }
    }
}
