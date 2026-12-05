//! bake upload.
use super::*;

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`SCARLETT_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`SCARLETT_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
pub(super) fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        (
            ms("SCARLETT_EARLY_TEXTURES_MS", 12),
            ms("SCARLETT_BAKE_TEXTURES_MS", 1500),
        )
    })
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`SCARLETT_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
pub(super) fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`SCARLETT_RECHECK_SOON=0`: after four, as
/// before).
pub(super) fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
pub(super) const BAKE_AHEAD: [u64; 2] = [12, 2];

/// Free-threaded wrapper around a reusable upload-only [`HostList`] protected
/// by [`BAKE_UPLOAD`]. D3D12 command allocators, lists, and retained COM
/// resources are free-threaded when externally synchronized.
pub(super) struct BakeList {
    pub(super) list: HostList,
    pub(super) scratch: BakeSync,
}
impl BakeList {
    pub(super) fn new(list: HostList) -> Self {
        Self {
            list,
            scratch: BakeSync::default(),
        }
    }
}
// SAFETY: accessed exclusively under `BAKE_UPLOAD`'s mutex.
unsafe impl Send for BakeList {}

/// Serializes synchronous one-shot ped/decoration bake uploads across
/// concurrent `SCARLETT_THIN=1` recording threads and owns the reusable
/// upload-only host command list.
pub(super) static BAKE_UPLOAD: std::sync::Mutex<Option<BakeList>> = std::sync::Mutex::new(None);

mod batch;
#[cfg(test)]
pub(super) use batch::{BAKE_UPLOAD_BATCH_BYTES, BAKE_UPLOAD_BATCH_TEXTURES};
pub(super) use batch::{
    BakeUploadBatch, bake_preparation_elapsed, complete_bake_batch, queue_bake_promotion,
};

pub(super) struct PauseBakeRecording {
    pub(super) budget: Option<(u64, u64, bool)>,
    pub(super) baking: bool,
}

impl PauseBakeRecording {
    pub(super) fn new() -> Self {
        Self {
            budget: PASS_BUDGET.replace(None),
            baking: crate::texture::BAKING.replace(false),
        }
    }
}

impl Drop for PauseBakeRecording {
    fn drop(&mut self) {
        PASS_BUDGET.set(self.budget);
        crate::texture::BAKING.set(self.baking);
    }
}

/// Pending descriptor publications for a synchronous bake upload pass: slots
/// stay on `neutral()` (or their previous compatible view) until the dedicated
/// upload list has finished executing on the host GPU.
#[derive(Default)]
pub(super) struct BakeSync {
    pub(super) publish: Vec<(u32, u64, u64)>,
    pub(super) keep: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    keep_index:
        std::collections::HashSet<usize, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    pub(super) batch: BakeUploadBatch,
    pub(super) flush_time: std::time::Duration,
}

/// A retained Arc prevents reuse of its allocation address until flush.
fn retain_once<T, S: std::hash::BuildHasher>(
    items: &mut Vec<std::sync::Arc<T>>,
    index: &mut std::collections::HashSet<usize, S>,
    item: std::sync::Arc<T>,
) {
    if index.insert(std::sync::Arc::as_ptr(&item) as usize) {
        items.push(item);
    }
}

impl BakeSync {
    /// Only call after a successful final flush: reset pass accounting
    /// and keep bounded scratch capacity, never live resource ownership.
    pub(super) fn recycle(mut self) -> Self {
        debug_assert!(
            self.publish.is_empty() && self.keep.is_empty() && self.keep_index.is_empty()
        );
        self.flush_time = Default::default();
        self.batch = Default::default();
        if self.publish.capacity() > 8192 {
            self.publish = Vec::new();
        }
        if self.keep.capacity() > 8192 {
            self.keep = Vec::new();
        }
        if self.keep_index.capacity() > 8192 {
            self.keep_index = Default::default();
        }
        self
    }

    pub(super) fn retain_texture(&mut self, copy: std::sync::Arc<crate::resource::HostTexture>) {
        retain_once(&mut self.keep, &mut self.keep_index, copy);
    }

    pub(super) fn uploaded(
        &mut self,
        bytes: u64,
        list: &HostList,
        heap: &crate::descriptor::host::HostHeap,
    ) {
        if self.batch.record(bytes)
            && let Some(gpu) = crate::host::host()
        {
            self.flush(gpu, list, heap);
        }
    }

    // Close, execute and reset remain one ordered transaction. Split the
    // profiling scopes to attribute a stall to recording, GPU wait or reset.
    fn finish_recorded_upload(gpu: &crate::host::Host, list: &HostList) {
        {
            let _phase = crate::slow_profile::scope("bake_upload", "close_list", 0, "none");
            list.close();
        }
        {
            let _phase = crate::slow_profile::scope("bake_upload", "execute_and_wait", 0, "none");
            gpu.execute_sync_internal(list);
        }
        {
            let _phase = crate::slow_profile::scope("bake_upload", "reset_list", 0, "none");
            list.reset();
        }
    }

    pub(super) fn flush(
        &mut self,
        gpu: &crate::host::Host,
        list: &HostList,
        heap: &crate::descriptor::host::HostHeap,
    ) {
        let began = std::time::Instant::now();
        let batch = std::mem::take(&mut self.batch);
        let pending = self.publish.len();
        let recorded = list.has_recorded_work();
        // Match the old final flush's execution context, including during
        // intermediate batches. Resume the same preparation scope afterward.
        let recording = PauseBakeRecording::new();
        complete_bake_batch(
            &mut self.publish,
            || {
                if recorded {
                    Self::finish_recorded_upload(gpu, list);
                } else if pending != 0 {
                    let _phase = crate::slow_profile::scope(
                        "bake_upload",
                        "settle_existing_fence",
                        pending as u64,
                        "slots",
                    );
                    crate::host::settle_for_fence();
                }
            },
            |(index, handle, key)| {
                let _ = heap.publish_uploaded_slot(index, handle, key);
            },
        );
        {
            let _phase = crate::slow_profile::scope(
                "bake_upload",
                "publish_view_changes",
                pending as u64,
                "slots",
            );
            heap.texture_views_remade();
            heap.texture_slots_flip();
        }
        {
            let _phase = crate::slow_profile::scope(
                "bake_upload",
                "release_retained_textures",
                self.keep.len() as u64,
                "textures",
            );
            self.keep.clear();
            self.keep_index.clear();
        }
        drop(recording);
        let elapsed = began.elapsed();
        self.flush_time += elapsed;
        if crate::texture::texture_profile() && (recorded || pending != 0) {
            tracing::info!(target: "scarlett_gpu::texture_profile",
                logical_bytes = batch.logical_bytes, textures = batch.textures,
                pending_publications = pending, recorded,
                flush_us = elapsed.as_micros() as u64, "bake_upload_batch");
        }
    }
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 7] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    "fa455c8a3c32577b",
    "d126bcae5d5d8d26",
    "fcee612943c008e0",
];

/// Geometry stages shared by every ped texture compositor / decoration bake
/// permutation (`vertex 089d6271be6650ef` fullscreen-triangle ped baker and
/// `mesh d4111a6e6ea49d91` decoration projection mesh), catching pixel-shader
/// permutations beyond `BAKE_PIXEL_SHADERS`.
pub(super) const BAKE_GEOMETRY_SHADERS: [&str; 2] = ["089d6271be6650ef", "d4111a6e6ea49d91"];

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

#[cfg(test)]
#[test]
fn bake_retention_deduplicates_and_can_retain_again_after_flush() {
    use std::{collections::HashSet, sync::Arc};
    let a = Arc::new(1);
    let b = Arc::new(2);
    let mut items = Vec::new();
    let mut index = HashSet::new();
    retain_once(&mut items, &mut index, a.clone());
    retain_once(&mut items, &mut index, a.clone());
    retain_once(&mut items, &mut index, b.clone());
    assert_eq!(items.len(), 2);
    assert_eq!(Arc::strong_count(&a), 2);
    items.clear();
    index.clear();
    assert_eq!(Arc::strong_count(&a), 1);
    retain_once(&mut items, &mut index, a.clone());
    assert_eq!(items.len(), 1);
    assert_eq!(Arc::strong_count(&a), 2);
}
