//! Refresh of already-uploaded ordinary textures at the submission boundary.
//! The immutable source is owned by the submission, never by the mutable
//! staging cache. Adapted from VIctory-NVIDIA 5d6bd84.
use super::*;
use std::sync::atomic::Ordering::{Acquire, Release};

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_PRELUDE").is_some_and(|v| v == "1"))
}

impl Staging {
    pub(crate) fn prelude_due(&self) -> bool {
        self.uploaded.load(Acquire) && self.dirty.load(Acquire)
    }

    pub(crate) fn prelude_bytes(&self) -> u64 {
        self.bytes
    }

    /// Snapshot and record under the same staging lock used by refresh.
    /// The destination is exclusively leased to this submission, and never
    /// overwritten by later lists. The callback records all subresources
    /// before the dirty state is acknowledged.
    pub(crate) fn snapshot_prelude(&self, record: impl FnOnce(*const u8, usize) -> bool) -> bool {
        let last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        if !self.prelude_due() {
            return false;
        }
        let Ok(bytes) = usize::try_from(self.bytes) else {
            return false;
        };
        if bytes == 0 || !record(self.data.cast_const(), bytes) {
            return false;
        }
        *self.holds.lock().unwrap_or_else(|e| e.into_inner()) =
            last.hash.map(|hash| (self.first, hash));
        self.dirty.store(false, Release);
        true
    }

    pub(crate) fn record_prelude_regions(
        &self,
        command: &ID3D12GraphicsCommandList,
        texture: &ID3D12Resource,
        source: &ID3D12Resource,
        offset: u64,
    ) {
        super::upload_recording::record_regions(command, texture, self, source, offset, |_, _| {});
    }
}
