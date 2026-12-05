//! Tracks CPU pointer exposure at the guest buffer ABI without storing bytes.
//! This is an ownership boundary for declared Map/Unmap lifetimes, NOT proof
//! that direct title pointers are absent or that a GPU range is exclusive.
//! Nested D3D12 maps share one pointer; only the last Unmap ends exposure.
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

// Live exposed objects, live Map depth, peak live objects, Map count,
// Unmap count, unpaired Unmaps, dropped while mapped, invalid Map ranges.
static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

pub(crate) fn stats() -> [u64; 8] {
    STATS.each_ref().map(|n| n.load(Relaxed))
}

#[derive(Default)]
pub(super) struct CpuPointerExposure {
    depth: Mutex<u32>,
}

impl CpuPointerExposure {
    /// Successful Maps may be nested. Track one logical exposure rather than
    /// pretending a nested call has acquired a new independent allocation.
    pub(super) fn begin(&self) -> bool {
        let mut depth = self.depth.lock().unwrap_or_else(|e| e.into_inner());
        let Some(next) = depth.checked_add(1) else { return false; };
        if *depth == 0 {
            let owners = STATS[0].fetch_add(1, Relaxed) + 1;
            STATS[2].fetch_max(owners, Relaxed);
        }
        *depth = next;
        STATS[1].fetch_add(1, Relaxed);
        STATS[3].fetch_add(1, Relaxed);
        true
    }

    /// Keep the exposure live until the written-range publication returns.
    /// This serializes Map/Unmap bookkeeping for one object, without holding
    /// any global pointer registry lock across memory-watch callbacks.
    pub(super) fn end(&self, publish: impl FnOnce(bool)) {
        let mut depth = self.depth.lock().unwrap_or_else(|e| e.into_inner());
        let paired = *depth != 0;
        publish(paired);
        STATS[4].fetch_add(1, Relaxed);
        if !paired {
            STATS[5].fetch_add(1, Relaxed);
            return;
        }
        *depth -= 1;
        STATS[1].fetch_sub(1, Relaxed);
        if *depth == 0 { STATS[0].fetch_sub(1, Relaxed); }
    }

    pub(super) fn invalid_map() { STATS[7].fetch_add(1, Relaxed); }
}

impl Drop for CpuPointerExposure {
    fn drop(&mut self) {
        let depth = *self.depth.get_mut().unwrap_or_else(|e| e.into_inner());
        if depth != 0 {
            // D3D12 allows lifetime mappings to end at final release. Record
            // this separately; never misreport it as an exclusive access.
            STATS[0].fetch_sub(1, Relaxed);
            STATS[1].fetch_sub(u64::from(depth), Relaxed);
            STATS[6].fetch_add(1, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_exposure_stays_live_until_last_publication() {
        let owner = CpuPointerExposure::default();
        assert!(owner.begin());
        assert!(owner.begin());
        assert_eq!(*owner.depth.lock().unwrap(), 2);
        owner.end(|paired| assert!(paired));
        assert_eq!(*owner.depth.lock().unwrap(), 1);
        owner.end(|paired| assert!(paired));
        assert_eq!(*owner.depth.lock().unwrap(), 0);
        owner.end(|paired| assert!(!paired));
        assert_eq!(*owner.depth.lock().unwrap(), 0);
        assert!(owner.begin());
        assert_eq!(*owner.depth.lock().unwrap(), 1);
    }

    #[test]
    fn mapping_depth_is_checked_without_wrap() {
        let owner = CpuPointerExposure::default();
        *owner.depth.lock().unwrap() = u32::MAX;
        assert!(!owner.begin());
        assert_eq!(*owner.depth.lock().unwrap(), u32::MAX);
        // Synthetic depth never contributed to global counters.
        *owner.depth.lock().unwrap() = 0;
    }
}
