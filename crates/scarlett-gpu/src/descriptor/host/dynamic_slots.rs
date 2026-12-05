//! dynamic slots for HostHeap.
use super::*;

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let mut guard = {
            let _wait =
                crate::slow_profile::scope("lock_wait", "HostHeap::dynamic", u64::from(n), "slots");
            self.next.lock().unwrap_or_else(|e| e.into_inner())
        };
        let hold =
            crate::slow_profile::scope("lock_hold", "HostHeap::dynamic", u64::from(n), "slots");
        let enough = self.free.load(std::sync::atomic::Ordering::Relaxed) >= n
            && n < self.too_long.load(std::sync::atomic::Ordering::Relaxed);
        let found = if enough { guard.take(n) } else { None };
        let Some(first) = found else {
            if enough {
                self.too_long
                    .fetch_min(n as u32, std::sync::atomic::Ordering::Relaxed);
            }
            drop(guard);
            drop(hold);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(n, capacity=self.dynamic,
                    free=self.free.load(std::sync::atomic::Ordering::Relaxed),
                    contiguous_failure= enough,
                    "no free dynamic descriptor slots: a table is not made")
            });
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::DynamicNs,
            started.elapsed().as_nanos() as u64,
        );
        let previous_free = self
            .free
            .fetch_sub(n as u32, std::sync::atomic::Ordering::Relaxed);
        if crate::descriptor::pressure_on() {
            let used = self.dynamic - previous_free + n as u32;
            if used > self.dynamic_peak.load(std::sync::atomic::Ordering::Relaxed) {
                self.dynamic_peak
                    .store(used, std::sync::atomic::Ordering::Relaxed);
            }
        }
        drop(guard);
        drop(hold);
        self.dynamic_base.checked_add(first)
    }

    #[cfg(test)]
    pub(crate) fn dynamic_free_for_test(&self) -> u32 {
        self.free.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn dynamic_capacity(&self) -> u32 {
        self.dynamic
    }

    /// The full guest namespace, independent of physical residency.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        if scarlett_shader::emit::native_view_extents() && self.extent_slots == 0 { return None; }
        self.strides.as_ref().map(|s| s.1)
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.0)
    }
}
