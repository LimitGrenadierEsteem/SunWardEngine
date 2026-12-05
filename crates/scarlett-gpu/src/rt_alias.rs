//! Conservative admission policy for future render-target heap aliasing.
//! The existing texture pool is NOT a writable-target allocator.
//! An audit is not proof of GPU completion or permission to recycle memory.

#[cfg(windows)]
mod allocator;
#[cfg(windows)]
mod arena;
#[cfg(windows)]
mod backing;
#[cfg(windows)]
pub(crate) mod generations;
#[cfg(windows)]
mod indirection;
#[cfg(windows)]
pub(crate) mod lease;
#[cfg(all(windows, test))]
mod placed;
mod policy;
mod registry;
#[cfg(windows)]
pub(crate) mod runtime;
#[cfg(windows)]
mod scheduler;
#[cfg(windows)]
pub(crate) mod snapshot_flight;
#[cfg(windows)]
mod transaction;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Evidence {
    pub lifetime_known: bool,
    pub previous_gpu_work_completed: bool,
    pub compatible_heap_properties: bool,
    pub aliasing_barrier_inserted: bool,
    pub descriptor_generation_valid: bool,
    pub no_pending_readback: bool,
    pub no_unsubmitted_or_future_use: bool,
    pub initialization_ordered: bool,
}

impl Evidence {
    pub(crate) fn permits_activation(self) -> bool {
        self.lifetime_known
            && self.previous_gpu_work_completed
            && self.compatible_heap_properties
            && self.aliasing_barrier_inserted
            && self.descriptor_generation_valid
            && self.no_pending_readback
            && self.no_unsubmitted_or_future_use
            && self.initialization_ordered
    }
}

// D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | ALLOW_DEPTH_STENCIL |
// ALLOW_UNORDERED_ACCESS. UAV textures are excluded conservatively as well.
pub(crate) const fn writable(flags: u32) -> bool {
    flags & 0x7 != 0
}

#[cfg(windows)]
pub(crate) fn guest_candidate(
    flags: u32,
    dimension: u32,
    samples: u32,
    layers: u32,
    mips: u32,
    reserved: bool,
) {
    if !runtime::enabled() || !writable(flags) {
        return;
    }
    let candidate = policy::Candidate {
        flags,
        dimension,
        samples,
        layers,
        mips,
        reserved,
        ..Default::default()
    };
    let reason = candidate
        .classify(true)
        .expect_err("guest has no explicit transient contract");
    runtime::guest_fallback(reason);
}

#[cfg(windows)]
mod audit {
    use super::*;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    static CREATED: AtomicU64 = AtomicU64::new(0);
    static DROPPED: AtomicU64 = AtomicU64::new(0);
    static CREATED_BYTES: AtomicU64 = AtomicU64::new(0);
    static DROPPED_BYTES: AtomicU64 = AtomicU64::new(0);
    static POOL_REJECTED: AtomicU64 = AtomicU64::new(0);

    fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("SCARLETT_RT_ALIAS_AUDIT").is_some_and(|v| v == "1"))
    }

    pub(crate) fn created(flags: u32, serial: u64, bytes: u64) {
        if !writable(flags) || !enabled() {
            return;
        }
        // No real allocator supplies these proofs yet. Never infer them from
        // a guest address, a HostTexture serial or a moment in time.
        debug_assert!(!Evidence::default().permits_activation());
        CREATED.fetch_add(1, Relaxed);
        CREATED_BYTES.fetch_add(bytes, Relaxed);
        tracing::trace!(
            serial,
            bytes,
            flags,
            "rt alias audit: host wrapper created; dedicated backing"
        );
    }

    pub(crate) fn dropped(flags: u32, serial: u64, bytes: u64) {
        if !writable(flags) || !enabled() {
            return;
        }
        super::runtime::dropped(serial);
        DROPPED.fetch_add(1, Relaxed);
        DROPPED_BYTES.fetch_add(bytes, Relaxed);
        // Wrapper drop is not a GPU fence and does not authorize recycling.
        tracing::trace!(
            serial,
            bytes,
            flags,
            "rt alias audit: host wrapper dropped; no reuse permission"
        );
    }

    pub(crate) fn reject_legacy_pool(flags: u32) -> bool {
        if !writable(flags) {
            return false;
        }
        if enabled() {
            POOL_REJECTED.fetch_add(1, Relaxed);
        }
        true
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn report() {
        if !enabled() {
            return;
        }
        super::runtime::report();
        tracing::info!(
            created = CREATED.load(Relaxed),
            dropped = DROPPED.load(Relaxed),
            created_bytes = CREATED_BYTES.load(Relaxed),
            dropped_bytes = DROPPED_BYTES.load(Relaxed),
            legacy_pool_rejected = POOL_REJECTED.load(Relaxed),
            physical_aliasing_enabled = false,
            "rt alias audit (wrapper lifetime only; cumulative counters)"
        );
    }
}
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) use audit::report;
#[cfg(windows)]
pub(crate) use audit::{created, dropped, reject_legacy_pool};

#[cfg(test)]
mod tests {
    use super::*;

    fn complete() -> Evidence {
        Evidence {
            lifetime_known: true,
            previous_gpu_work_completed: true,
            compatible_heap_properties: true,
            aliasing_barrier_inserted: true,
            descriptor_generation_valid: true,
            no_pending_readback: true,
            no_unsubmitted_or_future_use: true,
            initialization_ordered: true,
        }
    }

    #[test]
    fn unknown_is_denied() {
        assert!(!Evidence::default().permits_activation());
    }

    #[test]
    fn every_proof_is_mandatory() {
        let all = complete();
        assert!(all.permits_activation());
        for incomplete in [
            Evidence {
                lifetime_known: false,
                ..all
            },
            Evidence {
                previous_gpu_work_completed: false,
                ..all
            },
            Evidence {
                compatible_heap_properties: false,
                ..all
            },
            Evidence {
                aliasing_barrier_inserted: false,
                ..all
            },
            Evidence {
                descriptor_generation_valid: false,
                ..all
            },
            Evidence {
                no_pending_readback: false,
                ..all
            },
            Evidence {
                no_unsubmitted_or_future_use: false,
                ..all
            },
            Evidence {
                initialization_ordered: false,
                ..all
            },
        ] {
            assert!(!incomplete.permits_activation());
        }
    }

    #[test]
    fn writable_resources_are_not_legacy_pool_candidates() {
        for flags in 0..16 {
            assert_eq!(writable(flags), flags & 7 != 0);
        }
        assert!(!writable(0x10));
    }
}
