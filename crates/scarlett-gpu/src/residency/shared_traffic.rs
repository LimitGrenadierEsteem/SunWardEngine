//! Cumulative shared-memory allocation diagnostics.
use std::sync::atomic::{AtomicU64, Ordering};

// Cumulative traffic, not live resident bytes. No heap allocations on OOM paths.
struct SharedTraffic {
    ok_count: AtomicU64,
    ok_bytes: AtomicU64,
    fail_count: AtomicU64,
    fail_bytes: AtomicU64,
}
impl SharedTraffic {
    const fn new() -> Self {
        Self {
            ok_count: AtomicU64::new(0),
            ok_bytes: AtomicU64::new(0),
            fail_count: AtomicU64::new(0),
            fail_bytes: AtomicU64::new(0),
        }
    }
}
const SHARED_CLASSES: [&str; 5] = ["shadow", "host", "memory", "diagnostic", "other"];
static SHARED_TRAFFIC: [SharedTraffic; 5] = [const { SharedTraffic::new() }; 5];

fn shared_class(file: &str) -> usize {
    let file = file.rsplit(['/', '\\']).next().unwrap_or(file);
    match file {
        "shadow.rs" => 0,
        "host.rs" => 1,
        "memory.rs" => 2,
        "upcheck.rs" | "stamps.rs" => 3,
        _ => 4,
    }
}

pub(crate) fn record_shared_allocation(caller: &std::panic::Location<'_>, bytes: u64, ok: bool) {
    let t = &SHARED_TRAFFIC[shared_class(caller.file())];
    let (count, total) = if ok {
        (&t.ok_count, &t.ok_bytes)
    } else {
        (&t.fail_count, &t.fail_bytes)
    };
    count.fetch_add(1, Ordering::Relaxed);
    total.fetch_add(bytes, Ordering::Relaxed);
}

pub(crate) fn shared_failure_totals() -> [u64; 2] {
    SHARED_TRAFFIC.iter().fold([0u64; 2], |[count, bytes], t| {
        [
            count.saturating_add(t.fail_count.load(Ordering::Relaxed)),
            bytes.saturating_add(t.fail_bytes.load(Ordering::Relaxed)),
        ]
    })
}
// Allocation failure counts by phase.
static SHARED_FAILURE_PHASES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) fn record_shared_failure_phase(phase: &str) {
    let i = match phase {
        "create" => 0,
        "resident" => 1,
        "mapped" => 2,
        "map" => 3,
        _ => return,
    };
    SHARED_FAILURE_PHASES[i].fetch_add(1, Ordering::Relaxed);
}
pub(crate) fn shared_failure_phases() -> [u64; 4] {
    SHARED_FAILURE_PHASES
        .each_ref()
        .map(|v| v.load(Ordering::Relaxed))
}

pub(crate) fn log_shared_traffic() {
    for (name, t) in SHARED_CLASSES.iter().zip(&SHARED_TRAFFIC) {
        let ok = t.ok_count.load(Ordering::Relaxed);
        let failed = t.fail_count.load(Ordering::Relaxed);
        if ok == 0 && failed == 0 {
            continue;
        }
        tracing::info!(
            class = *name,
            successful = ok,
            failed,
            allocated_mib = t.ok_bytes.load(Ordering::Relaxed) >> 20,
            failed_requested_mib = t.fail_bytes.load(Ordering::Relaxed) >> 20,
            "shared allocation traffic (cumulative)"
        );
    }
}
