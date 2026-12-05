//! Bound concurrent native PSO creation, not cache hits or shader translation.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};

struct Gate {
    limit: usize,
    adaptive: bool,
    active: Mutex<usize>,
    ready: Condvar,
    peak: AtomicU64,
    waits: AtomicU64,
    wait_us: AtomicU64,
}
impl Gate {
    const fn new(limit: usize) -> Self {
        Self {
            limit,
            adaptive: false,
            active: Mutex::new(0),
            ready: Condvar::new(),
            peak: AtomicU64::new(0),
            waits: AtomicU64::new(0),
            wait_us: AtomicU64::new(0),
        }
    }
    fn adaptive() -> Self {
        Self { adaptive: true, ..Self::new(4) }
    }
    fn effective_limit(&self) -> usize {
        if self.adaptive { memory_limit().min(self.limit) } else { self.limit }
    }
    fn enter(&self) -> Permit<'_> {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= self.effective_limit() {
            let began = std::time::Instant::now();
            let _span = crate::slow_profile::scope(
                "pipeline_library",
                "creation_gate_wait",
                self.limit as u64,
                "slots",
            );
            self.waits.fetch_add(1, Relaxed);
            active = self
                .ready
                .wait_while(active, |n| *n >= self.effective_limit())
                .unwrap_or_else(|e| e.into_inner());
            self.wait_us
                .fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        }
        *active += 1;
        self.peak.fetch_max(*active as u64, Relaxed);
        Permit(self)
    }
}
struct Permit<'a>(&'a Gate);
impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let mut n = self.0.active.lock().unwrap_or_else(|e| e.into_inner());
        *n -= 1;
        drop(n);
        self.0.ready.notify_one();
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Graphics,
    Compute,
}
struct Policy {
    shared: Option<Gate>,
    graphics: Option<Gate>,
    compute: Option<Gate>,
}
impl Policy {
    fn new(legacy: usize, graphics: Option<usize>, compute: Option<usize>) -> Self {
        fn limit(n: usize) -> Option<Gate> {
            (n != 0).then(|| Gate::new(n.min(32)))
        }
        if graphics.is_some() || compute.is_some() {
            Self {
                shared: None,
                graphics: limit(graphics.unwrap_or(0)),
                compute: limit(compute.unwrap_or(0)),
            }
        } else {
            Self {
                shared: limit(legacy),
                graphics: None,
                compute: None,
            }
        }
    }
    fn gate(&self, kind: Kind) -> Option<&Gate> {
        self.shared.as_ref().or(match kind {
            Kind::Graphics => self.graphics.as_ref(),
            Kind::Compute => self.compute.as_ref(),
        })
    }
}
static POLICY: OnceLock<Policy> = OnceLock::new();
fn policy() -> &'static Policy {
    POLICY.get_or_init(|| {
        let read = |name| {
            std::env::var(name)
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
        };
        let shared = read("SCARLETT_PSO_CREATE_LIMIT");
        let graphics = read("SCARLETT_GRAPHICS_PSO_CREATE_LIMIT");
        let compute = read("SCARLETT_COMPUTE_PSO_CREATE_LIMIT");
        if shared.is_none() && graphics.is_none() && compute.is_none()
            && crate::resource::pc_native_profile::enabled()
        {
            tracing::info!("adaptive native PSO creation gate enabled");
            Policy { shared: Some(Gate::adaptive()), graphics: None, compute: None }
        } else {
            Policy::new(shared.unwrap_or(0), graphics, compute)
        }
    })
}
// Reserve headroom for the title and driver. Always allow one creator to
// progress; this is admission control, not a guarantee of allocation success.
fn slots_for_memory(total: u64, physical_free: u64, commit_free: u64) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    let headroom = physical_free.min(commit_free);
    if total <= 16 * GIB || headroom < 4 * GIB { 1 }
    else if total <= 32 * GIB || headroom < 8 * GIB { 2 }
    else { 4 }
}

fn memory_limit() -> usize {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: initialized structure with correct size, writable for the call.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 { return 1; }
    slots_for_memory(m.ullTotalPhys, m.ullAvailPhys, m.ullAvailPageFile)
}

// Observe real driver concurrency even when the optional gate is disabled.
struct Activity {
    active: AtomicU64,
    peak: AtomicU64,
    started: AtomicU64,
    finished: AtomicU64,
}
impl Activity {
    const fn new() -> Self {
        Self {
            active: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            started: AtomicU64::new(0),
            finished: AtomicU64::new(0),
        }
    }
    fn enter(&self) -> Active<'_> {
        self.started.fetch_add(1, Relaxed);
        let active = self.active.fetch_add(1, Relaxed) + 1;
        self.peak.fetch_max(active, Relaxed);
        Active(self)
    }
}
struct Active<'a>(&'a Activity);
impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Relaxed);
        self.0.finished.fetch_add(1, Relaxed);
    }
}
static NATIVE: [Activity; 2] = [Activity::new(), Activity::new()];

pub(super) fn create<T>(kind: Kind, f: impl FnOnce() -> T) -> T {
    let (index, label) = match kind {
        Kind::Graphics => (0, "graphics_gate_admission"),
        Kind::Compute => (1, "compute_gate_admission"),
    };
    let _permit = {
        let _phase = crate::slow_profile::scope("pipeline_library", label, 0, "none");
        policy().gate(kind).map(Gate::enter)
    };
    let _active = NATIVE[index].enter();
    f()
}
pub(super) fn report() {
    let p = policy();
    for (class, activity) in ["graphics", "compute"].into_iter().zip(&NATIVE) {
        tracing::debug!(
            class,
            active = activity.active.load(Relaxed),
            peak = activity.peak.load(Relaxed),
            started = activity.started.load(Relaxed),
            finished = activity.finished.load(Relaxed),
            "native PSO creation concurrency"
        );
    }
    for (class, gate) in [
        ("shared", &p.shared),
        ("graphics", &p.graphics),
        ("compute", &p.compute),
    ] {
        if let Some(g) = gate {
            let active = g.active.try_lock().ok().map(|n| *n);
            tracing::debug!(
                class,
                limit = g.limit,
                effective_limit = g.effective_limit(),
                ?active,
                peak = g.peak.load(Relaxed),
                waits = g.waits.load(Relaxed),
                wait_us = g.wait_us.load(Relaxed),
                "PSO creation gate totals"
            );
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn memory_pressure_bounds_native_creators() {
        let g = 1024 * 1024 * 1024;
        assert_eq!(slots_for_memory(16*g, 12*g, 20*g), 1);
        assert_eq!(slots_for_memory(64*g, 3*g, 20*g), 1);
        assert_eq!(slots_for_memory(64*g, 20*g, 2*g), 1);
        assert_eq!(slots_for_memory(32*g, 12*g, 20*g), 2);
        assert_eq!(slots_for_memory(64*g, 12*g, 20*g), 4);
    }

    #[test]
    fn ungated_activity_tracks_overlap_and_unwind() {
        let activity = Activity::new();
        let a = activity.enter();
        let b = activity.enter();
        assert_eq!(activity.active.load(Relaxed), 2);
        drop(a);
        drop(b);
        let _ = std::panic::catch_unwind(|| {
            let _active = activity.enter();
            panic!("test unwind");
        });
        assert_eq!(activity.active.load(Relaxed), 0);
        assert_eq!(activity.peak.load(Relaxed), 2);
        assert_eq!(activity.started.load(Relaxed), 3);
        assert_eq!(activity.finished.load(Relaxed), 3);
    }

    #[test]
    fn native_creation_gate_bounds_concurrency() {
        let g = Gate::new(2);
        let a = g.enter();
        let b = g.enter();
        std::thread::scope(|s| {
            let (tx, rx) = std::sync::mpsc::channel();
            let gate = &g;
            let t = s.spawn(move || {
                let _p = gate.enter();
                tx.send(()).unwrap();
            });
            // Both slots remain owned until the caller releases one.
            assert!(
                rx.recv_timeout(std::time::Duration::from_millis(25))
                    .is_err()
            );
            drop(a);
            rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
            t.join().unwrap();
        });
        drop(b);
        assert_eq!(*g.active.lock().unwrap(), 0);
        assert_eq!(g.peak.load(Relaxed), 2);
    }
    #[test]
    fn split_creation_limits_do_not_share_permits() {
        let p = Policy::new(2, Some(1), Some(1));
        let g = p.gate(Kind::Graphics).unwrap();
        let c = p.gate(Kind::Compute).unwrap();
        assert!(!std::ptr::eq(g, c));
        let _graphics = g.enter();
        let _compute = c.enter();
        assert_eq!(*g.active.lock().unwrap(), 1);
        assert_eq!(*c.active.lock().unwrap(), 1);
        let legacy = Policy::new(2, None, None);
        assert!(std::ptr::eq(
            legacy.gate(Kind::Graphics).unwrap(),
            legacy.gate(Kind::Compute).unwrap()
        ));
        let bypass = Policy::new(2, Some(2), Some(0));
        assert!(bypass.gate(Kind::Compute).is_none());
    }
    #[test]
    fn native_creation_gate_releases_on_unwind() {
        let g = Gate::new(1);
        let result = std::panic::catch_unwind(|| {
            let _p = g.enter();
            panic!("test failure");
        });
        assert!(result.is_err());
        assert_eq!(*g.active.lock().unwrap(), 0);
        let _p = g.enter();
    }
}
