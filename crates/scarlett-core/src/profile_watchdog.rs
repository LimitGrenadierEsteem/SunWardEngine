//! Bounded independent watchdog for instrumented scopes. It reports a
//! long-running call once, without cancelling work or acquiring GPU locks.
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicU64, Ordering::Relaxed},
};
use std::time::{Duration, Instant};
const CAPACITY: usize = 512;
#[derive(Clone, Copy)]
struct Active {
    id: u64,
    name: &'static str,
    thread: std::thread::ThreadId,
    start: Instant,
    reported: bool,
}
static ACTIVE: Mutex<[Option<Active>; CAPACITY]> = Mutex::new([None; CAPACITY]);
static LOST: AtomicU64 = AtomicU64::new(0);
fn timeout() -> Option<Duration> {
    static LIMIT: OnceLock<Option<Duration>> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("SCARLETT_PROFILE_WATCHDOG_MS")
            .ok()?
            .parse::<u64>()
            .ok()
            .filter(|&v| v != 0)
            .map(|v| Duration::from_millis(v.clamp(100, 600000)))
    })
}
fn mark_due(slots: &mut [Option<Active>], now: Instant, limit: Duration, out: &mut Vec<Active>) {
    for item in slots.iter_mut().flatten() {
        if !item.reported && now.saturating_duration_since(item.start) >= limit {
            item.reported = true;
            out.push(*item);
        }
    }
}
fn monitor(limit: Duration) {
    let mut due = Vec::with_capacity(CAPACITY);
    loop {
        std::thread::sleep(Duration::from_millis(250));
        let now = Instant::now();
        if let Ok(mut slots) = ACTIVE.try_lock() {
            mark_due(&mut *slots, now, limit, &mut due);
        }
        for a in due.drain(..) {
            tracing::warn!(target:"scarlett_core::profile_watchdog",call_id=a.id,method=a.name,thread=?a.thread,
                elapsed_ms=now.saturating_duration_since(a.start).as_millis() as u64,"long_running_method");
        }
        let lost = LOST.swap(0, Relaxed);
        if lost != 0 {
            tracing::debug!(target:"scarlett_core::profile_watchdog",lost,"watchdog_registration_overflow");
        }
    }
}
pub(super) struct Ticket {
    index: usize,
    id: u64,
}
impl Ticket {
    pub(super) fn begin(id: u64, name: &'static str, start: Instant) -> Option<Self> {
        let limit = timeout()?;
        static STARTED: OnceLock<bool> = OnceLock::new();
        if !*STARTED.get_or_init(|| {
            std::thread::Builder::new()
                .name("sunward-profile-watchdog".into())
                .spawn(move || monitor(limit))
                .is_ok()
        }) {
            return None;
        }
        let Ok(mut slots) = ACTIVE.try_lock() else {
            LOST.fetch_add(1, Relaxed);
            return None;
        };
        let Some(index) = slots.iter().position(Option::is_none) else {
            LOST.fetch_add(1, Relaxed);
            return None;
        };
        slots[index] = Some(Active {
            id,
            name,
            thread: std::thread::current().id(),
            start,
            reported: false,
        });
        Some(Self { index, id })
    }
}
impl Drop for Ticket {
    fn drop(&mut self) {
        let mut slots = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        if slots[self.index].is_some_and(|x| x.id == self.id) {
            slots[self.index] = None;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn watchdog_reports_active_method_once() {
        let now = Instant::now();
        let a = Active {
            id: 1,
            name: "test",
            thread: std::thread::current().id(),
            start: now,
            reported: false,
        };
        let mut slots = [Some(a), None];
        let mut due = Vec::new();
        let limit = Duration::from_millis(100);
        mark_due(&mut slots, now + Duration::from_millis(99), limit, &mut due);
        assert!(due.is_empty());
        mark_due(&mut slots, now + limit, limit, &mut due);
        assert_eq!(due.len(), 1);
        mark_due(&mut slots, now + limit * 2, limit, &mut due);
        assert_eq!(due.len(), 1);
    }
}
