//! Opt-in mutex owner/hold diagnostics. Observed owner is a snapshot, not
//! a proof of which thread ultimately delayed acquisition.
use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, MutexGuard};
#[cfg(feature = "diagnostics")]
use std::sync::{
    OnceLock,
    atomic::{AtomicU64, Ordering},
};
#[cfg(feature = "diagnostics")]
use std::time::Instant;

pub struct OwnerMutex<T> {
    inner: Mutex<T>,
    #[cfg(feature = "diagnostics")]
    name: &'static str,
    #[cfg(feature = "diagnostics")]
    owner: AtomicU64,
    #[cfg(feature = "diagnostics")]
    next_report_ms: AtomicU64,
}
impl<T> OwnerMutex<T> {
    pub const fn new(value: T, name: &'static str) -> Self {
        #[cfg(not(feature = "diagnostics"))]
        let _ = name;
        Self {
            inner: Mutex::new(value),
            #[cfg(feature = "diagnostics")]
            name,
            #[cfg(feature = "diagnostics")]
            owner: AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            next_report_ms: AtomicU64::new(0),
        }
    }
    pub fn lock(&self) -> OwnerGuard<'_, T> {
        #[cfg(feature = "diagnostics")]
        let start = enabled().then(Instant::now);
        #[cfg(feature = "diagnostics")]
        let observed_owner = if start.is_some() {
            self.owner.load(Ordering::Acquire)
        } else {
            0
        };
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let acquired = start.map(|_| Instant::now());
        #[cfg(feature = "diagnostics")]
        let tid = if acquired.is_some() { thread_id() } else { 0 };
        #[cfg(feature = "diagnostics")]
        if acquired.is_some() {
            self.owner.store(tid, Ordering::Release);
        }
        OwnerGuard {
            guard: Some(guard),
            #[cfg(feature = "diagnostics")]
            mutex: self,
            #[cfg(feature = "diagnostics")]
            start,
            #[cfg(feature = "diagnostics")]
            acquired,
            #[cfg(feature = "diagnostics")]
            tid,
            #[cfg(feature = "diagnostics")]
            observed_owner,
        }
    }
}
#[cfg(feature = "diagnostics")]
fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_LOCK_OWNER_PROFILE").is_some_and(|x| x == "1"))
        && tracing::enabled!(target:"scarlett_core::lock_profile",tracing::Level::DEBUG)
}
#[cfg(all(feature = "diagnostics", windows))]
fn thread_id() -> u64 {
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() as u64 }
}
#[cfg(all(feature = "diagnostics", not(windows)))]
fn thread_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    thread_local! {static ID:u64=NEXT.fetch_add(1,Ordering::Relaxed);}
    ID.with(|v| *v)
}
pub struct OwnerGuard<'a, T> {
    guard: Option<MutexGuard<'a, T>>,
    #[cfg(feature = "diagnostics")]
    mutex: &'a OwnerMutex<T>,
    #[cfg(feature = "diagnostics")]
    start: Option<Instant>,
    #[cfg(feature = "diagnostics")]
    acquired: Option<Instant>,
    #[cfg(feature = "diagnostics")]
    tid: u64,
    #[cfg(feature = "diagnostics")]
    observed_owner: u64,
}
impl<T> Deref for OwnerGuard<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.guard.as_deref().expect("live guard")
    }
}
impl<T> DerefMut for OwnerGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        self.guard.as_deref_mut().expect("live guard")
    }
}
impl<T> Drop for OwnerGuard<'_, T> {
    fn drop(&mut self) {
        #[cfg(feature = "diagnostics")]
        if let (Some(start), Some(acquired)) = (self.start, self.acquired) {
            let hold_us = acquired.elapsed().as_micros() as u64;
            let wait_us = acquired.duration_since(start).as_micros() as u64;
            self.mutex.owner.store(0, Ordering::Release);
            drop(self.guard.take());
            let threshold = crate::logging::slow_profile_threshold_ms().saturating_mul(1000);
            if threshold == 0 || wait_us.max(hold_us) < threshold {
                return;
            }
            static EPOCH: OnceLock<Instant> = OnceLock::new();
            let now = EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64;
            let next = self.mutex.next_report_ms.load(Ordering::Relaxed);
            if now >= next
                && self
                    .mutex
                    .next_report_ms
                    .compare_exchange(
                        next,
                        now.saturating_add(1000),
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_ok()
            {
                tracing::debug!(target:"scarlett_core::lock_profile",lock=self.mutex.name,
                    tid=self.tid,observed_owner_tid=self.observed_owner,wait_us,hold_us,"lock_owner_sample");
            }
            return;
        }
        drop(self.guard.take());
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn owner_mutex_preserves_mutual_exclusion() {
        let m = OwnerMutex::new(0, "test");
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    for _ in 0..1000 {
                        *m.lock() += 1;
                    }
                });
            }
        });
        assert_eq!(*m.lock(), 4000);
    }
}
