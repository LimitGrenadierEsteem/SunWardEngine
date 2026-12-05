//! Opt-in slow operation events. Producers never wait for the event buffer.
use std::time::Duration;
#[cfg(feature = "diagnostics")]
mod imp {
    use super::*;
    use std::{
        sync::{
            Mutex, OnceLock,
            atomic::{AtomicU64, Ordering::Relaxed},
        },
        time::{SystemTime, UNIX_EPOCH},
    };
    // Bound the diagnostic memory and let unrelated producer threads
    // proceed independently. Retain the longest events per shard.
    const SHARDS: usize = 8;
    const CAP: usize = 64;
    #[derive(Clone, Copy)]
    struct Event {
        group: &'static str,
        method: &'static str,
        site: &'static std::panic::Location<'static>,
        tid: u32,
        frame: u64,
        end_us: u64,
        elapsed_us: u64,
        amount: u64,
        unit: &'static str,
        cpu_us: Option<u64>,
    }
    static EVENTS: [Mutex<[Option<Event>; CAP]>; SHARDS] =
        [const { Mutex::new([None; CAP]) }; SHARDS];
    static LOST: AtomicU64 = AtomicU64::new(0);
    static REPLACED: AtomicU64 = AtomicU64::new(0);
    pub(super) fn threshold() -> u64 {
        static VALUE: OnceLock<u64> = OnceLock::new();
        *VALUE.get_or_init(|| scarlett_core::logging::slow_profile_threshold_ms() * 1000)
    }
    fn insert<const N: usize>(slots: &mut [Option<Event>; N], event: Event) -> bool {
        if let Some(slot) = slots.iter_mut().find(|s| s.is_none()) {
            *slot = Some(event);
            return true;
        }
        let Some(slot) = slots
            .iter_mut()
            .min_by_key(|s| s.as_ref().map_or(0, |e| e.elapsed_us))
        else {
            return false;
        };
        if slot
            .as_ref()
            .is_some_and(|e| e.elapsed_us < event.elapsed_us)
        {
            *slot = Some(event);
            true
        } else {
            false
        }
    }
    pub(super) fn record(
        group: &'static str,
        method: &'static str,
        duration: Duration,
        amount: u64,
        unit: &'static str,
        site: &'static std::panic::Location<'static>,
        cpu_us: Option<u64>,
    ) {
        let limit = threshold();
        let elapsed_us = duration.as_micros().min(u128::from(u64::MAX)) as u64;
        if limit == 0 || elapsed_us < limit {
            return;
        }
        let event = Event {
            group,
            method,
            site,
            tid: unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
            frame: crate::frame::current(),
            end_us: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_micros() as u64,
            elapsed_us,
            amount,
            unit,
            cpu_us,
        };
        // Windows thread IDs are often multiples of four.
        let shard = ((event.tid >> 2) as usize) % SHARDS;
        let Ok(mut slots) = EVENTS[shard].try_lock() else {
            LOST.fetch_add(1, Relaxed);
            return;
        };
        let full = slots.iter().all(Option::is_some);
        if !insert(&mut *slots, event) {
            LOST.fetch_add(1, Relaxed);
        } else if full {
            REPLACED.fetch_add(1, Relaxed);
        }
    }
    pub(super) fn drain(window_id: u64) {
        if threshold() == 0 {
            return;
        }
        let mut batch = Vec::with_capacity(SHARDS * CAP);
        for shard in &EVENTS {
            if let Ok(mut slots) = shard.try_lock() {
                let taken = std::mem::replace(&mut *slots, [None; CAP]);
                drop(slots);
                batch.extend(taken.into_iter().flatten());
            }
        }
        batch.sort_unstable_by_key(|e| e.end_us);
        for e in batch {
            tracing::debug!(target:"scarlett_gpu::slow_profile",window_id,group=e.group,method=e.method,
                tid=e.tid,frame_end=e.frame,end_unix_us=e.end_us,elapsed_us=e.elapsed_us,
                amount=e.amount,unit=e.unit,cpu_us=?e.cpu_us,
                off_cpu_us=?e.cpu_us.map(|cpu|e.elapsed_us.saturating_sub(cpu)),
                site=e.site.file(),line=e.site.line(),"slow_operation");
        }
        let lost = LOST.swap(0, Relaxed);
        let replaced = REPLACED.swap(0, Relaxed);
        if lost + replaced != 0 {
            tracing::info!(target:"scarlett_gpu::slow_profile",window_id,lost,replaced,"slow_operation_overflow");
        }
    }
    #[test]
    fn bounded_buffer_keeps_longest_events() {
        let event = |us| Event {
            group: "test",
            method: "test",
            site: std::panic::Location::caller(),
            tid: 1,
            frame: 2,
            end_us: 3,
            elapsed_us: us,
            amount: 0,
            unit: "none",
            cpu_us: None,
        };
        let mut slots = [None; 2];
        assert!(insert(&mut slots, event(10)));
        assert!(insert(&mut slots, event(20)));
        assert!(!insert(&mut slots, event(5)));
        assert!(insert(&mut slots, event(30)));
        let mut values = slots.map(|v| v.unwrap().elapsed_us);
        values.sort();
        assert_eq!(values, [20, 30]);
    }
}
#[inline]
#[track_caller]
pub(crate) fn record(
    group: &'static str,
    method: &'static str,
    duration: Duration,
    amount: u64,
    unit: &'static str,
) {
    #[cfg(feature = "diagnostics")]
    imp::record(
        group,
        method,
        duration,
        amount,
        unit,
        std::panic::Location::caller(),
        None,
    );
    #[cfg(not(feature = "diagnostics"))]
    let _ = (group, method, duration, amount, unit);
}
pub(crate) fn drain(window_id: u64) {
    #[cfg(feature = "diagnostics")]
    imp::drain(window_id);
    #[cfg(not(feature = "diagnostics"))]
    let _ = window_id;
}

#[cfg(feature = "diagnostics")]
fn cpu_sampling() -> bool {
    static CPU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CPU.get_or_init(|| scarlett_core::logging::profile_enabled("SCARLETT_SLOW_PROFILE_CPU", true))
}
#[cfg(feature = "diagnostics")]
fn thread_cpu_us() -> Option<u64> {
    use windows_sys::Win32::{
        Foundation::FILETIME,
        System::Threading::{GetCurrentThread, GetThreadTimes},
    };
    let mut created = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let mut exited = created;
    let mut kernel = created;
    let mut user = created;
    // SAFETY: pseudo-handle refers to the current thread; output pointers are valid.
    if unsafe {
        GetThreadTimes(
            GetCurrentThread(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    } == 0
    {
        return None;
    }
    let ticks = |v: FILETIME| (u64::from(v.dwHighDateTime) << 32) | u64::from(v.dwLowDateTime);
    Some(ticks(kernel).saturating_add(ticks(user)) / 10)
}

#[must_use]
pub(crate) struct Scope {
    #[cfg(feature = "diagnostics")]
    started: Option<(std::time::Instant, Option<u64>)>,
    #[cfg(feature = "diagnostics")]
    metadata: (
        &'static str,
        &'static str,
        u64,
        &'static str,
        &'static std::panic::Location<'static>,
    ),
}
#[inline]
#[track_caller]
pub(crate) fn scope(
    group: &'static str,
    method: &'static str,
    amount: u64,
    unit: &'static str,
) -> Scope {
    #[cfg(feature = "diagnostics")]
    {
        let started = (imp::threshold() != 0
            && tracing::enabled!(target:"scarlett_gpu::slow_profile", tracing::Level::DEBUG))
        .then(|| {
            (
                std::time::Instant::now(),
                if cpu_sampling() {
                    thread_cpu_us()
                } else {
                    None
                },
            )
        });
        Scope {
            started,
            metadata: (group, method, amount, unit, std::panic::Location::caller()),
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = (group, method, amount, unit);
        Scope {}
    }
}
#[cfg(feature = "diagnostics")]
impl Drop for Scope {
    fn drop(&mut self) {
        let Some((start, cpu_start)) = self.started else {
            return;
        };
        let elapsed = start.elapsed();
        if elapsed.as_micros() < u128::from(imp::threshold()) {
            return;
        }
        let cpu = cpu_start
            .and_then(|before| thread_cpu_us().and_then(|after| after.checked_sub(before)));
        let (group, method, amount, unit, site) = self.metadata;
        imp::record(group, method, elapsed, amount, unit, site, cpu);
    }
}
