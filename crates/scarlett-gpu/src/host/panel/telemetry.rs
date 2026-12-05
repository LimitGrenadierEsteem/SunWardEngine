//! Windows telemetry sampled outside the presentation path.
use std::collections::VecDeque;
use std::ptr::{null, null_mut};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows_sys::Win32::System::Performance::*;
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

pub(super) struct Window {
    samples: VecDeque<(Instant, f32)>,
}

impl Window {
    pub(super) fn new() -> Self {
        Self {
            samples: VecDeque::new(),
        }
    }

    pub(super) fn push(&mut self, now: Instant, ms: f32) {
        while self
            .samples
            .front()
            .is_some_and(|(t, _)| now.duration_since(*t) >= Duration::from_secs(30))
        {
            self.samples.pop_front();
        }
        if ms.is_finite() && ms > 0.0 {
            self.samples.push_back((now, ms));
        }
    }

    pub(super) fn rates(&self) -> Option<[f32; 3]> {
        let mut fastest = f32::INFINITY;
        let mut slowest = 0.0f32;
        let mut sum = 0.0f64;
        for &(_, ms) in &self.samples {
            fastest = fastest.min(ms);
            slowest = slowest.max(ms);
            sum += f64::from(ms);
        }
        (sum > 0.0).then(|| {
            [
                1000.0 / fastest,
                1000.0 / slowest,
                (1000.0 * self.samples.len() as f64 / sum) as f32,
            ]
        })
    }
}

pub(super) fn ram() -> Option<(u64, u64)> {
    let mut status = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: initialized structure of the requested length.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then(|| {
        (
            status.ullTotalPhys.saturating_sub(status.ullAvailPhys),
            status.ullTotalPhys,
        )
    })
}

pub(super) fn cpu_name() -> &'static str {
    static NAME: OnceLock<String> = OnceLock::new();
    NAME.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::__cpuid;
            if __cpuid(0x8000_0000).eax >= 0x8000_0004 {
                let mut bytes = Vec::with_capacity(48);
                for id in 0x8000_0002..=0x8000_0004 {
                    let r = __cpuid(id);
                    for word in [r.eax, r.ebx, r.ecx, r.edx] {
                        bytes.extend(word.to_le_bytes());
                    }
                }
                return String::from_utf8_lossy(&bytes)
                    .trim_matches(['\0', ' '])
                    .to_owned();
            }
        }
        std::env::consts::ARCH.to_owned()
    })
}

struct Query(PDH_HQUERY);
impl Drop for Query {
    fn drop(&mut self) {
        // SAFETY: the query belongs to this worker and owns its counters.
        unsafe { PdhCloseQuery(self.0) };
    }
}

fn engine_sample(counter: PDH_HCOUNTER) -> Option<f64> {
    let (mut bytes, mut count) = (0, 0);
    // SAFETY: first query asks for the buffer size. Storage below has pointer alignment.
    unsafe {
        if PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE, &mut bytes, &mut count, null_mut())
            != PDH_MORE_DATA
        {
            return None;
        }
        let mut storage = vec![0usize; (bytes as usize).div_ceil(size_of::<usize>())];
        let data = storage.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
        if PdhGetFormattedCounterArrayW(counter, PDH_FMT_DOUBLE, &mut bytes, &mut count, data) != 0
        {
            return None;
        }
        std::slice::from_raw_parts(data, count as usize)
            .iter()
            .filter_map(|item| {
                let value = item.FmtValue;
                (value.CStatus <= 1)
                    .then(|| value.Anonymous.doubleValue)
                    .filter(|v| v.is_finite())
            })
            .reduce(f64::max)
    }
}

struct SampleEvent(HANDLE);
impl Drop for SampleEvent {
    fn drop(&mut self) {
        // SAFETY: this worker owns the live event handle.
        unsafe { CloseHandle(self.0) };
    }
}

/// Field order matters: closing the query stops PDH's collection thread before
/// the event that thread signals is released.
struct Samples {
    query: Query,
    event: SampleEvent,
    counter: PDH_HCOUNTER,
}

impl Samples {
    fn start(high: i32, low: u32) -> Option<Self> {
        let path = format!(
            r"\GPU Engine(pid_{}_luid_0x{:08x}_0x{:08x}_*)\Utilization Percentage",
            std::process::id(),
            high as u32,
            low
        );
        let name: Vec<u16> = path.encode_utf16().chain([0]).collect();
        let (mut raw, mut counter) = (null_mut(), null_mut());
        // SAFETY: all handles and output pointers are local to the sampling worker.
        if unsafe { PdhOpenQueryW(null(), 0, &mut raw) } != 0 {
            return None;
        }
        let query = Query(raw);
        if unsafe { PdhAddEnglishCounterW(query.0, name.as_ptr(), 0, &mut counter) } != 0 {
            return None;
        }
        // Auto-reset, initially nonsignaled, private to this process.
        let event = unsafe { CreateEventW(null(), 0, 0, null()) };
        if event.is_null() {
            return None;
        }
        let samples = Self {
            query,
            event: SampleEvent(event),
            counter,
        };
        // PDH collects on its own timing thread and signals the event once per
        // second. No polling delay or collection runs on the presentation thread.
        // https://learn.microsoft.com/windows/win32/api/pdh/nf-pdh-pdhcollectquerydataex
        if unsafe { PdhCollectQueryDataEx(samples.query.0, 1, samples.event.0) } != 0 {
            return None;
        }
        Some(samples)
    }
}

pub(super) fn gpu_percent(high: i32, low: u32) -> Option<u32> {
    static START: OnceLock<()> = OnceLock::new();
    static VALUE: AtomicU32 = AtomicU32::new(u32::MAX);
    if !super::external::active() && !super::shown().load(Ordering::Relaxed) {
        VALUE.store(u32::MAX, Ordering::Relaxed);
        return None;
    }
    START.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("Sunward HUD GPU meter".into())
            .spawn(move || {
                let Some(samples) = Samples::start(high, low) else {
                    return;
                };
                let mut primed = false;
                loop {
                    // Only this telemetry worker waits. PDH supplies the next
                    // sample event; rendering never waits for telemetry.
                    if unsafe { WaitForSingleObject(samples.event.0, INFINITE) } != WAIT_OBJECT_0 {
                        VALUE.store(u32::MAX, Ordering::Relaxed);
                        return;
                    }
                    let visible =
                        super::external::active() || super::shown().load(Ordering::Relaxed);
                    let value = if visible && primed {
                        engine_sample(samples.counter)
                    } else {
                        None
                    };
                    VALUE.store(
                        value.map_or(u32::MAX, |v| v.clamp(0.0, 100.0).round() as u32),
                        Ordering::Relaxed,
                    );
                    // A rate needs two observations. Suppress old values while
                    // hidden and re-prime when the panel is shown again.
                    primed = visible;
                }
            });
    });
    let percent = VALUE.load(Ordering::Relaxed);
    (percent <= 100).then_some(percent)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn averages_by_elapsed_time_and_expires_at_thirty_seconds() {
        let start = Instant::now();
        let mut w = Window::new();
        w.push(start, 10.0);
        w.push(start + Duration::from_secs(1), 30.0);
        let values = w.rates().unwrap();
        assert_eq!(values[0], 100.0);
        assert!((values[1] - 100.0 / 3.0).abs() < 0.001);
        assert_eq!(values[2], 50.0);
        w.push(start + Duration::from_secs(30), 70.0);
        assert_eq!(w.rates().unwrap()[2], 20.0);
    }
}
