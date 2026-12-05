//! OS-side GPU engine and dedicated memory counters for the target PID.
use std::{
    ptr::{null, null_mut},
    sync::{Arc, Mutex},
    thread,
    time::Duration,
};
use sunward_monitor_ipc::tick;
use windows_sys::Win32::System::Performance::*;
#[derive(Clone, Default)]
pub struct Sample {
    pub engine: Option<u32>,
    pub dedicated: Option<u64>,
    pub stamp: u64,
}
struct Query(PDH_HQUERY);
impl Drop for Query {
    fn drop(&mut self) {
        unsafe {
            PdhCloseQuery(self.0);
        }
    }
}
impl Query {
    fn new() -> Option<Self> {
        let mut raw = null_mut();
        if unsafe { PdhOpenQueryW(null(), 0, &mut raw) } != 0 {
            return None;
        }
        Some(Self(raw))
    }
    fn counter(&self, path: &str) -> Option<PDH_HCOUNTER> {
        let name: Vec<u16> = path.encode_utf16().chain([0]).collect();
        let mut c = null_mut();
        (unsafe { PdhAddEnglishCounterW(self.0, name.as_ptr(), 0, &mut c) } == 0).then_some(c)
    }
}
fn array(counter: PDH_HCOUNTER, format: u32) -> Option<(Vec<usize>, usize)> {
    let (mut bytes, mut count) = (0, 0);
    unsafe {
        if PdhGetFormattedCounterArrayW(counter, format, &mut bytes, &mut count, null_mut())
            != PDH_MORE_DATA
        {
            return None;
        }
        if bytes == 0 || bytes > 16 * 1024 * 1024 {
            return None;
        }
        let mut storage = vec![0usize; (bytes as usize).div_ceil(size_of::<usize>())];
        let data = storage.as_mut_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>();
        if PdhGetFormattedCounterArrayW(counter, format, &mut bytes, &mut count, data) != 0 {
            return None;
        }
        if count as usize
            > storage.len() * size_of::<usize>() / size_of::<PDH_FMT_COUNTERVALUE_ITEM_W>()
        {
            return None;
        }
        Some((storage, count as usize))
    }
}
fn engine(counter: PDH_HCOUNTER) -> Option<u32> {
    let (storage, count) = array(counter, PDH_FMT_DOUBLE)?;
    let items = unsafe {
        std::slice::from_raw_parts(
            storage.as_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>(),
            count,
        )
    };
    items
        .iter()
        .filter_map(|x| unsafe {
            (x.FmtValue.CStatus <= 1)
                .then(|| x.FmtValue.Anonymous.doubleValue)
                .filter(|v| v.is_finite())
        })
        .reduce(f64::max)
        .map(|v| v.clamp(0., 100.).round() as u32)
}
fn memory(counter: PDH_HCOUNTER) -> Option<u64> {
    let (storage, count) = array(counter, PDH_FMT_LARGE)?;
    let items = unsafe {
        std::slice::from_raw_parts(
            storage.as_ptr().cast::<PDH_FMT_COUNTERVALUE_ITEM_W>(),
            count,
        )
    };
    items
        .iter()
        .filter_map(|x| unsafe {
            (x.FmtValue.CStatus <= 1)
                .then(|| x.FmtValue.Anonymous.largeValue)
                .and_then(|v| u64::try_from(v).ok())
        })
        .reduce(u64::saturating_add)
}
pub fn start(pid: u32) -> Arc<Mutex<Sample>> {
    let latest = Arc::new(Mutex::new(Sample::default()));
    let dest = latest.clone();
    let _ = thread::Builder::new()
        .name("Sunward Monitor PDH".into())
        .spawn(move || {
            loop {
                let Some(q) = Query::new() else {
                    thread::sleep(Duration::from_secs(2));
                    continue;
                };
                let e = q.counter(&format!(r"\GPU Engine(pid_{pid}_*)\Utilization Percentage"));
                let m = q.counter(&format!(
                    r"\GPU Process Memory(pid_{pid}_*)\Dedicated Usage"
                ));
                if e.is_none() && m.is_none() {
                    thread::sleep(Duration::from_secs(2));
                    continue;
                }
                let mut primed = false;
                loop {
                    if unsafe { PdhCollectQueryData(q.0) } != 0 {
                        break;
                    }
                    if primed {
                        let sample = Sample {
                            engine: e.and_then(engine),
                            dedicated: m.and_then(memory),
                            stamp: tick(),
                        };
                        if let Ok(mut target) = dest.try_lock() {
                            *target = sample;
                        }
                    }
                    primed = true;
                    thread::sleep(Duration::from_secs(1));
                }
                thread::sleep(Duration::from_secs(2));
            }
        });
    latest
}
