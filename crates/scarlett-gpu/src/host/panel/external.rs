//! Runtime side of the optional out-of-process monitor. No waits in hot hooks.
use std::os::windows::process::CommandExt;
use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};
use std::{process::Command, time::Duration};
use sunward_monitor_ipc::*;
static PUBLISHER: OnceLock<Publisher> = OnceLock::new();
static START: OnceLock<bool> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);
pub(super) fn active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}
pub(super) fn stop() {
    ACTIVE.store(false, Ordering::Release);
}
pub(super) fn start() -> bool {
    *START.get_or_init(|| {
        if std::env::var_os("SUNWARD_MONITOR_IN_PROCESS").is_some() {
            return false;
        }
        let Some(exe) = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.join("SunwardMonitor.exe")))
        else {
            return false;
        };
        if !exe.is_file() {
            return false;
        }
        let Ok((publisher, name)) = Publisher::create() else {
            return false;
        };
        publisher.put(VISIBLE, u64::from(super::shown().load(Ordering::Relaxed)));
        let pid = std::process::id().to_string();
        let created = publisher.get(CREATED).to_string();
        if PUBLISHER.set(publisher).is_err() {
            return false;
        }
        let child = match Command::new(exe)
            .args([name, pid, created])
            .creation_flags(0x08000000)
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                tracing::warn!(error=%e,"external monitor launch failed");
                return false;
            }
        };
        ACTIVE.store(true, Ordering::Release);
        let watch = std::thread::Builder::new()
            .name("Sunward IPC heartbeat".into())
            .spawn(move || {
                let mut child = child;
                let p = PUBLISHER.get().unwrap();
                loop {
                    if !active() {
                        let _ = child.kill();
                        let _ = child.wait();
                        return;
                    }
                    match child.try_wait() {
                        Ok(None) => {}
                        result => {
                            tracing::warn!(?result, "external monitor exited; in-process fallback");
                            ACTIVE.store(false, Ordering::Release);
                            if super::enabled() {
                                super::native::attach(p.get(HWND) as usize);
                            }
                            return;
                        }
                    }
                    let c = super::Counters::now();
                    p.put(DRAWS, c.draw);
                    p.put(DISPATCH, c.dispatch);
                    p.put(PIPELINES, crate::pipeline::making());
                    p.put(RECORD_NS, c.record);
                    p.put(SUBMIT_US, c.submit);
                    p.put(RUNTIME, tick());
                    std::thread::sleep(Duration::from_millis(250));
                }
            });
        if let Err(e) = watch {
            tracing::warn!(error=%e,"IPC heartbeat worker failed");
        }
        let gpu = std::thread::Builder::new()
            .name("Sunward IPC GPU sampler".into())
            .spawn(gpu_loop);
        if let Err(e) = gpu {
            tracing::warn!(error=%e,"IPC GPU sampler failed");
        }
        true
    }) && active()
}
fn gpu_loop() {
    let p = PUBLISHER.get().unwrap();
    let mut adapter = None;
    while active() {
        let host = super::super::made_host();
        if adapter.is_none() {
            adapter = host.and_then(|h| h.adapter.as_ref()).and_then(|a| {
                let d = unsafe { a.GetDesc1().ok()? };
                Some((d.AdapterLuid.HighPart, d.AdapterLuid.LowPart))
            });
        }
        let gpu = adapter
            .and_then(|(h, l)| super::telemetry::gpu_percent(h, l))
            .map_or(UNKNOWN, u64::from);
        let memory = host.and_then(|h| h.video_memory());
        p.put(GPU_PERCENT, gpu);
        p.put(VRAM, memory.map_or(UNKNOWN, |v| v[1]));
        p.put(BUDGET, memory.map_or(UNKNOWN, |v| v[0]));
        p.put(GPU_SAMPLE, tick());
        std::thread::sleep(Duration::from_millis(500));
    }
}
#[inline]
fn with(f: impl FnOnce(&Publisher)) {
    if active() {
        if let Some(p) = PUBLISHER.get() {
            f(p);
        }
    }
}
pub(super) fn attach(hwnd: usize) {
    with(|p| p.put(HWND, hwnd as u64));
}
pub(super) fn render() {
    with(|p| p.max(RENDER, tick()));
}
pub(super) fn presented() {
    with(|p| {
        p.max(PRESENT, tick());
        p.increment(FRAMES);
    });
}
pub(super) fn submitted() {
    with(|p| {
        p.max(SUBMISSION, tick());
        p.increment(SUBMISSIONS);
    });
}
pub(super) fn retired(value: u64) {
    with(|p| {
        if p.advance(RETIRED, value) {
            p.max(RETIRE_HEARTBEAT, tick());
        }
    });
}

pub(super) fn fence(value: u64) {
    if value != u64::MAX {
        with(|p| {
            if p.advance(FENCE_VALUE, value) {
                p.max(FENCE, tick());
            }
        });
    }
}
