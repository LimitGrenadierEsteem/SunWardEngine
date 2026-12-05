#[cfg(windows)]
mod gpu;
#[cfg(windows)]
mod ui;
#[cfg(windows)]
mod app {
    use std::{
        io,
        sync::{Arc, Mutex},
        thread,
        time::{Duration, Instant},
    };
    use sunward_monitor_ipc::*;
    use windows_sys::Win32::Foundation::*;
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::*;
    struct Process(HANDLE);
    impl Drop for Process {
        fn drop(&mut self) {
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
    impl Process {
        fn open(pid: u32, created: u64) -> io::Result<Self> {
            let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | 0x00100000, 0, pid) };
            if h.is_null() {
                return Err(io::Error::last_os_error());
            }
            let p = Self(h);
            if creation(h)? != created {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "PID reused"));
            }
            Ok(p)
        }
        fn exited(&self) -> io::Result<bool> {
            match unsafe { WaitForSingleObject(self.0, 0) } {
                WAIT_OBJECT_0 => Ok(true),
                WAIT_TIMEOUT => Ok(false),
                _ => Err(io::Error::last_os_error()),
            }
        }
        fn cpu(&self) -> Option<u64> {
            let (mut c, mut e, mut k, mut u) = (
                FILETIME::default(),
                FILETIME::default(),
                FILETIME::default(),
                FILETIME::default(),
            );
            if unsafe { GetProcessTimes(self.0, &mut c, &mut e, &mut k, &mut u) } == 0 {
                return None;
            }
            let ticks =
                |v: FILETIME| (u64::from(v.dwHighDateTime) << 32) | u64::from(v.dwLowDateTime);
            Some((ticks(k) + ticks(u)) / 10)
        }
    }
    fn ram() -> Option<(u64, u64)> {
        let mut v = MEMORYSTATUSEX {
            dwLength: size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        (unsafe { GlobalMemoryStatusEx(&mut v) } != 0).then(|| {
            (
                v.ullTotalPhys.saturating_sub(v.ullAvailPhys),
                v.ullTotalPhys,
            )
        })
    }
    #[derive(Clone, Default)]
    struct LocalSample {
        cpu: Option<f64>,
        ram: Option<(u64, u64)>,
        stamp: u64,
    }
    fn start_sampler(pid: u32, created: u64) -> io::Result<Arc<Mutex<LocalSample>>> {
        let latest = Arc::new(Mutex::new(LocalSample::default()));
        let dest = latest.clone();
        thread::Builder::new()
            .name("Sunward Monitor OS sampler".into())
            .spawn(move || {
                let Ok(p) = Process::open(pid, created) else {
                    return;
                };
                let cores = thread::available_parallelism().map_or(1, usize::from) as f64;
                let mut before = p.cpu();
                let mut last = Instant::now();
                loop {
                    thread::sleep(Duration::from_millis(500));
                    if p.exited().unwrap_or(true) {
                        break;
                    }
                    let now = Instant::now();
                    let elapsed = now.duration_since(last).as_secs_f64().max(0.001);
                    let current = p.cpu();
                    let cpu = current.zip(before).map(|(a, b)| {
                        (a.saturating_sub(b) as f64 / (elapsed * 1e4 * cores)).clamp(0., 100.)
                    });
                    let sample = LocalSample {
                        cpu,
                        ram: ram(),
                        stamp: tick(),
                    };
                    if let Ok(mut target) = dest.try_lock() {
                        *target = sample;
                    }
                    before = current;
                    last = now;
                }
            })?;
        Ok(latest)
    }
    fn age_text(now: u64, stamp: u64) -> String {
        age(now, stamp).map_or("not observed".into(), |n| {
            format!("{:.1}s", n as f64 / 1000.)
        })
    }
    fn gib(v: u64) -> String {
        if v == UNKNOWN {
            "--".into()
        } else {
            format!("{:.1}", v as f64 / 1073741824.)
        }
    }
    pub fn run() -> Result<(), Box<dyn std::error::Error>> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        if args
            .first()
            .is_some_and(|s| s == "--fixture" || s == "--fixture-ui")
        {
            return fixture(args[0] == "--fixture-ui");
        }
        if args.len() < 3 {
            return Err("usage: SunwardMonitor <mapping> <pid> <creation> [--probe]".into());
        }
        let pid: u32 = args[1].parse()?;
        let created: u64 = args[2].parse()?;
        let probe = args.iter().any(|a| a == "--probe");
        let p = Process::open(pid, created)?;
        let reader = Reader::open(&args[0], pid, created)?;
        let mut ui = if probe && !args.iter().any(|a| a == "--ui") {
            None
        } else {
            Some(super::ui::Ui::new(reader.snapshot()[VISIBLE] != 0)?)
        };
        let mut last_sample = Instant::now();
        let mut frames_before = reader.snapshot()[FRAMES];
        let samples = start_sampler(pid, created)?;
        let mut local = LocalSample::default();
        let gpu_samples = super::gpu::start(pid);
        let mut os_gpu = super::gpu::Sample::default();
        let mut fps = 0.;
        let mut exited = None;
        let mut last_probe = Instant::now();
        loop {
            let s = reader.snapshot();
            let now = tick();
            if p.exited()? && exited.is_none() {
                exited = Some(Instant::now());
                if probe {
                    println!("EXIT pid={pid} frames={}", s[FRAMES]);
                    break;
                }
            }
            if exited.is_some_and(|t| t.elapsed() >= Duration::from_secs(3)) {
                break;
            }
            let elapsed = last_sample.elapsed().as_secs_f64();
            if elapsed >= 0.5 {
                fps = s[FRAMES].saturating_sub(frames_before) as f64 / elapsed;
                frames_before = s[FRAMES];
                last_sample = Instant::now();
            }
            if let Ok(sample) = samples.try_lock() {
                local = sample.clone();
            }
            let fresh = age(now, local.stamp).is_some_and(|x| x < 3000);
            let cpu = if fresh { local.cpu } else { None };
            let memory = if fresh { local.ram } else { None };
            let state = if exited.is_some() {
                "PROCESS EXITED"
            } else if age(now, s[RUNTIME]).is_some_and(|x| x >= 1500) {
                "RUNTIME STALL"
            } else if s[PRESENT] == 0 {
                "LOADING"
            } else if age(now, s[PRESENT]).unwrap_or(0) >= 1000 {
                "FRAME STALL"
            } else {
                "RUNNING"
            };
            let gpu_fresh = age(now, s[GPU_SAMPLE]).is_some_and(|x| x < 3000);
            if let Ok(sample) = gpu_samples.try_lock() {
                os_gpu = sample.clone();
            }
            let os_fresh = age(now, os_gpu.stamp).is_some_and(|x| x < 3000);
            let gpu = if os_fresh && os_gpu.engine.is_some() {
                format!("{}% (OS)", os_gpu.engine.unwrap())
            } else if gpu_fresh && s[GPU_PERCENT] != UNKNOWN {
                format!("{}% (runtime)", s[GPU_PERCENT])
            } else {
                "-- (stale/unavailable)".into()
            };
            if probe && last_probe.elapsed() >= Duration::from_millis(500) {
                println!(
                    "SAMPLE state={state} frames={} runtime_age={} present_age={} ram={} cpu={} monitor_pid={} paints={}",
                    s[FRAMES],
                    age_text(now, s[RUNTIME]),
                    age_text(now, s[PRESENT]),
                    memory.is_some(),
                    cpu.is_some(),
                    std::process::id(),
                    ui.as_ref().map_or(0, |u| u.paints())
                );
                last_probe = Instant::now();
            }
            if let Some(ui) = &mut ui {
                let lines = [
                    format!("SUNWARD MONITOR | {state}"),
                    format!(
                        "PID {pid}   IPC v{VERSION}   uptime {}",
                        age_text(now, s[STARTED])
                    ),
                    format!("FPS    {:.1}", if state == "RUNNING" { fps } else { 0. }),
                    format!("Runtime heartbeat    {}", age_text(now, s[RUNTIME])),
                    format!("Render heartbeat     {}", age_text(now, s[RENDER])),
                    format!("Last present          {}", age_text(now, s[PRESENT])),
                    format!("Submission heartbeat {}", age_text(now, s[SUBMISSION])),
                    format!("GPU fence {}   {}", s[FENCE_VALUE], age_text(now, s[FENCE])),
                    format!("Frames {}   submissions {}", s[FRAMES], s[SUBMISSIONS]),
                    format!(
                        "Retired {}   {}",
                        s[RETIRED],
                        age_text(now, s[RETIRE_HEARTBEAT])
                    ),
                    format!(
                        "Process CPU  {}",
                        cpu.map_or("--".into(), |v| format!("{v:.1}%"))
                    ),
                    format!(
                        "System RAM   {}",
                        memory.map_or("--".into(), |(a, b)| format!("{} / {} GiB", gib(a), gib(b)))
                    ),
                    format!("GPU engine   {gpu}"),
                    format!(
                        "OS dedicated VRAM   {} GiB",
                        gib(if os_fresh {
                            os_gpu.dedicated.unwrap_or(UNKNOWN)
                        } else {
                            UNKNOWN
                        })
                    ),
                    format!(
                        "VRAM / budget  {} / {} GiB",
                        gib(if gpu_fresh { s[VRAM] } else { UNKNOWN }),
                        gib(if gpu_fresh { s[BUDGET] } else { UNKNOWN })
                    ),
                    format!("Pipelines {}   draws {}", s[PIPELINES], s[DRAWS]),
                    format!("Dispatches {}", s[DISPATCH]),
                    "F1 Hide / Show | Independent process".into(),
                ];
                if !ui.update(pid, s[HWND] as usize, exited.is_some(), &lines) {
                    break;
                }
            }
            thread::sleep(Duration::from_millis(20));
        }
        Ok(())
    }
    fn fixture(with_ui: bool) -> Result<(), Box<dyn std::error::Error>> {
        let (p, name) = Publisher::create()?;
        let mut command = std::process::Command::new(std::env::current_exe()?);
        command.args([
            name,
            std::process::id().to_string(),
            p.get(CREATED).to_string(),
            "--probe".into(),
        ]);
        if with_ui {
            command.arg("--ui");
        }
        let mut child = command.spawn()?;
        for _ in 0..5 {
            p.put(RUNTIME, tick());
            p.put(RENDER, tick());
            p.put(PRESENT, tick());
            p.increment(FRAMES);
            thread::sleep(Duration::from_millis(100));
        }
        for _ in 0..35 {
            p.put(RUNTIME, tick());
            thread::sleep(Duration::from_millis(100));
        }
        p.put(PRESENT, tick());
        p.increment(FRAMES);
        thread::sleep(Duration::from_millis(800));
        if child.try_wait()?.is_some() {
            return Err("monitor exited prematurely".into());
        }
        Ok(())
    }
}
#[cfg(windows)]
fn main() {
    if let Err(e) = app::run() {
        eprintln!("SunwardMonitor: {e}");
        std::process::exit(1);
    }
}
#[cfg(not(windows))]
fn main() {
    eprintln!("SunwardMonitor requires Windows");
}
