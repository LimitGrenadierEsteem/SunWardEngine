//! Independent, non-activating Win32 HUD surface. No game D3D12 calls.
use super::{Counters, EVERY, History, canvas, telemetry};
use std::collections::VecDeque;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F1, VK_SHIFT};
use windows_sys::Win32::UI::WindowsAndMessaging::*;

static GAME: AtomicUsize = AtomicUsize::new(0);
static WINDOW: AtomicUsize = AtomicUsize::new(0);
static FRAMES: AtomicU64 = AtomicU64::new(0);
static LAST_FRAME: AtomicU64 = AtomicU64::new(0);
static CLOCK: OnceLock<Instant> = OnceLock::new();
static START: OnceLock<()> = OnceLock::new();
static RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(super) fn stop() {
    RUNNING.store(false, Ordering::Release);
}
#[cfg(test)]
static UI_PAINTS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static UI_CPU_US: AtomicU64 = AtomicU64::new(0);
const MAX_SAMPLES: usize = 8192;
static INTERVALS: Mutex<VecDeque<(Instant, f32)>> = Mutex::new(VecDeque::new());

#[derive(Clone, Default)]
struct Gpu {
    name: String,
    percent: Option<u32>,
    memory: Option<(u64, u64)>,
    sampled: Option<Instant>,
}
static GPU: Mutex<Option<Gpu>> = Mutex::new(None);

#[derive(Clone, Default)]
struct Snapshot {
    readings: canvas::Readings,
    graph: Option<super::Graph>,
    sampled: Option<Instant>,
}
static LATEST: Mutex<Option<Snapshot>> = Mutex::new(None);

fn clock_us() -> u64 {
    CLOCK.get_or_init(Instant::now).elapsed().as_micros() as u64 + 1
}

/// Exactly one publication per successful Present. Never waits for the UI.
pub(super) fn presented() {
    let now = clock_us();
    let last = LAST_FRAME.swap(now, Ordering::Relaxed);
    FRAMES.fetch_add(1, Ordering::Release);
    if last != 0
        && let Ok(mut q) = INTERVALS.try_lock()
    {
        if q.len() == MAX_SAMPLES {
            q.pop_front();
        }
        q.push_back((Instant::now(), now.saturating_sub(last) as f32 / 1000.));
    }
}

pub(super) fn attach(hwnd: usize) {
    GAME.store(hwnd, Ordering::Relaxed);
    start();
}
pub(super) fn is_monitor(hwnd: usize) -> bool {
    hwnd != 0 && WINDOW.load(Ordering::Relaxed) == hwnd
}
pub(super) fn owns_key() -> bool {
    WINDOW.load(Ordering::Relaxed) != 0
}

pub(super) fn start() {
    START.get_or_init(|| {
        RUNNING.store(true, Ordering::Release);
        let _ = clock_us();
        if let Ok(mut q) = INTERVALS.try_lock() {
            q.reserve(MAX_SAMPLES);
        }
        if let Err(e) = std::thread::Builder::new()
            .name("Sunward monitor GPU".into())
            .spawn(gpu_loop)
        {
            tracing::warn!(error = %e, "monitor GPU worker failed");
        }
        if let Err(e) = std::thread::Builder::new()
            .name("Sunward monitor telemetry".into())
            .spawn(sample_loop)
        {
            tracing::warn!(error = %e, "monitor telemetry worker failed");
        }
        if let Err(e) = std::thread::Builder::new()
            .name("Sunward monitor UI".into())
            .spawn(window_loop)
        {
            tracing::warn!(error = %e, "monitor UI worker failed");
        }
    });
}

/// Driver calls may block; the window does not wait on this worker.
fn gpu_loop() {
    let mut adapter = None;
    while RUNNING.load(Ordering::Acquire) {
        if super::shown().load(Ordering::Relaxed) {
            let host = super::super::made_host();
            if adapter.is_none() {
                adapter = host.and_then(|h| h.adapter.as_ref()).and_then(|a| {
                    let desc = unsafe { a.GetDesc1().ok()? };
                    let n = desc
                        .Description
                        .iter()
                        .position(|&v| v == 0)
                        .unwrap_or(desc.Description.len());
                    Some((
                        String::from_utf16_lossy(&desc.Description[..n]),
                        desc.AdapterLuid.HighPart,
                        desc.AdapterLuid.LowPart,
                    ))
                });
            }
            let value = Gpu {
                name: adapter.as_ref().map_or_else(
                    || "GPU initializing".to_owned(),
                    |(name, _, _)| name.clone(),
                ),
                percent: adapter
                    .as_ref()
                    .and_then(|(_, h, l)| telemetry::gpu_percent(*h, *l)),
                memory: host
                    .and_then(|h| h.video_memory())
                    .map(|[budget, used, _, _]| (used, budget)),
                sampled: Some(Instant::now()),
            };
            if let Ok(mut dest) = GPU.try_lock() {
                *dest = Some(value);
            }
        }
        std::thread::sleep(EVERY);
    }
}

fn sample_loop() {
    let mut meter = Meter::new();
    while RUNNING.load(Ordering::Acquire) {
        std::thread::sleep(EVERY);
        if !RUNNING.load(Ordering::Acquire) {
            break;
        }
        let now = Instant::now();
        meter.sample(now);
        let snapshot = Snapshot {
            readings: meter.readings.clone(),
            graph: Some(meter.history.graph()),
            sampled: Some(now),
        };
        if let Ok(mut dest) = LATEST.try_lock() {
            *dest = Some(snapshot);
        }
    }
}

struct Meter {
    since: Instant,
    before: Counters,
    frames: u64,
    history: History,
    window: telemetry::Window,
    readings: canvas::Readings,
    cpu_meter: super::cpu::Meter,
    batch: VecDeque<(Instant, f32)>,
}
impl Meter {
    fn new() -> Self {
        Self {
            since: Instant::now(),
            before: Counters::now(),
            frames: FRAMES.load(Ordering::Acquire),
            history: History::new(),
            window: telemetry::Window::new(),
            readings: canvas::Readings::default(),
            cpu_meter: super::cpu::Meter::new(),
            batch: VecDeque::with_capacity(MAX_SAMPLES),
        }
    }
    fn sample(&mut self, now: Instant) {
        let elapsed = now.duration_since(self.since);
        if elapsed < EVERY {
            return;
        }
        // Swap the queue, not its contents, while holding the lock.
        if let Ok(mut q) = INTERVALS.try_lock() {
            std::mem::swap(&mut *q, &mut self.batch);
        }
        for (t, ms) in self.batch.drain(..) {
            self.history.push(ms);
            self.window.push(t, ms);
        }
        self.window.push(now, 0.);
        let frames = FRAMES.load(Ordering::Acquire);
        let n = frames.saturating_sub(self.frames) as f64;
        let time = elapsed.as_secs_f64().max(0.001);
        let current = Counters::now();
        let cpu_details = self.cpu_meter.sample(now);
        let cpu = cpu_details.game;
        let gpu = GPU
            .try_lock()
            .ok()
            .and_then(|g| g.clone())
            .unwrap_or_default();
        let fresh = gpu
            .sampled
            .is_some_and(|t| t.elapsed() < Duration::from_secs(3));
        self.readings = canvas::Readings {
            fps: (frames != 0).then_some(n / time),
            ms: if n > 0. { time * 1000. / n } else { 0. },
            rates: self.window.rates(),
            draws: if n > 0. {
                (current.draw.saturating_sub(self.before.draw) as f64 / n).round() as u64
            } else {
                0
            },
            dispatches: if n > 0. {
                (current.dispatch.saturating_sub(self.before.dispatch) as f64 / n).round() as u64
            } else {
                0
            },
            cpu,
            cpu_details,
            gpu: if fresh { gpu.percent } else { None },
            ram: telemetry::ram(),
            vram: if fresh { gpu.memory } else { None },
            record: if n > 0. {
                current.record.saturating_sub(self.before.record) as f64 / (n * 1e6)
            } else {
                0.
            },
            submit: if n > 0. {
                current.submit.saturating_sub(self.before.submit) as f64 / (n * 1e3)
            } else {
                0.
            },
            pending: crate::pipeline::making() as u64,
            gpu_name: if gpu.name.is_empty() {
                "GPU initializing".into()
            } else {
                gpu.name
            },
            ..Default::default()
        };
        self.before = current;
        self.frames = frames;
        self.since = now;
    }
}

fn frame_state(now: u64, last: u64) -> (bool, u64) {
    (last == 0, now.saturating_sub(last.max(1)) / 1000)
}

extern "system" fn wndproc(hwnd: HWND, msg: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    // All window calls are on the owner UI thread.
    unsafe {
        match msg {
            WM_NCHITTEST => HTTRANSPARENT as LRESULT,
            WM_MOUSEACTIVATE => MA_NOACTIVATE as LRESULT,
            WM_ERASEBKGND => 1,
            WM_PAINT => {
                let mut ps = PAINTSTRUCT::default();
                BeginPaint(hwnd, &mut ps);
                EndPaint(hwnd, &ps);
                0
            }
            WM_CLOSE => {
                super::shown().store(false, Ordering::Relaxed);
                0
            }
            _ => DefWindowProcW(hwnd, msg, w, l),
        }
    }
}

fn window_loop() {
    let class: Vec<u16> = "SunwardIndependentMonitor"
        .encode_utf16()
        .chain([0])
        .collect();
    let title: Vec<u16> = "Sunward Monitor".encode_utf16().chain([0]).collect();
    let Some(mut canvas) = canvas::Canvas::new(1) else {
        return;
    };
    let mut snapshot = Snapshot::default();
    let empty_graph = History::new().graph();
    // Independent GDI window: never acquires the presenter mutex or waits on a GPU fence.
    unsafe {
        let instance = GetModuleHandleW(null());
        let wc = WNDCLASSW {
            lpfnWndProc: Some(wndproc),
            hInstance: instance,
            lpszClassName: class.as_ptr(),
            ..Default::default()
        };
        if RegisterClassW(&wc) == 0 {
            return;
        }
        let hwnd = CreateWindowExW(
            WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TRANSPARENT | 0x00080000,
            class.as_ptr(),
            title.as_ptr(),
            WS_POPUP,
            0,
            0,
            canvas::WIDTH as i32,
            canvas::HEIGHT as i32,
            null_mut(),
            null_mut(),
            instance,
            null(),
        );
        if hwnd.is_null() {
            return;
        }
        WINDOW.store(hwnd as usize, Ordering::Relaxed);
        let mut visible = false;
        let mut last_position = None;
        let mut monitor_surface = rounded_surface::Surface::default();
        let mut monitor_surface_warning = false;
        let mut monitor_options = super::display_options();
        let mut monitor_slide = super::presentation::SlideAnimation::default();
        monitor_slide.reset(false, clock_us() / 1000);
        let mut msg = MSG::default();
        let mut f1_down = false;
        let mut next_paint = Instant::now();
        while RUNNING.load(Ordering::Acquire) {
            while PeekMessageW(&mut msg, null_mut(), 0, 0, PM_REMOVE) != 0 {
                if msg.message == WM_QUIT {
                    DestroyWindow(hwnd);
                    WINDOW.store(0, Ordering::Relaxed);
                    return;
                }
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
            let game = GAME.load(Ordering::Relaxed) as HWND;
            let mut rect = RECT {
                left: 0,
                top: 0,
                right: GetSystemMetrics(SM_CXSCREEN),
                bottom: GetSystemMetrics(SM_CYSCREEN),
            };
            let game_visible = game.is_null()
                || (IsWindow(game) != 0
                    && IsIconic(game) == 0
                    && GetForegroundWindow() == game
                    && rounded_surface::client_rect_in_screen(game as usize, &mut rect.left, &mut rect.top, &mut rect.right, &mut rect.bottom) != 0);
            let down = GetAsyncKeyState(VK_F1 as i32) < 0;
            let mut foreground_pid = 0;
            GetWindowThreadProcessId(GetForegroundWindow(), &mut foreground_pid);
            if down && !f1_down && foreground_pid == std::process::id() {
                if GetAsyncKeyState(VK_SHIFT as i32) < 0 {
                    super::cycle_view();
                    super::shown().store(true, Ordering::Relaxed);
                } else {
                    super::toggle();
                }
            }
            f1_down = down;
            // Input and eligibility are evaluated before the idle paint throttle.
            // Every user toggle changes the same phase, including a partial reversal.
            let monitor_now_ms = clock_us() / 1000;
            let monitor_next_options = super::display_options();
            let monitor_client = super::presentation::ClientRect {
                left: rect.left,
                top: rect.top,
                right: rect.right,
                bottom: rect.bottom,
            };
            let monitor_eligible = game_visible && monitor_client.has_space();
            if monitor_next_options.dock != monitor_options.dock || !monitor_eligible {
                monitor_slide.reset(false, monitor_now_ms);
            }
            monitor_options = monitor_next_options;
            if monitor_eligible {
                monitor_slide.set_target(super::shown().load(Ordering::Relaxed), monitor_now_ms);
            }
            let monitor_progress = monitor_slide.sample(monitor_now_ms);
            let monitor_frame = if monitor_eligible {
                super::presentation::frame_layout(
                    monitor_client,
                    canvas::WIDTH as i32,
                    monitor_options.detail.height(),
                    monitor_options.dock,
                    monitor_progress,
                )
            } else {
                None
            };
            let want = monitor_frame.is_some();
            let monitor_placement_changed = monitor_frame.map_or(false, |frame| {
                last_position != Some((frame.x, frame.y, frame.width, frame.height, frame.draw_x, frame.draw_y, frame.card_width, frame.card_height))
            });
            // The final endpoint is uploaded even after active() becomes false. A lost
            // game window hides immediately; settled telemetry keeps its 100 ms cadence.
            if Instant::now() < next_paint && !monitor_slide.active()
                && want == visible && !monitor_placement_changed
            {
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
            next_paint = Instant::now() + Duration::from_millis(100);
            if want {
                let monitor_frame = monitor_frame.expect("visible monitor frame");
                let x = monitor_frame.x;
                let y = monitor_frame.y;
                if last_position != Some((x, y, monitor_frame.width, monitor_frame.height, monitor_frame.draw_x, monitor_frame.draw_y, monitor_frame.card_width, monitor_frame.card_height)) || !visible {
                    if SetWindowPos(
                        hwnd,
                        HWND_TOPMOST,
                        x,
                        y,
                        monitor_frame.width,
                        monitor_frame.height,
                        SWP_NOACTIVATE | SWP_SHOWWINDOW,
                    ) == 0 {
                        ShowWindow(hwnd, SW_HIDE);
                        visible = false;
                        last_position = None;
                        std::thread::sleep(Duration::from_millis(20));
                        continue;
                    }
                    last_position = Some((x, y, monitor_frame.width, monitor_frame.height, monitor_frame.draw_x, monitor_frame.draw_y, monitor_frame.card_width, monitor_frame.card_height));
                }
                if let Ok(value) = LATEST.try_lock() {
                    if let Some(value) = value.as_ref() {
                        snapshot = value.clone();
                    }
                }
                let mut reading = snapshot.readings.clone();
                if snapshot
                    .sampled
                    .is_none_or(|t| t.elapsed() >= Duration::from_secs(3))
                {
                    reading.cpu = None;
                    reading.fps = None;
                    reading.rates = None;
                    reading.cpu_details = Default::default();
                    reading.ram = None;
                    reading.gpu = None;
                    reading.vram = None;
                    reading.telemetry_stale = true;
                }
                let (loading, age) = frame_state(clock_us(), LAST_FRAME.load(Ordering::Relaxed));
                reading.loading = loading;
                reading.frame_age_ms = age;
                if loading {
                    reading.fps = None;
                } else if age >= 1000 {
                    reading.fps = Some(0.);
                    reading.ms = age as f64;
                }
                let pixels = canvas.render_with_options(
                    &reading,
                    snapshot.graph.as_ref().unwrap_or(&empty_graph),
                    monitor_options.detail,
                );
                let mut info = BITMAPINFO::default();
                info.bmiHeader.biSize = size_of::<BITMAPINFOHEADER>() as u32;
                info.bmiHeader.biWidth = canvas::WIDTH as i32;
                info.bmiHeader.biHeight = -(canvas::HEIGHT as i32);
                info.bmiHeader.biPlanes = 1;
                info.bmiHeader.biBitCount = 32;
                info.bmiHeader.biCompression = BI_RGB;
                {
                    let painted = if monitor_surface.present(
                        hwnd as usize, { let source: *const std::ffi::c_void = pixels.as_ptr().cast(); source.cast::<u8>() },
                        std::ptr::addr_of!(info).cast::<u8>(),
                        canvas::WIDTH as usize, canvas::HEIGHT as usize,
                        monitor_options.detail.height() as usize, &monitor_frame,
                        255u8,
                    ) { 1u32 } else { 0u32 };
                    if painted == 0 {
                        if !monitor_surface_warning {
                            eprintln!("SunwardPerformanceMonitor: rounded upload failed (Win32 {})", monitor_surface.last_error());
                            monitor_surface_warning = true;
                        }
                        ShowWindow(hwnd, SW_HIDE);
                        visible = false;
                        last_position = None;
                        std::thread::sleep(Duration::from_millis(20));
                        continue;
                    }
                    monitor_surface_warning = false;
                    #[cfg(test)]
                    if painted > 0 {
                        UI_PAINTS.fetch_add(1, Ordering::Relaxed);
                    }
                    #[cfg(not(test))]
                    let _ = painted;
                }
            } else if visible {
                ShowWindow(hwnd, SW_HIDE);
            }
            visible = want;
            #[cfg(test)]
            {
                use windows_sys::Win32::Foundation::FILETIME;
                use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
                let (mut c, mut e, mut k, mut u) = (
                    FILETIME::default(),
                    FILETIME::default(),
                    FILETIME::default(),
                    FILETIME::default(),
                );
                if GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) != 0 {
                    let ticks = |v: FILETIME| {
                        (u64::from(v.dwHighDateTime) << 32) | u64::from(v.dwLowDateTime)
                    };
                    UI_CPU_US.store((ticks(k) + ticks(u)) / 10, Ordering::Relaxed);
                }
            }
            std::thread::sleep(Duration::from_millis(if monitor_slide.active() { 16 } else { 20 }));
        }
        DestroyWindow(hwnd);
        WINDOW.store(0, Ordering::Relaxed);
        UnregisterClassW(class.as_ptr(), instance);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_ui_and_telemetry_continue_without_present() {
        // A real Win32 window and sampler, but no D3D device/guest required.
        super::super::shown().store(true, Ordering::Relaxed);
        start();
        let limit = Instant::now() + Duration::from_secs(8);
        while UI_PAINTS.load(Ordering::Relaxed) == 0 && Instant::now() < limit {
            std::thread::sleep(Duration::from_millis(50));
        }
        let first = UI_PAINTS.load(Ordering::Relaxed);
        assert!(first > 0, "native monitor window did not paint");
        let seconds = std::env::var("SUNWARD_MONITOR_TEST_STALL_SECONDS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(5)
            .clamp(1, 30);
        assert_eq!(LAST_FRAME.load(Ordering::Relaxed), 0);
        let fresh = || LATEST.lock().unwrap().as_ref().and_then(|s| s.sampled);
        let deadline = Instant::now() + Duration::from_secs(3);
        while fresh().is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(fresh().is_some(), "no telemetry before first frame");
        presented();
        let initial_frames = FRAMES.load(Ordering::Acquire);
        let last = LAST_FRAME.load(Ordering::Relaxed);
        let before = UI_PAINTS.load(Ordering::Relaxed);
        let cpu_before = UI_CPU_US.load(Ordering::Relaxed);
        let mut sample = fresh().unwrap();
        let start = Instant::now();
        for _ in 0..seconds {
            std::thread::sleep(Duration::from_secs(1));
            let next = fresh().unwrap();
            assert!(next > sample && next.elapsed() < Duration::from_secs(2));
            sample = next;
            assert_eq!(FRAMES.load(Ordering::Acquire), initial_frames);
        }
        let paints = UI_PAINTS.load(Ordering::Relaxed) - before;
        assert!(paints >= seconds * 3);
        assert!(frame_state(clock_us(), last).1 >= seconds * 1000 - 20);
        let cpu_us = UI_CPU_US.load(Ordering::Relaxed).saturating_sub(cpu_before);
        eprintln!(
            "monitor stall={seconds}s paints={paints} UI CPU us={cpu_us} wall ms={} fresh telemetry",
            start.elapsed().as_millis()
        );
        presented();
        assert_eq!(FRAMES.load(Ordering::Acquire), initial_frames + 1);
        assert!(frame_state(clock_us(), LAST_FRAME.load(Ordering::Relaxed)).1 < 100);
        let until = Instant::now() + Duration::from_secs(2);
        while !LATEST
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .readings
            .fps
            .is_some_and(|fps| fps > 0.)
        {
            assert!(Instant::now() < until, "FPS did not recover");
            std::thread::sleep(Duration::from_millis(20));
        }
        if std::env::var_os("SUNWARD_MONITOR_TEST_FENCE").is_some() {
            fence_gate();
        }
        if std::env::var_os("SUNWARD_MONITOR_TEST_WINDOW").is_some() {
            window_acceptance();
        }
        super::super::shown().store(false, Ordering::Relaxed);
    }

    fn window_acceptance() {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{KEYEVENTF_KEYUP, keybd_event};
        struct TestWindow {
            hwnd: HWND,
            old: HWND,
        }
        impl Drop for TestWindow {
            fn drop(&mut self) {
                GAME.store(0, Ordering::Relaxed);
                unsafe {
                    DestroyWindow(self.hwnd);
                    if !self.old.is_null() && IsWindow(self.old) != 0 {
                        SetForegroundWindow(self.old);
                    }
                }
            }
        }
        let title: Vec<u16> = "Sunward test window".encode_utf16().chain([0]).collect();
        let class: Vec<u16> = "STATIC".encode_utf16().chain([0]).collect();
        unsafe {
            let old = GetForegroundWindow();
            let hwnd = CreateWindowExW(
                0,
                class.as_ptr(),
                title.as_ptr(),
                WS_OVERLAPPEDWINDOW,
                40,
                40,
                800,
                600,
                null_mut(),
                null_mut(),
                GetModuleHandleW(null()),
                null(),
            );
            assert!(!hwnd.is_null());
            let _fixture = TestWindow { hwnd, old };
            ShowWindow(hwnd, SW_SHOW);
            SetForegroundWindow(hwnd);
            assert_eq!(
                GetForegroundWindow(),
                hwnd,
                "interactive foreground required"
            );
            attach(hwnd as usize);
            let overlay = WINDOW.load(Ordering::Relaxed) as HWND;
            assert!(!overlay.is_null());
            let verify = |mode: &str| {
                std::thread::sleep(Duration::from_millis(350));
                let (mut game_rect, mut hud_rect) = (RECT::default(), RECT::default());
                assert_ne!(GetWindowRect(hwnd, &mut game_rect), 0);
                assert_ne!(GetWindowRect(overlay, &mut hud_rect), 0);
                assert_ne!(IsWindowVisible(overlay), 0);
                assert_eq!(
                    hud_rect.left,
                    (game_rect.right - canvas::WIDTH as i32 - 8).max(game_rect.left)
                );
                assert_eq!(hud_rect.top, game_rect.top + 8);
                eprintln!("native {mode} placement PASS");
            };
            verify("windowed");
            // Intentionally no PeekMessage/DispatchMessage for the fixture.
            // Only the monitor has a running message loop during this test.
            assert_eq!(GetForegroundWindow(), hwnd);
            assert!(GetAsyncKeyState(VK_F1 as i32) >= 0);
            let toggle = |expected: bool| {
                assert_eq!(GetForegroundWindow(), hwnd);
                keybd_event(VK_F1 as u8, 0, 0, 0);
                std::thread::sleep(Duration::from_millis(160));
                keybd_event(VK_F1 as u8, 0, KEYEVENTF_KEYUP, 0);
                std::thread::sleep(Duration::from_millis(160));
                assert_eq!(super::super::shown().load(Ordering::Relaxed), expected);
                assert_eq!(IsWindowVisible(overlay) != 0, expected);
            };
            toggle(false);
            toggle(true);
            eprintln!("native F1 without game message loop PASS");
            SetWindowLongPtrW(hwnd, GWL_STYLE, WS_POPUP as isize);
            SetWindowPos(
                hwnd,
                HWND_TOP,
                0,
                0,
                GetSystemMetrics(SM_CXSCREEN),
                GetSystemMetrics(SM_CYSCREEN),
                SWP_FRAMECHANGED | SWP_SHOWWINDOW,
            );
            verify("borderless fullscreen");
        }
    }

    fn fence_gate() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        let mut device: Option<ID3D12Device> = None;
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut device) }
            .expect("real D3D12 device");
        let device = device.unwrap();
        let queue: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }
        .unwrap();
        let gate: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let done: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        let event = unsafe { CreateEventW(null(), 0, 0, null()) };
        assert!(!event.is_null());
        unsafe {
            queue.Wait(&gate, 1).unwrap();
            queue.Signal(&done, 1).unwrap();
        }
        let release = gate.clone();
        let watchdog = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_secs(5));
            unsafe { release.Signal(1) }.unwrap();
        });
        let before = UI_PAINTS.load(Ordering::Relaxed);
        let frames = FRAMES.load(Ordering::Acquire);
        let sample = LATEST.lock().unwrap().as_ref().unwrap().sampled.unwrap();
        let started = Instant::now();
        unsafe {
            done.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE(event))
                .unwrap();
        }
        let wait = unsafe { WaitForSingleObject(event, 10000) };
        watchdog.join().unwrap();
        if wait == WAIT_OBJECT_0 {
            unsafe {
                CloseHandle(event);
            }
        }
        assert_eq!(wait, WAIT_OBJECT_0, "bounded D3D12 fence wait failed");
        assert!(started.elapsed() >= Duration::from_secs(4));
        assert_eq!(frames, FRAMES.load(Ordering::Acquire));
        let paints = UI_PAINTS.load(Ordering::Relaxed) - before;
        assert!(paints >= 15);
        let fresh = LATEST.lock().unwrap().as_ref().unwrap().sampled.unwrap();
        assert!(fresh > sample && fresh.elapsed() < Duration::from_secs(2));
        eprintln!(
            "native D3D12 fence gate wall_ms={} paints={paints}",
            started.elapsed().as_millis()
        );
        presented();
    }

    #[test]
    fn frame_age_advances_without_new_presents() {
        assert_eq!(frame_state(501001, 0), (true, 501));
        assert_eq!(frame_state(1500000, 200000), (false, 1300));
        assert_eq!(frame_state(2500000, 200000), (false, 2300));
        assert_eq!(frame_state(2500000, 2490000), (false, 10));
    }
}

// CPU-only rounded presentation; the runtime D3D12 path is unchanged.
#[path = "rounded_surface.rs"]
mod rounded_surface;
