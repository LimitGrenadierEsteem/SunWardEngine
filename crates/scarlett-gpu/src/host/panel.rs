//! F1 performance monitor with independent native window.
mod canvas;
mod cpu;
mod external;
mod native;
mod presentation;
mod telemetry;
// Default detailed diagnostics, docked at the right edge. Publish both
// settings together so the UI cannot observe a mixed configuration.
static DISPLAY_OPTIONS: AtomicU32 = AtomicU32::new(2 | (1 << 8));

fn display_options() -> presentation::Options {
    let raw = DISPLAY_OPTIONS.load(Ordering::Acquire);
    presentation::Options::from_raw(raw & 0xff, raw >> 8).unwrap_or_default()
}

pub(crate) fn configure_display(detail_level: u32, dock_side: u32) -> bool {
    if presentation::Options::from_raw(detail_level, dock_side).is_none() {
        return false;
    }
    DISPLAY_OPTIONS.store(detail_level | (dock_side << 8), Ordering::Release);
    true
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static STARTED: AtomicBool = AtomicBool::new(false);
pub(crate) fn enabled() -> bool {
    ENABLED.load(Ordering::Acquire)
}
pub(super) fn attach(hwnd: usize) {
    if enabled() {
        if external::active() {
            external::attach(hwnd);
        } else {
            native::attach(hwnd);
        }
    }
}
pub(super) fn presented() {
    if enabled() {
        if external::active() {
            external::presented();
        } else {
            native::presented();
        }
    }
}
pub(super) fn render_started() {
    if enabled() {
        external::render();
    }
}
pub(super) fn submitted() {
    if enabled() {
        external::submitted();
    }
}
pub(super) fn retired(value: u64) {
    if enabled() {
        external::retired(value);
    }
}
pub(super) fn fence(value: u64) {
    if enabled() {
        external::fence(value);
    }
}
pub(super) fn is_monitor(hwnd: usize) -> bool {
    native::is_monitor(hwnd)
}
/// One activation per runtime lifetime; only the script owns this lease.
pub(crate) fn start() -> bool {
    if STARTED.swap(true, Ordering::AcqRel) {
        return false;
    }
    ENABLED.store(true, Ordering::Release);
    // Keep existing independent UI and sampler implementation.
    // ASI owns the lifetime of the structured in-process dashboard.
    native::start();
    true
}
pub(crate) fn stop() {
    ENABLED.store(false, Ordering::Release);
    external::stop();
    native::stop();
}
pub(crate) fn message_toggle() {
    if enabled() && !external::active() && !native::owns_key() {
        toggle();
    }
}
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Duration;

const EVERY: Duration = Duration::from_millis(500);
const GRAPH_WIDTH: usize = 140;
const GRAPH_HEIGHT: u32 = 48;
const TARGET_MS: f32 = 1000.0 / 60.0;
#[derive(Clone)]
struct Graph {
    points: [[u8; GRAPH_WIDTH]; 2],
    limits: [f32; 2],
}

fn shown() -> &'static AtomicBool {
    static SHOWN: OnceLock<AtomicBool> = OnceLock::new();
    SHOWN.get_or_init(|| {
        AtomicBool::new(
            std::env::var_os("SCARLETT_PANEL").is_none() || crate::switch::on("SCARLETT_PANEL"),
        )
    })
}

pub(crate) fn toggle() {
    shown().fetch_xor(true, Ordering::Relaxed);
}

fn cycle_view() {
    // Keep dock bits and any future flags intact, even if SDK configuration
    // is published concurrently. The keyboard selection is session-local.
    let _ = DISPLAY_OPTIONS.fetch_update(Ordering::AcqRel, Ordering::Acquire, |raw| {
        let options = presentation::Options::from_raw(raw & 0xff, raw >> 8)?;
        Some((raw & !0xff) | options.detail.next() as u32)
    });
}

struct History {
    ms: std::collections::VecDeque<f32>,
}

impl History {
    fn new() -> Self {
        Self {
            ms: std::collections::VecDeque::with_capacity(GRAPH_WIDTH),
        }
    }

    fn push(&mut self, ms: f32) {
        if ms > 0.0 && ms.is_finite() {
            if self.ms.len() == GRAPH_WIDTH {
                self.ms.pop_front();
            }
            self.ms.push_back(ms);
        }
    }

    fn graph(&self) -> Graph {
        // Size both plots from the central 95% of the samples. A single long stall
        // still reaches the ceiling and appears in LONGEST without flattening the trace.
        let mut sorted = [0.0; GRAPH_WIDTH];
        let count = self.ms.len();
        for (i, &ms) in self.ms.iter().enumerate() {
            sorted[i] = ms;
        }
        sorted[..count].sort_unstable_by(f32::total_cmp);
        let cut = count / 40;
        let (fps, ms) = if count > 0 {
            (1000.0 / sorted[cut], sorted[count - 1 - cut])
        } else {
            (60.0, TARGET_MS)
        };
        let axis = |value: f32, choices: &[f32]| {
            choices
                .iter()
                .copied()
                .find(|&v| v >= value)
                .unwrap_or(*choices.last().unwrap())
        };
        let limits = [
            axis(fps, &[10., 20., 30., 60., 120., 240., 480., 1000.]),
            axis(ms, &[20., 40., 100., 250., 500., 1000., 2500., 5000.]),
        ];
        let mut graph = Graph {
            points: [[u8::MAX; GRAPH_WIDTH]; 2],
            limits,
        };
        for (index, &ms) in (GRAPH_WIDTH - self.ms.len()..).zip(&self.ms) {
            graph.points[0][index] = graph_y(1000.0 / ms, limits[0]);
            graph.points[1][index] = graph_y(ms, limits[1]);
        }
        graph
    }
}

fn graph_y(value: f32, limit: f32) -> u8 {
    ((1.0 - (value / limit).clamp(0.0, 1.0)) * (GRAPH_HEIGHT - 1) as f32).round() as u8
}

#[derive(Default)]
struct Counters {
    draw: u64,
    dispatch: u64,
    submit: u64,
    record: u64,
}
impl Counters {
    fn now() -> Self {
        Self {
            draw: crate::draw::drawn(),
            dispatch: crate::draw::dispatched(),
            submit: super::worked(),
            record: crate::copystat::recorded_ns(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monitor_is_opt_in_and_present_does_not_start_it() {
        assert!(!enabled());
        attach(0);
        presented();
        render_started();
        submitted();
        retired(1);
        fence(1);
        assert!(!enabled());
        assert!(!external::active());
        // Native UI tests may independently start their own fixture.
        assert!(!crate::handle_host_key(0x100, 0x70, 0));
    }

    #[test]
    fn chart_scales_follow_slow_frames_without_losing_the_latest_spike() {
        let mut h = History::new();
        for _ in 0..GRAPH_WIDTH {
            h.push(200.0);
        }
        h.push(8000.0);
        let g = h.graph();
        assert_eq!(g.limits, [10.0, 250.0]);
        assert_eq!(g.points[1][GRAPH_WIDTH - 1], 0);
        assert_eq!(g.points[0][0], graph_y(5.0, 10.0));
    }

    #[test]
    fn native_dashboard_draws_fps_frame_time_and_cpu_charts() {
        let mut history = History::new();
        for i in 0..GRAPH_WIDTH {
            history.push(10.0 + (i % 40) as f32);
        }
        let mut canvas = canvas::Canvas::new(1).unwrap();
        let mut r = canvas::Readings::default();
        r.cpu_details.game_history = vec![45.0; 60];
        r.cpu_details.system_history = vec![70.0; 60];
        let pixels = canvas.render(&r, &history.graph());
        let width = canvas::WIDTH as usize;
        let has = |x: usize, y: usize, w: usize, h: usize, color: u32| {
            (y..y + h)
                .any(|row| (x..x + w).any(|col| pixels[row * width + col] & 0x00ff_ffff == color))
        };
        assert!(has(14, 144, 140, 48, 0x66d995), "FPS trace missing");
        assert!(has(166, 144, 140, 48, 0x77b7eb), "frame-time trace missing");
        assert!(has(14, 409, 140, 38, 0x77daca), "Game CPU chart missing");
        assert!(has(166, 409, 140, 38, 0x77b7eb), "System CPU chart missing");
    }

    #[test]
    fn startup_paints_with_no_device_name_or_timing_samples() {
        let mut canvas = canvas::Canvas::new(1).unwrap();
        let pixels = canvas.render(
            &canvas::Readings::default(),
            &History::new().graph(),
        );
        assert_eq!(pixels.len(), (canvas::WIDTH * canvas::HEIGHT) as usize);
        assert_eq!(pixels[0] & 0x00ff_ffff, 0x111318);
    }
}
