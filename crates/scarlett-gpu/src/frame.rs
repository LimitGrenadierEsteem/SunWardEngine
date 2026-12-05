//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);

struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
}

static CLOCK: Mutex<Option<Clock>> = Mutex::new(None);
static FRAME: AtomicU64 = AtomicU64::new(0);

// A single host callback is registered before title execution. It runs only
// after an ORIGIN wait advances the guest frame token, on that calling thread.
static FRAME_CALLBACK: OnceLock<fn(u64, f64)> = OnceLock::new();
thread_local! {
    static LAST_CALLBACK_FRAME: std::cell::Cell<Option<Instant>> = const { std::cell::Cell::new(None) };
}

/// Register the optional per-frame host callback. Registration is process-wide
/// and intentionally one-shot; callbacks execute synchronously on the title's
/// ORIGIN-wait thread, never on a D3D12 queue worker.
pub fn register_frame_callback(callback: fn(u64, f64)) -> Result<(), &'static str> {
    FRAME_CALLBACK
        .set(callback)
        .map_err(|_| "frame callback already registered")
}

fn callback_delta(previous: Option<Instant>, now: Instant) -> f64 {
    previous.map_or(1.0 / 60.0, |then| now.duration_since(then).as_secs_f64())
}

fn notify_frame(frame: u64) {
    let Some(callback) = FRAME_CALLBACK.get().copied() else {
        return;
    };
    let now = Instant::now();
    let delta = LAST_CALLBACK_FRAME.with(|last| {
        let previous = last.replace(Some(now));
        callback_delta(previous, now)
    });
    // A Rust callback must not unwind through the extern "system" guest wait.
    let _ = catch_unwind(AssertUnwindSafe(|| callback(frame, delta)));
}

fn clock() -> std::sync::MutexGuard<'static, Option<Clock>> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let interval = match length {
        0 => SIXTIETH,
        us => Duration::from_micros(u64::from(us)),
    };
    tracing::info!(?interval, unpaced = unpaced(), "guest frame interval");
    // A new interval starts from now, after the last tick handed out.
    let first = LAST
        .iter()
        .map(|t| t.load(Ordering::Relaxed))
        .max()
        .unwrap_or(0);
    *clock() = Some(Clock {
        start: Instant::now(),
        interval,
        first,
    });
    S_OK
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub(crate) fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// For tests of what is done once a frame.
#[cfg(test)]
pub(crate) fn test_advance() {
    FRAME.fetch_add(1, Ordering::Relaxed);
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn last(kind: u32) -> &'static AtomicU64 {
    &LAST[(kind as usize).min(LAST.len() - 1)]
}

/// The next tick after now and after the last one a wait for `kind` ended
/// on (an event happens once per tick: a wait woken a little early must not
/// let the next one end on the same tick), and how long until it.
fn next_tick(kind: u32) -> (u64, Duration) {
    let mut clock = clock();
    let c = clock.get_or_insert_with(|| Clock {
        start: Instant::now(),
        interval: SIXTIETH,
        first: 0,
    });
    let elapsed = c.start.elapsed().as_nanos();
    let interval = c.interval.as_nanos().max(1);
    let tick =
        (c.first + (elapsed / interval + 1) as u64).max(last(kind).load(Ordering::Relaxed) + 1);
    let at = u128::from(tick - c.first) * interval;
    (
        tick,
        Duration::from_nanos(at.saturating_sub(elapsed) as u64),
    )
}

/// PC presentation is unpaced by default. Explicit 0 restores the guest clock
/// for diagnosis; the interval requested by the title remains available.
fn unpaced_setting(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "false" | "off"))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Policy {
    Unlimited,
    Guest,
    Cap(u32),
}

fn resolve_policy(cap: Option<&str>, legacy: Option<&str>) -> Option<Policy> {
    match cap.map(str::trim) {
        Some("guest") => Some(Policy::Guest),
        Some(s) => match s.parse::<u32>().ok()? {
            0 => Some(Policy::Unlimited),
            n @ 1..=1000 => Some(Policy::Cap(n)),
            _ => None,
        },
        None => Some(if unpaced_setting(legacy) {
            Policy::Unlimited
        } else {
            Policy::Guest
        }),
    }
}

const GUEST: u32 = u32::MAX;

fn encode_policy(mode: Policy) -> u32 {
    match mode {
        Policy::Unlimited => 0,
        Policy::Guest => GUEST,
        Policy::Cap(n) => n,
    }
}

fn decode_policy(value: u32) -> Policy {
    match value {
        0 => Policy::Unlimited,
        GUEST => Policy::Guest,
        n => Policy::Cap(n),
    }
}

fn live_value(s: &str) -> Option<u32> {
    let s = s.trim();
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u32>().ok().filter(|&n| n <= 1000)
}

fn policy() -> Policy {
    use std::sync::atomic::AtomicU32;
    static MODE: std::sync::OnceLock<AtomicU32> = std::sync::OnceLock::new();
    let mode = MODE.get_or_init(|| {
        let cap = std::env::var("SCARLETT_FPS_CAP").ok();
        let legacy = std::env::var("SCARLETT_FRAME_UNPACED").ok();
        let initial = resolve_policy(cap.as_deref(), legacy.as_deref()).unwrap_or_else(|| {
            tracing::warn!(?cap, "invalid SCARLETT_FPS_CAP; falling back to guest clock");
            Policy::Guest
        });
        tracing::info!(mode = ?initial, "PC frame pacing policy");
        // Guest is intentionally a launch-only diagnostic mode. Live control
        // never modifies guest clocks or the simulation's timing functions.
        if initial != Policy::Guest {
            if let Some(path) = std::env::var_os("SCARLETT_FPS_CONTROL_FILE").filter(|p| !p.is_empty()) {
                let path = std::path::PathBuf::from(path);
                let _ = std::thread::Builder::new().name("fps-control".into()).spawn(move || {
                    loop {
                        std::thread::sleep(Duration::from_millis(100));
                        let Some(mode) = MODE.get() else { continue; };
                        // Reject oversized, incomplete or malformed input; keep last valid mode.
                        use std::io::Read;
                        let mut s = String::new();
                        if std::fs::File::open(&path).and_then(|f| f.take(32).read_to_string(&mut s)).is_ok()
                            && s.len() < 32
                            && let Some(n) = live_value(&s)
                        {
                            let old = mode.swap(n, Ordering::AcqRel);
                            if old != n {
                                tracing::info!(mode = ?decode_policy(n), "live PC frame pacing changed");
                            }
                        }
                    }
                }).inspect_err(|e| tracing::warn!(error = %e, "FPS control worker not started"));
            }
        }
        AtomicU32::new(encode_policy(initial))
    });
    decode_policy(mode.load(Ordering::Acquire))
}

fn unpaced() -> bool {
    policy() != Policy::Guest
}

fn cap_period(fps: u32) -> Duration {
    Duration::from_nanos(1_000_000_000u64.div_ceil(u64::from(fps)))
}

/// Cap the title's Present submissions, not simulation timers. No debt or
/// catch-up burst after a slow frame; no lock or sleep in Unlimited mode.
fn pace_cap(last: &mut Option<Instant>, period: Duration) -> Duration {
    let start = Instant::now();
    if let Some(previous) = *last {
        loop {
            let remaining = period.saturating_sub(previous.elapsed());
            if remaining.is_zero() {
                break;
            }
            std::thread::sleep(remaining);
        }
    }
    *last = Some(Instant::now());
    start.elapsed()
}

pub(crate) fn pace_present() {
    let Policy::Cap(fps) = policy() else {
        return;
    };
    static LAST_PRESENT: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = LAST_PRESENT.lock().unwrap_or_else(|e| e.into_inner());
    let elapsed = pace_cap(&mut last, cap_period(fps));
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        crate::copystat::add(crate::copystat::C::PaceWaits, 1);
        crate::copystat::add(crate::copystat::C::PaceUs, elapsed.as_micros() as u64);
    }
    #[cfg(not(all(windows, feature = "diagnostics")))]
    let _ = elapsed;
}

/// Device method: blocks until the next tick (or the time-out) in paced mode; an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. Ticks are absolute (start plus whole intervals), so
/// lateness never accumulates.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    wait_impl(
        kind,
        timeout_ms,
        flags,
        token,
        unpaced() || crate::fastboot::skip_pacing(),
    )
}

fn wait_impl(kind: u32, timeout_ms: u32, flags: u32, token: *mut u64, bypass: bool) -> HRESULT {
    let origin = kind == ORIGIN;
    // Remove only synthetic display cadence, not resource synchronization.
    if bypass {
        if origin {
            let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
            if !token.is_null() {
                // SAFETY: checked non-null; the title passes its token.
                unsafe { token.write(frame) };
            }
            notify_frame(frame);
        }
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::copystat::add(crate::copystat::C::PaceWaits, 1);
        return S_OK;
    }
    let (mut tick, mut wait) = next_tick(kind);
    let limit = Duration::from_millis(u64::from(timeout_ms));
    // A blocking wait for an event that has happened since the last wait
    // for it ended (a frame took longer than a tick) ends at once, on the
    // tick that passed: sleeping on to the next one cost 17 ms of every
    // 730 ms frame (run 58: "2.0 frame waits sleeping 16.8 ms"). Polls (a
    // time-out shorter than a tick) answer as before.
    // `SCARLETT_LATE_WAITS=1` sleeps to the next tick, as before.
    static SLEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*SLEEP.get_or_init(|| std::env::var_os("SCARLETT_LATE_WAITS").is_some_and(|v| v == "1"))
        && limit >= wait
        && tick > last(kind).load(Ordering::Relaxed) + 1
    {
        tick -= 1;
        wait = Duration::ZERO;
    }
    let _called = crate::timeline::span("the title's frame wait");
    let hr = if wait > limit {
        if !limit.is_zero() {
            std::thread::sleep(limit);
        }
        TIMEOUT
    } else {
        if !wait.is_zero() {
            std::thread::sleep(wait);
        }
        last(kind).fetch_max(tick, Ordering::Relaxed);
        S_OK
    };
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait.min(limit).as_micros() as u64);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if origin && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
        notify_frame(frame);
    }
    #[cfg(feature = "diagnostics")]
    tracing::debug!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick,
        wait_us = wait.as_micros() as u64,
        frame = current(),
        "frame wait"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn callback_delta_uses_monotonic_time() {
        let now = Instant::now();
        assert!((callback_delta(None, now) - 1.0 / 60.0).abs() < f64::EPSILON);
        let previous = now - Duration::from_millis(25);
        assert!((callback_delta(Some(previous), now) - 0.025).abs() < 0.000_001);
    }

    #[test]
    fn waits_end_on_ticks_and_count_frames() {
        let null = std::ptr::null();
        let wait = |_: This, kind, timeout, _: *const u8, flags, token| {
            wait_impl(kind, timeout, flags, token, false)
        };
        assert_eq!(set_interval(null, null, 2_000, 1, 0), S_OK);
        let mut first = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut first), S_OK);
        let before = Instant::now();
        let mut second = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut second), S_OK);
        assert!(second > first);
        // At the tick, not at the time-out (a busy PC may wake it late).
        assert!(before.elapsed() <= Duration::from_millis(500));
        assert_eq!(wait(null, 0, 0, std::ptr::null(), 0, &mut second), TIMEOUT);
        // Tokens count frames, a frame started early on a time-out too.
        let mut early = 0;
        let flags = TOKEN_ON_TIMEOUT;
        assert_eq!(
            wait(null, 0, 0, std::ptr::null(), flags, &mut early),
            TIMEOUT
        );
        let mut next = 0;
        assert_eq!(wait(null, 0, 1_000, std::ptr::null(), 0, &mut next), S_OK);
        assert!(early == second + 1 && next == early + 1);
        assert!(LAST[0].load(Ordering::Relaxed) >= 2);

        // The title's loop (the clock is global, so in the same test): an
        // origin poll that times out (and starts the frame), then a
        // blocking flip wait. Each flip takes its own tick.
        const FLIP: u32 = 2;
        // (The ticks are far apart, and it may take a few tries: a busy PC
        // wakes a wait tens of milliseconds late at times.)
        assert_eq!(set_interval(null, null, 60_000, 3, 0), S_OK);
        let mut token = 0;
        let mut four = || -> Vec<u64> {
            (0..4)
                .map(|_| {
                    let _ = wait(null, 0, 0, std::ptr::null(), TOKEN_ON_TIMEOUT, &mut token);
                    assert_eq!(
                        wait(null, FLIP, u32::MAX, std::ptr::null(), 0, &mut token),
                        S_OK
                    );
                    LAST[2].load(Ordering::Relaxed)
                })
                .collect()
        };
        let mut flips = four();
        for _ in 0..10 {
            if flips.windows(2).all(|w| w[1] == w[0] + 1) {
                break;
            }
            flips = four();
        }
        assert!(flips.windows(2).all(|w| w[1] == w[0] + 1), "{flips:?}");
        // Even when a flip wait begins on the tick another just ended on.
        let (tick, _) = next_tick(FLIP);
        assert!(tick > flips[3]);
        assert_eq!(set_interval(null, null, 33_333, 3, 0), S_OK);
        let mut token = 0;
        let mut previous = current();
        for _ in 0..128 {
            assert_eq!(
                wait_impl(ORIGIN, 0, TOKEN_ON_TIMEOUT, &mut token, true),
                S_OK
            );
            assert_eq!(token, previous + 1);
            assert_eq!(wait_impl(FLIP, u32::MAX, 0, &mut token, true), S_OK);
            assert_eq!(token, previous + 1);
            previous = token;
        }
    }

    /// Run alone: both modes use the same guest interval, event order and
    /// work, but no real renderer. This measures the synthetic limiter only.
    #[test]
    #[ignore = "timed A/B microbenchmark; run alone"]
    fn frame_policy_ab_benchmark() {
        let null = std::ptr::null();
        let run = |bypass: bool| {
            assert_eq!(set_interval(null, null, 33_333, 3, 0), S_OK);
            let mut token = 0;
            let start = Instant::now();
            let mut times = Vec::with_capacity(30);
            for _ in 0..30 {
                let before = Instant::now();
                let hr = wait_impl(ORIGIN, 0, TOKEN_ON_TIMEOUT, &mut token, bypass);
                assert!(hr == S_OK || hr == TIMEOUT);
                assert_eq!(wait_impl(2, u32::MAX, 0, &mut token, bypass), S_OK);
                // A deterministic simulated 5 ms render workload in both cases.
                let work = Instant::now();
                while work.elapsed() < Duration::from_millis(5) {
                    std::hint::spin_loop();
                }
                times.push(before.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(f64::total_cmp);
            let elapsed = start.elapsed().as_secs_f64();
            println!(
                "bypass={bypass} frames=30 total_ms={:.3} fps={:.3} p50_ms={:.3} p95_ms={:.3} p99_ms={:.3}",
                elapsed * 1000.,
                30. / elapsed,
                times[15],
                times[28],
                times[29]
            );
            elapsed
        };
        let paced = run(false);
        let unpaced = run(true);
        assert!(paced > unpaced, "paced={paced} unpaced={unpaced}");
    }

    #[test]
    fn cap_does_not_accumulate_debt_or_allow_early_presents() {
        let period = cap_period(120);
        let mut last = None;
        pace_cap(&mut last, period);
        for _ in 0..3 {
            let previous = last.unwrap();
            pace_cap(&mut last, period);
            assert!(last.unwrap().duration_since(previous) >= period);
        }
        last = Some(Instant::now() - Duration::from_secs(1));
        pace_cap(&mut last, period);
        let previous = last.unwrap();
        pace_cap(&mut last, period);
        assert!(last.unwrap().duration_since(previous) >= period);
    }

    #[test]
    fn live_control_rejects_invalid_and_accepts_numeric_only() {
        for (raw, expected) in [
            ("0\n", Some(0)),
            ("11", Some(11)),
            ("144", Some(144)),
            ("1000", Some(1000)),
            ("1001", None),
            ("guest", None),
            ("", None),
            ("-1", None),
            ("1 2", None),
            ("+1", None),
        ] {
            assert_eq!(live_value(raw), expected);
        }
        for mode in [
            Policy::Unlimited,
            Policy::Guest,
            Policy::Cap(11),
            Policy::Cap(1000),
        ] {
            assert_eq!(decode_policy(encode_policy(mode)), mode);
        }
    }

    #[test]
    fn pc_pacing_is_unlimited_unless_explicitly_disabled() {
        assert_eq!(resolve_policy(None, None), Some(Policy::Unlimited));
        assert_eq!(resolve_policy(None, Some("0")), Some(Policy::Guest));
        assert_eq!(
            resolve_policy(Some("0"), Some("0")),
            Some(Policy::Unlimited)
        );
        assert_eq!(
            resolve_policy(Some("guest"), Some("1")),
            Some(Policy::Guest)
        );
        assert_eq!(resolve_policy(Some("144"), None), Some(Policy::Cap(144)));
        assert_eq!(resolve_policy(Some("1001"), None), None);
        assert_eq!(resolve_policy(Some("invalid"), None), None);
        assert_eq!(cap_period(60).as_nanos(), 16_666_667);
        assert!(unpaced_setting(None));
        assert!(unpaced_setting(Some("1")));
        assert!(!unpaced_setting(Some("0")));
        assert!(!unpaced_setting(Some("off")));
    }
}
