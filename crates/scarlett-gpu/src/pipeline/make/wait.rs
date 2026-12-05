//! Frame wait budgets and completion notification for pipeline workers.
use super::Pending;
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Bounded wait buckets. A completion wakes only the matching bucket.
const DONE_SHARDS: usize = 64;
static DONE: [(Mutex<()>, Condvar); DONE_SHARDS] =
    [const { (Mutex::new(()), Condvar::new()) }; DONE_SHARDS];
pub(super) fn done_for(p: &Pending) -> &'static (Mutex<()>, Condvar) {
    &DONE[((p as *const Pending as usize) >> 4) % DONE_SHARDS]
}
pub(super) fn notify_done(p: &Pending) {
    let (lock, done) = done_for(p);
    // Pair with the waiter's predicate check before sleeping.
    let held = lock.lock().unwrap_or_else(|e| e.into_inner());
    drop(held);
    done.notify_all();
}

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("SCARLETT_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            // 0 by default: a draw whose pipeline is still being made is
            // left out of that frame instead of holding it up to 500 ms (a
            // first run then stood at ~1 fps, ~780 ms a frame, while the
            // title's pipelines were made). What every lit test run used.
            .unwrap_or(0);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// As [`wait_budget`], for passes over the screen (`SCARLETT_SCREEN_WAIT_MS`,
/// 10 s; 0: like the others). Below the title's 30 s watchdog.
fn screen_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("SCARLETT_SCREEN_WAIT_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(10_000);
        Duration::from_millis(millis)
    })
}

/// Whether passes over the screen go before the others.
pub(super) fn screens_first() -> bool {
    !screen_budget().is_zero()
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `SCARLETT_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// Waits for `p` while frame `frame` has budget left.
pub(super) fn wait(p: &Pending, frame: u64) {
    // Completion may have won the race between the caller's check and
    // entering the wait path. Do not reserve frame budget or lock a bucket.
    if p.made.get().is_some() {
        return;
    }
    // One-shot scene producers share a wall-clock deadline, not exclusive
    // reservations: concurrent recording threads must all be able to wait.
    if p.scene_input && screens_first() {
        static SCENE_DEADLINE: Mutex<Option<(u64, Instant)>> = Mutex::new(None);
        let budget = screen_budget().min(Duration::from_secs(10));
        let deadline = {
            let mut slot = SCENE_DEADLINE.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_none_or(|(f, _)| *f < frame) {
                *slot = Some((frame, Instant::now() + budget));
            }
            slot.as_ref().filter(|(f, _)| *f == frame).map(|(_, d)| *d)
        };
        if let Some(deadline) = deadline {
            let (lock, done) = done_for(p);
            let held = lock.lock().unwrap_or_else(|e| e.into_inner());
            let _result = done.wait_timeout_while(
                held, deadline.saturating_duration_since(Instant::now()),
                |_| p.made.get().is_none(),
            ).unwrap_or_else(|e| e.into_inner());
        }
        return;
    }
    let screen = p.screen && screens_first();
    let budget = if screen {
        screen_budget()
    } else {
        wait_budget()
    };
    if budget.is_zero() {
        return;
    }
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now); of the passes over the screen too.
    static SPENT: [Mutex<(u64, Duration)>; 2] =
        [const { Mutex::new((u64::MAX, Duration::ZERO)) }; 2];
    let spent_of = &SPENT[usize::from(screen)];
    let shared = shared_budget();
    let left = {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = budget.saturating_sub(spent.1);
        if shared {
            spent.1 += left;
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    let _phase = crate::slow_profile::scope(
        "pipeline_scheduler",
        if screen { "screen_wait" } else { "draw_wait" },
        0,
        "none",
    );
    let (lock, done) = done_for(p);
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done
            .wait_timeout(held, rest)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    drop(held);
    let waited = started.elapsed().min(left);
    if screen && waited > Duration::from_millis(500) {
        tracing::info!(
            ms = waited.as_millis() as u64,
            made = p.made.get().is_some(),
            shaders = ?p.shaders,
            "a pass over the screen was waited for (SCARLETT_SCREEN_WAIT_MS=0: use ordinary frame budget)"
        );
    }
    {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}
