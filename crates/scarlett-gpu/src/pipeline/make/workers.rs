//! Worker startup, task execution, priority and backpressure policy.
use super::wait::{notify_done, screens_first};
use super::{
    Pending,
    queue::{EARLY, MAKING, NOT_QUEUED, Queue, REQUESTED, Task},
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

// Requested work takes precedence over speculation in the native PC path.
// Keep the legacy policy selectable for controlled A/B.
pub(super) fn adaptive_priority() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_PSO_ADAPTIVE_PRIORITY")
        .map_or_else(crate::resource::pc_native_profile::enabled, |v| v == "1"))
}

/// How many workers may make pipelines at once that are known to take long
/// and that no draw has asked for: a quarter of them. On a fresh cache (a
/// change of the translator or the driver) the early list begins with
/// programs that take tens of seconds each: all 16 workers were in them
/// through the whole of the title's loading, 97 pipelines made in 20 s, and
/// the first minute and a half of the world ran at 0.5 to 1.6 s a frame,
/// dropping up to 2,900 draws a frame (run shaders-1).
/// `SCARLETT_PIPELINE_SLOW=0`: in the order the title creates them, as before.
fn slow_history_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("SCARLETT_PIPELINE_SLOW").is_none_or(|v| v != "0"))
}

pub(super) fn slow_limit_for(general: usize, adaptive: bool, pressure: bool) -> usize {
    // The total early budget still reserves a demand worker. Use two
    // speculative slots on a small three/four-worker PC; retain the
    // conservative quarter-pool cap on larger machines and under pressure.
    if pressure { 1 }
    else if adaptive && general <= 4 { general.saturating_sub(1).clamp(1, 2) }
    else { (general / 4).max(1) }
}
fn slow_limit(general: usize, adaptive: bool, pressure: bool) -> usize {
    if !slow_history_enabled() { usize::MAX }
    else { slow_limit_for(general, adaptive, pressure) }
}

// Only speculative jobs need the slow-history lookup. Do not acquire the
// history mutex (or load its file on first use) under the scheduler lock.
pub(super) fn classify_slow(p: &Pending, priority: u8) -> bool {
    priority == EARLY && slow_history_enabled() && super::super::library::slow(&p.key)
}

static QUEUE: std::sync::LazyLock<Mutex<Queue>> =
    std::sync::LazyLock::new(|| Mutex::new(Queue::new()));
static AVAILABLE: Condvar = Condvar::new();
static SCREEN_AVAILABLE: Condvar = Condvar::new();

fn wake_requested(p: &Pending, priority: u8) {
    if priority == REQUESTED && p.screen && screens_first() {
        SCREEN_AVAILABLE.notify_one();
    }
    AVAILABLE.notify_one();
}

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
pub(super) fn start(p: &Arc<Pending>, priority: u8) {
    // Capture late demand even when the speculative worker already owns it.
    if priority == REQUESTED && p.made.get().is_none() {
        p.requested_at.get_or_init(Instant::now);
    }
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            let _ = p.made.set(None);
            notify_done(p);
            tracing::error!("pipeline worker pool unavailable; refusing inline compilation");
        }
        return;
    }
    let slow = classify_slow(p, priority);
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push_as(p, priority, slow) {
        if new {
            PEAK.fetch_max(
                WAITING.fetch_add(1, Ordering::Relaxed) + 1,
                Ordering::Relaxed,
            );
        }
        drop(queue);
        wake_requested(p, priority);
    }
}

/// Workers that make passes over the screen alone, besides the others.
const SCREEN_WORKERS: usize = 2;

pub(super) fn speculative_limit(
    general: usize,
    adaptive: bool,
    graph: bool,
    pressure: bool,
) -> usize {
    if pressure && (adaptive || graph) {
        return 1;
    }
    // Preserve a general worker for demand when speculative work saturates.
    if adaptive {
        general.saturating_sub(1).max(1)
    } else {
        usize::MAX
    }
}

fn next(screens_only: bool, general: usize) -> Task {
    static FANOUT: OnceLock<bool> = OnceLock::new();
    let fanout = *FANOUT.get_or_init(|| {
        std::env::var_os("SCARLETT_SHADER_DEPENDENCY_FANOUT")
            .map_or_else(crate::resource::pc_native_profile::enabled, |v| v == "1")
    });
    let graph = super::super::shader_workers::enabled();
    let adaptive = adaptive_priority();
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let task = {
            let _phase = crate::slow_profile::scope("pipeline_scheduler", "select_task", 0, "none");
            let pressure = crate::residency::pressured();
            queue.task_with_budget(
                screens_only,
                slow_limit(general, adaptive, pressure),
                graph,
                speculative_limit(general, adaptive, graph, pressure),
                fanout,
            )
        };
        if let Some(task) = task {
            drop(queue);
            if fanout && matches!(&task, Task::Shader { .. }) {
                // A requeued pipeline may expose another independent stage.
                AVAILABLE.notify_one();
                SCREEN_AVAILABLE.notify_one();
            }
            return task;
        }
        let available = if screens_only {
            &SCREEN_AVAILABLE
        } else {
            &AVAILABLE
        };
        queue = available.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// How many workers make pipelines: `asked` (`SCARLETT_PIPELINE_WORKERS`, 1 to
/// 64), else two thirds of the logical processors, 2 to 16. They run below the
/// title's own threads, and a cold cache queues hundreds at once.
pub(super) fn worker_count(asked: Option<usize>, processors: usize) -> usize {
    worker_count_for(asked, processors, false)
}

pub(super) fn worker_count_for(
    asked: Option<usize>,
    processors: usize,
    limited_ram: bool,
) -> usize {
    match asked {
        Some(n) => n.clamp(1, 64),
        None if limited_ram => (processors * 3 / 4).clamp(2, 8),
        None => (processors * 2 / 3).clamp(2, 16),
    }
}

/// On a small CPU, do not dedicate two of three workers to screen passes.
/// General workers can also take a screen job; screen-only workers cannot
/// service the hundreds of requested world pipelines.
pub(super) fn screen_worker_count(total: usize, graph: bool, enabled: bool) -> usize {
    if !enabled { return 0; }
    if !graph { return SCREEN_WORKERS; }
    // The screen queue already has first pick on every general worker.
    // On small pools, hard partitioning strands a third of the workers
    // after the loading-screen PSO is ready. Preserve the dedicated fast
    // lane only when at least four general workers remain.
    SCREEN_WORKERS.min(total.saturating_sub(4))
}

/// Priority values are Win32's LOWEST (-2), BELOW_NORMAL (-1), NORMAL (0).
/// Native demand gets the same scheduling class as the game, never above it.
/// Speculation remains subordinate; an explicit lowest override still works.
pub(super) fn task_priority(adaptive: bool, early: bool, lowest: bool, shader: bool) -> i32 {
    if adaptive && !early { 0 }
    else if early && lowest && !shader { -2 }
    else { -1 }
}

/// Starts the workers ([`worker_count`]) on first use.
pub(super) fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let workers = worker_count_for(
            std::env::var("SCARLETT_PIPELINE_WORKERS")
                .ok()
                .and_then(|v| v.trim().parse().ok()),
            std::thread::available_parallelism().map_or(2, |n| n.get()),
            crate::residency::limited_host_ram(),
        );
        let graph = super::super::shader_workers::enabled();
        let screens = screen_worker_count(workers, graph, screens_first());
        let general = if graph { workers - screens } else { workers };
        tracing::info!(
            workers = general + screens,
            general,
            screens,
            graph,
            "pipeline workers"
        );
        for i in 0..general + screens {
            let screens_only = i >= general;
            let prewarm_library = i == 0 && general > 1;
            let spawned = std::thread::Builder::new()
                .name(format!("scarlett-pipelines-{i}"))
                .spawn(move || {
                    // Below the title's own threads (loading, recording),
                    // and the streaming one, which is below normal itself
                    // (`SCARLETT_PIPELINE_LOWEST=0`: level with it, as before).
                    let adaptive = adaptive_priority();
                    let lowest = !screens_only && std::env::var_os("SCARLETT_PIPELINE_LOWEST")
                        .map_or(!adaptive, |v| v != "0");
                    // SAFETY: a plain call on our own thread.
                    unsafe {
                        use windows::Win32::System::Threading::*;
                        let priority = if lowest {
                            THREAD_PRIORITY_LOWEST
                        } else {
                            THREAD_PRIORITY_BELOW_NORMAL
                        };
                        let _ = SetThreadPriority(GetCurrentThread(), priority);
                    }
                    if prewarm_library {
                        super::super::library::prewarm_if_ready();
                    }
                    let mut current_priority = if lowest { -2 } else { -1 };
                    loop {
                        let task = next(screens_only, general);
                        let early = match &task {
                            Task::Shader { early, .. } | Task::Pipeline { early, .. } => *early,
                        };
                        if graph || adaptive {
                            // Promote actual requests, not the entire pool.
                            // Avoid a kernel call when the priority is unchanged.
                            let priority = task_priority(adaptive, early, lowest,
                                matches!(&task, Task::Shader { .. }));
                            if priority != current_priority {
                                unsafe {
                                    use windows::Win32::System::Threading::*;
                                    if SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY(priority)).is_ok() {
                                        current_priority = priority;
                                    }
                                }
                            }
                        }
                        let p = match task {
                            Task::Shader { shader, early } => {
                                ACTIVE_SHADER.fetch_add(1, Ordering::Relaxed);
                                super::super::shader_workers::translate(&shader);
                                ACTIVE_SHADER.fetch_sub(1, Ordering::Relaxed);
                                FINISHED_SHADER.fetch_add(1, Ordering::Relaxed);
                                let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                                queue.shader_done(&shader);
                                if early {
                                    queue.early_active -= 1;
                                }
                                drop(queue);
                                // One shader can unblock several independent pipelines.
                                SCREEN_AVAILABLE.notify_all();
                                AVAILABLE.notify_all();
                                continue;
                            }
                            Task::Pipeline { pipeline, .. } => pipeline,
                        };
                        if let Some(requested) = p.requested_at.get() {
                            crate::slow_profile::record(
                                "pipeline_scheduler",
                                if p.compute {
                                    "compute_requested_age"
                                } else {
                                    "graphics_requested_age"
                                },
                                requested.elapsed(),
                                0,
                                "none",
                            );
                        } else if let Some(queued) = p.queued_at.get() {
                            crate::slow_profile::record(
                                "pipeline_scheduler",
                                if p.compute {
                                    "compute_speculative_age"
                                } else {
                                    "graphics_speculative_age"
                                },
                                queued.elapsed(),
                                0,
                                "none",
                            );
                        }
                        if let Some(queued) = p.queued_at.get() {
                            crate::slow_profile::record(
                                "pipeline_scheduler",
                                if p.compute {
                                    "compute_queue"
                                } else {
                                    "graphics_queue"
                                },
                                queued.elapsed(),
                                0,
                                "none",
                            );
                        }
                        {
                            let _phase = crate::slow_profile::scope(
                                "pipeline_scheduler",
                                if p.compute {
                                    "compute_worker"
                                } else {
                                    "graphics_worker"
                                },
                                0,
                                "none",
                            );
                            ACTIVE_PSO.fetch_add(1, Ordering::Relaxed);
                            p.make();
                            ACTIVE_PSO.fetch_sub(1, Ordering::Relaxed);
                            FINISHED_PSO.fetch_add(1, Ordering::Relaxed);
                        }
                        if let Some(requested) = p.requested_at.get() {
                            crate::slow_profile::record(
                                "pipeline_scheduler",
                                if p.compute {
                                    "compute_requested_to_ready"
                                } else {
                                    "graphics_requested_to_ready"
                                },
                                requested.elapsed(),
                                0,
                                "none",
                            );
                        }
                        if early || p.was_slow.load(Ordering::Relaxed) {
                            let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                            if early {
                                queue.early_active -= 1;
                            }
                            if p.was_slow.load(Ordering::Relaxed) {
                                queue.slow_now -= 1;
                            }
                            drop(queue);
                            AVAILABLE.notify_all();
                        }
                        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                            drained();
                        } else {
                            super::super::library::request_checkpoint();
                        }
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "no pipeline worker");
            } else {
                running = true;
            }
        }
        running
    })
}

static ACTIVE_SHADER: AtomicU64 = AtomicU64::new(0);
static ACTIVE_PSO: AtomicU64 = AtomicU64::new(0);
static FINISHED_SHADER: AtomicU64 = AtomicU64::new(0);
static FINISHED_PSO: AtomicU64 = AtomicU64::new(0);

/// Diagnostic samples distinguish admitted work, parked dependencies,
/// ongoing native creation, and completed pipelines (including refusals).
pub(crate) fn report() {
    if waiting() == 0 { return; }
    let Ok(queue) = QUEUE.try_lock() else { return; };
    let (screen,requested,early,slow,blocked) = queue.progress_counts();
    let (early_active,slow_active)=(queue.early_active,queue.slow_now);
    drop(queue);
    tracing::info!(
        pending=waiting(), screen, requested, early, slow, blocked,
        early_active, slow_active,
        active_shader=ACTIVE_SHADER.load(Ordering::Relaxed),
        active_pso=ACTIVE_PSO.load(Ordering::Relaxed),
        finished_shader=FINISHED_SHADER.load(Ordering::Relaxed),
        finished_pso=FINISHED_PSO.load(Ordering::Relaxed),
        "PC pipeline scheduler progress"
    );
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::super::library::request_checkpoint();
}
