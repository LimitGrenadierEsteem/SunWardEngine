//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The ordinary wait budget defaults to zero per title frame. A one-shot
//! pass whose pipeline is not ready can be lost. Passes over the screen
//! (no vertex input, no depth) have workers and a longer budget of
//! their own ([`wait::screen_budget`]): the title fills its lighting tables with
//! such draws once, at the world's first frame, and behind a world's worth of
//! pipelines they were dropped; that run had no lamps and no diffuse light to
//! its end (run textures-d2, the first after a new translation; Belobug
//! 18e57db8 found the same).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

mod queue;
mod wait;
mod workers;
use queue::{EARLY, NOT_QUEUED, REQUESTED};
use wait::{notify_done, wait};
pub(crate) use workers::{waiting, report as report_scheduler};
use workers::{start, workers};
#[cfg(test)]
mod tests;

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    queued_at: OnceLock<Instant>,
    requested_at: OnceLock<Instant>,
    compute: bool,
    /// Taken by a worker from the slow queue.
    was_slow: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    has_mesh: bool,
    capability_noted: AtomicBool,
    /// A pass over the screen ([`GraphicsState::screen_pass`]) or a confirmed
    /// opening-scene / bake producer that must never sit behind cold RT shaders.
    screen: bool,
    /// Confirmed first-scene / bake producer prepared early even on a cold cache.
    scene_input: bool,
    /// Why this pipeline is intentionally skipped (e.g. RT resolve without BVH).
    left_out: Option<&'static str>,
    /// Left out while ray tracing is off (`ray_tracing`, live).
    ray_pass: Option<&'static str>,
}

fn named(shaders: &[Arc<Shader>], name: &[u8]) -> bool {
    shaders
        .iter()
        .any(|s| s.stage == "compute" && s.container.windows(name.len()).any(|w| w == name))
}

fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    static SKIP_RT_RESOLVE: OnceLock<bool> = OnceLock::new();
    let skip_rt = *SKIP_RT_RESOLVE.get_or_init(|| {
        let builder = super::ray_tracing::builder_requested();
        if builder {
            return false;
        }
        // Without BVH, ~1,000 CS_RaytracingResolve shaders shade no hits while
        // clogging the cold compiler queue; skip unless SCARLETT_RT_RESOLVE=1.
        std::env::var_os("SCARLETT_RT_RESOLVE").is_none_or(|v| v == "0")
    });
    if skip_rt && named(shaders, b"CS_RaytracingResolve") {
        return Some("shades ray-tracing hits without BVH, left out");
    }
    static SKIP_ACTIVATE_RAYS: OnceLock<bool> = OnceLock::new();
    let skip_activate = *SKIP_ACTIVATE_RAYS.get_or_init(|| {
        let builder = super::ray_tracing::builder_requested();
        if builder {
            return std::env::var_os("SCARLETT_ACTIVATE_RAYS").is_some_and(|v| v == "0");
        }
        std::env::var_os("SCARLETT_ACTIVATE_RAYS").is_none_or(|v| v == "0")
    });
    if skip_activate && named(shaders, b"CS_ScreenProbes_ActivateRays") {
        return Some("ray activation shader without BVH, left out");
    }
    None
}

/// Apply the same non-RT exclusions to offline native precompilation.
pub(super) fn offline_exclusion(shaders:&[Arc<Shader>])->Option<&'static str> {
    left_out(shaders).or_else(|| if super::ray_tracing::off_now() {
        super::ray_tracing::omission(shaders)
    } else {None})
}

/// Confirmed first-scene producers. Prepare these at creation even on a cold
/// launch so cutscene lighting, tiling, and bakes never miss their first frame.
fn scene_input(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| {
        matches!(
            s.hash.as_str(),
            "970c4fbb3b017c0e"
                | "068c90badc86f1fd"
                | "e4a7e088c7780ce8"
                | "ebe4e53f031f5249"
                | "2cc4c197ee29e291"
                | "369cbe906ea72764"
        ) || crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str())
    })
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    /// Left out for good, or a ray tracing pass while ray tracing is off.
    fn skipped(&self) -> bool {
        self.left_out.is_some() || (self.ray_pass.is_some() && super::ray_tracing::off_now())
    }

    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
        }
        key.update(
            graphics
                .as_ref()
                .map(|g| g.key_text())
                .unwrap_or_default()
                .as_bytes(),
        );
        let scene_input = scene_input(&shaders);
        let screen = (graphics.as_ref().is_some_and(|g| g.screen_pass())
            && shaders.iter().all(|s| s.stage != "mesh"))
            || scene_input;
        let has_mesh = shaders.iter().any(|s| s.stage == "mesh");
        let compute = matches!(shaders.as_slice(), [s] if s.stage == "compute");
        let left_out = left_out(&shaders);
        let ray_pass = super::ray_tracing::omission(&shaders);
        Pending {
            screen,
            scene_input,
            left_out,
            ray_pass,
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            queued_at: OnceLock::new(),
            requested_at: OnceLock::new(),
            compute,
            was_slow: AtomicBool::new(false),
            made: OnceLock::new(),
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
            has_mesh,
            capability_noted: AtomicBool::new(false),
        }
    }

    // A missing device is not evidence that a feature is unsupported.
    fn capability_blocked(&self) -> bool {
        self.has_mesh && !super::mesh_raster_available()
            && mesh_blocked(
                self.has_mesh,
                crate::host::made_host().map(|h| h.mesh_shaders()),
            )
    }

    fn note_capability_block(&self) -> bool {
        if !self.capability_blocked() {
            return false;
        }
        if !self.capability_noted.swap(true, Ordering::Relaxed) {
            let count = CAPABILITY_REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
            if count.is_power_of_two() {
                tracing::warn!(
                    mesh_pipelines = count,
                    "mesh pipelines unsupported on host device; compute raster disabled or unavailable"
                );
            }
        }
        true
    }

    pub(super) fn key(&self) -> &str {
        &self.key
    }

    fn make(&self) {
        self.made.get_or_init(|| {
            let began = Instant::now();
            let made = if self.note_capability_block() {
                None
            } else {
                HostPipeline::new(&self.shaders, self.graphics.as_deref())
            };
            super::library::note_time(&self.key, began.elapsed().as_millis() as u64);
            made
        });
        notify_done(self);
    }
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    if p.capability_blocked() {
        return Some("mesh capability unavailable (compute raster disabled or unavailable)".into());
    }
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                match super::host::refusal(&p.shaders, p.graphics.as_deref()) {
                    Some(why) => format!("refused {:?} ({why})", p.shaders),
                    None => format!("refused {:?}", p.shaders),
                }
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// The hashes of the shaders `p` is made of.
pub(crate) fn hashes(p: &Pending) -> String {
    let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    hashes.join("+")
}

static CAPABILITY_REFUSED: AtomicU64 = AtomicU64::new(0);

fn mesh_blocked(has_mesh: bool, support: Option<bool>) -> bool {
    has_mesh && support == Some(false)
}

#[test]
fn capability_preflight_preserves_supported_and_unknown_paths() {
    for s in [None, Some(true), Some(false)] {
        assert!(!mesh_blocked(false, s));
        assert_eq!(mesh_blocked(true, s), s == Some(false));
    }
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if p.skipped() {
        return None;
    }
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
    if p.note_capability_block() {
        return None;
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        wait(p, crate::frame::current());
        if p.scene_input && p.made.get().is_none() {
            tracing::error!(shaders = ?p.shaders, key = %p.key,
                "critical scene PSO deadline expired; lighting producer not ready");
        }
    }
    p.made.get()?.as_ref()
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(super) enum Preparation {
    Ready,
    Pending,
    Failed,
}

pub(super) fn prepare_background(p: &Arc<Pending>) -> Preparation {
    if p.skipped() || p.note_capability_block() {
        return Preparation::Failed;
    }
    match p.made.get() {
        Some(Some(_)) => Preparation::Ready,
        Some(None) => Preparation::Failed,
        None => {
            if !workers() {
                return Preparation::Failed;
            }
            start(p, REQUESTED);
            Preparation::Pending
        }
    }
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it),
/// or if it is a confirmed opening-scene / bake producer.
pub(crate) fn early(p: &Arc<Pending>) {
    if p.skipped() || p.note_capability_block() {
        return;
    }
    if !p.shaders.is_empty() && (p.scene_input || super::library::wanted_early(&p.key)) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, if p.scene_input { REQUESTED } else { EARLY });
    }
}
