//! cache access.
use super::*;

/// A pipeline's name in the library: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    identity(kind, root, code, state).to_hex()[..32].to_owned()
}

#[cfg(test)]
#[test]
fn compute_identity_preserves_disk_name_and_distinguishes_inputs() {
    let a = identity("compute", b"root", &[b"dxil"], "");
    assert_eq!(name("compute", b"root", &[b"dxil"], ""), a.to_hex()[..32]);
    assert_ne!(a, identity("compute", b"root2", &[b"dxil"], ""));
    assert_ne!(a, identity("compute", b"root", &[b"dxil2"], ""));
    assert_ne!(a, identity("graphics", b"root", &[b"dxil"], ""));
    assert_ne!(a, identity("compute", b"rootd", &[b"xil"], ""));
    // Reference the pre-refactor length-prefixed key format directly.
    let mut legacy = blake3::Hasher::new();
    for p in [
        b"compute".as_slice(),
        b"root".as_slice(),
        b"dxil".as_slice(),
        b"".as_slice(),
    ] {
        legacy.update(&(p.len() as u64).to_le_bytes());
        legacy.update(p);
    }
    assert_eq!(legacy.finalize(), a);
}

fn identity(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> blake3::Hash {
    let _profile = crate::slow_profile::scope(
        "pipeline_stage",
        "library_identity",
        code.iter()
            .map(|b| b.len() as u64)
            .sum::<u64>()
            .saturating_add(root.len() as u64),
        "bytes",
    );
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root]
        .into_iter()
        .chain(code.iter().copied())
        .chain([state.as_bytes()])
    {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize()
}

type ComputeKey = (usize, [u8; 32]);
type ComputeResult = windows::core::Result<ID3D12PipelineState>;
static COMPUTE_FLIGHT: OnceLock<
    crate::pipeline::single_flight::SingleFlight<ComputeKey, ComputeResult>,
> = OnceLock::new();

static LOOKUPS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
fn lookup_profile() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| scarlett_core::logging::profile_enabled("SCARLETT_PSO_PROFILE", true))
}
fn lookup_count(at: usize) {
    if lookup_profile() {
        LOOKUPS[at].fetch_add(1, Ordering::Relaxed);
    }
}

struct LoadStats {
    calls: AtomicU64,
    hits: AtomicU64,
    elapsed_us: AtomicU64,
    max_us: AtomicU64,
    active: AtomicU64,
    peak: AtomicU64,
}
impl LoadStats {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            elapsed_us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
            active: AtomicU64::new(0),
            peak: AtomicU64::new(0),
        }
    }
    fn measure<T, E>(&self, f: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
        if !lookup_profile() {
            return f();
        }
        let start = std::time::Instant::now();
        let active = self.active.fetch_add(1, Ordering::Relaxed) + 1;
        self.peak.fetch_max(active, Ordering::Relaxed);
        struct Active<'a>(&'a AtomicU64);
        impl Drop for Active<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }
        let _active = Active(&self.active);
        let result = f();
        let us = start.elapsed().as_micros().min(u64::MAX as u128) as u64;
        self.calls.fetch_add(1, Ordering::Relaxed);
        if result.is_ok() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        }
        self.elapsed_us.fetch_add(us, Ordering::Relaxed);
        self.max_us.fetch_max(us, Ordering::Relaxed);
        result
    }
}
static NATIVE_LOADS: [LoadStats; 4] = [const { LoadStats::new() }; 4];
fn load_index(kind: creation_gate::Kind, secondary: bool) -> usize {
    (if kind == creation_gate::Kind::Compute {
        2
    } else {
        0
    }) + usize::from(secondary)
}
fn report_native_loads() {
    if !lookup_profile() || !tracing::enabled!(tracing::Level::DEBUG) {
        return;
    }
    for (class, stats) in [
        "graphics_primary",
        "graphics_secondary",
        "compute_primary",
        "compute_secondary",
    ]
    .into_iter()
    .zip(&NATIVE_LOADS)
    {
        let calls = stats.calls.load(Ordering::Relaxed);
        if calls == 0 {
            continue;
        }
        tracing::debug!(
            class,
            calls,
            hits = stats.hits.load(Ordering::Relaxed),
            elapsed_us = stats.elapsed_us.load(Ordering::Relaxed),
            max_us = stats.max_us.load(Ordering::Relaxed),
            active = stats.active.load(Ordering::Relaxed),
            peak = stats.peak.load(Ordering::Relaxed),
            "native pipeline load totals"
        );
    }
}
fn log_lookup_counts() {
    if !tracing::enabled!(tracing::Level::DEBUG) {
        return;
    }
    let [
        primary,
        secondary,
        miss,
        bypass,
        create_error,
        store_ok,
        store_error,
    ] = LOOKUPS.each_ref().map(|n| n.load(Ordering::Relaxed));
    tracing::debug!(
        primary,
        secondary,
        miss,
        bypass,
        create_error,
        store_ok,
        store_error,
        "pipeline library lookup totals"
    );
}
pub(crate) fn log_pipeline_caches() {
    log_lookup_counts();
    report_native_loads();
    crate::pipeline::shader_workers::report();
    crate::pipeline::make::report_scheduler();
    creation_gate::report();
    crate::pipeline::host::log_root_cache();
    log_graphics_flight();
    static LAST: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((0, 0));
    if let Some(flight) = COMPUTE_FLIGHT.get() {
        let next = flight.stats();
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if *last == next {
            return;
        }
        *last = next;
        drop(last);
        let (leaders, joined) = next;
        tracing::info!(leaders, joined, "compute PSO single-flight totals");
    }
}

static GRAPHICS_FLIGHT: OnceLock<
    crate::pipeline::single_flight::SingleFlight<ComputeKey, ComputeResult>,
> = OnceLock::new();

pub(crate) fn graphics_flight(
    device: &ID3D12Device,
    digest: impl FnOnce() -> [u8; 32],
    make: impl FnOnce() -> ComputeResult,
) -> ComputeResult {
    use windows::core::Interface;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| {
        std::env::var_os("SCARLETT_GRAPHICS_SINGLE_FLIGHT")
            .map_or_else(crate::resource::pc_native_profile::enabled, |v| v == "1")
    }) {
        return make();
    }
    GRAPHICS_FLIGHT
        .get_or_init(crate::pipeline::single_flight::SingleFlight::new)
        .run((device.as_raw() as usize, digest()), make)
}

#[cfg(test)]
pub(crate) fn graphics_flight_stats() -> (u64, u64) {
    GRAPHICS_FLIGHT.get().map_or((0, 0), |f| f.stats())
}

fn log_graphics_flight() {
    static LAST: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((0, 0));
    if let Some(flight) = GRAPHICS_FLIGHT.get() {
        let next = flight.stats();
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if *last == next {
            return;
        }
        *last = next;
        drop(last);
        let (leaders, joined) = next;
        tracing::info!(leaders, joined, "graphics/mesh PSO single-flight totals");
    }
}

/// Complete native compute identity, independent of the legacy disk name.
/// The compute factory uses default flags/node mask/cached PSO fields.
pub(crate) fn compute_pipeline(
    device: &ID3D12Device,
    root: &[u8],
    code: &[u8],
    load: impl Fn(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    let digest = identity("compute", root, &[code], "");
    let make = || {
        let name = digest.to_hex()[..32].to_owned();
        pipeline_kind(creation_gate::Kind::Compute, &name, load, create)
    };
    if !*ENABLED
        .get_or_init(|| std::env::var_os("SCARLETT_COMPUTE_SINGLE_FLIGHT").is_none_or(|v| v != "0"))
    {
        return make();
    }
    let key = (device.as_raw() as usize, *digest.as_bytes());
    COMPUTE_FLIGHT
        .get_or_init(crate::pipeline::single_flight::SingleFlight::new)
        .run(key, make)
}

/// The pipeline named `name`: loaded from the library by `load` if it is
/// there with the same description, else made by `create` and stored.
/// A name the library already holds with a description that differs (an
/// entry an earlier build stored: entries are never replaced) can never
/// be stored again, so such a pipeline is stored and looked up under
/// [`second_name`] as well.
pub(crate) fn pipeline(
    name: &str,
    load: impl Fn(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    pipeline_kind(creation_gate::Kind::Graphics, name, load, create)
}

fn pipeline_kind(
    kind: creation_gate::Kind,
    name: &str,
    load: impl Fn(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    let resolved = {
        let _profile = crate::slow_profile::scope("pipeline_library", "resolve_library", 0, "none");
        library()
    };
    let Some(library) = resolved else {
        lookup_count(3);
        MADE.fetch_add(1, Ordering::Relaxed);
        return creation_gate::create(kind, create).inspect_err(|_| lookup_count(4));
    };
    let wide = HSTRING::from(name);
    let began = std::time::Instant::now();
    let loaded = {
        let _all = {
            let _profile =
                crate::slow_profile::scope("pipeline_library", "global_lock_wait", 0, "none");
            one_call()
        };
        let _one = {
            let _profile =
                crate::slow_profile::scope("pipeline_library", "same_name_lock_wait", 0, "none");
            same_name(name)
        };
        let _call = call("load", name);
        let primary = {
            let _profile =
                crate::slow_profile::scope("pipeline_library", "load_primary", 0, "none");
            NATIVE_LOADS[load_index(kind, false)]
                .measure(|| load(&library.library, PCWSTR(wide.as_ptr())))
        };
        if primary.is_ok() {
            lookup_count(0);
        }
        primary.or_else(|first| {
            let second = HSTRING::from(second_name(name));
            let _profile =
                crate::slow_profile::scope("pipeline_library", "load_secondary", 0, "none");
            NATIVE_LOADS[load_index(kind, true)]
                .measure(|| load(&library.library, PCWSTR(second.as_ptr())))
                .inspect(|_| lookup_count(1))
                .map_err(|_| first)
        })
    };
    // The load read the library's file (see `trim`).
    LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
    TRIMMED.store(false, Ordering::Relaxed);
    let refused = match loaded {
        Ok(pso) => {
            LOADED.fetch_add(1, Ordering::Relaxed);
            crate::host::trail(|| {
                let label = LABEL.with(|l| l.borrow().clone());
                format!(
                    "pipeline library: loaded {label} in {:.1} ms",
                    began.elapsed().as_secs_f64() * 1e3
                )
            });
            return Ok(pso);
        }
        Err(e) => {
            lookup_count(2);
            e
        }
    };
    // Compiled outside any lock: compiles take up to seconds.
    let pso = {
        creation_gate::create(kind, || {
            let _call = call("make", name);
            let _profile = crate::slow_profile::scope(
                "pipeline_library",
                "native_create_after_miss",
                0,
                "none",
            );
            create().inspect_err(|_| lookup_count(4))
        })?
    };
    MADE.fetch_add(1, Ordering::Relaxed);
    let stored = {
        let _all = {
            let _profile =
                crate::slow_profile::scope("pipeline_library", "store_global_lock_wait", 0, "none");
            one_call()
        };
        let _stores = {
            let _profile =
                crate::slow_profile::scope("pipeline_library", "saving_lock_wait", 0, "none");
            library.saving.read().unwrap_or_else(|e| e.into_inner())
        };
        let _call = call("store", name);
        // SAFETY: a live pipeline; a name already stored (a description that
        // differs) is refused, which leaves the library as it was.
        let stored = {
            let _profile =
                crate::slow_profile::scope("pipeline_library", "store_primary", 0, "none");
            unsafe { library.library.StorePipeline(PCWSTR(wide.as_ptr()), &pso) }
        };
        lookup_count(if stored.is_ok() { 5 } else { 6 });
        match &stored {
            Err(e) if e.code() == windows::Win32::Foundation::E_INVALIDARG => {
                let second = HSTRING::from(second_name(name));
                // SAFETY: as above.
                let again = {
                    let _profile = crate::slow_profile::scope(
                        "pipeline_library",
                        "store_secondary",
                        0,
                        "none",
                    );
                    unsafe { library.library.StorePipeline(PCWSTR(second.as_ptr()), &pso) }
                };
                lookup_count(if again.is_ok() { 5 } else { 6 });
                if again.is_ok() {
                    library.added.fetch_add(1, Ordering::Relaxed);
                }
            }
            _ => {}
        }
        stored
    };
    if stored.is_ok() {
        library.added.fetch_add(1, Ordering::Relaxed);
    }
    let why = why_made(&refused, &stored);
    if matches!(why, Why::Differs) {
        DIFFERED.fetch_add(1, Ordering::Relaxed);
        let label = LABEL.with(|l| l.borrow().clone());
        tracing::warn!(
            pipeline = %label,
            name,
            "pipeline library: this name is stored with a description that differs; made again and stored under a second name"
        );
    }
    crate::host::trail(|| {
        let label = LABEL.with(|l| l.borrow().clone());
        format!(
            "pipeline library: made {label} in {:.1} ms ({})",
            began.elapsed().as_secs_f64() * 1e3,
            why.text(&refused, &stored)
        )
    });
    Ok(pso)
}

/// The name a pipeline is also stored under when its own name is taken by
/// a description that differs.
pub(super) fn second_name(name: &str) -> String {
    format!("{name}+")
}

/// Pipelines whose name was in the library with a description that differs
/// from the one asked for: the library refused them although it holds them.
pub(crate) static DIFFERED: AtomicU64 = AtomicU64::new(0);

/// Why a pipeline was made rather than loaded. A load answers E_INVALIDARG
/// both when the name is not in the library and when the description
/// differs from the stored one (the documented meanings); the store that
/// follows tells them apart, since it answers E_INVALIDARG only for a name
/// that is already there.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// Not in the library yet: the first time this pipeline is made.
    New,
    /// In the library under this name, stored with another description.
    Differs,
    /// The load failed for another reason.
    Other,
}

pub(crate) fn why_made(load: &windows::core::Error, store: &windows::core::Result<()>) -> Why {
    use windows::Win32::Foundation::E_INVALIDARG;
    if load.code() != E_INVALIDARG {
        return Why::Other;
    }
    match store {
        Ok(()) => Why::New,
        Err(e) if e.code() == E_INVALIDARG => Why::Differs,
        Err(_) => Why::Other,
    }
}

impl Why {
    pub(super) fn text(
        &self,
        load: &windows::core::Error,
        store: &windows::core::Result<()>,
    ) -> String {
        let kept = match store {
            Ok(()) => "stored for the next start".to_owned(),
            Err(e) => format!("not stored: {e}"),
        };
        match self {
            Why::New => format!("not in the library yet; {kept}"),
            Why::Differs => format!(
                "the library holds this name with a description that differs from this one, so it refused it ({load}); stored under a second name for the next start"
            ),
            Why::Other => format!("the library did not load it: {load}; {kept}"),
        }
    }
}
