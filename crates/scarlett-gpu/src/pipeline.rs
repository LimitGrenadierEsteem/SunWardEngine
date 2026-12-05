//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Vec<u8>,
    /// Its part in the stand-in for the indirect light.
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    /// Whether it is one of the programs that only make the structure
    /// builder's input geometry ([`bvh_input`]).
    #[cfg(windows)]
    pub(crate) bvh_input: bool,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
    #[cfg(windows)]
    prewarm_queued: std::sync::atomic::AtomicBool,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
const SHADER_SHARDS: usize = 32;
static SHADERS: [Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>>; SHADER_SHARDS] =
    [const { Mutex::new(None) }; SHADER_SHARDS];

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let shard = usize::from(full.as_bytes()[0]) % SHADER_SHARDS;
    let mut shaders = SHADERS[shard].lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let hash = full.to_hex()[..16].to_owned();
            Arc::new(Shader {
                stage,
                #[cfg(windows)]
                bvh_input: stage == "compute" && bvh_input(&hash),
                hash,
                container: bytes.to_vec(),
                #[cfg(windows)]
                ambient: (stage == "compute")
                    .then(|| crate::ambient::role(bytes))
                    .flatten(),
                #[cfg(windows)]
                translated: OnceLock::new(),
                #[cfg(windows)]
                prewarm_queued: std::sync::atomic::AtomicBool::new(false),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: scarlett_shader::emit::HostShader,
    /// A compute program's threads in a group.
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<scarlett_shader::UsedResource>,
    pub(crate) tables: crate::draw::TablePlan,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]).
    pub(crate) stores_by_address: bool,
    /// Whether it stores through a view it picks from the heap by an index,
    /// once asked (`crate::picked`).
    pub(crate) picks: std::sync::atomic::AtomicU8,
    pub(crate) mesh_expansion: Option<MeshTranslated>,
    pub(crate) private_mesh_raster: bool,
}

#[cfg(windows)]
pub(crate) struct MeshTranslated {
    pub(crate) layout: scarlett_shader::emit::MeshExpansionLayout,
    pub(crate) vertex: Arc<Shader>,
}

#[cfg(windows)]
pub(crate) fn mesh_raster_available() -> bool {
    crate::host::made_host().is_some_and(|h| h.capabilities().shader_model >= 0x66 &&
        std::env::var_os("SCARLETT_MESH_RASTER").is_none_or(|v| v != "0"))
}
#[cfg(windows)]
fn choose_mesh_raster(shader_model:i32,native_mesh:bool,mode:Option<&str>)->bool {
    shader_model>=0x66 && mode!=Some("0") && (!native_mesh || mode==Some("force"))
}
#[cfg(windows)]
fn use_mesh_raster() -> bool {
    let mode=std::env::var("SCARLETT_MESH_RASTER").ok();
    crate::host::made_host().is_some_and(|h|
        choose_mesh_raster(h.capabilities().shader_model,h.mesh_shaders(),mode.as_deref()))
}
#[cfg(all(test,windows))]
#[test]
fn mesh_raster_selection_preserves_native_rtx() {
    assert!(choose_mesh_raster(0x66,false,None));
    assert!(!choose_mesh_raster(0x66,true,None));
    assert!(!choose_mesh_raster(0x66,true,Some("1")));
    assert!(choose_mesh_raster(0x66,true,Some("force")));
    assert!(!choose_mesh_raster(0x66,false,Some("0")));
    assert!(!choose_mesh_raster(0x65,false,Some("force")));
}
#[cfg(windows)]
fn generated_mesh_vertex(host: scarlett_shader::emit::HostShader) -> Arc<Shader> {
    let hash = blake3::hash(&host.dxil).to_hex()[..16].to_owned();
    let tables = crate::draw::TablePlan::new(&[], &host.root_indexed_views);
    Arc::new(Shader { stage: "vertex", hash, container: Vec::new(), ambient: None,
        bvh_input: false, prewarm_queued: Default::default(),
        translated: OnceLock::from(Some(Translated { host, threads: None, used: Vec::new(), tables,
            stores: false, stores_by_address: false, picks: Default::default(), mesh_expansion: None,
            private_mesh_raster: true })) })
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        if let Some(ready) = self.translated.get() {
            return ready.as_ref();
        }
        let _resolve = crate::slow_profile::scope(
            "shader_translate",
            "cold_resolve_or_join",
            self.container.len() as u64,
            "bytes",
        );
        let began = std::time::Instant::now();
        let mut leader = false;
        let result = self.translated.get_or_init(|| {
            leader = true;
            let done = {
                let _work = crate::slow_profile::scope(
                    "shader_translate",
                    "translate_work",
                    self.container.len() as u64,
                    "bytes",
                );
                translate(&self.container)
            };
            let _publish = crate::slow_profile::scope(
                "shader_translate",
                "publish_and_log",
                self.container.len() as u64,
                "bytes",
            );
            // `SCARLETT_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
            // translated (`.dxil`), by the hash crash reports name it with
            // Optional hash filter keeps a DRED-targeted shader dump small.
            // With no filter, preserve the existing all-shader dump behavior.
            let save_filter = std::env::var("SCARLETT_SHADER_SAVE_HASH").ok();
            let save_selected = save_filter
                .as_deref()
                .map_or(true, |filter| filter.eq_ignore_ascii_case(&self.hash));
            if save_selected {
                if let Some(dir) = std::env::var_os("SCARLETT_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
            }
            if let Ok(t) = &done {
                KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                KEPT[3].fetch_add(
                    t.host.dxil.len() as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
            }
            match &done {
                Ok(t) => tracing::info!(
                    stage = self.stage,
                    hash = %self.hash,
                    user_data = t.host.user_data.len(),
                    samplers = t.host.samplers.len(),
                    "shader translated"
                ),
                Err(e) => tracing::warn!(
                    stage = self.stage,
                    hash = %self.hash,
                    error = %e,
                    "shader does not translate; its pipelines' draws are dropped"
                ),
            }
            done.ok()
        });
        if !leader {
            crate::slow_profile::record(
                "shader_translate",
                "follower_wait",
                began.elapsed(),
                self.container.len() as u64,
                "bytes",
            );
        }
        result.as_ref()
    }
}

#[cfg(windows)]
impl Shader {
    /// The console programs of the container; `None` if they are not known.
    pub(crate) fn programs(&self) -> Option<Vec<scarlett_shader::NativeProgram>> {
        use scarlett_shader::{Container, FourCC};
        let c = Container::parse(&self.container).ok()?;
        let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
        scarlett_shader::native_programs(part.data).ok()
    }
}

#[cfg(windows)]
fn translate(container: &[u8]) -> Result<Translated, String> {
    use scarlett_shader::{Container, FourCC, HwStage};
    // The translation depends on it (a view index past a capped heap).
    {
        let _phase = crate::slow_profile::scope("shader_translate", "view_limit", 0, "none");
        crate::descriptor::host::probe_view_limit();
    }
    let c = {
        let _phase = crate::slow_profile::scope(
            "shader_translate",
            "container_parse",
            container.len() as u64,
            "bytes",
        );
        Container::parse(container).map_err(|e| e.to_string())?
    };
    let programs = {
        let _phase = crate::slow_profile::scope(
            "shader_translate",
            "native_programs",
            container.len() as u64,
            "bytes",
        );
        match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
            Some(part) => scarlett_shader::native_programs(part.data).map_err(|e| e.to_string())?,
            None => Vec::new(),
        }
    };
    let host = {
        let _phase = crate::slow_profile::scope(
            "shader_translate",
            "host_shader",
            container.len() as u64,
            "bytes",
        );
        if use_mesh_raster() && programs.iter().any(|p| p.stage == HwStage::Ms) {
            let expansion = scarlett_shader::emit::translate_mesh_expansion(container).map_err(|e| e.to_string())?;
            let vertex = generated_mesh_vertex(expansion.layout.raster_vertex_shader().map_err(|e| e.to_string())?);
            (expansion.compute, Some(MeshTranslated { layout: expansion.layout, vertex }))
        } else { (crate::shader_cache::host_shader(container)?, None) }
    };
    let (host, mesh_expansion) = host;
    let _metadata = crate::slow_profile::scope(
        "shader_translate",
        "resource_plan",
        programs.len() as u64,
        "programs",
    );
    let stores = programs.is_empty() || programs.iter().any(stores);
    let threads = programs.iter().find_map(|p| match &p.io {
        scarlett_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => {
            Some(cs.threads)
        }
        _ => None,
    });
    let stores_by_address = programs.is_empty() || programs.iter().any(stores_by_address);
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    let tables = crate::draw::TablePlan::new(&used, &host.root_indexed_views);
    Ok(Translated {
        host,
        threads,
        used,
        tables,
        stores,
        stores_by_address,
        picks: Default::default(),
        mesh_expansion,
        private_mesh_raster: false,
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch queues them
/// for background preparation and the group stays off while any is pending. While one cannot be made the builder
/// is off; it is looked at again when the title creates another. A stage
/// that could not be bound stops the stages after it for the rest of that
/// frame and the next ([`builder_rests`]); it turned the builder off for the
/// rest of the run at first.
///
/// shortcut: and only with `SCARLETT_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made, of so many (0: none).
    off: usize,
    /// No stage runs before this frame.
    rests: u64,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: 0,
    rests: 0,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use scarlett_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| scarlett_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(scarlett_shader::spill::is_spilled))
}

/// The title's compute programs that skin, deform or unpack geometry for
/// the ray-tracing structures only, by container hash (the 41 programs of
/// that library in its shader archive): what they write is read by the
/// structure builder's stages and by nothing else a frame runs (measured:
/// every draw and dispatch naming their output buffer was one of them).
#[cfg(windows)]
const BVH_INPUTS: [&str; 41] = [
    "023439f44041b689",
    "1a77e876755eff12",
    "207bf7d2f14a87e6",
    "2cb480030989538a",
    "3cf39f4495b908d0",
    "409e2cddc90b6d0d",
    "4518151afe8c6c09",
    "60b09004fef7f2f1",
    "64fe9fa3cb71d57f",
    "6b39336022e5e663",
    "71ab19b0a4669299",
    "75bd00da58a1615c",
    "77edaab306206e9a",
    "81dc252c4d183e30",
    "822e62ded676ef45",
    "827b309e779552d7",
    "82a2ad6d07417d36",
    "878933b499cfa14d",
    "8f9eb68d0c6dd5cf",
    "904e7a51e3fab26c",
    "90a0692af4320129",
    "952fd529dd779b27",
    "96d1ef386a0ddcfb",
    "9db486cee396e315",
    "9ffcaff533995118",
    "a567b9ef845fb680",
    "aff8936db59182b7",
    "b5a672a450b321e2",
    "b8e420aac4197681",
    "c7213dc64c67638b",
    "c7aef9c89f12051f",
    "c968414adaaeb93d",
    "ca2c77616107b128",
    "cb90a66c7fe122aa",
    "cd34b8dd52ee5c0c",
    "ced45910ad577dcb",
    "d28b4922384831fe",
    "d3022ba8427bc72c",
    "dd24ff46af3ae6ee",
    "e06a21f3cea46973",
    "f16876929fa64f9f",
];

#[cfg(windows)]
fn bvh_input(hash: &str) -> bool {
    BVH_INPUTS.contains(&hash)
}

/// `SCARLETT_BVH_INPUT_SKIP`: a dispatch of a [`bvh_input`] program is
/// dropped while the structure builder does not run (it is off unless
/// `SCARLETT_BVH_BUILDER=1`): its output would only be read by the builder.
/// On by default, `0` turns it off; also a live switch of `SCARLETT_AB`.
///
/// Measured on an RTX 3060 (one clean in-session A/B run, 20 s phases, the cell
/// at the start of the story): 45-90 dispatches a frame dropped, median frame
/// 118-129 -> 82-83 ms, p95 150-156 -> 97-100 ms, the picture the same
/// (characters keep animating: what is drawn does not read that output).
#[cfg(windows)]
pub(crate) fn bvh_input_skipped(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on =
        *ON.get_or_init(|| std::env::var_os("SCARLETT_BVH_INPUT_SKIP").is_none_or(|v| v != "0"));
    #[cfg(feature = "diagnostics")]
    let on = crate::ab::pick("SCARLETT_BVH_INPUT_SKIP").unwrap_or(on);
    if !on || this.is_null() {
        return false;
    }
    if ray_tracing::builder_allowed() {
        return false;
    }
    pipeline(this).shaders.iter().any(|s| s.bvh_input)
}

/// `SCARLETT_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this)
        && *ON.get_or_init(|| std::env::var_os("SCARLETT_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs for the rest of
/// this frame and the next (what it fed is not there).
#[cfg(windows)]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::frame::current() + 2;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(
            why,
            "the ray-tracing structure builder rests for this frame and the next: its stages run all or none"
        );
    }
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    if !ray_tracing::builder_allowed() {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off == b.pipelines.len() || crate::frame::current() < b.rests {
        return false;
    }
    if b.whole {
        return true;
    }
    let mut pending = false;
    let mut missing = Vec::new();
    for p in &b.pipelines {
        match make::prepare_background(p) {
            make::Preparation::Ready => {}
            make::Preparation::Pending => pending = true,
            make::Preparation::Failed => missing.push(make::hashes(p)),
        }
    }
    if missing.is_empty() && pending {
        // Never run a partial builder, nor mark an unfinished pipeline failed.
        // Do not start midway through this frame: earlier producer stages
        // may already have been omitted. Re-evaluate on a later frame.
        b.rests = crate::frame::current().saturating_add(1);
        return false;
    }
    if !missing.is_empty() {
        b.off = b.pipelines.len();
        tracing::warn!(
            missing = missing.len(),
            of = b.pipelines.len(),
            which = ?missing,
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    b.off = 0;
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &scarlett_shader::NativeProgram) -> bool {
    use scarlett_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Mimg
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store to memory through raw addresses
/// (`crate::memory`): a flat or global store or atomic, or code that does
/// not decode. The programs that only walk ray-tracing structures do not,
/// whatever they store through views.
#[cfg(windows)]
fn stores_by_address(program: &scarlett_shader::NativeProgram) -> bool {
    use scarlett_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Flat | Encoding::Global)
            && i.name().is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            })
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "SCARLETT_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("SCARLETT_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    p.shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops
        .get_or_insert_with(HashMap::new)
        .entry(why)
        .or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}
mod creation_abi;
pub(crate) use creation_abi::*;

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
mod graphics_state;
#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
pub mod known;
#[cfg(windows)]
pub(crate) mod library;
#[cfg(windows)]
mod make;
#[cfg(windows)]
pub mod precompiled;
#[cfg(windows)]
mod ray_tracing;
#[cfg(windows)]
mod shader_workers;
mod single_flight;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
}

#[cfg(test)]
mod tests {
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }
}
