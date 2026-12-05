//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use scarlett_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;
use crate::prep_profile::{Counter as PrepCounter, Scope as PrepScope};

mod table_alias;
mod table_plan;
mod table_scratch;
pub(crate) use table_plan::TablePlan;

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
}
mod bake_upload;
pub(crate) use bake_upload::*;

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `SCARLETT_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_WRITE_SKIP").is_none_or(|v| v != "0"))
}
mod indirect_windows;
pub(crate) use indirect_windows::*;

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<(Vec<TargetKey>, Option<TargetKey>)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// The host heaps (view, sampler) the list has while `host_heaps_set`:
    /// another title heap that comes to the same host heaps leaves the list
    /// as it is ([`same_host_heaps`]).
    host_heap_objs: [usize; 2],
    /// Tables made afresh in this list: (table, slot count, contents) в†’ first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<
        (u64, u64, u32, u64),
        FreshTable,
        std::hash::BuildHasherDefault<crate::host::AddressHash>,
    >,
    // Reused across groups and draws; never owns a descriptor or resource.
    table_selected: Vec<u32>,
    last_cbv_alias: Option<table_alias::CbvAlias>,
    /// The dynamic slots the list holds: title heap, host heap id, first,
    /// count; given back when the list has run, is reset or released.
    dynamic: Vec<(usize, u64, u32, u32)>,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) в†’ dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: std::collections::HashMap<(u64, u64, bool), RootSlot>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: std::collections::HashMap<(u64, u64), RootSlot>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
}

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, id, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, id, first, n);
        }
    }
}

impl State {
    /// Move the physical slot leases to the part that recorded them.
    /// No later part may reuse a previous part's root/table cache.
    pub(crate) fn take_part_tables(&mut self) -> Self {
        let mut part = Self::default();
        part.dynamic = std::mem::take(&mut self.dynamic);
        self.fresh_tables.clear();
        self.last_cbv_alias = None;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.ambient_tables.clear();
        self.recording = 0;
        self.window = None;
        self.discard_batch(PrepCounter::BatchCloseList);
        self.tables_gone = false;
        part
    }

    /// Detached recordings are consumed, unlike replayable guest lists.
    /// Release only after the actual covering native fence has landed.
    pub(crate) fn retire_detached_tables(&mut self) {
        for (heap, id, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, id, first, n);
        }
        self.fresh_tables.clear();
        self.last_cbv_alias = None;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.recording = 0;
        self.tables_gone = true;
    }

    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        // A guest list may be submitted again without reset. Virtual heaps
        // relocate every view table: keep those physical slots until the
        // recording is discarded, just like its immutable guest map.
        if scarlett_shader::emit::guest_view_mapping() {
            return;
        }
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!("a list ran again after its descriptor tables were given back")
            });
        }
        for (heap, id, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, id, first, n);
        }
        self.fresh_tables.clear();
        self.last_cbv_alias = None;
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = true;
    }
}

/// An experiment on the title's scissor rectangles (`SCARLETT_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SCARLETT_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`SCARLETT_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("SCARLETT_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `SCARLETT_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("SCARLETT_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((
            parts.next()?.to_owned(),
            parts.next().unwrap_or("").to_owned(),
        ))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15])
        && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}
mod draw_metrics;
pub(crate) use draw_metrics::*;

/// Logical extent and physical alignment prefix of the same retained view.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct RootExtent {
    bias: u32,
    bytes: u32,
}
impl RootExtent {
    fn plan(offset: u64, len: u64, width: u64, biased: bool) -> Option<(u64, u64, Self)> {
        let w = crate::descriptor::host::RawViewWindow::plan(offset, len, width)?;
        if !biased && w.byte_bias != 0 { return None; }
        let bytes = u32::try_from(w.logical_bytes).ok()?;
        let physical = u64::from(w.dwords) * 4;
        if physical > u64::from(u32::MAX) + 1 { return None; }
        Some((w.first_dword * 4, physical, Self { bias: w.byte_bias, bytes }))
    }

    fn word(self, dword: u32) -> u32 {
        match dword {
            0 => self.bias,
            1 => self.bytes,
            _ => 0,
        }
    }
}

/// A root SRV's dynamic slot in a list, and the host copy it shows.
struct RootSlot {
    index: u32,
    shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
    extent: RootExtent,
}

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start.
/// Collected only when [`heap_view_audit_enabled`] is true; zero otherwise
/// does not mean that the views were checked. With `SCARLETT_VIEW_EXTENT=0`
/// the audit counts the views that were read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);

/// `SCARLETT_HEAP_VIEW_AUDIT=1` explicitly enables the diagnostic comparison
/// between a heap view's retained resource and the copy being refreshed.
/// The comparison takes descriptor ownership locks, so compiling diagnostics
/// or enabling trace logging alone must not add it to every inspected slot.
/// Configured logging policy may still disable optional profiling.
#[cfg(feature = "diagnostics")]
pub(crate) fn heap_view_audit_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_HEAP_VIEW_AUDIT").is_some_and(|v| v == "1")
            && scarlett_core::logging::profile_enabled("SCARLETT_HEAP_VIEW_AUDIT", true)
    })
}
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

mod buffer_sweep;
pub(crate) use buffer_sweep::BufferSweep;
use buffer_sweep::heap_buffer_pass;

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`SCARLETT_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`SCARLETT_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`SCARLETT_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

/// Dispatches dropped by `SCARLETT_BVH_INPUT_SKIP`.
static BVH_INPUT_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// At a present: every 256th, how many dispatches a frame
/// `SCARLETT_BVH_INPUT_SKIP` dropped since, if any.
pub(crate) fn bvh_input_report() {
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    static LAST: AtomicU64 = AtomicU64::new(0);
    if !(FRAMES.fetch_add(1, Ordering::Relaxed) + 1).is_multiple_of(256) {
        return;
    }
    let now = BVH_INPUT_SKIPPED.load(Ordering::Relaxed);
    let n = now - LAST.swap(now, Ordering::Relaxed);
    if n > 0 {
        tracing::info!(
            target: "scarlett_gpu::host",
            "SCARLETT_BVH_INPUT_SKIP: {:.1} dispatches a frame of the structure builder's input programs dropped (the builder is off)",
            n as f64 / 256.0
        );
    }
}

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `SCARLETT_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool, biased: bool) -> Option<(u64, RootExtent)> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("SCARLETT_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let (shadow, logical) = crate::shadow::find_root(address)?;
    let len = logical.min(if srv { limit } else { 1 << 16 });
    let span = shadow.native_span(address, len)?;
    let gpu = span.gpu;
    if srv || gpu % 256 == 0 {
        let extent = if srv {
            RootExtent::plan(span.offset, span.len, shadow.width(), biased)?.2
        } else {
            RootExtent::default()
        };
        let base = unsafe { shadow.buffer.GetGPUVirtualAddress() };
        let gpu = checked_root_bias(base, gpu, u64::from(extent.bias))?;
        shadow.refresh(list, address, len);
        #[cfg(feature = "diagnostics")]
        crate::book::root(gpu, len);
        return Some((gpu, extent));
    }
    Some((list.fill_scratch(address as *const u8, len)?, RootExtent::default()))
}

fn checked_root_bias(base: u64, gpu: u64, bias: u64) -> Option<u64> {
    if base == 0 || bias > 15 {
        return None;
    }
    let aligned = gpu.checked_sub(bias)?;
    (aligned >= base).then_some(aligned)
}

#[cfg(test)]
mod native_root_bias_tests {
    use super::{RootExtent, checked_root_bias};

    #[test]
    fn native_root_extent_keeps_prefix_and_tail_out_of_logical_length() {
        let (start, physical, extent) = RootExtent::plan(19, 5, 64, true).unwrap();
        assert_eq!((start, physical), (16, 8));
        assert_eq!((extent.word(0), extent.word(1)), (3, 5));
        assert_eq!(RootExtent::plan(19, 5, 64, false), None);
        assert_eq!(RootExtent::plan(16, 5, 21, true), None);
        assert_eq!(RootExtent::plan(16, 0, 64, true), None);
        assert_eq!(RootExtent::plan(0, 1 << 32, 1 << 32, true), None);
        assert_eq!(RootExtent::plan(15, u64::from(u32::MAX), 1 << 33, true), None);
        assert_eq!(RootExtent::default().word(1), 0);
        let (start, physical, extent) = RootExtent::plan(32, 64, 4096, false).unwrap();
        assert_eq!((start, physical, extent.word(0), extent.word(1)), (32, 64, 0, 64));
    }

    #[test]
    fn native_root_bias_stays_in_backing() {
        assert_eq!(checked_root_bias(0x1000, 0x1013, 3), Some(0x1010));
        assert_eq!(checked_root_bias(0x1000, 0x1000, 0), Some(0x1000));
        assert_eq!(checked_root_bias(0x1000, 0x1003, 4), None);
        assert_eq!(checked_root_bias(0x1000, 0x1020, 16), None);
        assert_eq!(checked_root_bias(0, 0x1000, 0), None);
        assert_eq!(checked_root_bias(1, 2, 3), None);
    }
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

mod dispatch;
mod draw_calls;
mod heap_refresh;
mod mesh_dispatch;
mod mesh_raster;
mod pipeline_binding;
mod root_arguments;
mod state_setup;
mod table_binding;
mod table_materialization;
mod texture_pass_plan;
mod texture_refresh;

mod draw_lifecycle;
mod indirect_execution;

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/ScarlettPort bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `SCARLETT_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage
        .translated()
        .host
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests;

mod indirect_signature;
use indirect_signature::host_signature;

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

use crate::small_list::Few;

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// The list's epoch ([`HostList::epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    ready: Vec<((usize, usize, bool, usize), bool)>,
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`SCARLETT_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("SCARLETT_READY_ONCE")
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(
            self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5,
            0x8bb8_4b93_962e_acc9 ^ u64::from(c),
        );
        self.0 = fold(
            first ^ 0x4b33_a62e_d433_d4a3,
            0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23),
        ) ^ first;
    }
}

mod shader_resources;
use shader_resources::{readable, readable_resolved};
mod slot_diagnostics;
pub(crate) use slot_diagnostics::*;

/// Whether a change of title heaps that leaves the host heaps as they are
/// skips `SetDescriptorHeaps` and the root signature's reset (on by
/// default; `SCARLETT_SAME_HOST_HEAPS=0`: set again on every change, as
/// before).
fn same_host_heaps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("SCARLETT_SAME_HOST_HEAPS").map_or(true, |v| v.trim() != "0"))
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("STENCIL REF {reference:#x}")
    });
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
// Explicit tuning is an upper bound in adaptive mode, never a request
// to bypass residency protection. Required bakes keep their old semantics.
// Ordinary passes share the frame growth budget; an emergency reuse pass
// measures only its own work. Its allocator quota remains authoritative.
fn staging_pass_spent(total: u64, before: u64, reuse_only: bool) -> u64 {
    if reuse_only {
        total.saturating_sub(before)
    } else {
        total
    }
}

#[cfg(test)]
mod bake_tests;

fn protect_speculative_staging(required: bool, explicit: bool, adaptive: bool) -> bool {
    !required && (!explicit || adaptive)
}
#[cfg(test)]
#[test]
fn adaptive_staging_protects_explicit_budgets_but_not_required_bakes() {
    for explicit in [false, true] {
        for adaptive in [false, true] {
            assert!(!protect_speculative_staging(true, explicit, adaptive));
            assert_eq!(
                protect_speculative_staging(false, explicit, adaptive),
                !explicit || adaptive
            );
        }
    }
}

fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
mod recording_sync_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
mod record_hash_tests;

#[cfg(all(test, feature = "diagnostics"))]
mod replay_tests;
