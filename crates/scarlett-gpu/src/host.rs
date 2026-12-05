//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `SCARLETT_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

mod memory_policy;
mod retirement;
pub(crate) use memory_policy::{
    available_physical_ram, keep_freed, ram_idle_ms, vram_idle_ms, vram_keep,
};
#[cfg(test)]
use memory_policy::{ram_idle_for, vram_idle_for};
use retirement::{
    LIST_KEEP_STATS, RETIRE_DROP_STATS, RETIRE_DUPLICATES, RETIRE_GENERIC_REQUESTS,
    RETIRE_RESOURCE_REQUESTS, RETIREMENTS, bury, bury_lag, ordered_retirement, retirement_dedup,
};
pub(crate) use retirement::{retire, retire_resource, submissions};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

/// Immutable capability snapshot tied to the lifetime of the host device.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Capabilities {
    pub mesh: bool,
    pub mesh_tier: i32,
    pub shader_model: i32,
    pub wave_min: u32,
    pub wave_max: u32,
    pub ray_tier: i32,
    pub depth_bounds: bool,
    pub aniso_point_mip: bool,
}
fn native_mesh(mesh_tier: i32, shader_model: i32) -> bool {
    mesh_tier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED.0 && shader_model >= D3D_SHADER_MODEL_6_6.0
}
#[test]
fn mesh_requires_tier_and_shader_model() {
    assert!(!native_mesh(0, D3D_SHADER_MODEL_6_6.0));
    assert!(!native_mesh(10, D3D_SHADER_MODEL_6_5.0));
    assert!(native_mesh(10, D3D_SHADER_MODEL_6_6.0));
}
pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    capabilities: OnceLock<Capabilities>,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    event: HANDLE,
    rtvs: ID3D12DescriptorHeap,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// With `SCARLETT_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// 1-descriptor shader-visible fallback heaps bound when a command list
    /// omits a view or sampler heap while using directly-indexed root signatures.
    fallback_view: OnceLock<Option<ID3D12DescriptorHeap>>,
    fallback_sampler: OnceLock<Option<ID3D12DescriptorHeap>>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
mod clock_policy;
pub(crate) use clock_policy::*;

/// Whether new memory is made resident, and waited for, before anything can
/// name it (on by default; `SCARLETT_WAIT_RESIDENT=0`: as before). A heap or
/// resource of the default kind is resident once it is made, but its
/// mapping into the card's address space is work of the system's that runs
/// later: only lists sent after it wait for it. Lists sent before run on,
/// and read our descriptor heaps as they are: a slot that shows a texture
/// in a new block is a page fault for them until the block is mapped. The
/// device losses of the night of 2026-11-25 were that (run n08: the fault
/// lay in a texture made in the same tenth of a second, in a new block).
fn wait_resident() -> bool {
    // Residency is mandatory for the native PC path. The historical
    // diagnostic switch must not disable it.
    if crate::resource::pc_native_profile::enabled() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_WAIT_RESIDENT").is_none_or(|v| v != "0"))
}

/// The flag memory is made with that [`resident`] waits for.
pub(crate) fn not_resident() -> D3D12_HEAP_FLAGS {
    if wait_resident() {
        D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT
    } else {
        D3D12_HEAP_FLAG_NONE
    }
}

/// A queue of its own that new memory is waited for with ([`mapped`]).
struct Aside {
    queue: ID3D12CommandQueue,
    list: ID3D12CommandList,
    fence: ID3D12Fence,
    event: windows::Win32::Foundation::HANDLE,
    value: u64,
    _keep: (ID3D12CommandAllocator, [ID3D12Resource; 2]),
}
// SAFETY: D3D12 objects are free-threaded, the event is waited on by one
// thread at a time (the lock).
unsafe impl Send for Aside {}
mod residency;
pub(crate) use residency::*;
mod resource_sweep;
pub(crate) use resource_sweep::*;

mod submission_clock;
pub(crate) use submission_clock::*;

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of run 60,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second allocator and list, made when it
/// first needs one, [`lazy_prelude`]); and, in diagnostics builds, the
/// bytes the process's private memory grew by while lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];
mod memory_telemetry;
pub(crate) use memory_telemetry::*;
mod failure_report;
pub use failure_report::*;

mod device_creation;
#[cfg(feature = "diagnostics")]
pub(crate) mod smoke;
pub(crate) use device_creation::*;

#[cfg(test)]
mod tests;

/// The batches of clamped records in one scratch buffer
/// ([`HostList::batch_place`]).
const BATCHES: u32 = 8;

// Opt-in: record exact backing serials retained by this batch of lists.
// This does not claim coverage of descriptor-only or auxiliary GPU uses.
fn audit_rt_submission(host: &Host, runs: &[&HostList], value: u64) {
    if !crate::rt_alias::runtime::enabled() {
        return;
    }
    let mut serials = std::collections::BTreeSet::new();
    for list in runs {
        {
            let states = list.states.lock().unwrap_or_else(|e| e.into_inner());
            serials.extend(states.values().filter_map(|(_, _, copy)| {
                crate::rt_alias::writable(copy.flags()).then_some(copy.serial)
            }));
        }
        {
            let deferred = list.deferred();
            for record in deferred.descriptor_generations.values() {
                record.submitted(&host.device, &host.queue, &host.fence, value);
            }
            serials.extend(
                deferred.texture_copies.values().filter_map(|copy| {
                    crate::rt_alias::writable(copy.flags()).then_some(copy.serial)
                }),
            );
        }
        {
            let twins = list.twins.lock().unwrap_or_else(|e| e.into_inner());
            serials.extend(twins.values().map(|t| t.depth.serial));
        }
    }
    crate::rt_alias::runtime::submitted(&host.device, &host.queue, &host.fence, value, serials);
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    allocator: ID3D12CommandAllocator,
    pub(crate) list: ID3D12GraphicsCommandList,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: ScratchArena,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    twins: Mutex<std::collections::HashMap<usize, TwinUse>>,
    /// The list that runs those transitions just before this one, made
    /// when the list first has such transitions ([`lazy_prelude`]).
    prelude: OnceLock<Option<Prelude>>,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>,
    /// What its indirect executions ran, for the report of a removed device.
    #[cfg(feature = "diagnostics")]
    indirects: indirects::Shared,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps.
    budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` when the list closes.
    card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    // Private geometry and indirect plans. Native DIRECT lists share
    // queue-owned generations; each use restores COMMON and every list
    // retains its exact resources through fence completion.
    mesh_scratch: Mutex<[Option<(ID3D12Resource,u64)>;2]>,
    /// Scratch buffers of the batched clamps (`crate::indirect::batch`), and
    /// how many batches of this recording have a place in them.
    batch_args: Mutex<(Vec<ID3D12Resource>, u32)>,
    /// Refreshes of host copies that a thread of ours is still finding, and
    /// where among the list's steps they belong ([`aside`]).
    coming: Mutex<Option<(usize, std::sync::Arc<aside::Coming>)>>,
    /// Another number each time something changes that what a draw reads
    /// depends on ([`HostList::changed_something`]); no two lists have the
    /// same.
    epoch: std::sync::atomic::AtomicU64,
    recording_id: std::sync::atomic::AtomicU64,
    native_open: std::sync::atomic::AtomicBool,
    native_recorded: std::sync::atomic::AtomicBool,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: std::sync::Arc<Mutex<Vec<Note>>>,
    /// With `SCARLETT_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
}

impl Drop for HostList {
    fn drop(&mut self) {
        crate::gpuprof::discard(&self.list);
    }
}

/// A list's prelude: an allocator and a closed list.
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// Whether a host list's prelude is made when the list first needs one. A
/// prelude runs the texture transitions and twin copies a list needs before
/// it; lists that name no texture never have one, and every host list was
/// made with one all the same: twice the host objects per list, for the
/// title's 630 lists and for every list made anew.
/// `SCARLETT_LAZY_PRELUDE=0`: made with the list, as before.
fn lazy_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_LAZY_PRELUDE").is_none_or(|v| v != "0"))
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States =
    std::collections::HashMap<usize, (u32, u32, std::sync::Arc<crate::resource::HostTexture>)>;

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    depth: std::sync::Arc<crate::resource::HostTexture>,
    twin: std::sync::Arc<crate::resource::Twin>,
    /// The sides (depth texture, twin) the list uses as it finds them.
    needs: [bool; 2],
    /// Whether each side lacks what the other was written last, where the
    /// list is now; `None`: as the list found it.
    behind: [Option<bool>; 2],
    /// The draw or dispatch being prepared writes the twin.
    writing: bool,
    /// The depth plane's twin holds what the plane lacks although the list
    /// copied the twins since: the plane's pass waits for the list's close.
    late: bool,
}
mod plane_copy;
pub(crate) use plane_copy::*;
mod dred_policy;
pub(crate) use dred_policy::*;

mod scratch_arena;
use scratch_arena::ScratchArena;
mod scratch_pool;
pub(crate) use scratch_pool::*;
mod card_work;
pub(crate) use card_work::*;
mod deferred_records;
use deferred_records::*;
mod texture_prelude;

mod shader_spans;
use shader_spans::*;

#[cfg(test)]
mod shader_span_tests;

impl Drop for Deferred {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.plane_uploads));
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}
mod relay_policy;
pub(crate) use relay_policy::*;

mod relay_state;
use relay_state::*;
pub(crate) mod pc_compute_upload;
pub(crate) mod pc_queue_order;

mod flight_state;
#[cfg(test)]
mod relay_tests;
use flight_state::*;

mod dependency_diagnostics;
pub(crate) use dependency_diagnostics::*;

/// Whether a small fill of upload memory, or copy of a title buffer, goes on without waiting for
/// flights when the title itself wrote the memory since they were given it
/// (`SCARLETT_FILL_TITLE=1`; off by default).
///
/// The title's 174 MB heap is declared written as a whole (a root view has
/// no size), and the title keeps a ring of constants in it: one fill of 480
/// bytes a frame, at a new place each time, waited for every flight's
/// copy-back, some 30 ms of a 130 ms frame (run blame1: 38 of the 40 waits
/// named). The title writes those bytes just before the draw that reads
/// them, which takes the block's guard off ([`crate::watch::written_since_taken`]).
///
/// Or no shader's write went into that page in the last 600 frames
/// ([`crate::watch::landed_lately`]): the first alone left two thirds of
/// the wait, for constants at the end of a 64 KiB page that the title wrote
/// before the page was taken.
///
/// What can go wrong: a constant a flight's shader really writes, in a
/// block that the title (or an earlier flight's copy-back) also wrote, or
/// for the first time, is read as it was before that flight.
fn fill_is_titles(src: usize, len: usize) -> bool {
    const SMALL: usize = 64 << 10;
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("SCARLETT_FILL_TITLE").is_some_and(|v| v == "1"));
    #[cfg(feature = "diagnostics")]
    let on = crate::ab::pick("SCARLETT_FILL_TITLE").unwrap_or(on);
    on && len <= SMALL
        && (crate::watch::written_since_taken(src, len)
            || !crate::watch::landed_lately(src, len, 600))
}
mod hazard_diagnostics;
pub(crate) use hazard_diagnostics::*;

mod resource_hazards;
pub(crate) use resource_hazards::*;
mod submission_join;
pub(crate) use submission_join::*;

mod fence_management;
pub(crate) use fence_management::*;

/// Diagnostic ceiling only, never for play (`SCARLETT_DIAG_NO_BACK`,
/// A/B-able): what a frame costs without the copy-back of what shaders
/// wrote (title memory keeps the bytes it last had, so the picture is
/// wrong; the card's compares still run).
pub(crate) fn diag_bypass(name: &'static str) -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick(name) {
        return on;
    }
    static KNOWN: std::sync::Mutex<Vec<(&'static str, bool)>> = std::sync::Mutex::new(Vec::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, on)) = known.iter().find(|k| k.0 == name) {
        return on;
    }
    let on = crate::switch::on(name);
    known.push((name, on));
    on
}
mod relay_worker;
use relay_worker::*;
mod relay_metrics;
use relay_metrics::*;

pub(crate) mod aside;
pub(crate) mod awake;
mod card_steps;
#[cfg(feature = "diagnostics")]
pub(crate) use card_steps::pc_native_copy_pool_probe;
pub(crate) mod indirects;
mod native_copy_span;
#[cfg(feature = "diagnostics")]
pub(crate) mod panel;
#[cfg(feature = "diagnostics")]
pub(crate) use native_copy_span::pc_native_copy_batch_probe;
#[cfg(feature = "diagnostics")]
pub(crate) use native_copy_span::pc_native_copy_probe;
mod place;
mod send;
pub(crate) use send::{goes_as_words, words_under};
#[cfg(feature = "diagnostics")]
pub(crate) use send::pc_directory_upload_probe;
#[cfg(feature = "diagnostics")]
pub(crate) mod spans;
#[cfg(feature = "diagnostics")]
mod stamps;
mod torn;
#[cfg(feature = "diagnostics")]
mod traffic;
pub(crate) mod upcheck;
#[cfg(feature = "diagnostics")]
pub(crate) use stamps::{timeline_ready, timeline_restart, timeline_stamps};

mod copy_declarations;
#[cfg(test)]
mod late_tests;
pub(crate) use copy_declarations::*;

mod card_submission;
use card_submission::ReadbackBuffer;
#[cfg(feature = "diagnostics")]
pub(crate) use card_submission::{pc_private_arena_range_probe, pc_range_readback_probe};
mod command_list_factory;
mod device_diagnostics;
mod submission_scheduler;

mod deferred_execution;
mod list_lifecycle;
mod list_recording;
mod resource_retention;
mod resource_transitions;
mod scratch_allocator;
pub(crate) use scratch_allocator::direct::enabled as direct_scratch_enabled;

/// The numbers of [`HostList::epoch`].
fn next_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A table by a copy's address.
pub(crate) type ByCopy<T> =
    std::collections::HashMap<usize, T, std::hash::BuildHasherDefault<AddressHash>>;

/// A hash for addresses of ours: the bits that tell them apart, spread. The
/// tables it serves are asked 40,000 times a frame, and hold no one's keys
/// but our own.
#[derive(Default)]
pub(crate) struct AddressHash(u64);

impl std::hash::Hasher for AddressHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_usize(usize::from(b));
        }
    }
    fn write_usize(&mut self, n: usize) {
        let h = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write_u64(&mut self, n: u64) {
        self.write_usize(n as usize);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_usize(n as usize);
    }
}
mod submission_metrics;
use submission_metrics::*;

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`SCARLETT_WIDE_REFRESH=0` disables it; `=1` forces it).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wide_refresh_enabled(
            std::env::var("SCARLETT_WIDE_REFRESH").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    })
}

fn wide_refresh_enabled(setting: Option<&str>, logical_cpus: Option<usize>) -> bool {
    match setting {
        Some("1") => true,
        Some("0") => false,
        _ => logical_cpus.is_some_and(|n| n >= 4),
    }
}

mod batch_planning;
#[cfg(test)]
mod wide_refresh_tests;
use batch_planning::*;

#[cfg(test)]
mod front_tests;

/// What a step is to the copies' refreshes, for [`written_spans`].
#[derive(Clone, Copy)]
enum Touch {
    /// A refresh of a copy (by address), from, to.
    Refresh(usize, usize, usize),
    /// The copy is given to shaders.
    Write(usize),
    /// Title memory is written.
    Title,
    Nothing,
    /// Another part of the submission begins.
    Part,
}

mod refresh_policy;
#[cfg(test)]
mod written_spans_tests;
use refresh_policy::*;

mod batch_refresh;
mod mapped_memory;
pub(crate) use mapped_memory::*;

mod present_support;
mod transfer_buffers;
pub(crate) use present_support::*;

mod presentation;
mod window_host;
use window_host::*;

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

mod failure_context;
mod memory_resources;
use failure_context::*;

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}
mod fallback_window;
use fallback_window::*;

#[cfg(test)]
mod trail;

#[cfg(test)]
mod spare;

#[cfg(test)]
mod refresh_tests;

#[cfg(test)]
mod batch;

/// The first hardware adapter by high-performance preference, with its name;
/// `None` when DXGI cannot rank adapters, which keeps the default adapter.
fn high_performance_adapter() -> Option<(windows::Win32::Graphics::Dxgi::IDXGIAdapter1, String)> {
    use windows::Win32::Graphics::Dxgi::*;
    // SAFETY: plain DXGI factory and adapter queries.
    unsafe {
        let factory: IDXGIFactory6 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        (0..8).find_map(|i| {
            let adapter: IDXGIAdapter1 = factory
                .EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
                .ok()?;
            let desc = adapter.GetDesc1().ok()?;
            if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                return None;
            }
            let n = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            Some((adapter, String::from_utf16_lossy(&desc.Description[..n])))
        })
    }
}
