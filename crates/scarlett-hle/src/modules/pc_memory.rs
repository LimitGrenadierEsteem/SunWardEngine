//! Native Windows title-memory manager and guest-compatible PC entry points.
//!
//! This module owns the process heap, virtual reservations, physical sections,
//! aliases and their single registry. Pc* entry points retain the established
//! guest-compatible arguments; no PC handler calls an XMem handler. Legacy
//! imports are aliases in `super::xmem`, sharing this backend and its state.
//! Address constraints, dirty notifications and GPU lifetime rules are unchanged.

//! Allocation and mapping use the host heap and virtual memory; the GPU works
//! from CPU addresses. Packed title arguments remain an ABI boundary.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_COMMITMENT_LIMIT, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, GetProcessHeap, HeapAlloc, HeapFree, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER,
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
    MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT,
    SEC_RESERVE, UnmapViewOfFile2, VirtualAlloc, VirtualFree, VirtualQueryEx,
};
use windows_sys::Win32::System::ProcessStatus::{
    K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION,
    PROCESS_MEMORY_COUNTERS,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
use windows_sys::core::BOOL;

use crate::HleModule;

mod host_memory;

const MIB: usize = 1 << 20;

/// Whether we run under Wine (its ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: LazyLock<bool> = LazyLock::new(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    });
    *WINE
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Counts only ordinary PC default-heap blocks, including allocator header
// and alignment. Virtual allocations and physical section pages are separate.
static DEFAULT_HEAP_BYTES: AtomicUsize = AtomicUsize::new(0);
static DEFAULT_HEAP_LIVE: AtomicUsize = AtomicUsize::new(0);

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory.
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;

// Console GPU protection bits from VIctory-NVIDIA 62312df.
// NOACCESS on an empty placeholder is not proof that its replacements are read-only.
const PAGE_GRAPHICS_READONLY: u32 = 0x1000;
const PAGE_GRAPHICS_READWRITE: u32 = 0x2000;
const PAGE_GRAPHICS_EXECUTE: u32 = 0x4000;
const PAGE_GRAPHICS_EXECUTE_READ: u32 = 0x8000;
const PAGE_GRAPHICS_EXECUTE_READWRITE: u32 = 0x1_0000;
const GPU_READ_ONLY: u32 =
    PAGE_GRAPHICS_READONLY | PAGE_GRAPHICS_EXECUTE | PAGE_GRAPHICS_EXECUTE_READ;
const GPU_WRITABLE: u32 = PAGE_GRAPHICS_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE;

fn note_gpu_protection(at: *const c_void, len: usize, asked: u32) {
    if at.is_null() || len == 0 {
        return;
    }
    if asked & GPU_READ_ONLY != 0 && asked & GPU_WRITABLE == 0 {
        scarlett_gpu::title_memory_gpu_readonly(at as usize, len);
    } else {
        scarlett_gpu::title_memory_gpu_writable(at as usize, len);
    }
}

/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

pub extern "system" fn PcVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    pc_virtual_alloc(base, size, kind, flags, protect, 0)
}

/// Native reservation/commit path shared by the ABI adapter and default heap.
/// A low-address default-heap request can need stricter alignment than the
/// page-size flags express; carry it to VirtualAlloc2 instead of discarding it.
fn pc_virtual_alloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
    minimum_alignment: usize,
) -> *mut c_void {
    scarlett_core::profile_scope!("PcVirtualAlloc", size);
    let (lowest, highest) = address_range(flags);
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: minimum_alignment.max(if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
            2 * MIB
        } else {
            0
        }),
    };
    let asked = protect;
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`PcMapPhysicalPages`); on the host only a placeholder can.
    // shortcut: committing part of such a reservation later would fail
    // (the title's 23 calls never do); replace that part of the
    // placeholder then.
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Keep the host placeholder and record the title's GPU protection.
            note_gpu_protection(base, size, asked);
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    let mut kind = kind & !(PAGES_2M | PAGES_64K_BIT);
    if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // The GPU side copies only the pages the title wrote since its last
        // copy (`scarlett_gpu`, decision 0007); placeholders cannot be
        // watched (their physical-page views are copied whole).
        if kind & MEM_RESERVE_PLACEHOLDER == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    }
    // SAFETY: translated ABI arguments and live address requirements.
    let at = unsafe { host_memory::allocate(base, size, kind, protect, &mut parameter) };
    if at.is_null() {
        let error = std::io::Error::last_os_error();
        if kind & MEM_COMMIT != 0 {
            commit_refused(size, "virtual memory", error);
        } else {
            tracing::warn!(
                size,
                kind = format_args!("{kind:#x}"),
                flags = format_args!("{flags:#x}"),
                %error,
                "PcVirtualAlloc refused"
            );
        }
    }
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "PcVirtualAlloc"
        );
    }
    if !at.is_null() {
        if !placeholder {
            scarlett_gpu::title_memory_allocated(at as usize, size);
        }
        note_gpu_protection(at, size, asked);
    }
    note_protection(asked, kind, flags, at as usize, size);
    at
}

/// What the title asks its memory to be (the console's protection, with the
/// bits that say how each processor reaches it: 0x200 uncached, 0x400
/// write-combined, 0x800 and on the GPU's): said for the 1st, 2nd, 4th.. time of
/// each, with how much so far. (For placing it: memory the CPU reaches
/// uncached or write-combined is memory it does not read.)
fn note_protection(protect: u32, kind: u32, flags: u64, at: usize, size: usize) {
    type Seen = std::collections::HashMap<(u32, u32, u64), (u64, usize)>;
    static SEEN: std::sync::Mutex<Option<Seen>> = std::sync::Mutex::new(None);
    let (n, bytes) = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let e = seen
            .get_or_insert_with(Default::default)
            .entry((protect, kind, flags))
            .or_default();
        *e = (e.0 + 1, e.1 + size);
        *e
    };
    if n.is_power_of_two() {
        tracing::info!(
            "title memory asked for as protection {protect:#x}, kind {kind:#x}, flags {flags:#x}: {n} times, {} MB, last {at:#x}+{size:#x}",
            bytes >> 20
        );
    }
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `PcVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn PcVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `PcAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Metadata immediately before an aligned pointer into a process-heap block.
#[repr(C)]
struct HeapBlock {
    block: *mut c_void,
    bytes: usize,
}

const HEADER: usize = size_of::<HeapBlock>();

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__PcAllocationHooks__` (legacy titles use `__XMemAllocationHooks__`): `PcAlloc` and
/// `PcFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe {
                    GetProcAddress(base as _, c"__PcAllocationHooks__".as_ptr().cast())
                        .or_else(|| GetProcAddress(base as _, c"__XMemAllocationHooks__".as_ptr().cast()))
                }
                .map_or(0, |f| f as usize);
                tracing::info!(found = at != 0, "title allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`PcAllocDefault`].
pub extern "system" fn PcAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => PcAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`PcAlloc`].
pub extern "system" fn PcFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => PcFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// Allocate ordinary title blocks on the Windows process heap. The
/// address-constrained path shares the native VirtualAlloc2 implementation.
pub extern "system" fn PcAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    let alignment = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    if attributes & ALLOC_32BIT != 0 {
        // Such a block cannot fit in the requested address range. Reject it
        // before passing a nonsensical size to the host or diagnostic sums.
        if size > u32::MAX as usize {
            return std::ptr::null_mut();
        }
        return pc_virtual_alloc(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
            // VirtualAlloc2 address requirements use allocation-granularity
            // alignment (64 KiB on Windows), even for smaller heap requests.
            alignment.max(PAGE),
        );
    }
    let Some(bytes) = size.checked_add(HEADER).and_then(|n| n.checked_add(alignment - 1))
        .filter(|&n| n <= isize::MAX as usize) else {
        return std::ptr::null_mut();
    };
    // SAFETY: the process owns this serialized heap. The extra bytes cover
    // both the header and padding for every supported alignment.
    unsafe {
        let block = HeapAlloc(GetProcessHeap(), 0, bytes).cast::<u8>();
        if block.is_null() {
            return std::ptr::null_mut();
        }
        let start = block.add(HEADER);
        let user = start.add(start.align_offset(alignment));
        user.sub(HEADER).cast::<HeapBlock>().write(HeapBlock { block: block.cast(), bytes });
        DEFAULT_HEAP_BYTES.fetch_add(bytes, Ordering::Relaxed);
        DEFAULT_HEAP_LIVE.fetch_add(1, Ordering::Relaxed);
        user.cast()
    }
}

/// Free an allocation made by either spelling of the default-heap ABI.
pub extern "system" fn PcFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    if attributes & ALLOC_32BIT != 0 {
        PcVirtualFree(address, 0, MEM_RELEASE);
        return;
    }
    // SAFETY: the caller passes the live user pointer returned by this heap.
    // Read the original base and size before releasing the entire allocation.
    let header = unsafe { address.cast::<u8>().sub(HEADER).cast::<HeapBlock>().read() };
    if unsafe { HeapFree(GetProcessHeap(), 0, header.block) } != 0 {
        DEFAULT_HEAP_BYTES.fetch_sub(header.bytes, Ordering::Relaxed);
        DEFAULT_HEAP_LIVE.fetch_sub(1, Ordering::Relaxed);
    } else {
        tracing::error!(error = %std::io::Error::last_os_error(), "Windows title heap free failed");
    }
}

/// A retail console has no tools memory.
pub extern "system" fn PcIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

mod commit_bits;

// Committed backing owned by live sections, independent of the number of views or page IDs.
static SECTION_COMMITTED_BYTES: AtomicUsize = AtomicUsize::new(0);

struct Section {
    handle: HANDLE,
    pages: usize,
    /// A view of the whole section, kept ([`Section::window`]); 0 if the
    /// host gave none.
    window: std::sync::OnceLock<usize>,
    /// A bit per page: committed, as far as [`Section::window`] asked.
    committed: Box<[std::sync::atomic::AtomicU64]>,
}

impl Section {
    fn note_committed(&self, pages: std::ops::Range<usize>) {
        let added = commit_bits::mark(&self.committed, pages);
        if added != 0 {
            SECTION_COMMITTED_BYTES.fetch_add(added * PAGE, Ordering::Relaxed);
        }
    }

    /// Where bytes of `n` pages from page `index` on can be written,
    /// whether or not the pages are mapped anywhere, committed.
    ///
    /// Every DirectStorage write mapped a view of its pages, committed it,
    /// faulted each of its 4 KiB pages in and unmapped it again, all of it
    /// under the process's one address-space lock, with 24 workers, the
    /// title's own mapping calls (about 100,000 views of one page) and our
    /// guards asking for the same lock. One view of the section, kept,
    /// costs that once per page.
    /// `SCARLETT_SECTION_WINDOW=0`: a view for each write, as before.
    fn window(&self, index: usize, n: usize) -> Option<usize> {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
        static ON: LazyLock<bool> =
            LazyLock::new(|| std::env::var_os("SCARLETT_SECTION_WINDOW").is_none_or(|v| v != "0"));
        scarlett_core::profile_scope!("section_window", n);
        let end = index.checked_add(n)?;
        if !*ON || end > self.pages {
            return None;
        }
        let base = *self.window.get_or_init(|| {
            // SAFETY: the whole of a section we own.
            unsafe { MapViewOfFile(self.handle, FILE_MAP_WRITE, 0, 0, self.pages * PAGE) }.Value
                as usize
        });
        if base == 0 {
            return None;
        }
        if commit_bits::contains(&self.committed, index..end) {
            return Some(base + index * PAGE);
        }
        let missing =
            |page: usize| self.committed[page / 64].load(Ordering::Acquire) >> (page % 64) & 1 == 0;
        let mut page = index;
        while page < end {
            if !missing(page) {
                page += 1;
                continue;
            }
            let run = (page..end).take_while(|&p| missing(p)).count();
            if run == 0 {
                continue; // another worker committed it meanwhile
            }
            if !commit(base + page * PAGE, run * PAGE) {
                return None;
            }
            self.note_committed(page..page + run);
            page += run;
        }
        Some(base + index * PAGE)
    }
}

impl Section {
    /// Commits the pages from `index` on that a view at `base` shows, unless
    /// all of them are ([`lean`]): committed for one view is for all.
    fn commit_shown(&self, index: usize, base: usize, len: usize) -> bool {
        scarlett_core::profile_scope!("commit_shown", len);
        let pages = index..(index + len / PAGE).min(self.pages);
        if lean() && commit_bits::contains(&self.committed, pages.clone()) {
            return true;
        }
        if !counted(Call::Commit, || commit(base, len)) {
            return false;
        }
        self.note_committed(pages);
        true
    }
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Drop for Section {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        if let Some(&base) = self.window.get()
            && base != 0
        {
            // SAFETY: our view; whoever writes through it holds the section.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: base as *mut c_void,
                })
            };
        }
        scarlett_gpu::title_memory_section_gone(self.handle as usize);
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.handle) };
        let pages: usize = self.committed.iter_mut()
            .map(|word| word.get_mut().count_ones() as usize).sum();
        SECTION_COMMITTED_BYTES.fetch_sub(pages * PAGE, Ordering::Relaxed);
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

#[derive(Default)]
struct Physical {
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Placeholders that are some view's own, left by its unmapping: address
    /// and length. The title may have joined one with others since.
    holes: HashMap<usize, usize>,
}

impl Physical {
    /// Compare the canonical Windows section and physical offset, not a
    /// CPU address token or a GPU virtual address. A repeated mapping of
    /// the identical live pages needs no placeholder or GPU epoch change.
    /// Caller holds REMAP_SERIAL, and all views in this registry have been
    /// successfully committed by show().
    fn matches_run(&self, base: usize, len: usize, wanted: &Slice) -> bool {
        let Some(end) = base.checked_add(len) else { return false; };
        if len == 0 || !mapping_span(base, len) { return false; }
        let mut at = base;
        while at < end {
            let Some((&start, (size, present))) = self.views.range(..=at).next_back()
                else { return false; };
            let Some(view_end) = start.checked_add(*size).filter(|&v| v > at)
                else { return false; };
            if !Arc::ptr_eq(&present.section, &wanted.section)
                || present.index.checked_add((at - start) / PAGE)
                    != wanted.index.checked_add((at - base) / PAGE) {
                return false;
            }
            at = view_end.min(end);
        }
        true
    }

    /// What the page at `at` shows.
    fn slice_at(&self, at: usize) -> Option<Slice> {
        self.views
            .range(..=at)
            .next_back()
            .filter(|(base, (size, _))| at < *base + size)
            .map(|(base, (_, s))| Slice {
                index: s.index + (at - base) / PAGE,
                section: s.section.clone(),
            })
    }
}

/// The title's pages by number.
struct Pages {
    next_page: usize,
    pages: HashMap<usize, Slice>,
}

/// Where the title sees its pages: [`Physical::views`] the other way.
/// Locked apart from them, and only for a moment ([`PAGES`]).
#[derive(Default)]
struct Shown {
    /// The addresses that show a page, by the page's section and index.
    /// Views of more than [`SHORT`] pages are in `long`.
    pages: HashMap<(usize, usize), Vec<usize>>,
    /// Long views indexed by section identity: (address, bytes, first page).
    long: HashMap<usize, Vec<(usize, usize, usize)>>,
}

/// Pages of a view noted page by page in [`Shown::pages`].
const SHORT: usize = 64;

/// Taken after [`PHYSICAL`] where both are.
static SHOWN: LazyLock<RwLock<Shown>> = LazyLock::new(Default::default);

fn shown_mut() -> RwLockWriteGuard<'static, Shown> {
    scarlett_core::profile_scope!("SHOWN::write_wait", 0);
    SHOWN.write().unwrap_or_else(|e| e.into_inner())
}

impl Shown {
    fn note(&mut self, base: usize, len: usize, slice: &Slice) {
        let section = Arc::as_ptr(&slice.section) as usize;
        if len / PAGE > SHORT {
            self.long
                .entry(section)
                .or_default()
                .push((base, len, slice.index));
            return;
        }
        for k in 0..len / PAGE {
            self.pages
                .entry((section, slice.index + k))
                .or_default()
                .push(base + k * PAGE);
        }
    }

    fn forget(&mut self, base: usize, len: usize, slice: &Slice) {
        let section = Arc::as_ptr(&slice.section) as usize;
        if len / PAGE > SHORT {
            if let Some(views) = self.long.get_mut(&section) {
                views.retain(|view| view.0 != base);
                if views.is_empty() {
                    self.long.remove(&section);
                }
            }
            return;
        }
        for k in 0..len / PAGE {
            let key = (section, slice.index + k);
            if let Some(at) = self.pages.get_mut(&key) {
                at.retain(|&at| at != base + k * PAGE);
                if at.is_empty() {
                    self.pages.remove(&key);
                }
            }
        }
    }

    /// Where the title sees the page at `slice`: addresses and bytes.
    fn visit(&self, slice: &Slice, mut emit: impl FnMut(usize)) {
        let section = Arc::as_ptr(&slice.section) as usize;
        if let Some(addresses) = self.pages.get(&(section, slice.index)) {
            for &at in addresses {
                emit(at);
            }
        }
        if let Some(views) = self.long.get(&section) {
            for &(base, len, index) in views {
                if (index..index + len / PAGE).contains(&slice.index) {
                    emit(base + (slice.index - index) * PAGE);
                }
            }
        }
    }
}

/// See [`pages_written`].
pub(crate) fn stream_notice() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("SCARLETT_STREAM_NOTICE").is_none_or(|v| v != "0"));
    *ON
}

/// The views, changed by the title's mapping calls; held for as long as
/// those take (the host maps, commits and unmaps under it).
static PHYSICAL: LazyLock<scarlett_core::lock_profile::OwnerMutex<Physical>> =
    LazyLock::new(|| {
        scarlett_core::lock_profile::OwnerMutex::new(Physical::default(), "PcMemory::PHYSICAL")
    });

fn physical() -> scarlett_core::lock_profile::OwnerGuard<'static, Physical> {
    scarlett_core::profile_scope!("PHYSICAL::lock_wait", 0);
    PHYSICAL.lock()
}

/// Serializes remap planning and application without blocking texture readers.
/// PHYSICAL is held only for a planning snapshot or the actual apply; it is
/// never held while waiting for the GPU mapping writer.
static REMAP_SERIAL: Mutex<()> = Mutex::new(());

fn remap_serial() -> std::sync::MutexGuard<'static, ()> {
    scarlett_core::profile_scope!("REMAP_SERIAL::lock_wait", 0);
    REMAP_SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's pages. Apart from the views: DirectStorage looks pages up at
/// every request, from 24 workers, and used to wait there for the title's
/// mapping calls (12,000 waits of 1 to 170 ms in a load of 90 s). Written
/// only where the title allocates or frees pages. Taken after [`PHYSICAL`]
/// where both are.
static PAGES: LazyLock<RwLock<Pages>> = LazyLock::new(|| {
    RwLock::new(Pages {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        pages: HashMap::new(),
    })
});

fn page_table() -> RwLockReadGuard<'static, Pages> {
    scarlett_core::profile_scope!("PAGES::read_wait", 0);
    PAGES.read().unwrap_or_else(|e| e.into_inner())
}

fn page_table_mut() -> RwLockWriteGuard<'static, Pages> {
    scarlett_core::profile_scope!("PAGES::write_wait", 0);
    PAGES.write().unwrap_or_else(|e| e.into_inner())
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn PcAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    scarlett_core::profile_scope!("PcAllocatePhysicalPages", 0);
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    // A pagefile-backed section of `size` bytes, its pages committed when
    // first mapped or written (`commit`): the title asks for 6.1
    // GiB at once, which a busy host often cannot commit (error 1450).
    // SAFETY: plain section creation.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            // Under Wine a committed section is a sparse file, free until
            // touched, and committing a reserved one page by page costs a
            // wineserver request each that scans every range committed so
            // far: commit it whole there.
            PAGE_READWRITE | if on_wine() { SEC_COMMIT } else { SEC_RESERVE },
            (size as u64 >> 32) as u32,
            size as u32,
            std::ptr::null(),
        )
    };
    if handle.is_null() {
        let error = std::io::Error::last_os_error();
        tracing::warn!(n, %error, "PcAllocatePhysicalPages failed");
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
        return 0;
    }
    // Reserve unique guest IDs before publishing the host section. The
    // title packs page_number >> 4 into 21 bits, so crossing that range
    // would truncate an identity and could alias an unrelated allocation.
    let first = {
        let mut table = page_table_mut();
        let first = table.next_page;
        let Some(end) = guest_page_id_end(first, n) else {
            drop(table);
            // SAFETY: this section has not been published or mapped.
            unsafe {
                CloseHandle(handle);
                count.write(0);
            }
            tracing::warn!(n, first, "guest physical page ID space exhausted");
            return 0;
        };
        table.next_page = end;
        first
    };
    tracing::debug!(
        n,
        first_guest_page = first,
        flags = format_args!("{flags:#x}"),
        "PcAllocatePhysicalPages"
    );
    // For the GPU side's in-place census: only a committed section can be
    // opened as a host heap.
    scarlett_gpu::title_memory_section(handle as usize, size as u64, on_wine());
    let section = Arc::new(Section {
        handle,
        pages: n,
        window: std::sync::OnceLock::new(),
        committed: (0..n.div_ceil(64))
            .map(|_| std::sync::atomic::AtomicU64::new(0))
            .collect(),
    });
    if on_wine() {
        // This backend created the complete section with SEC_COMMIT.
        section.note_committed(0..n);
    }
    let mut table = page_table_mut();
    for index in 0..n {
        let slice = Slice {
            section: section.clone(),
            index,
        };
        table.pages.insert(first + index * FRAMES, slice);
    }
    // Title memory is touched without our locks: a fault there may wait for
    // a mapping call, which takes them.
    drop(table);
    for index in 0..n {
        // SAFETY: the title passes room for `n` page numbers.
        unsafe { pages.add(index).write(first + index * FRAMES) };
    }
    1
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

// Exclusive end of the compact guest ID namespace. It is not a host
// physical RAM limit or a GPU virtual address.
const GUEST_PAGE_ID_END: usize = (1usize << 21) * FRAMES;

fn guest_page_id_end(first: usize, n: usize) -> Option<usize> {
    if n == 0 || first == 0 || first % FRAMES != 0 {
        return None;
    }
    first
        .checked_add(n.checked_mul(FRAMES)?)
        .filter(|&end| end <= GUEST_PAGE_ID_END)
}

#[cfg(test)]
mod native_page_identity_tests {
    use super::{guest_page_id_end, FRAMES, GUEST_PAGE_ID_END};

    #[test]
    fn guest_page_identity_preserves_packed_width() {
        let last = GUEST_PAGE_ID_END - FRAMES;
        assert_eq!(last / FRAMES, 0x1f_ffff);
        assert_eq!(guest_page_id_end(last, 1), Some(GUEST_PAGE_ID_END));
        assert_eq!(guest_page_id_end(last, 2), None);
        assert_eq!(guest_page_id_end(GUEST_PAGE_ID_END, 1), None);
        assert_eq!(guest_page_id_end(FRAMES, usize::MAX), None);
        assert_eq!(guest_page_id_end(FRAMES + 1, 1), None);
        assert_eq!(guest_page_id_end(0, 1), None);
        assert_eq!(guest_page_id_end(FRAMES, 0), None);
    }
}

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn PcFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    scarlett_core::profile_scope!("PcFreePhysicalPages", n);
    if pages.is_null() {
        return 0;
    }
    // SAFETY: the title passes `n` page numbers.
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) }.to_vec();
    let mut table = page_table_mut();
    // Dropped without the lock: the last page of a section unmaps its window.
    let gone: Vec<Slice> = numbers
        .iter()
        .filter_map(|number| table.pages.remove(number))
        .collect();
    drop(table);
    drop(gone);
    1
}

mod physical_io;
pub(crate) use physical_io::{
    PageWindow, page_window, pages_known, pages_shown, pages_written, shown_at, write_physical,
};
#[cfg(test)]
use physical_io::{View, runs};

/// What the title's mapping calls cost since the last asking, for the
/// streaming log, counted only while that log is on: calls, pages,
/// milliseconds in all, the longest one's and waiting for the lock; the same
/// of the GPU's page-mapping copies ([`map_alias`]; calls and milliseconds);
/// and by system call (unmap, split, map, commit) how many and their
/// milliseconds.
static MAPPING: [std::sync::atomic::AtomicU64; 15] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 15];

pub(crate) fn map_costs() -> Option<String> {
    let n: [u64; 15] = std::array::from_fn(|i| MAPPING[i].swap(0, Ordering::Relaxed));
    let time = |i: usize| matches!(i, 2 | 3 | 4 | 6 | 8 | 10 | 12 | 14);
    (n[0] + n[5] > 0).then(|| {
        let all: Vec<String> = n
            .iter()
            .enumerate()
            .map(|(i, &n)| if time(i) { n / 1_000_000 } else { n })
            .map(|n| n.to_string())
            .collect();
        all.join("\t")
    })
}

/// The system calls that change a mapping, as [`MAPPING`] counts them.
#[derive(Clone, Copy)]
enum Call {
    Unmap = 7,
    Split = 9,
    Map = 11,
    Commit = 13,
}

/// Runs `f`, a system call, and counts it while the streaming log is on.
fn counted<T>(call: Call, f: impl FnOnce() -> T) -> T {
    if !super::dstorage::stream_log::on() {
        return f();
    }
    let started = std::time::Instant::now();
    let done = f();
    MAPPING[call as usize].fetch_add(1, Ordering::Relaxed);
    MAPPING[call as usize + 1].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    done
}

/// Counts a mapping call when dropped.
struct Costed {
    started: std::time::Instant,
    /// `None`: a copy of mappings.
    pages: Option<usize>,
    waited: u64,
}

impl Costed {
    fn begin(pages: Option<usize>) -> Option<Costed> {
        super::dstorage::stream_log::on().then(|| Costed {
            started: std::time::Instant::now(),
            pages,
            waited: 0,
        })
    }
}

impl Drop for Costed {
    fn drop(&mut self) {
        let ns = self.started.elapsed().as_nanos() as u64;
        let Some(pages) = self.pages else {
            MAPPING[5].fetch_add(1, Ordering::Relaxed);
            MAPPING[6].fetch_add(ns, Ordering::Relaxed);
            return;
        };
        for (i, n) in [1, pages as u64, ns].into_iter().enumerate() {
            MAPPING[i].fetch_add(n, Ordering::Relaxed);
        }
        MAPPING[3].fetch_max(ns, Ordering::Relaxed);
        MAPPING[4].fetch_add(self.waited, Ordering::Relaxed);
    }
}

/// Whether a mapping change asks the host only for what it needs: no split
/// of a placeholder that is already the view's own, no commit of section
/// pages that are committed (`SCARLETT_MAP_LEAN=0`: both every time, as
/// before).
///
/// All of the title's streaming goes through one thread, which maps the
/// pages of a batch and then submits it. Each call waits for the process's
/// one address-space lock, behind the guards' and the driver's: 200 to 400
/// us a page in the world against 10 in a menu, 2 to 4 s of every 5 s of
/// that thread (runs stream-1 and -2; all six stacks taken of it in the
/// opening were in these calls), so that models came as fast as their pages
/// could be mapped. A page took up to four calls (unmap, split, map,
/// commit), twice: the title maps a page into its pool and then has the GPU
/// map it into its tiled heap.
fn lean() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("SCARLETT_MAP_LEAN").is_none_or(|v| v != "0"));
    *ON
}

/// The title's streaming thread runs below normal priority, as do sixteen
/// workers of ours when pipelines are made; on the console nothing else
/// wants its core. Called where that thread maps and submits: lifts a
/// thread that is below normal to above it (`SCARLETT_STREAM_PRIORITY=0`:
/// left as the title set it).
pub(crate) fn lift_thread() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("SCARLETT_STREAM_PRIORITY").is_none_or(|v| v != "0"));
    if !*ON {
        return;
    }
    // SAFETY: plain calls on this thread.
    unsafe {
        let thread = GetCurrentThread();
        if matches!(GetThreadPriority(thread), -2..0) {
            SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn PcMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let base = address as usize;
    let Some(len) = n.checked_mul(PAGE) else {
        return std::ptr::null_mut();
    };
    if !mapping_span(base,len) {
        return std::ptr::null_mut();
    }
    if n == 0 {
        return address;
    }
    let pages =
        (!pages.is_null()).then(|| unsafe { std::slice::from_raw_parts(pages, n) }.to_vec());
    let mut costed = Costed::begin(Some(n));
    let _called = scarlett_gpu::timeline::span("the title's PcMapPhysicalPages");
    let _busy = Busy::begin();
    let _serial = remap_serial();
    scarlett_core::profile_scope!("REMAP_SERIAL::lock_hold", 0);
    let plan = pages.as_ref().map(|pages| {
        scarlett_core::profile_scope!("remap_plan_pages", pages.len());
        let waited = costed.as_ref().map(|_| std::time::Instant::now());
        let _physical = physical();
        if let (Some(costed), Some(waited)) = (&mut costed, waited) {
            costed.waited = costed
                .waited
                .saturating_add(waited.elapsed().as_nanos() as u64);
        }
        let table = page_table();
        // Coalesce before taking the GPU remapping gate. Retain one Arc per
        // contiguous run, not one per page. A missing page invalidates the
        // entire request before the destination is changed.
        let mut runs: Vec<(usize, usize, Slice)> = Vec::new();
        let mut unknown = None;
        for (i, &page) in pages.iter().enumerate() {
            let Some(slice) = table.pages.get(&page) else {
                unknown = Some(page);
                break;
            };
            if let Some((_, count, first)) = runs.last_mut() {
                if Arc::ptr_eq(&first.section, &slice.section)
                    && first.index.checked_add(*count) == Some(slice.index)
                {
                    *count += 1;
                    continue;
                }
            }
            runs.push((i, 1, slice.clone()));
        }
        (runs, unknown)
    });
    if let Some((_,Some(page))) = &plan {
        tracing::warn!(page,"PcMapPhysicalPages: unknown page; destination unchanged");
        return std::ptr::null_mut();
    }
    // Fast path: all source IDs were validated and each destination
    // already exposes the identical section range. Do not enter the GPU
    // mapping writer or remove its guards/copies on an unchanged mapping.
    if lean() && let Some((runs, _)) = &plan {
        let unchanged = {
            let state = physical();
            runs.iter().all(|(i, count, slice)|
                state.matches_run(base + i * PAGE, count * PAGE, slice))
        };
        if unchanged {
            note_native_mapping_reuse(n);
            return address;
        }
    }
    let _changing = {
        scarlett_core::profile_scope!("remapping_gate", 0);
        scarlett_gpu::title_memory_remapping()
    };
    scarlett_core::profile_scope!("remapping_gate_hold", 0);
    let waited = costed.as_ref().map(|_| std::time::Instant::now());
    let mut physical = physical();
    if let (Some(costed), Some(waited)) = (&mut costed, waited) {
        costed.waited = costed
            .waited
            .saturating_add(waited.elapsed().as_nanos() as u64);
    }
    if !unmap(&mut physical, base, len) {return std::ptr::null_mut();}
    let Some((runs, unknown)) = plan else {
        return address;
    };
    for (i, count, first) in runs {
        if !map(&mut physical, base + i * PAGE, count * PAGE, first) {
            return std::ptr::null_mut();
        }
    }
    if let Some(page) = unknown {
        tracing::warn!(page, "PcMapPhysicalPages: unknown page");
        return std::ptr::null_mut();
    }
    address
}
/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn PcMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    if n == 0 {
        return 1;
    }
    lift_thread();
    let mut wanted=Vec::new();
    if wanted.try_reserve(n).is_err() {return 0;}
    for i in 0..n {
        // SAFETY: the title passes n addresses and, unless null, n pages.
        wanted.push(unsafe {(*addresses.add(i) as usize, if pages.is_null(){0}else{*pages.add(i)})});
    }
    scatter(&wanted).into()
}

/// Maps the physical pages shown at `[from, from + len)` at `to` as well,
/// in place of what `to` shows; `from` 0 unmaps. The GPU's page-mapping
/// copies (`scarlett_gpu`, queue `CopyPageMappingsBatchX`):
/// the title maps pages into a pool view, then has the GPU map them into its tiled
/// heap. Page by page; false if a source page is not mapped physical memory.
pub fn map_alias(to: u64, from: u64, len: u64) -> bool {
    map_aliases(&[(to,from,len)])
}
/// Validate alignment and checked extent before reserving any host operation.
fn mapping_span(base:usize,len:usize) -> bool {
    len == 0 || (base != 0 && base % PAGE == 0 && len % PAGE == 0 && base.checked_add(len).is_some())
}
/// Apply ranges in listed order. Preflight every source, including sources
/// produced by an earlier range. A missing source is not an unmap command.
/// OS failures can still leave a committed prefix; never report success.
pub fn map_aliases(ranges: &[(u64, u64, u64)]) -> bool {
    let _costed=Costed::begin(None);
    lift_thread();
    let _serial=remap_serial();
    let plan = {
        let physical=physical();
        let mut overlay=HashMap::<usize,Option<Slice>>::new();
        let mut plan=Vec::<(usize,Option<Slice>)>::new();
        for &(to,from,len) in ranges {
            let (Ok(to),Ok(from),Ok(len))=(usize::try_from(to),usize::try_from(from),usize::try_from(len)) else {return false;};
            if !mapping_span(to,len) || (from!=0 && !mapping_span(from,len)) {return false;}
            let first=plan.len();
            if plan.try_reserve(len/PAGE).is_err() || overlay.try_reserve(len/PAGE).is_err() {return false;}
            for k in (0..len).step_by(PAGE) {
                let slice=if from==0 {None} else {
                    let source=from+k;
                    let slice=overlay.get(&source).cloned().unwrap_or_else(||physical.slice_at(source));
                    let Some(slice)=slice else {return false;};
                    Some(slice)
                };
                plan.push((to+k,slice));
            }
            // Update only after resolving the entire range (memmove semantics).
            for (at,slice) in &plan[first..] {overlay.insert(*at,slice.clone());}
        }
        plan
    };
    let group=map_batch_pages();
    let mut at=0;
    while at<plan.len() {
        let _busy=Busy::begin();
        let mut ops=Vec::new();
        let mut touched=std::collections::HashSet::new();
        while at<plan.len() && ops.len()<group && touched.insert(plan[at].0) {
            let (to,slice)=&plan[at];
            ops.push(Op::new(*to,slice.clone()));
            at+=1;
        }
        if !apply_mapping_batch(ops) {return false;}
    }
    true
}
/// Maps (page number not 0) or unmaps each address; false if a page is not
/// the title's or the host refuses one.
fn scatter(wanted: &[(usize, usize)]) -> bool {
    let group = map_batch_pages();
    let _serial = remap_serial();
    let plan = {
        let table=page_table();
        let mut plan=Vec::new();
        if plan.try_reserve(wanted.len()).is_err() {return false;}
        for &(to,page) in wanted {
            if !mapping_span(to,PAGE) {return false;}
            let slice=if page==0 {None} else {
                let Some(slice)=table.pages.get(&page) else {
                    tracing::warn!(page,"PcMapPhysicalPagesScatter: unknown page");
                    return false;
                };
                Some(slice.clone())
            };
            plan.push((to,slice));
        }
        plan
    };
    let mut at=0;
    while at<plan.len() {
        let _busy=Busy::begin();
        let mut touched=std::collections::HashSet::new();
        let mut ops=Vec::new();
        while at<plan.len() && ops.len()<group && touched.insert(plan[at].0) {
            let (to,slice)=&plan[at];
            ops.push(Op::new(*to,slice.clone()));
            at+=1;
        }
        if !apply_mapping_batch(ops) {return false;}
    }
    true
}
// Shared native Windows mapping path for scatter and ordered alias batches.
 // Evaluate each batch after the preceding one has completed: later requests
 // for the same address may intentionally refer to a different owner.
static REUSED_MAPPING_PAGES: AtomicU64 = AtomicU64::new(0);
static REUSED_MAPPING_BATCHES: AtomicU64 = AtomicU64::new(0);

fn note_native_mapping_reuse(pages: usize) {
    if pages == 0 { return; }
    let pages = REUSED_MAPPING_PAGES.fetch_add(pages as u64, Ordering::Relaxed) + pages as u64;
    let batches = REUSED_MAPPING_BATCHES.fetch_add(1, Ordering::Relaxed) + 1;
    if batches.is_power_of_two() {
        tracing::info!(pages, batches, bytes = pages.saturating_mul(PAGE as u64),
            "PC native mapping reuse; no host remap or GPU invalidation");
    }
}

/// Caller holds REMAP_SERIAL, and there are no repeated destinations in ops.
/// Only a proven same owner is removed; explicit unmaps and missing/changed
/// mappings retain the existing failure handling and GPU lifetime contract.
fn apply_mapping_batch(mut ops: Vec<Op>) -> bool {
    if lean() {
        let before = ops.len();
        {
            let state = physical();
            ops.retain(|op| !op.slice.as_ref().is_some_and(|slice|
                state.matches_run(op.at, PAGE, slice)));
        }
        note_native_mapping_reuse(before - ops.len());
    }
    if ops.is_empty() { return true; }
    let _changing = scarlett_gpu::title_memory_remapping();
    change(&mut physical(), ops)
}

/// Maximum pages planned and applied in one remapping transaction.
/// Independent of the number of threads that execute the host system calls.
const DEFAULT_MAP_BATCH_PAGES: usize = 16;
const MAX_MAP_BATCH_PAGES: usize = 256;

fn parse_map_batch_pages(value: Option<&str>) -> usize {
    value
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_MAP_BATCH_PAGES)
        .clamp(1, MAX_MAP_BATCH_PAGES)
}

fn map_batch_pages() -> usize {
    static ASKED: LazyLock<usize> = LazyLock::new(|| {
        parse_map_batch_pages(std::env::var("SCARLETT_MAP_BATCH_PAGES").ok().as_deref())
    });
    *ASKED
}

/// Reserve capacity for the title and submission workers. An explicit
/// numeric override remains unchanged for reproducible A/B measurements.
fn host_map_thread_limit(limit: usize, logical: usize) -> usize {
    limit.min(logical.saturating_sub(2).max(1))
}

fn adaptive_map_threads() -> usize {
    static COUNT: LazyLock<usize> = LazyLock::new(|| {
        let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
        host_map_thread_limit(WIDE, logical)
    });
    *COUNT
}

/// 1 keeps all work on the caller; auto grows only while mapping is busy.
fn active_map_threads(asked: Option<usize>, busy: bool, adaptive: usize) -> usize {
    asked.unwrap_or(if busy { adaptive } else { 1 })
}

fn side_by_side() -> usize {
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = scarlett_gpu::switched("SCARLETT_MAP_THREADS") {
        return if on { 8 } else { 1 };
    }
    let asked = asked_threads();
    active_map_threads(asked, asked.is_none() && BUSY.2.load(Ordering::Relaxed), adaptive_map_threads())
}

/// Threads while the title streams fast: they stand in the host's queue side
/// by side, each for a millisecond or two a page in the world's first seconds.
const WIDE: usize = 16;

/// SCARLETT_MAP_THREADS as a number; None means adaptive one-to-WIDE.
fn parse_map_threads(value: Option<&str>) -> Option<usize> {
    match value {
        Some(v) if v.trim() == "auto" => None,
        value => Some(
            value
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(8)
                .clamp(1, 32),
        ),
    }
}

fn asked_threads() -> Option<usize> {
    static ASKED: LazyLock<Option<usize>> = LazyLock::new(|| {
        match std::env::var("SCARLETT_MAP_THREADS") {
            Ok(value) => parse_map_threads(Some(&value)),
            Err(_) => Some(adaptive_map_threads().min(8)),
        }
    });
    *ASKED
}
/// Of the window under way: when it began, the nanoseconds spent mapping in
/// it; and whether the last one was busy.
static BUSY: (
    Mutex<Option<std::time::Instant>>,
    AtomicU64,
    std::sync::atomic::AtomicBool,
) = (
    Mutex::new(None),
    AtomicU64::new(0),
    std::sync::atomic::AtomicBool::new(false),
);

/// Counts the time a mapping call of the title's takes, as long as it lives.
/// More than a quarter of a window, and the calls are what loading waits for
/// (one thread of the title's makes them); less than a twentieth, they are
/// not any more.
struct Busy(std::time::Instant);

impl Busy {
    fn begin() -> Option<Busy> {
        Self::for_threads(asked_threads())
    }

    fn for_threads(asked: Option<usize>) -> Option<Busy> {
        // Fixed thread counts never consult BUSY. Avoid its timestamps,
        // atomics and shared mutex on every mapping call in that mode.
        asked.is_none().then(|| Busy(std::time::Instant::now()))
    }
}

/// Whether mapping is busy after a window of `window` with `spent` in it.
fn busy_after(was: bool, spent: std::time::Duration, window: std::time::Duration) -> bool {
    spent * if was { 20 } else { 4 } > window
}

impl Drop for Busy {
    fn drop(&mut self) {
        const WINDOW: std::time::Duration = std::time::Duration::from_millis(250);
        let now = std::time::Instant::now();
        let all = BUSY
            .1
            .fetch_add((now - self.0).as_nanos() as u64, Ordering::Relaxed)
            + (now - self.0).as_nanos() as u64;
        let mut began = BUSY.0.lock().unwrap_or_else(|e| e.into_inner());
        let window = now - *began.get_or_insert(self.0);
        if window < WINDOW {
            return;
        }
        *began = Some(now);
        BUSY.1.store(0, Ordering::Relaxed);
        let was = BUSY.2.load(Ordering::Relaxed);
        let is = busy_after(was, std::time::Duration::from_nanos(all), window);
        if was != is {
            BUSY.2.store(is, Ordering::Relaxed);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if asked_threads().is_none() && SAID.fetch_add(1, Ordering::Relaxed) < 200 {
                tracing::info!(
                    "title pages are mapped by {} (SCARLETT_MAP_THREADS): {:.0} ms of the last {:.0} ms went into mapping calls",
                    if is {
                        "several threads"
                    } else {
                        "the caller alone"
                    },
                    all as f64 / 1e6,
                    window.as_secs_f64() * 1e3
                );
            }
        }
    }
}

/// A page of address space to unmap and, with a slice, map anew.
#[derive(Clone,Copy,Debug,PartialEq,Eq)]
#[repr(u8)]
enum MapOutcome { Failed=0, Done=1, OldView=2 }
impl MapOutcome {
    fn from_u8(value:u8)->Self {
        match value {1=>Self::Done,2=>Self::OldView,_=>Self::Failed}
    }
}
struct Op {
    at: usize,
    slice: Option<Slice>,
    /// A view of this page alone is there, to be unmapped.
    had: bool,
    previous: Option<Slice>,
    /// The placeholder is the page's own (or will be, after the unmapping).
    own: bool,
}

impl Op {
    fn new(at: usize, slice: Option<Slice>) -> Op {
        Op {
            at,
            slice,
            had: false,
            previous: None,
            own: false,
        }
    }

    /// The system calls; whether the host did as asked.
    fn run(&self) -> MapOutcome {
        if self.had {
            // SAFETY: a view we mapped; it becomes a placeholder again.
            let gone = counted(Call::Unmap, || unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: self.at as *mut c_void,
                    },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            });
            if gone == 0 {
                return MapOutcome::OldView;
            }
        }
        let Some(slice) = &self.slice else {
            return MapOutcome::Done;
        };
        if show(self.at, PAGE, slice, self.own) {MapOutcome::Done} else {MapOutcome::Failed}
    }
}

/// Does `ops`, each of another page, side by side: first what is noted of
/// the pages goes, then the system calls, then what is there now is noted.
/// With [`PHYSICAL`] and the change of mapping (`title_memory_remapping`)
/// held.
fn change(physical: &mut Physical, mut ops: Vec<Op>) -> bool {
    scarlett_core::profile_scope!("change", ops.len());
    let mut prepared=Vec::with_capacity(ops.len());
    let mut ok=true;
    for mut op in ops.drain(..) {
        let there = physical
            .views
            .range(..=op.at)
            .next_back()
            .filter(|(base, view)| op.at < **base + view.0)
            .map(|(base, view)| (*base, view.0));
        match there {
            Some((base, PAGE)) if base == op.at => {
                if let Some((size, slice)) = physical.views.remove(&op.at) {
                    shown_mut().forget(op.at, size, &slice);
                    op.previous=Some(slice);
                }
                scarlett_gpu::title_memory_unmapping(op.at, PAGE);
                physical.holes.remove(&op.at);
                (op.had, op.own) = (true, lean());
            }
            // Part of a larger view.
            Some(_) => {
                if !unmap(physical, op.at, PAGE) {ok=false;continue;}
            }
            None => {}
        }
        if op.had {
            prepared.push(op);
            continue;
        }
        op.own = physical.holes.remove(&op.at) == Some(PAGE) && lean();
        if op.slice.is_some() && !op.own {
            // Cut out of a larger placeholder here, not side by side: a
            // thread that maps a piece while others cut the same one can
            // fail.
            split(op.at, PAGE);
            op.own = true;
        }
        prepared.push(op);
    }
    let done = {
        scarlett_core::profile_scope!("mapping_syscall_batch", prepared.len());
        pool::all(prepared)
    };
    for (op, done) in done {
        if done == MapOutcome::OldView {
            let slice=op.previous.expect("old mapped page owner");
            shown_mut().note(op.at,PAGE,&slice);
            scarlett_gpu::title_memory_remapped(op.at,PAGE);
            scarlett_gpu::title_memory_view(op.at,PAGE,slice.section.handle as usize,(slice.index*PAGE) as u64);
            physical.views.insert(op.at,(PAGE,slice));
            ok=false;
            continue;
        }
        match op.slice {
            Some(slice) if done == MapOutcome::Done => {
                // As in `map`.
                shown_mut().note(op.at, PAGE, &slice);
                scarlett_gpu::title_memory_remapped(op.at, PAGE);
                scarlett_gpu::title_memory_view(
                    op.at,
                    PAGE,
                    slice.section.handle as usize,
                    (slice.index * PAGE) as u64,
                );
                physical.views.insert(op.at, (PAGE, slice));
            }
            None if op.had && done == MapOutcome::Done => {
                physical.holes.insert(op.at, PAGE);
            }
            _ => ok &= done == MapOutcome::Done,
        }
    }
    ok
}

/// The threads that do the system calls of [`change`].
mod pool;

mod host_mapping;
use host_mapping::*;
/// The oldest layout we know; newer titles pass other flag values (Minecraft
/// 0x20000001) and read the same leading fields.
#[repr(C)]
#[derive(Debug, Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

/// Retain the GPU-optimal guest budget even if a stale transfer counter
/// exceeds the current standard-memory class. This is guest ABI accounting,
/// not a DXGI local-memory budget.
fn guest_title_budget_after_transfer(gpu_optimal: usize, standard: usize, transferred: usize) -> usize {
    gpu_optimal.saturating_add(standard.saturating_sub(transferred))
}

mod budget;

static PC_ACCOUNTING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

pub(crate) fn enable_pc_accounting() {
    PC_ACCOUNTING.store(true, Ordering::Release);
}

fn imports_pc_memory_v5(
    imports: &[scarlett_pe::ImportModule],
    delay_imports: &[scarlett_pe::ImportModule],
) -> bool {
    imports.iter().chain(delay_imports).any(|module| {
        module.dll.eq_ignore_ascii_case("pcvm.dll")
            && module.entries.iter().any(|entry| {
                matches!(&entry.symbol, scarlett_pe::ImportSymbol::Name { name, .. }
                    if name == "PcMemoryStatisticsV5")
            })
    })
}

/// Select native accounting before any code in a migrated title executes.
/// Old images without this versioned import retain their compatible policy.
pub fn configure_title_memory_abi(
    imports: &[scarlett_pe::ImportModule],
    delay_imports: &[scarlett_pe::ImportModule],
) -> bool {
    let native = imports_pc_memory_v5(imports, delay_imports);
    if native {
        enable_pc_accounting();
    }
    native
}

fn pc_capacity() -> Option<usize> {
    // Cache a successful native budget, not an unsuccessful OS query.
    static CAPACITY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if let Some(&capacity) = CAPACITY.get() {
        return Some(capacity);
    }
    let snapshot = host_memory::system_memory()?;
    let capacity = budget::pc_capacity(snapshot.ram, snapshot.commit_limit)?;
    let capacity = *CAPACITY.get_or_init(|| {
        tracing::info!(
            ram = snapshot.ram, available_ram = snapshot.available_ram,
            commit = snapshot.commit_limit, commit_used = snapshot.commit_used,
            capacity, "PC CPU memory budget from Windows; VRAM separate"
        );
        capacity
    });
    Some(capacity)
}

/// Stable, opt-in PC guest memory budget; preserve the default guest ABI.
/// RAM and system commit determine CPU-addressable capacity. Dedicated VRAM
/// is not added to it; the GPU runtime already uses live DXGI segment budgets.
fn title_memory_budget() -> Option<(usize, usize)> {
    let legacy = scarlett_gpu::console::current()?.title_memory();
    static PC_BUDGET: LazyLock<Option<(usize, usize)>> = LazyLock::new(|| {
        if std::env::var_os("SCARLETT_PC_MEMORY_BUDGET").is_none_or(|v| v != "1") {
            return None;
        }
        let snapshot = host_memory::system_memory()?;
        let (ram, commit) = (snapshot.ram, snapshot.commit_limit);
        let legacy = scarlett_gpu::console::current()?.title_memory();
        let chosen = budget::choose(legacy, ram, commit)?;
        tracing::info!(ram, commit, gpu_class = chosen.0, standard = chosen.1,
            "opt-in PC guest memory budget; VRAM accounted separately");
        Some(chosen)
    });
    Some((*PC_BUDGET).unwrap_or(legacy))
}

/// The title's budget and our process's commit as what it uses. No tools
/// memory: a retail console.
// shortcut: all fields are filled whatever the flags ask for, and use is
// not split by bandwidth class (GPU-optimal use reads 0); track
// allocations per class if a title budgets from that field.
pub extern "system" fn PcGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> BOOL {
    // A migrated PC title never consults a console memory profile, even
    // when an older middleware spelling reaches this entry point.
    if PC_ACCOUNTING.load(Ordering::Acquire) {
        return PcMemoryStatisticsV5(_which, out);
    }
    if out.is_null() {
        return 0;
    }
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) } == 0 {
        return 0;
    }
    let Some((gpu_optimal, standard)) = title_memory_budget() else {
        return PcMemoryStatisticsV5(_which, out);
    };
    let stats = WorkingSet {
        title_limit: guest_title_budget_after_transfer(
            gpu_optimal,
            standard,
            TRANSFERRED.load(Ordering::Relaxed),
        ),
        title_used: counters.PagefileUsage,
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    // What the title is told, logged at the first asking and at every
    // 1,024th: "used" is all the process has committed, the layer's own
    // memory and the card's included (27 GB in run 60's gameplay against a
    // limit of 13.5 GB). A title that budgets its streaming from these two
    // figures believes it is far over its limit.
    // shortcut: the figure is not yet the title's own memory alone (its
    // heaps and the pages it mapped); count those if this line shows the
    // title asking.
    static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        // Count guest page IDs, not virtual views or resident bytes. A
        // contended census is skipped rather than blocking the streaming path.
        let guest_physical_live_bytes = PAGES.try_read().ok()
            .map(|pages| pages.pages.len().saturating_mul(PAGE));
        tracing::info!(
            guest_physical_live_bytes = ?guest_physical_live_bytes,
            process_commit_bytes = counters.PagefileUsage,
            process_working_set_bytes = counters.WorkingSetSize,
            guest_gpu_optimal_limit_bytes = gpu_optimal,
            guest_standard_limit_bytes = standard,
            asked = asked + 1,
            which = _which,
            limit_mb = stats.title_limit >> 20,
            used_mb = stats.title_used >> 20,
            "the title asks how much memory it uses"
        );
    }
    // SAFETY: checked non-null; the title passes room for the structure.
    unsafe { out.write(stats) };
    1
}

// Versioned entry point for the patched executable. Preserve the legacy
// fields until ownership accounting and selector semantics are proven.
// Native memory counters are separate telemetry, not guest tools memory.
pub extern "system" fn SunwardMemoryStatisticsV3(which: u32, out: *mut WorkingSet) -> BOOL {
    let result = PcGetWorkingSetStatistics(which, out);
    if result != 0 {
        static TITLE: AtomicU64 = AtomicU64::new(0);
        static TOOLS: AtomicU64 = AtomicU64::new(0);
        static OTHER: AtomicU64 = AtomicU64::new(0);
        let counter = match which {
            0x20000001 => &TITLE,
            0x2000000a => &TOOLS,
            _ => &OTHER,
        };
        let asked = counter.fetch_add(1, Ordering::Relaxed);
        if asked.is_multiple_of(1024) {
            let guest_physical_bytes = PAGES.try_read().ok()
                .map(|pages| pages.pages.len().saturating_mul(PAGE));
            let native = scarlett_gpu::dxgi::native_memory_snapshot();
            tracing::info!(
                which, asked = asked + 1,
                guest_physical_bytes = ?guest_physical_bytes,
                native = ?native,
                "Sunward native memory statistics V3"
            );
        }
    }
    result
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn PcTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::info!(kind, size, "PcTransferMemory");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = if PC_ACCOUNTING.load(Ordering::Acquire) {
        let Some(cap) = pc_capacity() else { return 0; };
        cap
    } else {
        let Some((_, standard)) = title_memory_budget() else { return 0; };
        standard
    };
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

/// The title's own `VirtualFree`. What the GPU side noted of the memory goes
/// first: the address may be other memory's the moment it is free.
pub(super) extern "system" fn PcVirtualFree(address: *mut c_void, size: usize, kind: u32) -> BOOL {
    const MEM_COALESCE_PLACEHOLDERS: u32 = 1;
    // Splitting and joining placeholders changes nothing they show.
    if kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0 {
        scarlett_gpu::title_memory_freed(address as usize, size);
    }
    // SAFETY: the title's own arguments.
    unsafe { VirtualFree(address, size, kind) }
}

// The PC-facing ABI uses the same proven argument layouts, without a
// dependency on the original Xbox DLL. Keep legacy exports for old DLLs.
pub extern "system" fn PcMemoryStatisticsV4(which: u32, out: *mut WorkingSet) -> BOOL {
    let result = PcGetWorkingSetStatistics(which, out);
    if result != 0 {
        static ASKED: AtomicU64 = AtomicU64::new(0);
        let asked = ASKED.fetch_add(1, Ordering::Relaxed);
        if asked.is_multiple_of(1024) {
            tracing::info!(
                which,
                default_heap_live_bytes = DEFAULT_HEAP_BYTES.load(Ordering::Relaxed),
                default_heap_live_blocks = DEFAULT_HEAP_LIVE.load(Ordering::Relaxed),
                section_committed_bytes = SECTION_COMMITTED_BYTES.load(Ordering::Relaxed),
                guest_page_bytes = ?PAGES.try_read().ok()
                    .map(|pages| pages.pages.len().saturating_mul(PAGE)),
                native = ?scarlett_gpu::dxgi::native_memory_snapshot(),
                "Sunward PC memory statistics V4"
            );
        }
    }
    result
}

/// PC-facing statistics with the exact existing 80-byte layout. The CPU
/// budget comes from RAM/commit policy; DXGI VRAM is separate.
/// The pressure estimate remains conservative pending full attribution.
pub extern "system" fn PcMemoryStatisticsV5(which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() { return 0; }
    let Some(capacity) = pc_capacity() else { return 0; };
    let mut counters = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) } == 0 {
        return 0;
    }
    enable_pc_accounting();
    let heap = DEFAULT_HEAP_BYTES.load(Ordering::Relaxed);
    let sections = SECTION_COMMITTED_BYTES.load(Ordering::Relaxed);
    let used = budget::pc_pressure(counters.PagefileUsage, heap, sections);
    let stats = WorkingSet {
        title_limit: capacity.saturating_sub(TRANSFERRED.load(Ordering::Relaxed)),
        title_used: used,
        // The guest GPU-optimal field describes CPU-addressable memory,
        // not the separate PC local-video-memory segment.
        ..Default::default()
    };
    static ASKED: AtomicU64 = AtomicU64::new(0);
    if ASKED.fetch_add(1, Ordering::Relaxed).is_multiple_of(1024) {
        tracing::info!(which, capacity, process_private_commit = counters.PagefileUsage,
            owned_heap_bytes = heap, section_committed_bytes = sections,
            reported_pressure = used, native = ?scarlett_gpu::dxgi::native_memory_snapshot(),
            "Sunward PC memory statistics V5; conservative CPU pressure");
    }
    // SAFETY: existing ABI; checked non-null.
    unsafe { out.write(stats) };
    1
}

/// Windows memory entry points belong to the native manager, independently
/// of whether any legacy XMem imports are present.
pub(crate) fn host_memory_module() -> HleModule {
    HleModule {
        name: "pc-win32-memory",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-memory-*"],
        exports: vec![crate::HleExport {
            name: "VirtualFree",
            address: PcVirtualFree as *const () as usize,
        }],
    }
}

pub(crate) fn pc_module() -> HleModule {
    HleModule {
        name: "pc-memory",
        dlls: &["pcvm.dll"],
        exports: vec![
            crate::HleExport { name: "PcAlloc", address: PcAlloc as *const () as usize },
            crate::HleExport { name: "PcAllocDefault", address: PcAllocDefault as *const () as usize },
            crate::HleExport { name: "PcAllocatePhysicalPages", address: PcAllocatePhysicalPages as *const () as usize },
            crate::HleExport { name: "PcFree", address: PcFree as *const () as usize },
            crate::HleExport { name: "PcFreeDefault", address: PcFreeDefault as *const () as usize },
            crate::HleExport { name: "PcFreePhysicalPages", address: PcFreePhysicalPages as *const () as usize },
            crate::HleExport { name: "PcMemoryStatisticsV4", address: PcMemoryStatisticsV4 as *const () as usize },
            crate::HleExport { name: "PcMemoryStatisticsV5", address: PcMemoryStatisticsV5 as *const () as usize },
            crate::HleExport { name: "PcIsToolsMemAvailable", address: PcIsToolsMemAvailable as *const () as usize },
            crate::HleExport { name: "PcMapPhysicalPages", address: PcMapPhysicalPages as *const () as usize },
            crate::HleExport { name: "PcMapPhysicalPagesScatter", address: PcMapPhysicalPagesScatter as *const () as usize },
            crate::HleExport { name: "PcTransferMemory", address: PcTransferMemory as *const () as usize },
            crate::HleExport { name: "PcVirtualAlloc", address: PcVirtualAlloc as *const () as usize },
            crate::HleExport { name: "PcVirtualQuery", address: PcVirtualQuery as *const () as usize },
        ],
    }
}

// Legacy DLL imports retain their exact spellings and signatures. All work
// lives in the PC functions above; no Xbox memory DLL is loaded or called.


#[cfg(test)]
mod native_budget_tests {
    use super::{guest_title_budget_after_transfer, WorkingSet, SunwardMemoryStatisticsV3};

    #[test]
    fn native_statistics_v3_preserves_guest_abi() {
        use crate::{HleResolver, HostPolicy};
        use scarlett_loader::{ImportResolver, Resolution};
        use scarlett_pe::ImportSymbol;
        let r = HleResolver::new(HostPolicy::none());
        let symbol = ImportSymbol::Name { hint: 16, name: "SunwardMemoryStatisticsV3".into() };
        let Resolution::Found { address, .. } = r.resolve("xmem.dll", &symbol) else {
            panic!("native memory statistics ABI not bound");
        };
        assert_eq!(address, SunwardMemoryStatisticsV3 as *const () as usize);
        assert_eq!(std::mem::size_of::<WorkingSet>(), 80);
        assert_eq!(std::mem::offset_of!(WorkingSet, title_used), 8);
        assert_eq!(std::mem::offset_of!(WorkingSet, tools_limit), 16);
        assert_eq!(std::mem::offset_of!(WorkingSet, kernel_pool_used), 72);
        assert_eq!(SunwardMemoryStatisticsV3(0x20000001, std::ptr::null_mut()), 0);
    }

    #[test]
    fn pc_memory_v4_exports_match_existing_abi() {
        use super::*;
        use crate::{HleResolver, HostPolicy};
        use scarlett_loader::{ImportResolver, Resolution};
        use scarlett_pe::ImportSymbol;
        let r = HleResolver::new(HostPolicy::none());
        let module = pc_module();
        assert_eq!(module.exports.len(), 14);
        for export in module.exports {
            let symbol = ImportSymbol::Name { hint: 0, name: export.name.into() };
            let Resolution::Found { address, .. } = r.resolve("pcvm.dll", &symbol) else {
                panic!("missing PC memory export {}", export.name);
            };
            assert_eq!(address, export.address);
        }
        assert_eq!(PcMemoryStatisticsV4(0x20000001, std::ptr::null_mut()), 0);
        assert_eq!(std::mem::size_of::<WorkingSet>(), 80);
    }

    #[test]
    fn pc_default_heap_uses_windows_heap_and_preserves_alignment() {
        use super::*;
        use windows_sys::Win32::System::Memory::HeapSize;

        let attrs = 16 << ALIGNMENT_SHIFT;
        assert!(PcAllocDefault(usize::MAX, attrs).is_null());
        for size in [0, 1, 65537] {
            let at = PcAllocDefault(size, attrs);
            assert!(!at.is_null());
            assert_eq!(at as usize % 65536, 0);
            // SAFETY: this live PC allocation has a header immediately before the user pointer.
            let (block, bytes) = unsafe {
                let header = &*at.cast::<u8>().sub(HEADER).cast::<HeapBlock>();
                (header.block, header.bytes)
            };
            let actual = unsafe { HeapSize(GetProcessHeap(), 0, block) };
            assert_ne!(actual, usize::MAX);
            assert!(actual >= bytes && bytes >= size + HEADER);
            unsafe { at.cast::<u8>().write_bytes(0x5a, size) };
            PcFreeDefault(at, attrs);
        }
        PcFreeDefault(std::ptr::null_mut(), 0);
    }

    #[test]
    fn native_accounting_is_selected_by_exact_pc_import_before_device_creation() {
        use super::imports_pc_memory_v5;
        use scarlett_pe::{ImportEntry, ImportModule, ImportSymbol};
        let module = |dll: &str, name: &str| ImportModule {
            dll: dll.into(),
            entries: vec![ImportEntry {
                symbol: ImportSymbol::Name { hint: 0, name: name.into() },
                iat_slot_rva: 0x1000,
            }],
        };
        let current = module("PCVM.DLL", "PcMemoryStatisticsV5");
        assert!(imports_pc_memory_v5(&[current.clone()], &[]));
        assert!(imports_pc_memory_v5(&[], &[current]));
        assert!(!imports_pc_memory_v5(&[], &[]));
        assert!(!imports_pc_memory_v5(&[module("pcvm.dll", "PcMemoryStatisticsV4")], &[]));
        assert!(!imports_pc_memory_v5(&[module("xmem.dll", "PcMemoryStatisticsV5")], &[]));
        assert!(!imports_pc_memory_v5(&[module("xmem.dll", "XMemGetWorkingSetStatistics")], &[]));
    }

    #[test]
    fn guest_transfer_only_reduces_standard_class() {
        assert_eq!(guest_title_budget_after_transfer(10, 4, 2), 12);
        assert_eq!(guest_title_budget_after_transfer(10, 4, 4), 10);
        assert_eq!(guest_title_budget_after_transfer(10, 4, 99), 10);
        assert_eq!(guest_title_budget_after_transfer(usize::MAX, 4, 0), usize::MAX);
    }
}

#[cfg(any(test,feature="diagnostics"))]
pub(crate) fn pc_mapping_probe() -> Result<(),String> {
    let mut pages=[0usize;3];
    let mut count=3usize;
    if PcAllocatePhysicalPages(0,&mut count,pages.as_mut_ptr())==0 || count!=3 {return Err("physical allocation".into());}
    let a=PcVirtualAlloc(std::ptr::null_mut(),3*PAGE,MEM_RESERVE|PAGES_64K,0,PAGE_READWRITE);
    let b=PcVirtualAlloc(std::ptr::null_mut(),PAGE,MEM_RESERVE|PAGES_64K,0,PAGE_READWRITE);
    let result=(||->Result<(),String>{
        if a.is_null() || b.is_null() || PcMapPhysicalPages(a,3,pages.as_ptr())!=a {return Err("initial map".into());}
        let at=|i:usize|a.wrapping_byte_add(i*PAGE);
        unsafe {for i in 0..3 {at(i).cast::<u8>().write((i+1) as u8);}}
        let read=|| unsafe{[at(0).cast::<u8>().read(),at(1).cast::<u8>().read(),at(2).cast::<u8>().read()]};
        if !PcMapPhysicalPages(a,3,[pages[2],0,pages[0]].as_ptr()).is_null() || read()!=[1,2,3] {return Err("contiguous invalid source changed memory".into());}
        if PcMapPhysicalPagesScatter([at(0),at(1)].as_ptr(),2,[pages[2],usize::MAX].as_ptr())!=0 || read()!=[1,2,3] {return Err("scatter invalid source changed memory".into());}
        if map_aliases(&[(a as u64,at(2) as u64,PAGE as u64),(at(1) as u64,b as u64,PAGE as u64)]) || read()!=[1,2,3] {return Err("alias invalid source changed memory".into());}
        if !map_alias(at(1) as u64,a as u64,(2*PAGE) as u64) || read()!=[1,1,2] {return Err("overlapping alias lost snapshot".into());}
        if !map_aliases(&[(b as u64,at(2) as u64,PAGE as u64),(a as u64,b as u64,PAGE as u64)]) || read()!=[2,1,2] {return Err("ordered alias dependencies".into());}
        if !map_alias(b as u64,0,PAGE as u64) {return Err("explicit unmap".into());}
        Ok(())
    })();
    if !a.is_null() {
        let _=PcMapPhysicalPages(a,3,std::ptr::null());
        unsafe {VirtualFree(a,3*PAGE,MEM_RELEASE|1);VirtualFree(a,0,MEM_RELEASE);}
    }
    if !b.is_null() {
        let _=PcMapPhysicalPages(b,1,std::ptr::null());
        unsafe {VirtualFree(b,0,MEM_RELEASE);}
    }
    PcFreePhysicalPages(3,pages.as_ptr());
    result?;
    println!("PC_MAPPING_PROBE PASS: invalid contiguous/scatter/alias plans preserved bytes; overlap, ordered dependencies and unmap verified");
    Ok(())
}

#[cfg(test)]
mod tests;

