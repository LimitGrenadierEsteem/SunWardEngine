//! The recorder: what the host layer makes and records with D3D12, seen at
//! the D3D12 boundary (`super::hook`), and one frame of it written down
//! (`super::snap`). On with `SCARLETT_RECORD=<folder>` only; without it
//! nothing is hooked.
//!
//! From the device's creation on it keeps what objects were made from and
//! what each descriptor slot holds, and follows the states of textures.
//! Lists are recorded only while it is armed: a few frames ahead of the one
//! captured, since the title records lists before they run.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::{BOOL, GUID, HRESULT, IUnknown, Interface, PCWSTR};

use super::hook::{self, method, noted_entry, orig};
use super::states::{self, Change, States};
use super::wire::{self, ALL, Barrier, Cmd, Loc, NONE, Part, Place, Slot, Va, Wire, slot};
use super::{gpu, pso, snap};

type Ptr = *mut c_void;
type Out = *mut *mut c_void;

/// What to record.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Captures go to `capture-<n>` in it.
    pub folder: PathBuf,
    pub at: At,
    /// Frames to capture.
    pub frames: u32,
    /// Record lists from the start on, not only once a capture is near: for
    /// a title that submits lists it recorded long before.
    pub always: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum At {
    /// Seconds after the device was made.
    Seconds(f64),
    /// A number of presents.
    Frame(u64),
    /// When a file named `go` appears in the folder (this works in the
    /// other cases too).
    Trigger,
}

impl Settings {
    /// From `SCARLETT_RECORD`, `SCARLETT_RECORD_AT` (seconds, or `f<frame>`),
    /// `SCARLETT_RECORD_FRAMES` and `SCARLETT_RECORD_ALWAYS=1`.
    pub fn from_env() -> Option<Settings> {
        let folder = PathBuf::from(std::env::var_os("SCARLETT_RECORD").filter(|v| !v.is_empty())?);
        let at = parse_at(&std::env::var("SCARLETT_RECORD_AT").unwrap_or_default());
        let frames = std::env::var("SCARLETT_RECORD_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1);
        let always = std::env::var_os("SCARLETT_RECORD_ALWAYS").is_some_and(|v| v == "1");
        Some(Settings {
            folder,
            at,
            frames: std::cmp::max(frames, 1),
            always,
        })
    }
}

fn parse_at(text: &str) -> At {
    let text = text.trim();
    if let Some(frame) = text.strip_prefix('f').and_then(|n| n.parse().ok()) {
        return At::Frame(frame);
    }
    match text.parse::<f64>() {
        Ok(s) => At::Seconds(s),
        Err(_) => At::Trigger,
    }
}

pub(super) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn read<T>(m: &RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    m.read().unwrap_or_else(|e| e.into_inner())
}

fn write<T>(m: &RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    m.write().unwrap_or_else(|e| e.into_inner())
}

/// A resource that lives.
pub(super) struct Res {
    pub(super) id: u32,
    pub(super) ptr: usize,
    pub(super) place: Place,
    pub(super) desc: wire::Desc,
    pub(super) made_in: i32,
    pub(super) clear: Option<[u32; 5]>,
    pub(super) subs: u32,
    pub(super) seen: gpu::Seen,
    /// Made while a frame was being captured.
    pub(super) late: bool,
}

impl Res {
    pub(super) fn is_buffer(&self) -> bool {
        self.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER.0
    }

    /// The object, without a reference of its own.
    pub(super) fn object(&self) -> ManuallyDrop<ID3D12Resource> {
        borrow(self.ptr as Ptr)
    }
}

/// A COM object named by its address, without a reference.
pub(super) fn borrow<T: Interface>(p: Ptr) -> ManuallyDrop<T> {
    // SAFETY: the caller's live object; never released here.
    ManuallyDrop::new(unsafe { T::from_raw(p) })
}

/// A descriptor heap: where it lies and what its slots hold.
pub(super) struct Heap {
    pub(super) id: u32,
    pub(super) kind: i32,
    pub(super) count: u32,
    pub(super) flags: i32,
    cpu: usize,
    gpu: u64,
    step: usize,
    slots: *mut Slot,
}

// SAFETY: slots are written by the thread that writes the descriptor (the
// same rule as the descriptors': one writer at a time) and read as plain
// data.
unsafe impl Send for Heap {}
// SAFETY: as above.
unsafe impl Sync for Heap {}

impl Heap {
    fn new(id: u32, desc: &D3D12_DESCRIPTOR_HEAP_DESC, cpu: usize, gpu: u64, step: usize) -> Heap {
        let layout = Self::layout(desc.NumDescriptors);
        // SAFETY: a layout of at least one slot; a zeroed slot is an empty
        // one.
        let slots = unsafe { std::alloc::alloc_zeroed(layout) }.cast::<Slot>();
        if slots.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Heap {
            id,
            kind: desc.Type.0,
            count: desc.NumDescriptors,
            flags: desc.Flags.0,
            cpu,
            gpu,
            step,
            slots,
        }
    }

    fn layout(count: u32) -> std::alloc::Layout {
        std::alloc::Layout::array::<Slot>(count.max(1) as usize)
            .unwrap_or(std::alloc::Layout::new::<Slot>())
    }

    pub(super) fn visible(&self) -> bool {
        self.flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE.0 != 0
    }

    pub(super) fn get(&self, i: u32) -> Slot {
        if i >= self.count {
            return Slot::EMPTY;
        }
        // SAFETY: a slot of ours.
        unsafe { self.slots.add(i as usize).read_volatile() }
    }

    fn set(&self, i: u32, s: &Slot) {
        if i < self.count {
            // SAFETY: a slot of ours.
            unsafe { self.slots.add(i as usize).write_volatile(*s) };
        }
    }

    /// All slots, as they are now.
    pub(super) fn all(&self) -> Vec<Slot> {
        let mut out = Vec::with_capacity(self.count as usize);
        // SAFETY: `count` slots of ours.
        unsafe {
            std::ptr::copy_nonoverlapping(self.slots, out.as_mut_ptr(), self.count as usize);
            out.set_len(self.count as usize);
        }
        out
    }
}

impl Drop for Heap {
    fn drop(&mut self) {
        // SAFETY: as allocated.
        unsafe { std::alloc::dealloc(self.slots.cast(), Self::layout(self.count)) };
    }
}

#[derive(Default)]
pub(super) struct Heaps {
    by_cpu: BTreeMap<usize, Arc<Heap>>,
    by_gpu: BTreeMap<u64, Arc<Heap>>,
}

impl Heaps {
    fn add(&mut self, heap: Arc<Heap>) {
        let end = heap.cpu + heap.count as usize * heap.step;
        let gone: Vec<usize> = self
            .by_cpu
            .range(..end)
            .rev()
            .take_while(|(_, h)| h.cpu + h.count as usize * h.step > heap.cpu)
            .map(|(&k, _)| k)
            .collect();
        for k in gone {
            self.by_cpu.remove(&k);
        }
        if heap.visible() {
            self.by_gpu.insert(heap.gpu, heap.clone());
        }
        self.by_cpu.insert(heap.cpu, heap);
    }

    fn remove(&mut self, id: u32) {
        self.by_cpu.retain(|_, h| h.id != id);
        self.by_gpu.retain(|_, h| h.id != id);
    }

    fn cpu(&self, at: usize) -> Option<(&Arc<Heap>, u32)> {
        let (_, h) = self.by_cpu.range(..=at).next_back()?;
        let i = (at - h.cpu) / h.step;
        (i < h.count as usize).then_some((h, i as u32))
    }

    fn gpu(&self, at: u64) -> Option<(&Arc<Heap>, u32)> {
        let (_, h) = self.by_gpu.range(..=at).next_back()?;
        let i = (at - h.gpu) / h.step as u64;
        (i < u64::from(h.count)).then_some((h, i as u32))
    }

    pub(super) fn visible(&self) -> impl Iterator<Item = &Arc<Heap>> {
        self.by_gpu.values()
    }
}

/// A command list's recording.
pub(super) struct ListState {
    pub(super) kind: i32,
    inner: Mutex<ListInner>,
}

#[derive(Default)]
struct ListInner {
    /// Recorded from its reset on.
    whole: bool,
    bytes: Vec<u8>,
    changes: Vec<Change>,
    closed: Option<(Option<Arc<Vec<u8>>>, Arc<Vec<Change>>)>,
}

impl ListState {
    fn push(&self, cmd: &Cmd) {
        let mut inner = lock(&self.inner);
        if inner.whole {
            cmd.put(&mut inner.bytes);
        }
    }

    /// The recording closed last: its commands if it was recorded whole,
    /// and the states it changes. None if it was not seen closed since its
    /// reset.
    pub(super) fn closed(&self) -> Option<(Option<Arc<Vec<u8>>>, Arc<Vec<Change>>)> {
        lock(&self.inner).closed.clone()
    }
}

struct QueueState {
    kind: i32,
}

/// Shader code, written to `shaders.bin` as it is met, once each.
pub(super) struct Codes {
    file: Option<std::fs::File>,
    at: u64,
    index: HashMap<[u8; 32], u32>,
    pub(super) all: Vec<wire::Code>,
}

/// Objects by their address: ids.
#[derive(Default)]
struct Ids([RwLock<HashMap<usize, u32>>; 32]);

impl Ids {
    fn shard(&self, p: usize) -> &RwLock<HashMap<usize, u32>> {
        &self.0[(p >> 5 ^ p >> 12) % 32]
    }
    fn get(&self, p: usize) -> Option<u32> {
        read(self.shard(p)).get(&p).copied()
    }
    fn set(&self, p: usize, id: u32) {
        write(self.shard(p)).insert(p, id);
    }
    fn remove(&self, p: usize, id: u32) {
        let mut map = write(self.shard(p));
        if map.get(&p) == Some(&id) {
            map.remove(&p);
        }
    }
}

pub(super) struct Recorder {
    pub(super) settings: Settings,
    /// Where this process' capture goes.
    pub(super) folder: PathBuf,
    pub(super) began: std::time::Instant,
    next: AtomicU32,
    ids: Ids,
    pub(super) resources: RwLock<HashMap<u32, Arc<Res>>>,
    /// Buffers by their GPU address: size and id.
    addresses: RwLock<BTreeMap<u64, (u64, u32)>>,
    pub(super) descriptors: RwLock<Heaps>,
    lists: RwLock<HashMap<usize, Arc<ListState>>>,
    pub(super) heaps: Mutex<HashMap<u32, wire::Heap>>,
    pub(super) roots: Mutex<HashMap<u32, Arc<Vec<u8>>>>,
    pub(super) pipelines: Mutex<HashMap<u32, Arc<Vec<Part>>>>,
    pub(super) signatures: Mutex<HashMap<u32, wire::Signature>>,
    pub(super) queries: Mutex<HashMap<u32, wire::QueryHeap>>,
    pub(super) names: Mutex<HashMap<u32, String>>,
    pub(super) codes: Mutex<Codes>,
    pub(super) states: Mutex<States>,
    pub(super) queues: Mutex<Vec<(ID3D12CommandQueue, i32)>>,
    device: Mutex<Option<ID3D12Device>>,
    /// Lists are recorded.
    armed: AtomicBool,
    /// A frame is being captured: descriptor writes are noted, resources
    /// made are kept alive.
    pub(super) watching: AtomicBool,
    pub(super) writes: Mutex<Vec<(u32, u32, u32)>>,
    /// Resources kept alive for a capture, by id. One that dies all the same
    /// (its last reference was going when ours was taken) is taken out: see
    /// `Recorder::gone`.
    pub(super) held: Mutex<HashMap<u32, ID3D12Resource>>,
    /// What could not be recorded, with how often.
    problems: Mutex<BTreeMap<String, u64>>,
    /// Submissions and presents, one at a time.
    pub(super) submits: Mutex<snap::Phase>,
}

static RECORDER: OnceLock<Recorder> = OnceLock::new();

/// The recorder, if it is on.
pub(super) fn recorder() -> Option<&'static Recorder> {
    RECORDER.get()
}

/// Whether the recorder is on.
pub fn on() -> bool {
    RECORDER.get().is_some()
}

thread_local! {
    static OURS: Cell<u32> = const { Cell::new(0) };
}

/// While it lives, this thread's D3D12 calls are our own: not recorded.
pub(super) struct Ours;

impl Ours {
    pub(super) fn new() -> Ours {
        OURS.with(|o| o.set(o.get() + 1));
        Ours
    }
}

impl Drop for Ours {
    fn drop(&mut self) {
        OURS.with(|o| o.set(o.get() - 1));
    }
}

/// While what this returns lives, this thread's D3D12 calls are not
/// recorded.
pub(crate) fn unrecorded() -> impl Drop {
    Ours::new()
}

fn ours() -> bool {
    OURS.with(|o| o.get() > 0)
}

impl Recorder {
    fn new(settings: Settings) -> std::io::Result<Recorder> {
        std::fs::create_dir_all(&settings.folder)?;
        let mut n = 1;
        let folder = loop {
            let folder = settings.folder.join(format!("capture-{n}"));
            match std::fs::create_dir(&folder) {
                Ok(()) => break folder,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => n += 1,
                Err(e) => return Err(e),
            }
        };
        let file = std::fs::File::create(folder.join("shaders.bin"))?;
        Ok(Recorder {
            settings,
            folder,
            began: std::time::Instant::now(),
            next: AtomicU32::new(1),
            ids: Ids::default(),
            resources: RwLock::default(),
            addresses: RwLock::default(),
            descriptors: RwLock::default(),
            lists: RwLock::default(),
            heaps: Mutex::default(),
            roots: Mutex::default(),
            pipelines: Mutex::default(),
            signatures: Mutex::default(),
            queries: Mutex::default(),
            names: Mutex::default(),
            codes: Mutex::new(Codes {
                file: Some(file),
                at: 0,
                index: HashMap::new(),
                all: Vec::new(),
            }),
            states: Mutex::default(),
            queues: Mutex::default(),
            device: Mutex::default(),
            armed: AtomicBool::new(false),
            watching: AtomicBool::new(false),
            writes: Mutex::default(),
            held: Mutex::default(),
            problems: Mutex::default(),
            submits: Mutex::new(snap::Phase::default()),
        })
    }

    fn id(&self) -> u32 {
        self.next.fetch_add(1, Ordering::Relaxed)
    }

    /// Notes something that is not in the capture.
    pub(super) fn problem(&self, what: &str) {
        self.problem_times(what, 1);
    }

    pub(super) fn problem_times(&self, what: &str, n: u64) {
        let mut problems = lock(&self.problems);
        let seen = problems.entry(what.to_owned()).or_insert(0);
        if *seen == 0 {
            tracing::warn!("frame recorder: {what}");
        }
        *seen += n;
    }

    /// The problems so far.
    pub(super) fn problems(&self) -> Vec<String> {
        lock(&self.problems)
            .iter()
            .map(|(what, n)| {
                if *n == 1 {
                    what.clone()
                } else {
                    format!("{what} ({n} times)")
                }
            })
            .collect()
    }

    pub(super) fn arm(&self, on: bool) {
        self.armed.store(on, Ordering::SeqCst);
    }

    pub(super) fn device(&self) -> Option<ID3D12Device> {
        lock(&self.device).clone()
    }

    /// Whether a list was made through the hooked device (the swap chain may
    /// have others).
    pub(super) fn knows(&self, p: Ptr) -> bool {
        read(&self.lists).contains_key(&(p as usize))
    }

    /// The state of a list, if its methods are still ours.
    pub(super) fn list(&self, p: Ptr) -> Option<Arc<ListState>> {
        let state = read(&self.lists).get(&(p as usize)).cloned()?;
        // SAFETY: a live list: it is being submitted.
        if !unsafe { hook::ours(p) } {
            self.problem("a list lost its hooks");
            return None;
        }
        Some(state)
    }

    /// The buffer an address lies in.
    pub(super) fn va(&self, address: u64) -> Va {
        if address == 0 {
            return Va::Null {};
        }
        match read(&self.addresses).range(..=address).next_back() {
            Some((&start, &(size, res))) if address - start < size => Va::At {
                res,
                offset: address - start,
            },
            _ => Va::Unknown { address },
        }
    }

    /// The id of an object, [`NONE`] for null; an unknown one is a problem.
    fn object(&self, p: Ptr, what: &str) -> u32 {
        if p.is_null() {
            return NONE;
        }
        self.ids.get(p as usize).unwrap_or_else(|| {
            self.problem(&format!("{what} was used that was not seen made"));
            NONE
        })
    }

    /// The id of a resource; one not seen made (a swap chain's buffer) is
    /// taken in now.
    pub(super) fn resource(&self, p: Ptr) -> u32 {
        if p.is_null() {
            return NONE;
        }
        if let Some(id) = self.ids.get(p as usize) {
            return id;
        }
        self.add(p, Place::BackBuffer {}, 0, None)
    }

    /// Takes a new resource in.
    fn add(&self, p: Ptr, place: Place, made_in: i32, clear: Option<[u32; 5]>) -> u32 {
        let object = borrow::<ID3D12Resource>(p);
        // SAFETY: a live resource.
        let d = unsafe { object.GetDesc() };
        let desc = gpu::from_desc(&d);
        let id = self.id();
        let seen = match &place {
            Place::Committed { props, .. } => gpu::seen(props),
            Place::Placed { heap, .. } => lock(&self.heaps)
                .get(heap)
                .map_or(gpu::Seen::No, |h| gpu::seen(&h.props)),
            Place::BackBuffer {} => gpu::Seen::No,
        };
        let subs = gpu::subresources(&desc);
        let is_buffer = desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER.0;
        // SAFETY: a live buffer.
        let va = if is_buffer {
            unsafe { object.GetGPUVirtualAddress() }
        } else {
            0
        };
        let placed = matches!(place, Place::Placed { .. });
        let late = self.watching.load(Ordering::SeqCst);
        {
            let mut states = lock(&self.states);
            if !is_buffer {
                let decays = d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS.0 != 0;
                states.add(id, subs, made_in as u32, decays);
            }
            if placed {
                states.in_use(id);
            }
        }
        if va != 0 {
            write(&self.addresses).insert(va, (desc.width, id));
        }
        let res = Arc::new(Res {
            id,
            ptr: p as usize,
            place,
            desc,
            made_in,
            clear,
            subs,
            seen,
            late,
        });
        write(&self.resources).insert(id, res);
        self.ids.set(p as usize, id);
        if late {
            lock(&self.held).insert(id, ID3D12Resource::clone(&object));
        }
        self.tell_gone(
            &*object,
            Gone::Resource {
                id,
                ptr: p as usize,
                va,
            },
        );
        id
    }

    fn gone(&self, what: &Gone) {
        match *what {
            Gone::Resource { id, ptr, va } => {
                // The memory goes whatever we hold: letting go of it later
                // would be a call into what is there then.
                if let Some(dead) = lock(&self.held).remove(&id) {
                    std::mem::forget(dead);
                    self.problem(
                        "a resource died as the frame started: its contents may be missing",
                    );
                }
                self.ids.remove(ptr, id);
                write(&self.resources).remove(&id);
                if va != 0 {
                    let mut all = write(&self.addresses);
                    if all.get(&va).is_some_and(|&(_, i)| i == id) {
                        all.remove(&va);
                    }
                }
                lock(&self.states).remove(id);
                lock(&self.names).remove(&id);
            }
            Gone::List { ptr } => {
                write(&self.lists).remove(&ptr);
            }
            Gone::Heap { id, ptr } => {
                self.ids.remove(ptr, id);
                write(&self.descriptors).remove(id);
            }
        }
    }

    /// Has us told when an object dies.
    fn tell_gone(&self, object: &impl Interface, what: Gone) {
        const KEY: GUID = GUID::from_u128(0x3d0d5c1e_7a1b_4a53_9a3e_5f2b1e6b9c41);
        let notice = Box::into_raw(Box::new(Notice {
            methods: &NOTICE,
            references: AtomicU32::new(1),
            what,
        }));
        // SAFETY: a COM object of ours with one reference, which this drops
        // at the end; the object takes its own.
        unsafe {
            let notice = IUnknown::from_raw(notice.cast());
            let set = object
                .cast::<ID3D12Object>()
                .and_then(|o| o.SetPrivateDataInterface(&KEY, &notice));
            if set.is_err() {
                self.problem("an object's end cannot be followed");
                std::mem::forget(notice);
            }
        }
    }

    fn view(&self, at: usize) -> Slot {
        match read(&self.descriptors).cpu(at) {
            Some((h, i)) => h.get(i),
            None => {
                self.problem("a descriptor handle in no heap seen made");
                Slot::EMPTY
            }
        }
    }

    fn set_view(&self, at: usize, s: &Slot) {
        let all = read(&self.descriptors);
        let Some((h, i)) = all.cpu(at) else {
            drop(all);
            self.problem("a view was made in no descriptor heap seen made");
            return;
        };
        h.set(i, s);
        self.wrote(h, i, 1);
    }

    /// After slots were written: noted if a frame is being captured.
    fn wrote(&self, h: &Heap, first: u32, n: u32) {
        if h.visible() && self.watching.load(Ordering::SeqCst) {
            lock(&self.writes).push((h.id, first, n));
        }
    }

    fn copy_views(&self, to: usize, from: usize, n: u32) {
        let all = read(&self.descriptors);
        let (Some((a, i)), Some((b, j))) = (all.cpu(to), all.cpu(from)) else {
            drop(all);
            self.problem("descriptors were copied in no heap seen made");
            return;
        };
        for k in 0..n {
            a.set(i + k, &b.get(j + k));
        }
        self.wrote(a, i, n);
    }

    fn code(&self, bytes: &[u8]) -> u32 {
        use std::io::Write;
        let hash = *blake3::hash(bytes).as_bytes();
        let mut codes = lock(&self.codes);
        if let Some(&i) = codes.index.get(&hash) {
            return i;
        }
        let i = codes.all.len() as u32;
        let at = codes.at;
        let wrote = codes
            .file
            .as_mut()
            .is_some_and(|f| f.write_all(bytes).is_ok());
        if !wrote {
            drop(codes);
            self.problem("shader code could not be written");
            return u32::MAX;
        }
        codes.at += bytes.len() as u64;
        codes.all.push(wire::Code {
            at,
            len: bytes.len() as u64,
            hash,
        });
        codes.index.insert(hash, i);
        i
    }

    fn pipeline(&self, p: Ptr, parts: Vec<Part>) {
        let id = self.id();
        lock(&self.pipelines).insert(id, Arc::new(parts));
        self.ids.set(p as usize, id);
    }

    /// `name` is an object's, for reports.
    fn name(&self, p: Ptr, name: &str) {
        if let Some(id) = self.ids.get(p as usize) {
            lock(&self.names).insert(id, name.to_owned());
        }
    }
}

struct Keeper<'a>(&'a Recorder);

impl pso::Keep for Keeper<'_> {
    fn root(&mut self, root: Ptr) -> u32 {
        self.0.object(root, "a root signature")
    }
    fn code(&mut self, code: &[u8]) -> u32 {
        self.0.code(code)
    }
    fn lost(&mut self, what: &str) {
        self.0.problem(what);
    }
}

/// Which object died.
enum Gone {
    Resource { id: u32, ptr: usize, va: u64 },
    List { ptr: usize },
    Heap { id: u32, ptr: usize },
}

/// A COM object an object of D3D12's holds and lets go of when it dies.
#[repr(C)]
struct Notice {
    methods: *const NoticeTable,
    references: AtomicU32,
    what: Gone,
}

#[repr(C)]
struct NoticeTable {
    query: unsafe extern "system" fn(Ptr, *const GUID, Out) -> HRESULT,
    add: unsafe extern "system" fn(Ptr) -> u32,
    release: unsafe extern "system" fn(Ptr) -> u32,
}
static NOTICE: NoticeTable = NoticeTable {
    query: notice_query,
    add: notice_add,
    release: notice_release,
};

unsafe extern "system" fn notice_query(this: Ptr, iid: *const GUID, out: Out) -> HRESULT {
    // SAFETY: COM's rules: a valid id and place for the answer.
    unsafe {
        if *iid == IUnknown::IID {
            notice_add(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn notice_add(this: Ptr) -> u32 {
    // SAFETY: one of ours, alive while a reference is.
    unsafe {
        (*this.cast::<Notice>())
            .references
            .fetch_add(1, Ordering::Relaxed)
            + 1
    }
}

unsafe extern "system" fn notice_release(this: Ptr) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Notice>())
            .references
            .fetch_sub(1, Ordering::AcqRel)
            - 1;
        if left == 0 {
            let notice = Box::from_raw(this.cast::<Notice>());
            if let Some(r) = recorder() {
                r.gone(&notice.what);
            }
        }
        left
    }
}

/// Starts the recorder if the environment asks for it, and hooks `device`.
/// Called right after the device was made.
pub(crate) fn from_env(device: &ID3D12Device) {
    let Some(settings) = Settings::from_env() else {
        return;
    };
    match start(settings, device) {
        Ok(folder) => tracing::info!(folder = %folder.display(), "frame recorder on"),
        Err(e) => tracing::warn!(error = %e, "frame recorder not started"),
    }
}

/// Starts the recorder (once a process) and hooks `device`, which must have
/// made nothing the frame will use. Where the capture will be.
pub fn start(settings: Settings, device: &ID3D12Device) -> std::io::Result<PathBuf> {
    let r = Recorder::new(settings)?;
    let folder = r.folder.clone();
    if RECORDER.set(r).is_err() {
        return Err(std::io::Error::other("the recorder is already on"));
    }
    let r = recorder().ok_or_else(|| std::io::Error::other("no recorder"))?;
    *lock(&r.device) = Some(device.clone());
    r.arm(r.settings.always);
    // The newer interfaces may be other pointers (they are the same one
    // without the debug layer).
    let mut all = vec![device.as_raw()];
    let mut more: Vec<IUnknown> = Vec::new();
    for iid in [
        ID3D12Device1::IID,
        ID3D12Device2::IID,
        ID3D12Device3::IID,
        ID3D12Device4::IID,
        ID3D12Device5::IID,
        ID3D12Device8::IID,
        ID3D12Device10::IID,
        ID3D12Device11::IID,
        ID3D12Device13::IID,
    ] {
        if let Some(p) = query(device.as_raw(), &iid) {
            all.push(p.as_raw());
            more.push(p);
        }
    }
    for p in all {
        // SAFETY: a live device; the entries below are of their methods'
        // types (the compiler checks them).
        unsafe { hook::install(p, std::ptr::null(), device_table) };
    }
    Ok(folder)
}

/// Unhooks `device` (tests).
pub fn unhook(device: &ID3D12Device) {
    // SAFETY: a live device, used by no other thread (the caller's word).
    unsafe { hook::remove(device.as_raw()) };
}

/// The object's interface `iid`.
fn query(p: Ptr, iid: &GUID) -> Option<IUnknown> {
    let object = borrow::<IUnknown>(p);
    let mut out = std::ptr::null_mut();
    // SAFETY: a live COM object.
    unsafe {
        object.query(iid, &mut out).ok().ok()?;
        (!out.is_null()).then(|| IUnknown::from_raw(out))
    }
}

/// Names an object for reports.
pub fn name(object: &impl Interface, text: &str) {
    if let Some(r) = recorder() {
        r.name(object.as_raw(), text);
    }
}

/// At the end of a frame, before the swap chain's present: `texture`, in
/// `state`, is shown.
pub fn present(texture: &ID3D12Resource, state: D3D12_RESOURCE_STATES) {
    if let Some(r) = recorder() {
        snap::present(r, texture, state.0 as u32);
    }
}

/// Where the capture is, once it is done.
pub fn finished() -> Option<PathBuf> {
    let r = recorder()?;
    lock(&r.submits).done().then(|| r.folder.clone())
}

/// Sets a method of a table to a function of its type.
macro_rules! set {
    ($t:ident, $vtbl:ident . $name:ident = $f:expr) => {{
        // The compiler checks the function's type here.
        let _ = |v: &mut $vtbl| v.$name = $f;
        $t[method!($vtbl.$name)] = $f as *const () as usize;
    }};
}

/// The object's own method.
macro_rules! own {
    ($this:ident, $vtbl:ident . $name:ident) => {
        orig::<$vtbl>($this).$name
    };
}

/// Entries for methods that are not recorded: counted, and named in the
/// capture's notes if they were called.
macro_rules! not_recorded {
    ($t:ident, $class:ident, $names:ident: $($vtbl:ident . $name:ident),* $(,)?) => {
        const $names: &[(usize, &str)] = &[$((method!($vtbl.$name), stringify!($name))),*];
        $($t[method!($vtbl.$name)] = noted_entry::<{ hook::$class * hook::SLOTS + method!($vtbl.$name) }>();)*
    };
}
mod hook_tables;
pub(super) use hook_tables::*;

/// The recorder, for a call that is the host layer's and not our own, which
/// succeeded.
fn made(hr: HRESULT, out: Out) -> Option<(&'static Recorder, Ptr)> {
    if hr.is_err() || out.is_null() || ours() {
        return None;
    }
    // SAFETY: the call's answer.
    let p = unsafe { *out };
    (!p.is_null()).then_some(())?;
    Some((recorder()?, p))
}
mod device_hooks;
use device_hooks::*;

mod pipeline_hooks;
use pipeline_hooks::*;

mod resource_hooks;
use resource_hooks::*;

mod descriptor_hooks;
use descriptor_hooks::*;

mod list_hooks;
use list_hooks::*;

mod transfer_hooks;
use transfer_hooks::*;

mod state_hooks;
use state_hooks::*;

mod root_hooks;
use root_hooks::*;

mod draw_hooks;
use draw_hooks::*;

mod query_hooks;
use query_hooks::*;

/// The first subresources of all: what [`ALL`] means in a barrier.
const _: () = assert!(ALL == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);

#[cfg(test)]
mod tests;
