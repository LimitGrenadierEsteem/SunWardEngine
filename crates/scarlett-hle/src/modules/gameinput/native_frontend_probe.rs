//! Version-guarded native frontend input-map hook.
//!
//! Install before the guest starts, while its main image remains mapped.
//! SCARLETT_PC_UI_NATIVE_PROBE=on enables bounded read-only observations.
//! SCARLETT_PC_UI_NATIVE=on additionally enables the separately guarded native
//! mouse focus/activation bridge after the original input-map callback.
//!
//! Immutable guest proof:
//!   22541b0 forwards (this, dispatch delegate, filter delegate) to vtable+a0
//!   and tests AL. Both concrete bodies preserve that three-pointer Win64 ABI.
//!   2254520 -> 2254680 -> 2254720 invokes configured processors at vtable+40.
//!   2253ca0 is the composite processor. 2251970 reads axis enums at+24/+28.
//! Values below are RVAs, not absolute addresses. TABLES are vtable bases.

#![cfg(windows)]

#[path = "native_frontend_bridge.rs"]
mod bridge;

use std::{
    collections::hash_map::DefaultHasher,
    ffi::c_void,
    fmt,
    hash::{Hash, Hasher},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

const TABLES: [(usize, usize); 3] = [
    (0x6195f80, 0x2254520),
    (0x6196030, 0x2254520),
    (0x6195ed0, 0x2255f90),
];
const SLOT_OFFSET: usize = 0xa0;
const PAGES: [usize; 2] = [0x6195000, 0x6196000];
const AXIS_TABLES: [usize; 3] = [0x6196200, 0x6196260, 0x6196620];
const COMPOSITE_TABLE: usize = 0x61962c0;
const BUTTON_TABLE: usize = 0x6196500;
const PHASE_BUTTON_TABLE: usize = 0x6196560;
const CODE: [(usize, usize, u64); 16] = [
    (0x22541b0, 0x41, 0x4368e251890027cf),
    (0x2254520, 0x83, 0x2d5cc6b6ae7acaa0),
    (0x2255f90, 0x6f, 0xb604fd4e3bad5c88),
    (0x2254680, 0x91, 0x3753531ee2bef1b2),
    (0x2254720, 0xa4, 0x6d2b0a1ba6c84c48),
    (0x2253ca0, 0x8e, 0xd141d043eef61f68),
    (0x2251970, 0x1db, 0x85f0ecd69bedab2b),
    // Synchronous delegate and typed view-chain reads below.
    (0x2a534a0, 0x19, 0x77b91057fc649318),
    (0x2a53c00, 0x39, 0x8cdd8743f98e6715),
    (0x583f240, 0x11, 0xd34ea41e61ede066),
    (0x530dc70, 0x5, 0x71a8701ff882e7ea),
    (0x4f21d00, 0xd, 0xda20f09463c72c56),
    (0x76bfb0, 0x8, 0xc7154cd6625e15dd),
    (0x2252230, 0xb2, 0x5930a65084590dd1),
    (0x2251e10, 0x11c, 0x30f8f6ba8cf8fc59),
    (0xa7ef90, 0x6, 0xa3dbcb2d9d6ef034),
];
const MAX_PRIORITY: usize = 32;
const MAX_NODES: usize = 64;
const MAX_DEPTH: usize = 3;
const MAX_IDENTITIES: usize = 64;
const MAX_SNAPSHOTS: usize = 96;
const PAGE_READWRITE: u32 = 4;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> isize;
    fn GetCurrentThreadId() -> u32;
    fn GetLastError() -> u32;
    fn SetLastError(error: u32);
    fn ReadProcessMemory(
        process: isize,
        address: *const c_void,
        buffer: *mut c_void,
        size: usize,
        read: *mut usize,
    ) -> i32;
    fn VirtualProtect(address: *mut c_void, size: usize, protection: u32, old: *mut u32) -> i32;
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Addr(usize);
impl fmt::Debug for Addr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#x}", self.0)
    }
}

#[derive(Clone, Copy)]
struct Image {
    base: usize,
    size: usize,
}
impl Image {
    fn at(self, rva: usize, size: usize) -> Option<usize> {
        (rva.checked_add(size)? <= self.size)
            .then(|| self.base.checked_add(rva))
            .flatten()
    }
    fn rva(self, address: usize) -> Option<usize> {
        let rva = address.checked_sub(self.base)?;
        (rva < self.size).then_some(rva)
    }
}

static IMAGE: OnceLock<Image> = OnceLock::new();
static ENABLED: AtomicBool = AtomicBool::new(false);
static FRONTEND_ENABLED: AtomicBool = AtomicBool::new(false);
static MEMO: Mutex<Memo> = Mutex::new(Memo::new());
type Dispatch = unsafe extern "win64" fn(usize, usize, usize) -> u8;

fn read<const N: usize>(address: usize) -> Option<[u8; N]> {
    if address < 0x10000 || address.checked_add(N).is_none() {
        return None;
    }
    let mut bytes = [0; N];
    let mut count = 0;
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const c_void,
            bytes.as_mut_ptr().cast(),
            N,
            &mut count,
        )
    };
    (ok != 0 && count == N).then_some(bytes)
}
fn word(bytes: &[u8], offset: usize) -> Option<usize> {
    Some(usize::from_le_bytes(
        bytes.get(offset..offset.checked_add(8)?)?.try_into().ok()?,
    ))
}
fn u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(offset..offset.checked_add(4)?)?.try_into().ok()?,
    ))
}
fn u16_at(bytes: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        bytes.get(offset..offset.checked_add(2)?)?.try_into().ok()?,
    ))
}
fn pointer(address: usize) -> Option<usize> {
    word(&read::<8>(address)?, 0)
}
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |hash, value| {
        (hash ^ u64::from(*value)).wrapping_mul(0x100000001b3)
    })
}

#[derive(Debug)]
struct Delegate {
    context: Addr,
    function: Addr,
    function_rva: Option<Addr>,
    context_first_word: Option<Addr>,
}
// Delegate contexts may be stack captures or mutable data, not C++ objects.
// Preserve them in the emitted observation, but fingerprint only code identity.
impl Hash for Delegate {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.function.hash(state);
    }
}
fn delegate(image: Image, address: usize) -> Option<Delegate> {
    let bytes = read::<16>(address)?;
    let context = word(&bytes, 0)?;
    let function = word(&bytes, 8)?;
    Some(Delegate {
        context: Addr(context),
        function: Addr(function),
        function_rva: image.rva(function).map(Addr),
        context_first_word: pointer(context).map(Addr),
    })
}

#[derive(Debug, Hash)]
struct NodeKey {
    address: Addr,
    vtable: Addr,
    vtable_rva: Option<Addr>,
    kind: &'static str,
    enums: Option<[u32; 2]>,
    action_enum: Option<u32>,
    query_mode: Option<u32>,
    filter_mode: Option<u8>,
    event: Option<Addr>,
    event_vtable: Option<Addr>,
    event_type_function: Option<Addr>,
    event_size_function: Option<Addr>,
    event_size: Option<u32>,
    child_count: Option<u16>,
    child_array: Option<Addr>,
}
#[derive(Debug)]
struct Node {
    key: NodeKey,
    // Payload bytes are diagnostic only: changing coordinates/consumed bits do
    // not change the configuration fingerprint or produce per-frame logs.
    event_bytes: Option<[u8; 24]>,
}
#[derive(Debug, Hash)]
struct Priority {
    address: Addr,
    count: Option<u32>,
    array: Option<Addr>,
}
#[derive(Debug)]
struct Snapshot {
    map: Addr,
    map_vtable_rva: Addr,
    dispatch: Option<Delegate>,
    filter: Option<Delegate>,
    routing_key: Option<RoutingKey>,
    priority_count: u16,
    priority_array: Addr,
    priorities: Vec<Priority>,
    nodes: Vec<Node>,
    truncated: bool,
    unreadable: bool,
}
impl Snapshot {
    fn fingerprint(&self) -> u64 {
        let mut hash = DefaultHasher::new();
        self.map.hash(&mut hash);
        self.map_vtable_rva.hash(&mut hash);
        self.dispatch.hash(&mut hash);
        self.filter.hash(&mut hash);
        self.routing_key.hash(&mut hash);
        self.priority_count.hash(&mut hash);
        self.priority_array.hash(&mut hash);
        self.priorities.hash(&mut hash);
        for node in &self.nodes {
            node.key.hash(&mut hash);
        }
        self.truncated.hash(&mut hash);
        self.unreadable.hash(&mut hash);
        hash.finish()
    }
    fn node(&mut self, image: Image, address: usize, depth: usize) {
        if self.nodes.iter().any(|node| node.key.address.0 == address) {
            return;
        }
        if self.nodes.len() >= MAX_NODES || depth > MAX_DEPTH {
            self.truncated = true;
            return;
        }
        let Some(vtable) = pointer(address) else {
            self.unreadable = true;
            return;
        };
        let rva = image.rva(vtable);
        let axis = rva.is_some_and(|value| AXIS_TABLES.contains(&value));
        let composite = rva == Some(COMPOSITE_TABLE);
        let button = rva == Some(BUTTON_TABLE);
        let phase_button = rva == Some(PHASE_BUTTON_TABLE);
        let mut key = NodeKey {
            address: Addr(address),
            vtable: Addr(vtable),
            vtable_rva: rva.map(Addr),
            kind: if axis {
                "axis"
            } else if button {
                "button"
            } else if phase_button {
                "phase_button"
            } else if composite {
                "composite"
            } else {
                "other"
            },
            enums: None,
            action_enum: None,
            query_mode: None,
            filter_mode: None,
            event: None,
            event_vtable: None,
            event_type_function: None,
            event_size_function: None,
            event_size: None,
            child_count: None,
            child_array: None,
        };
        let mut event_bytes = None;
        if axis || composite || button || phase_button {
            if let Some(bytes) = read::<0x38>(address) {
                if axis || button || phase_button {
                    if axis {
                        key.enums =
                            Some([u32_at(&bytes, 0x24).unwrap(), u32_at(&bytes, 0x28).unwrap()]);
                    } else {
                        key.action_enum = u32_at(&bytes, 0x20);
                        key.query_mode = button.then(|| u32_at(&bytes, 0x18).unwrap());
                        key.filter_mode = Some(if button { bytes[0x24] } else { 0 });
                    }
                    let event = word(&bytes, 8).unwrap();
                    key.event = Some(Addr(event));
                    if let Some(vtable) = pointer(event) {
                        key.event_vtable = Some(Addr(vtable));
                        if image
                            .at(image.rva(vtable).unwrap_or(usize::MAX), 16)
                            .is_some()
                        {
                            key.event_type_function =
                                vtable.checked_add(8).and_then(pointer).map(Addr);
                            key.event_size_function = image
                                .rva(vtable)
                                .and_then(|rva| image.at(rva, 0x20))
                                .and_then(|table| pointer(table + 0x18))
                                .map(Addr);
                            if key.event_size_function == image.at(0xa7ef90, 1).map(Addr) {
                                key.event_size = Some(8);
                            }
                        }
                        event_bytes = read::<24>(event);
                    }
                } else {
                    key.child_count = u16_at(&bytes, 0x30);
                    key.child_array = word(&bytes, 0x28).map(Addr);
                }
            } else {
                self.unreadable = true;
            }
        }
        let children = (key.child_count, key.child_array);
        self.nodes.push(Node { key, event_bytes });
        if let (Some(count), Some(array)) = children {
            if usize::from(count) > MAX_NODES {
                self.truncated = true;
                return;
            }
            for index in 0..usize::from(count) {
                let child = array.0.checked_add(index * 8).and_then(pointer);
                match child {
                    Some(0) => {}
                    Some(child) => self.node(image, child, depth + 1),
                    None => self.unreadable = true,
                }
            }
        }
    }
}

fn snapshot(image: Image, map: usize, dispatch: usize, filter: usize) -> Option<Snapshot> {
    let bytes = read::<0x98>(map)?;
    let vtable = word(&bytes, 0)?;
    let vtable_rva = image.rva(vtable)?;
    if !TABLES.iter().any(|(table, _)| *table == vtable_rva) {
        return None;
    }
    let count = u16_at(&bytes, 0x90)?;
    let array = word(&bytes, 0x88)?;
    let mut result = Snapshot {
        map: Addr(map),
        map_vtable_rva: Addr(vtable_rva),
        dispatch: delegate(image, dispatch),
        filter: delegate(image, filter),
        routing_key: None,
        priority_count: count,
        priority_array: Addr(array),
        priorities: Vec::new(),
        nodes: Vec::new(),
        truncated: false,
        unreadable: false,
    };
    result.routing_key = routing_key(image, result.dispatch.as_ref());
    if usize::from(count) > MAX_PRIORITY {
        result.truncated = true;
        return Some(result);
    }
    for index in 0..usize::from(count) {
        let Some(address) = array.checked_add(index * 8).and_then(pointer) else {
            result.unreadable = true;
            continue;
        };
        if address == 0 {
            continue;
        }
        let Some(bytes) = read::<16>(address) else {
            result.unreadable = true;
            continue;
        };
        let count = u32_at(&bytes, 4)?;
        let array = word(&bytes, 8)?;
        result.priorities.push(Priority {
            address: Addr(address),
            count: Some(count),
            array: Some(Addr(array)),
        });
        if count as usize > MAX_NODES {
            result.truncated = true;
            continue;
        }
        for index in 0..count as usize {
            let processor = array.checked_add(index * 16).and_then(pointer);
            match processor {
                Some(0) => {}
                Some(processor) => result.node(image, processor, 0),
                None => result.unreadable = true,
            }
        }
    }
    Some(result)
}

// Only stable native routing identities participate in the memo key. Stack
// wrapper addresses and mutable raw headers do not. A map reused by a new menu,
// or a previously empty delegate that becomes valid, earns a fresh snapshot.
#[derive(Debug, Hash, PartialEq, Eq)]
struct RoutingKey {
    owner: Addr,
    final_context: Addr,
    final_function: Addr,
    stack_array: Option<Addr>,
    stack_count: Option<u16>,
    top: Option<Addr>,
    top_vtable: Option<Addr>,
}
fn routing_key(image: Image, dispatch: Option<&Delegate>) -> Option<RoutingKey> {
    let dispatch = dispatch?;
    if dispatch.function_rva != Some(Addr(0x2a534a0)) {
        return None;
    }
    let owner = pointer(dispatch.context.0)?;
    let bytes = owner.checked_add(0xa8).and_then(read::<16>)?;
    let final_context = word(&bytes, 0)?;
    let final_function = word(&bytes, 8)?;
    let mut key = RoutingKey {
        owner: Addr(owner),
        final_context: Addr(final_context),
        final_function: Addr(final_function),
        stack_array: None,
        stack_count: None,
        top: None,
        top_vtable: None,
    };
    if image.rva(final_function) == Some(0x2a53c00) {
        if let Some(bytes) = read::<0x18>(final_context) {
            let array = word(&bytes, 8).unwrap();
            let count = u16_at(&bytes, 0x10).unwrap();
            key.stack_array = Some(Addr(array));
            key.stack_count = Some(count);
            key.top = stack_top_address(array, count).and_then(pointer).map(Addr);
            key.top_vtable = key.top.and_then(|address| pointer(address.0)).map(Addr);
        }
    }
    Some(key)
}

// These details are captured only for a configuration snapshot that will be
// emitted, on the same native call stack as the original map invocation. They
// never participate in the fingerprint, and no guest pointer is retained.
const MAX_STACK: usize = 64;
const NEIGHBOR_OFFSETS: [usize; 16] = [
    0x30, 0x58, 0x68, 0x8, 0x10, 0x18, 0x20, 0x28, 0x38, 0x40, 0x48, 0x50, 0x70, 0x78, 0x80, 0x88,
];
const NAVIGATION_TABLE: usize = 0x6314eb0;
const ROOT_VIEW_TABLE: usize = 0x6310bd0;
const MAX_VIEW_PARENTS: usize = 16;
const MAX_RAW_SECOND_HOP: usize = 16;
const MAX_SECOND_HOP_POINTER_READS: usize = 64;

struct HexBytes(Vec<u8>);
impl fmt::Debug for HexBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("\"")?;
        for byte in &self.0 {
            write!(f, "{byte:02x}")?;
        }
        f.write_str("\"")
    }
}
#[derive(Debug)]
struct Header {
    address: Addr,
    first_word: Addr,
    first_word_rva: Option<Addr>,
    virtual_20: Option<Addr>,
    virtual_20_rva: Option<Addr>,
    bytes: HexBytes,
}
fn header<const N: usize>(image: Image, address: usize) -> Option<Header> {
    let bytes = read::<N>(address)?;
    let first_word = word(&bytes, 0)?;
    // An in-image first word is only a candidate vtable. No method is invoked.
    let virtual_20 = image
        .rva(first_word)
        .and_then(|rva| image.at(rva, 0x28))
        .and_then(|table| pointer(table + 0x20));
    Some(Header {
        address: Addr(address),
        first_word: Addr(first_word),
        first_word_rva: image.rva(first_word).map(Addr),
        virtual_20: virtual_20.map(Addr),
        virtual_20_rva: virtual_20.and_then(|value| image.rva(value)).map(Addr),
        bytes: HexBytes(bytes.to_vec()),
    })
}
fn plausible_neighbor(image: Image, address: usize) -> bool {
    address >= 0x10000
        && address < 0x0000_8000_0000_0000
        && address & 7 == 0
        && image.rva(address).is_none()
}
fn stack_top_address(array: usize, count: u16) -> Option<usize> {
    let count = usize::from(count);
    if count == 0 || count > MAX_STACK {
        return None;
    }
    array.checked_add((count - 1).checked_mul(8)?)
}
#[derive(Debug)]
struct Neighbor {
    offset: Addr,
    address: Addr,
    header: Option<Header>,
}
#[derive(Debug)]
struct RawSecondHop {
    neighbor_offset: Addr,
    pointer_offset: Addr,
    header: Header,
}
fn raw_second_hop(image: Image, neighbors: &[Neighbor]) -> Vec<RawSecondHop> {
    let mut result: Vec<RawSecondHop> = Vec::new();
    let mut attempts = 0;
    for neighbor in neighbors {
        let Some(captured) = neighbor.header.as_ref() else {
            continue;
        };
        // An immediate neighbor whose first word is outside the guest image
        // may be an array or other data. Preserve evidence, not a type claim.
        if captured.first_word_rva.is_some() {
            continue;
        }
        for offset in (0..captured.bytes.0.len()).step_by(8) {
            if result.len() >= MAX_RAW_SECOND_HOP || attempts >= MAX_SECOND_HOP_POINTER_READS {
                return result;
            }
            let Some(address) = word(&captured.bytes.0, offset) else {
                continue;
            };
            if !plausible_neighbor(image, address)
                || neighbors.iter().any(|value| value.address.0 == address)
                || result.iter().any(|value| value.header.address.0 == address)
            {
                continue;
            }
            attempts += 1;
            if pointer(address)
                .and_then(|first| image.rva(first))
                .is_none()
            {
                continue;
            }
            if let Some(header) = header::<0x200>(image, address) {
                result.push(RawSecondHop {
                    neighbor_offset: neighbor.offset,
                    pointer_offset: Addr(offset),
                    header,
                });
            }
        }
    }
    result
}
#[derive(Debug)]
struct ViewLink {
    header: Header,
    parent: Addr,
    stable: bool,
}
#[derive(Debug)]
struct TypedViewChain {
    owner: Option<Header>,
    view: Addr,
    links: Vec<ViewLink>,
    registry: Option<Addr>,
    viewport: Option<Addr>,
    stopped: &'static str,
}
fn typed_view_chain(image: Image, top: &Header) -> Option<TypedViewChain> {
    // This is the only case in which +30 is interpreted as a controller owner.
    if top.first_word_rva != Some(Addr(NAVIGATION_TABLE)) {
        return None;
    }
    let owner_address = word(&top.bytes.0, 0x30)?;
    let owner = header::<0x80>(image, owner_address);
    let view = owner
        .as_ref()
        .and_then(|value| word(&value.bytes.0, 0x10))?;
    let mut result = TypedViewChain {
        owner,
        view: Addr(view),
        links: Vec::new(),
        registry: None,
        viewport: None,
        stopped: "parent bound",
    };
    let mut current = view;
    for _ in 0..MAX_VIEW_PARENTS {
        if result
            .links
            .iter()
            .any(|value| value.header.address.0 == current)
        {
            result.stopped = "cycle";
            break;
        }
        let Some(value) = header::<0x208>(image, current) else {
            result.stopped = "unreadable";
            break;
        };
        let Some(parent) = word(&value.bytes.0, 0x70) else {
            break;
        };
        let stable = pointer(current) == Some(value.first_word.0)
            && current.checked_add(0x70).and_then(pointer) == Some(parent);
        let is_root = value.first_word_rva == Some(Addr(ROOT_VIEW_TABLE));
        if stable
            && is_root
            && parent == 0
            && image.at(ROOT_VIEW_TABLE + 0x1b0, 8).and_then(pointer) == image.at(0x76bfb0, 1)
        {
            result.registry = word(&value.bytes.0, 0x1e8).map(Addr);
            result.viewport = word(&value.bytes.0, 0x1f0).map(Addr);
            result.stopped = "verified root";
        }
        result.links.push(ViewLink {
            header: value,
            parent: Addr(parent),
            stable,
        });
        if !stable {
            result.stopped = "changed during copy";
            break;
        }
        if parent == 0 {
            if !is_root {
                result.stopped = "other root";
            }
            break;
        }
        current = parent;
    }
    Some(result)
}
#[derive(Debug)]
struct RoutingDetail {
    wrapper_context: Addr,
    owner: Option<Header>,
    final_context: Option<Addr>,
    final_function: Option<Addr>,
    final_function_rva: Option<Addr>,
    final_header: Option<Header>,
    stack_array: Option<Addr>,
    stack_count: Option<u16>,
    top: Option<Header>,
    neighbors: Vec<Neighbor>,
    raw_second_hop: Vec<RawSecondHop>,
    // Raw two-hop evidence only. It is NOT typed as a view unless the separate
    // typed chain proves the navigation-controller vtable.
    raw_30_then_10: Option<Header>,
    typed_view: Option<TypedViewChain>,
    owner_stable: bool,
    stack_stable: bool,
    key_stable: bool,
}
fn routing_detail(
    image: Image,
    dispatch: Option<&Delegate>,
    expected: Option<&RoutingKey>,
) -> Option<RoutingDetail> {
    let dispatch = dispatch?;
    if dispatch.function_rva != Some(Addr(0x2a534a0)) {
        return None;
    }
    let owner_address = pointer(dispatch.context.0)?;
    let owner = header::<0xc0>(image, owner_address)?;
    let final_context = word(&owner.bytes.0, 0xa8)?;
    let final_function = word(&owner.bytes.0, 0xb0)?;
    let mut result = RoutingDetail {
        wrapper_context: dispatch.context,
        owner: Some(owner),
        final_context: Some(Addr(final_context)),
        final_function: Some(Addr(final_function)),
        final_function_rva: image.rva(final_function).map(Addr),
        final_header: None,
        stack_array: None,
        stack_count: None,
        top: None,
        neighbors: Vec::new(),
        raw_second_hop: Vec::new(),
        raw_30_then_10: None,
        typed_view: None,
        owner_stable: false,
        stack_stable: false,
        key_stable: false,
    };
    if image.rva(final_function) == Some(0x2a53c00) {
        result.final_header = header::<0x200>(image, final_context);
        if let Some(bytes) = result.final_header.as_ref().map(|value| &value.bytes.0) {
            let array = word(bytes, 8).unwrap();
            let count = u16_at(bytes, 0x10).unwrap();
            result.stack_array = Some(Addr(array));
            result.stack_count = Some(count);
            if let Some(slot) = stack_top_address(array, count) {
                if let Some(top_address) = pointer(slot) {
                    result.top = header::<0x200>(image, top_address);
                    if let Some(top) = result.top.as_ref() {
                        for offset in NEIGHBOR_OFFSETS {
                            let Some(address) = word(&top.bytes.0, offset) else {
                                continue;
                            };
                            if !plausible_neighbor(image, address)
                                || address == top_address
                                || result
                                    .neighbors
                                    .iter()
                                    .any(|value| value.address.0 == address)
                            {
                                continue;
                            }
                            let captured = header::<0x80>(image, address);
                            if offset == 0x30 {
                                result.raw_30_then_10 = captured
                                    .as_ref()
                                    .and_then(|value| word(&value.bytes.0, 0x10))
                                    .filter(|address| plausible_neighbor(image, *address))
                                    .and_then(|address| header::<0x208>(image, address));
                            }
                            result.neighbors.push(Neighbor {
                                offset: Addr(offset),
                                address: Addr(address),
                                header: captured,
                            });
                        }
                        result.raw_second_hop = raw_second_hop(image, &result.neighbors);
                        result.typed_view = typed_view_chain(image, top);
                        result.stack_stable = pointer(slot) == Some(top_address)
                            && pointer(top_address) == Some(top.first_word.0)
                            && top.virtual_20
                                == top
                                    .first_word
                                    .0
                                    .checked_add(0x20)
                                    .and_then(pointer)
                                    .map(Addr)
                            && final_context.checked_add(8).and_then(pointer) == Some(array)
                            && final_context
                                .checked_add(0x10)
                                .and_then(read::<2>)
                                .and_then(|bytes| u16_at(&bytes, 0))
                                == Some(count);
                    }
                }
            }
        }
    }
    result.owner_stable = pointer(dispatch.context.0) == Some(owner_address)
        && owner_address.checked_add(0xa8).and_then(pointer) == Some(final_context)
        && owner_address.checked_add(0xb0).and_then(pointer) == Some(final_function);
    result.key_stable = routing_key(image, Some(dispatch)).as_ref() == expected;
    Some(result)
}

struct Memo {
    entries: Vec<(usize, u64)>,
    emitted: usize,
}
impl Memo {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            emitted: 0,
        }
    }
    fn record(&mut self, identity: usize, fingerprint: u64) -> bool {
        if self.emitted >= MAX_SNAPSHOTS {
            return false;
        }
        if let Some(position) = self.entries.iter().position(|(key, _)| *key == identity) {
            let old = self.entries.remove(position);
            self.entries.push((identity, fingerprint));
            if old.1 == fingerprint {
                return false;
            }
        } else {
            if self.entries.len() == MAX_IDENTITIES {
                self.entries.remove(0);
            }
            self.entries.push((identity, fingerprint));
        }
        self.emitted += 1;
        true
    }
}
fn observe(image: Image, map: usize, dispatch: usize, filter: usize) {
    if MEMO
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .emitted
        >= MAX_SNAPSHOTS
    {
        return;
    }
    let Some(snapshot) = snapshot(image, map, dispatch, filter) else {
        return;
    };
    let fingerprint = snapshot.fingerprint();
    let emit = {
        let mut memo = MEMO.lock().unwrap_or_else(|error| error.into_inner());
        memo.record(map, fingerprint)
    };
    if emit {
        let routing = routing_detail(
            image,
            snapshot.dispatch.as_ref(),
            snapshot.routing_key.as_ref(),
        );
        tracing::info!(
            thread = unsafe { GetCurrentThreadId() },
            fingerprint = format_args!("{fingerprint:016x}"),
            ?snapshot,
            ?routing,
            "native frontend passive input map"
        );
    }
}

unsafe fn forward(original: usize, map: usize, dispatch: usize, filter: usize) -> u8 {
    let Some(image) = IMAGE.get().copied() else {
        // The installer publishes IMAGE before touching any slot.
        return 0;
    };
    if ENABLED.load(Ordering::Acquire) {
        let saved_error = unsafe { GetLastError() };
        let _ = catch_unwind(AssertUnwindSafe(|| observe(image, map, dispatch, filter)));
        unsafe { SetLastError(saved_error) };
    }
    let function: Dispatch = unsafe { std::mem::transmute(image.base + original) };
    let result = unsafe { function(map, dispatch, filter) };
    if FRONTEND_ENABLED.load(Ordering::Acquire) {
        let saved_error = unsafe { GetLastError() };
        let accepted = catch_unwind(AssertUnwindSafe(|| unsafe {
            bridge::process(map, dispatch, filter)
        }))
        .unwrap_or(false);
        unsafe { SetLastError(saved_error) };
        if accepted {
            return 1;
        }
    }
    result
}
unsafe extern "win64" fn base_dispatch(map: usize, dispatch: usize, filter: usize) -> u8 {
    unsafe { forward(0x2254520, map, dispatch, filter) }
}
unsafe extern "win64" fn map_dispatch(map: usize, dispatch: usize, filter: usize) -> u8 {
    unsafe { forward(0x2255f90, map, dispatch, filter) }
}

fn protect(address: usize, protection: u32) -> Option<u32> {
    let mut previous = 0;
    let ok = unsafe { VirtualProtect(address as *mut c_void, 0x1000, protection, &mut previous) };
    (ok != 0).then_some(previous)
}

/// Install only before guest threads start. The mapped image must outlive hooks.
///
/// Returns false without modifying anything unless an explicit frontend or
/// diagnostic switch is enabled. A failed rollback leaves only dormant forwarding hooks, with IMAGE
/// retained permanently. Any protection restoration failure is reported.
pub unsafe fn install(base: usize, size: usize) -> Result<bool, &'static str> {
    let probe = std::env::var("SCARLETT_PC_UI_NATIVE_PROBE")
        .is_ok_and(|value| value.eq_ignore_ascii_case("on"));
    let frontend = std::env::var("SCARLETT_PC_UI_NATIVE")
        .or_else(|_| std::env::var("VICTORY_PC_UI_NATIVE"))
        .is_ok_and(|value| value.eq_ignore_ascii_case("on"));
    if !probe && !frontend {
        return Ok(false);
    }
    if base & 0xfff != 0 {
        return Err("native frontend probe image base is not page aligned");
    }
    let image = Image { base, size };
    if IMAGE.get().is_some() {
        return Err("native frontend probe installation already attempted");
    }
    for (rva, length, expected) in CODE {
        let address = image.at(rva, length).ok_or("probe code outside image")?;
        let mut bytes = vec![0u8; length];
        let mut count = 0;
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                address as *const c_void,
                bytes.as_mut_ptr().cast(),
                length,
                &mut count,
            )
        };
        if ok == 0 || count != length || fnv(&bytes) != expected {
            return Err("native frontend probe function signature mismatch");
        }
    }
    for (table, original) in TABLES {
        let slot = image
            .at(table + SLOT_OFFSET, 8)
            .ok_or("probe slot outside image")?;
        if pointer(slot) != image.at(original, 1) {
            return Err("native frontend probe vtable mismatch");
        }
    }
    let mut pages = [0; 2];
    for (index, rva) in PAGES.iter().copied().enumerate() {
        pages[index] = image.at(rva, 0x1000).ok_or("probe page outside image")?;
    }
    if frontend {
        bridge::configure(base, size)?;
    }
    IMAGE.set(image).map_err(|_| "probe install race")?;
    let mut old = [0; 2];
    for index in 0..pages.len() {
        let Some(previous) = protect(pages[index], PAGE_READWRITE) else {
            let mut restored = true;
            for done in 0..index {
                restored &= protect(pages[done], old[done]).is_some();
            }
            return Err(if restored {
                "native frontend probe could not make vtable pages writable"
            } else {
                "native frontend probe page preparation AND restoration failed"
            });
        };
        old[index] = previous;
    }
    for (table, original) in TABLES {
        let hook = if original == 0x2254520 {
            base_dispatch as *const () as usize
        } else {
            map_dispatch as *const () as usize
        };
        unsafe { ((base + table + SLOT_OFFSET) as *mut usize).write_volatile(hook) };
    }
    let restored: [bool; 2] =
        std::array::from_fn(|index| protect(pages[index], old[index]).is_some());
    if restored.iter().all(|value| *value) {
        ENABLED.store(probe, Ordering::Release);
        FRONTEND_ENABLED.store(frontend, Ordering::Release);
        tracing::info!(probe, frontend, "native PC frontend hooks installed");
        return Ok(true);
    }
    // No guest threads are running. Try to restore all original slots. Pages
    // that cannot be made writable keep safe, disabled forwarding hooks.
    let writable: [bool; 2] =
        std::array::from_fn(|index| protect(pages[index], PAGE_READWRITE).is_some());
    let mut rolled_back = true;
    for (table, original) in TABLES {
        let slot_rva = table + SLOT_OFFSET;
        let page = PAGES
            .iter()
            .position(|rva| *rva == slot_rva & !0xfff)
            .unwrap();
        if writable[page] {
            unsafe { ((base + slot_rva) as *mut usize).write_volatile(base + original) };
        } else {
            rolled_back = false;
        }
    }
    let restored: [bool; 2] =
        std::array::from_fn(|index| protect(pages[index], old[index]).is_some());
    Err(if restored.iter().all(|value| *value) && rolled_back {
        "native frontend probe protection failed; original vtables restored"
    } else {
        "native frontend probe rollback/protection restoration incomplete; dormant forwarding may remain"
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_frames_leave_room_for_pause_configuration_changes() {
        let mut memo = Memo::new();
        assert!(memo.record(1, 10));
        for _ in 0..10_000 {
            assert!(!memo.record(1, 10));
        }
        assert!(memo.record(1, 11));
        assert!(memo.record(2, 20));
        assert_eq!(memo.emitted, 3);
    }

    #[test]
    fn identity_cache_and_total_diagnostics_are_bounded() {
        let mut memo = Memo::new();
        for index in 0..MAX_SNAPSHOTS {
            assert!(memo.record(index, index as u64));
        }
        assert_eq!(memo.entries.len(), MAX_IDENTITIES);
        assert!(!memo.record(999, 999));
        assert!(!memo.record(MAX_SNAPSHOTS - 1, u64::MAX));
    }

    #[test]
    fn temporary_delegate_context_does_not_consume_configuration_budget() {
        fn fingerprint(value: &Delegate) -> u64 {
            let mut hash = DefaultHasher::new();
            value.hash(&mut hash);
            hash.finish()
        }
        let first = Delegate {
            context: Addr(0x10000),
            function: Addr(0x20000),
            function_rva: Some(Addr(0x100)),
            context_first_word: Some(Addr(7)),
        };
        let moved = Delegate {
            context: Addr(0x11000),
            function: Addr(0x20000),
            function_rva: Some(Addr(0x100)),
            context_first_word: Some(Addr(9)),
        };
        let other_code = Delegate {
            context: Addr(0x11000),
            function: Addr(0x30000),
            function_rva: Some(Addr(0x200)),
            context_first_word: Some(Addr(9)),
        };
        assert_eq!(fingerprint(&first), fingerprint(&moved));
        assert_ne!(fingerprint(&first), fingerprint(&other_code));
    }

    #[test]
    fn table_bases_derive_exact_verified_slots_and_two_distinct_pages() {
        let slots = TABLES.map(|(table, _)| table + SLOT_OFFSET);
        assert_eq!(slots, [0x6196020, 0x61960d0, 0x6195f70]);
        for slot in slots {
            assert!(PAGES.contains(&(slot & !0xfff)));
        }
        let image = Image {
            base: usize::MAX - 10,
            size: 100,
        };
        assert_eq!(image.at(20, 8), None);
        assert_eq!(
            Image {
                base: 100,
                size: 10
            }
            .at(8, 8),
            None
        );
    }

    #[test]
    fn stack_capture_bounds_and_unknown_pointer_evidence_are_conservative() {
        assert_eq!(stack_top_address(0x10000, 0), None);
        assert_eq!(stack_top_address(0x10000, 1), Some(0x10000));
        assert_eq!(stack_top_address(0x10000, 64), Some(0x101f8));
        assert_eq!(stack_top_address(0x10000, 65), None);
        assert_eq!(stack_top_address(usize::MAX - 3, 2), None);
        let image = Image {
            base: 0x100000,
            size: 0x20000,
        };
        assert!(!plausible_neighbor(image, 0));
        assert!(!plausible_neighbor(image, 0x100003));
        assert!(!plausible_neighbor(image, 0x110000));
        assert!(!plausible_neighbor(image, 0x8000_0000_0000));
        assert!(plausible_neighbor(image, 0x50000));
        let top = Header {
            address: Addr(0x50000),
            first_word: Addr(image.base + 0x100),
            first_word_rva: Some(Addr(0x100)),
            virtual_20: None,
            virtual_20_rva: None,
            bytes: HexBytes(vec![0; 0x200]),
        };
        assert!(typed_view_chain(image, &top).is_none());
        assert_eq!(NEIGHBOR_OFFSETS.len(), 16);
    }

    #[test]
    fn reused_map_route_identity_changes_get_a_new_snapshot() {
        fn hash(key: &RoutingKey) -> u64 {
            let mut value = DefaultHasher::new();
            key.hash(&mut value);
            value.finish()
        }
        let mut key = RoutingKey {
            owner: Addr(1),
            final_context: Addr(0),
            final_function: Addr(0),
            stack_array: None,
            stack_count: None,
            top: None,
            top_vtable: None,
        };
        let mut memo = Memo::new();
        assert!(memo.record(7, hash(&key)));
        assert!(!memo.record(7, hash(&key)));
        key.final_context = Addr(2);
        key.final_function = Addr(3);
        key.top = Some(Addr(4));
        key.top_vtable = Some(Addr(5));
        assert!(memo.record(7, hash(&key)));
        assert!(!memo.record(7, hash(&key)));
        key.top = Some(Addr(6));
        assert!(memo.record(7, hash(&key)));
        assert_eq!(memo.emitted, 3);
    }
}
