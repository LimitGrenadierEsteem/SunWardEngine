//! Version-guarded native keyboard/mouse device bridge for Xbox v1.0.2.1.
//!
//! The title's native device already accepts mouse and cursor control families,
//! but this console implementation returns literal zero for their state.
//! Unlike a GFx movie hook, this path lets native input consumers select their
//! own targets. It does not assume that pause menus are Scaleform movies.
//!
//! Enable only with SCARLETT_PC_NATIVE_INPUT=probe or on. Probe forwards both
//! original methods and records bounded query stacks; it never owns input.
//! The on mode currently supplies only proven normalized cursor coordinates,
//! cursor accept/valid, and mouse buttons. Raw MOUSE_X/Y and wheel magnitudes
//! remain original until their units and native consumption are verified.

use super::pc::PointerSnapshot;
#[path = "native_input_activity_notify.rs"]
mod activity;
#[path = "native_cursor_bindings.rs"]
mod cursor_bindings;
#[path = "native_input_subscription.rs"]
mod subscription;
#[path = "native_input_test.rs"]
mod test_input;

const CURSOR_X: u32 = 0x2000;
const CURSOR_Y: u32 = 0x2001;
const CURSOR_ACCEPT: u32 = 0x2002;
const CURSOR_VALID: u32 = 0x2003;
const MOUSE_LEFT: u32 = 0x1000;
const CODES: [u32; 7] = [
    CURSOR_X,
    CURSOR_Y,
    CURSOR_VALID,
    MOUSE_LEFT,
    0x1001,
    0x1002,
    CURSOR_ACCEPT,
];
const CONTROL_COUNT: usize = CODES.len();
const MAX_HISTORY: usize = 64;
const BUTTON_MASK: u32 = 0x1f;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Frame {
    values: [f32; CONTROL_COUNT],
    edges: [u32; CONTROL_COUNT],
    window: usize,
    focus_epoch: u64,
    capture_epoch: u64,
    generation: u64,
    synthetic: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct FrontendPointer {
    pub window: usize,
    pub focus_epoch: u64,
    pub capture_epoch: u64,
    pub generation: u64,
    pub x: f32,
    pub y: f32,
    pub left_down: bool,
    pub left_pressed: bool,
}

impl Frame {
    fn control(&self, code: u32) -> Option<(f32, u32)> {
        CODES
            .iter()
            .position(|v| *v == code)
            .map(|i| (self.values[i], self.edges[i]))
    }

    fn neutral(mut self) -> Self {
        self.edges = [0; CONTROL_COUNT];
        // Retain the last coordinates for releases; CURSOR_VALID is zero.
        for i in 2..CONTROL_COUNT {
            if self.values[i] != 0.0 && is_button(i) {
                self.edges[i] = 8;
            }
            self.values[i] = 0.0;
        }
        self
    }
}

fn is_button(index: usize) -> bool {
    index >= 3
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Change {
    index: usize,
    previous: f32,
    value: f32,
    flags: u32,
}

#[derive(Clone, Debug)]
struct Step {
    frame: Frame,
    changes: Vec<Change>,
}

#[derive(Clone, Copy, Debug)]
struct Pending {
    pointer: PointerSnapshot,
    edge: bool,
}

#[derive(Clone, Copy, Debug)]
struct Gate {
    mask: u32,
    wanted: u32,
    observed: u32,
    since_ms: u64,
    generation: u64,
}

#[derive(Default)]
struct NativeState {
    frame: Frame,
    last: Option<PointerSnapshot>,
    applied: Option<PointerSnapshot>,
    pending: std::collections::VecDeque<Pending>,
    gate: Option<Gate>,
    armed: bool,
}

#[derive(Default)]
struct Plan {
    steps: Vec<Step>,
    rebased: bool,
    overflow: bool,
    timed_out: bool,
}

fn valid_pointer(p: PointerSnapshot) -> bool {
    p.window != 0
        && p.width != 0
        && p.height != 0
        && p.x.is_finite()
        && p.y.is_finite()
        && (0.0..1.0).contains(&p.x)
        && (0.0..1.0).contains(&p.y)
}

fn same_surface(a: PointerSnapshot, b: PointerSnapshot) -> bool {
    a.epoch == b.epoch && a.window == b.window && a.width == b.width && a.height == b.height
}

impl NativeState {
    fn push_frame(&mut self, plan: &mut Plan, mut next: Frame) {
        let mut changes = Vec::new();
        for i in 0..CONTROL_COUNT {
            let previous = self.frame.values[i];
            let value = next.values[i];
            if previous == value {
                continue;
            }
            let edge = if is_button(i) {
                if value != 0.0 { 4 } else { 8 }
            } else {
                0
            };
            next.edges[i] |= edge;
            changes.push(Change {
                index: i,
                previous,
                value,
                flags: 3 | edge,
            });
        }
        if !changes.is_empty() {
            next.generation = self.frame.generation.wrapping_add(1);
        }
        self.frame = next;
        if !changes.is_empty() {
            plan.steps.push(Step {
                frame: next,
                changes,
            });
        }
    }

    fn reset(&mut self, plan: &mut Plan, focus_epoch: u64, capture_epoch: u64) {
        let mut next = self.frame.neutral();
        next.focus_epoch = focus_epoch;
        next.capture_epoch = capture_epoch;
        self.push_frame(plan, next);
        self.last = None;
        self.applied = None;
        self.pending.clear();
        self.gate = None;
        self.armed = false;
    }

    fn baseline(&mut self, plan: &mut Plan, pointer: PointerSnapshot) {
        let mut next = self.frame;
        next.window = pointer.window;
        next.focus_epoch = pointer.epoch;
        next.values[0] = pointer.x;
        next.values[1] = pointer.y;
        next.values[2] = 1.0;
        self.armed = pointer.buttons & BUTTON_MASK == 0;
        self.push_frame(plan, next);
        self.last = Some(pointer);
        self.applied = Some(pointer);
        self.pending.clear();
        self.gate = None;
        plan.rebased = true;
    }

    fn observe(&mut self, code: u32, value: f32, generation: u64) {
        let bit = match code {
            MOUSE_LEFT | CURSOR_ACCEPT => 1,
            0x1001 => 2,
            0x1002 => 4,
            _ => return,
        };
        if let Some(gate) = &mut self.gate {
            if gate.generation == generation
                && gate.mask & bit != 0
                && (value != 0.0) == (gate.wanted & bit != 0)
            {
                gate.observed |= bit;
            }
        }
    }

    fn accept(&mut self, plan: &mut Plan, pointer: PointerSnapshot, now_ms: u64) -> bool {
        self.armed |= pointer.buttons & BUTTON_MASK == 0;
        let buttons = if self.armed { pointer.buttons & 7 } else { 0 };
        let before = (0..3).fold(0, |bits, bit| {
            bits | if self.frame.values[3 + bit] != 0.0 {
                1 << bit
            } else {
                0
            }
        });
        let mut next = self.frame;
        next.values[0] = pointer.x;
        next.values[1] = pointer.y;
        next.values[2] = 1.0;
        for bit in 0..3 {
            next.values[3 + bit] = if buttons & (1 << bit) != 0 { 1.0 } else { 0.0 };
        }
        next.values[6] = next.values[3];
        self.push_frame(plan, next);
        self.applied = Some(pointer);
        let mask = before ^ buttons;
        if mask != 0 {
            self.gate = Some(Gate {
                mask,
                wanted: buttons & mask,
                observed: 0,
                since_ms: now_ms,
                generation: self.frame.generation,
            });
            return true;
        }
        false
    }

    fn plan(
        &mut self,
        pointer: Option<PointerSnapshot>,
        history: &[PointerSnapshot],
        focus_epoch: u64,
        capture_epoch: u64,
        stale: bool,
        now_ms: u64,
    ) -> Plan {
        let mut plan = Plan::default();
        if self.gate.is_none() {
            self.frame.edges = [0; CONTROL_COUNT];
        }
        let pointer = pointer.filter(|p| valid_pointer(*p) && p.epoch == focus_epoch);
        let reset = stale
            || self.frame.focus_epoch != focus_epoch
            || self.frame.capture_epoch != capture_epoch;
        if reset {
            self.reset(&mut plan, focus_epoch, capture_epoch);
        }
        let Some(pointer) = pointer else {
            if !reset {
                self.reset(&mut plan, focus_epoch, capture_epoch);
            }
            return plan;
        };
        let Some(last) = self.last else {
            self.baseline(&mut plan, pointer);
            return plan;
        };
        if !same_surface(last, pointer) || pointer.sequence < last.sequence {
            self.reset(&mut plan, focus_epoch, capture_epoch);
            self.baseline(&mut plan, pointer);
            return plan;
        }
        let events: Vec<_> = history
            .iter()
            .copied()
            .filter(|p| p.sequence > last.sequence && p.sequence <= pointer.sequence)
            .collect();
        let invalid = events.iter().enumerate().any(|(i, p)| {
            !valid_pointer(*p)
                || !same_surface(*p, pointer)
                || p.sequence != last.sequence + 1 + i as u64
        }) || (pointer.sequence > last.sequence
            && events.last().is_none_or(|p| p.sequence != pointer.sequence));
        if invalid || events.len() > 256 {
            self.reset(&mut plan, focus_epoch, capture_epoch);
            self.baseline(&mut plan, pointer);
            plan.overflow = true;
            return plan;
        }
        let mut prior_buttons = last.buttons;
        for event in events {
            let edge = event.buttons & 7 != prior_buttons & 7;
            if !edge && self.pending.back().is_some_and(|p| !p.edge) {
                self.pending.back_mut().unwrap().pointer = event;
            } else {
                self.pending.push_back(Pending {
                    pointer: event,
                    edge,
                });
            }
            prior_buttons = event.buttons;
            self.last = Some(event);
        }
        // Bound edges after coalescing the full 256-entry host ring. A slow
        // render frame with many motion messages must not lose its one click.
        if self.pending.len() > MAX_HISTORY {
            self.reset(&mut plan, focus_epoch, capture_epoch);
            self.baseline(&mut plan, pointer);
            plan.overflow = true;
            return plan;
        }
        if let Some(gate) = self.gate {
            if gate.observed & gate.mask != gate.mask {
                if now_ms.saturating_sub(gate.since_ms) < 1000 {
                    return plan;
                }
                self.reset(&mut plan, focus_epoch, capture_epoch);
                self.baseline(&mut plan, pointer);
                plan.timed_out = true;
                return plan;
            }
            self.gate = None;
        }
        self.frame.edges = [0; CONTROL_COUNT];
        // Each down and up remains observable until a current native query
        // consumes that phase. A click cannot collapse to value0/flags12.
        while let Some(pending) = self.pending.pop_front() {
            if self.accept(&mut plan, pending.pointer, now_ms) {
                break;
            }
        }
        plan
    }
}

/// A loader TLS rewrite is allowed only at a known instruction boundary and
/// only when the destination is the exact register thunk table emitted by
/// scarlett-loader/src/tls.rs. Everything else retains its whole-function hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LoaderTlsIdentity {
    table: usize,
    displacement: u32,
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    })
}

fn tls_load(register: u8) -> [u8; 9] {
    [
        0x65,
        0x48 | (register >> 3) << 2,
        0x8b,
        (register & 7) << 3 | 4,
        0x25,
        0x58,
        0,
        0,
        0,
    ]
}

fn loader_tls_table(displacement: u32) -> Vec<u8> {
    let mut table = vec![0; 16 * 32];
    for register in 0..16u8 {
        let (high, low) = (register >> 3, register & 7);
        let mut code = tls_load(register).to_vec();
        code.extend([0x48 | high << 2 | high, 0x8d, 0x80 | low << 3 | low]);
        if low == 4 {
            code.push(0x24);
        }
        code.extend(displacement.to_le_bytes());
        code.push(0xc3);
        let start = usize::from(register) * 32;
        table[start..start + code.len()].copy_from_slice(&code);
    }
    table
}

fn guarded_code_hash(
    image_base: usize,
    image_size: usize,
    rva: usize,
    bytes: &[u8],
    sites: &[(usize, u8)],
    identity: &mut Option<LoaderTlsIdentity>,
    mut read: impl FnMut(usize, usize) -> Option<Vec<u8>>,
) -> Option<u64> {
    let image_end = image_base.checked_add(image_size)?;
    let at = image_base.checked_add(rva)?;
    if at.checked_add(bytes.len())? > image_end {
        return None;
    }
    let mut normalized = bytes.to_vec();
    for &(offset, register) in sites {
        if register >= 16 || register == 4 {
            return None;
        }
        let end = offset.checked_add(9)?;
        let instruction = bytes.get(offset..end)?;
        let original = tls_load(register);
        if instruction == original {
            continue;
        }
        if instruction[0] != 0xe8 || instruction[5..] != [0x0f, 0x1f, 0x40, 0] {
            return None;
        }
        let displacement = i32::from_le_bytes(instruction[1..5].try_into().ok()?);
        let target = at
            .checked_add(offset)?
            .checked_add(5)?
            .checked_add_signed(displacement as isize)?;
        let table = target.checked_sub(usize::from(register) * 32)?;
        // The loader allocates one page on a Windows allocation-granule
        // boundary outside the image, then places register r at r * 32.
        if table < 0x10000
            || table & 0xffff != 0
            || !(table.checked_add(16 * 32)? <= image_base || table >= image_end)
        {
            return None;
        }
        let thunk_bytes = read(table, 16 * 32)?;
        if thunk_bytes.len() != 16 * 32 {
            return None;
        }
        // RAX's thunk has its signed LEA displacement at offset12.
        let slot_displacement = u32::from_le_bytes(thunk_bytes[12..16].try_into().ok()?);
        if slot_displacement == 0
            || slot_displacement > i32::MAX as u32
            || slot_displacement & 7 != 0
            || thunk_bytes != loader_tls_table(slot_displacement)
        {
            return None;
        }
        let found = LoaderTlsIdentity {
            table,
            displacement: slot_displacement,
        };
        if identity.is_some_and(|prior| prior != found) {
            return None;
        }
        *identity = Some(found);
        normalized[offset..end].copy_from_slice(&original);
    }
    Some(fnv(&normalized))
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::collections::HashSet;
    use std::ffi::c_void;
    use std::mem::{MaybeUninit, size_of};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        ReadProcessMemory, RtlCaptureStackBackTrace, WriteProcessMemory,
    };
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadId};
    use windows_sys::Win32::UI::WindowsAndMessaging::GetForegroundWindow;

    use super::super::pc;

    const VTABLE: usize = 0x065f_2100;
    const DEVICE: usize = 0x09ab_1bc0;
    const UPDATE: usize = 0x0545_7890;
    const QUERY: usize = 0x0523_99b0;
    const DISPATCH: usize = 0x00a7_5a50;
    const UPDATE_SLOT: usize = 0x10;
    const QUERY_SLOT: usize = 0x48;

    type Update = unsafe extern "win64" fn(usize, usize);
    type Query = unsafe extern "win64" fn(usize, u32, *mut u32) -> f32;
    type Dispatch = unsafe extern "win64" fn(usize, *mut f32, u32, *const u32, f32);

    static BRIDGE: OnceLock<Bridge> = OnceLock::new();

    struct Bridge {
        base: usize,
        size: usize,
        on: bool,
        active: AtomicBool,
        updating: AtomicBool,
        start: Instant,
        native: Mutex<Session>,
        published: Mutex<Frame>,
        trace: Mutex<Trace>,
    }

    #[derive(Default)]
    struct Session {
        state: NativeState,
        updated: Option<Instant>,
        last_window: usize,
        test_input: Option<test_input::TestInput>,
        motion: activity::Provenance,
    }

    #[derive(Default)]
    struct Trace {
        queries: HashSet<(u32, [usize; 4])>,
        next_query: [u64; 16],
        captures: usize,
        listener_head: Option<usize>,
        updates: u64,
        deliveries: usize,
        counts: [u64; 16],
        next_summary_ms: u64,
    }

    fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(|error| error.into_inner())
    }

    /// Install before starting guest threads. The mapped image must outlive
    /// every callback, and installation/unloading must not race guest execution.
    pub unsafe fn install(base: usize, size: usize) -> bool {
        if pc::profile() != pc::Profile::Pc {
            return false;
        }
        let on = match std::env::var("SCARLETT_PC_NATIVE_INPUT")
            .unwrap_or_default()
            .as_str()
        {
            "probe" => false,
            "on" | "1" => true,
            "" | "off" | "0" => return false,
            _ => {
                tracing::warn!("native PC input bridge skipped: unknown mode");
                return false;
            }
        };
        if base < 0x10000 || base.checked_add(size).is_none() {
            return false;
        }
        if let Some(bridge) = BRIDGE.get() {
            return bridge.base == base
                && bridge.active.load(Ordering::Acquire)
                && read_copy::<usize>(base + VTABLE + UPDATE_SLOT)
                    == Some(update_hook as *const () as usize)
                && read_copy::<usize>(base + VTABLE + QUERY_SLOT)
                    == Some(query_hook as *const () as usize);
        }
        for (slot, method) in [
            (UPDATE_SLOT, UPDATE),
            (QUERY_SLOT, QUERY),
            (0x18, 0x01b4_3ca0),
            (0x40, 0x043a_1610),
        ] {
            if !inside(size, VTABLE + slot, 8)
                || read_copy::<usize>(base + VTABLE + slot) != Some(base + method)
            {
                tracing::warn!(slot, "native PC input bridge skipped: vtable mismatch");
                return false;
            }
        }
        // Preserve whole-function version guards. The loader legitimately
        // rewrites these three known GS TLS loads before installing hooks.
        // Normalize only exact, independently validated loader thunks.
        let mut tls_identity = None;
        let signatures: [(usize, usize, u64, &[(usize, u8)]); 4] = [
            (UPDATE, 0x158, 0xa3dc_5b90_29b5_41b2, &[(0x43, 2)]),
            (QUERY, 0xa2, 0xc459_e2f2_5bb5_a8fa, &[]),
            (
                DISPATCH,
                0x186,
                0x6d94_244a_5b48_6b24,
                &[(0x40, 2), (0x74, 1)],
            ),
            (0x0523_9a60, 0x7b, 0xe275_136d_13d6_1f7f, &[]),
        ];
        for (rva, length, expected, sites) in signatures {
            let hash = if inside(size, rva, length) {
                read_bytes(base + rva, length).and_then(|bytes| {
                    guarded_code_hash(
                        base,
                        size,
                        rva,
                        &bytes,
                        sites,
                        &mut tls_identity,
                        read_bytes,
                    )
                })
            } else {
                None
            };
            if hash != Some(expected) {
                tracing::warn!(rva, "native PC input bridge skipped: code mismatch");
                return false;
            }
        }
        if !inside(size, DEVICE, 0x40) {
            return false;
        }
        let test_input = match std::env::var_os("SCARLETT_PC_NATIVE_INPUT_TEST_FILE") {
            Some(path) if on => {
                let Some(input) = test_input::TestInput::new(path.into()) else {
                    tracing::warn!(
                        "native PC input bridge skipped: invalid absolute test-file path"
                    );
                    return false;
                };
                tracing::warn!(
                    "native PC input uses explicit synthetic test file; OS input is unchanged"
                );
                Some(input)
            }
            _ => None,
        };
        if on && subscription::configure(base, size, &mut tls_identity).is_err() {
            return false;
        }
        if on && cursor_bindings::configure(base, size, &mut tls_identity).is_err() {
            return false;
        }
        if on && activity::configure(base, size, &mut tls_identity).is_err() {
            return false;
        }
        if BRIDGE
            .set(Bridge {
                base,
                size,
                on,
                active: AtomicBool::new(false),
                updating: AtomicBool::new(false),
                start: Instant::now(),
                native: Mutex::new(Session {
                    test_input,
                    ..Session::default()
                }),
                published: Mutex::new(Frame::default()),
                trace: Mutex::new(Trace::default()),
            })
            .is_err()
        {
            return false;
        }
        // Both slots are in the same vtable page. Change and restore one range
        // while no guest threads exist, so partial installation is impossible.
        if !unsafe { replace_pair(base) } {
            return false;
        }
        BRIDGE.get().unwrap().active.store(true, Ordering::Release);
        if on {
            pc::mark_native_pointer_ready();
        }
        tracing::info!(on, "native PC keyboard/mouse bridge installed");
        true
    }

    unsafe fn replace_pair(base: usize) -> bool {
        let address = base + VTABLE + UPDATE_SLOT;
        let length = QUERY_SLOT + 8 - UPDATE_SLOT;
        let first = address as *mut usize;
        let second = (base + VTABLE + QUERY_SLOT) as *mut usize;
        if read_copy::<usize>(first as usize) != Some(base + UPDATE)
            || read_copy::<usize>(second as usize) != Some(base + QUERY)
        {
            return false;
        }
        let mut old = 0;
        if unsafe { VirtualProtect(address as *const c_void, length, PAGE_READWRITE, &mut old) }
            == 0
        {
            return false;
        }
        unsafe {
            first.write(update_hook as *const () as usize);
            second.write(query_hook as *const () as usize);
        }
        let mut ignored = 0;
        if unsafe { VirtualProtect(address as *const c_void, length, old, &mut ignored) } == 0 {
            unsafe {
                first.write(base + UPDATE);
                second.write(base + QUERY);
            }
            if unsafe { VirtualProtect(address as *const c_void, length, old, &mut ignored) } == 0 {
                tracing::error!(
                    "native PC input pointers rolled back; page protection restore failed"
                );
            }
            return false;
        }
        true
    }

    unsafe extern "win64" fn update_hook(device: usize, argument: usize) {
        let Some(bridge) = BRIDGE.get() else { return };
        let original: Update = unsafe { std::mem::transmute(bridge.base + UPDATE) };
        if !bridge.active.load(Ordering::Acquire)
            || device != bridge.base + DEVICE
            || bridge.updating.swap(true, Ordering::AcqRel)
        {
            unsafe { original(device, argument) };
            return;
        }
        struct Busy<'a>(&'a AtomicBool);
        impl Drop for Busy<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _busy = Busy(&bridge.updating);

        if bridge.on {
            let _ = std::panic::catch_unwind(|| prepare(bridge));
        }
        // The original still dispatches keyboard changes exactly once. Its six
        // mouse cache fields stay untouched at their original zero values.
        unsafe { original(device, argument) };

        let _ = std::panic::catch_unwind(|| {
            observe_update(bridge, device);
            if bridge.on {
                let observed = subscription::update(device);
                deliver(bridge, device, &observed);
            }
        });
    }

    fn prepare(bridge: &Bridge) {
        let pointer = pc::pointer_snapshot();
        let foreground = unsafe { GetForegroundWindow() } as usize;
        let mut session = lock(&bridge.native);
        if let Some(p) = pointer {
            session.last_window = p.window;
        }
        let owned = session.last_window != 0
            && foreground == session.last_window
            && !pc::text_entry_active()
            && !super::super::cursor_locked();
        drop(session);
        pc::set_native_pointer_owner(owned);
    }

    fn deliver(bridge: &Bridge, device: usize, observed: &[subscription::Acknowledgement]) {
        if read_copy::<usize>(device) != Some(bridge.base + VTABLE) {
            return;
        }
        let focus_epoch = pc::focus_epoch();
        let capture_epoch = pc::capture_epoch();
        let foreground = unsafe { GetForegroundWindow() } as usize;
        let now = Instant::now();
        let thread = unsafe { GetCurrentThreadId() };
        let synthetic_feed = {
            let mut session = lock(&bridge.native);
            session
                .test_input
                .as_mut()
                .map(|input| input.poll(focus_epoch, capture_epoch, now))
        };
        let synthetic = synthetic_feed.is_some();
        let (mut pointer, history) = if let Some(feed) = synthetic_feed {
            (feed.pointer, feed.history)
        } else {
            let pointer = pc::pointer_snapshot();
            let after = lock(&bridge.native).state.last.map_or(0, |p| p.sequence);
            (pointer, pc::pointer_events(after))
        };
        if pc::text_entry_active()
            || super::super::cursor_locked()
            || (!synthetic && pointer.is_some_and(|p| p.window != foreground))
        {
            pointer = None;
        }
        let host_motion = pc::host_pointer_motion();
        // The host collector can stamp motion after the earlier plan clock.
        // Observe time after reading its snapshot so fresh motion is not
        // mistaken for a future sample and consumed without notification.
        let motion_now = Instant::now();
        let activity_scope = pc::activity_scope_token();
        let (plan, final_frame, motion) = {
            let mut session = lock(&bridge.native);
            for ack in observed {
                session.state.observe(ack.code, ack.value, ack.generation);
            }
            // The title schedules this serialized job on different workers.
            // OS thread identity is diagnostic only; continuity is determined
            // by elapsed time and the actual pointer/focus/capture epochs.
            // Until coordinate bindings are synchronized, baseline the actual
            // pointer with buttons disarmed. A suppressed held press must not
            // become a late activation when binding initialization completes.
            let stale = !cursor_bindings::buttons_ready()
                || session
                    .updated
                    .is_some_and(|v| now.saturating_duration_since(v) > Duration::from_secs(3));
            session.updated = Some(now);
            session.state.frame.synthetic = synthetic;
            let plan = session.state.plan(
                pointer,
                &history,
                focus_epoch,
                capture_epoch,
                stale,
                bridge.start.elapsed().as_millis() as u64,
            );
            let eligible = !plan.rebased
                && !plan.overflow
                && !plan.timed_out
                && session.state.frame.values[2] != 0.0;
            // Consume provenance even while initialization or loss of scope
            // makes this update ineligible. Old movement is never deferred.
            session.motion.scope(activity_scope);
            let host = session.motion.host(
                host_motion,
                pointer,
                focus_epoch,
                capture_epoch,
                eligible && !synthetic,
                motion_now,
            );
            let fixture = session.motion.fixture(
                if synthetic { pointer } else { None },
                focus_epoch,
                capture_epoch,
                eligible && synthetic,
                motion_now,
            );
            (
                plan,
                session.state.frame,
                if synthetic { fixture } else { host },
            )
        };
        subscription::set_desired(final_frame);
        let dispatch: Dispatch = unsafe { std::mem::transmute(bridge.base + DISPATCH) };
        for step in &plan.steps {
            // Publish the complete coordinates and button state before any
            // listener can synchronously query this same device.
            *lock(&bridge.published) = step.frame;
            for change in &step.changes {
                let mut previous = change.previous;
                let flags = change.flags;
                let _delivery =
                    subscription::scope(step.frame.generation, CODES[change.index], change.value);
                // Native dispatcher owns listener traversal and callback
                // mutation semantics. No Rust mutex is held across it.
                unsafe {
                    dispatch(
                        device,
                        &mut previous,
                        CODES[change.index],
                        &flags,
                        change.value,
                    );
                }
            }
        }
        *lock(&bridge.published) = final_frame;
        subscription::retry_releases();
        subscription::replay_coordinates(final_frame);
        // Every dispatcher/retry/replay and its consumer lock has returned.
        // TestInput's short Rust guard also ends before taking the outer native
        // context mutex, preserving context-before-consumer lock ordering.
        if let Some(mut motion) = motion {
            let current_focus = pc::focus_epoch();
            let current_capture = pc::capture_epoch();
            let active_source = if synthetic {
                let deadline = {
                    lock(&bridge.native).test_input.as_ref().and_then(|input| {
                        input.activity_deadline(current_focus, current_capture, Instant::now())
                    })
                };
                if let Some(deadline) = deadline {
                    motion.fixture_deadline(deadline);
                    true
                } else {
                    false
                }
            } else {
                true
            };
            if active_source && let Some(index) = subscription::attached_mouse_index(device) {
                activity::notify(index, motion);
            }
        }
        let should_log = {
            let mut trace = lock(&bridge.trace);
            let changed = !plan.steps.is_empty();
            if changed && trace.deliveries < 64 {
                trace.deliveries += 1;
                true
            } else {
                false
            }
        };
        if should_log || plan.overflow {
            tracing::info!(
                thread, synthetic, steps = plan.steps.len(), rebased = plan.rebased,
                overflow = plan.overflow, timed_out = plan.timed_out, values = ?final_frame.values,
                edges = ?final_frame.edges,
                "native PC pointer delivery"
            );
        }
    }

    unsafe extern "win64" fn query_hook(device: usize, code: u32, edge_flags: *mut u32) -> f32 {
        let Some(bridge) = BRIDGE.get() else {
            return 0.0;
        };
        let original: Query = unsafe { std::mem::transmute(bridge.base + QUERY) };
        if bridge.active.load(Ordering::Acquire) && device == bridge.base + DEVICE {
            let _ = std::panic::catch_unwind(|| observe_query(bridge, code));
            if bridge.on {
                let answer = std::panic::catch_unwind(|| {
                    let mut frame = *lock(&bridge.published);
                    let focus = pc::focus_epoch();
                    let capture = pc::capture_epoch();
                    let source_active = if frame.synthetic {
                        lock(&bridge.native)
                            .test_input
                            .as_ref()
                            .is_some_and(|input| input.active(focus, capture, Instant::now()))
                    } else {
                        frame.window != 0
                            && unsafe { GetForegroundWindow() } as usize == frame.window
                    };
                    if pc::text_entry_active()
                        || super::super::cursor_locked()
                        || focus != frame.focus_epoch
                        || capture != frame.capture_epoch
                        || !source_active
                    {
                        frame = frame.neutral();
                    }
                    frame.control(code).map(|(value, flags)| {
                        if cursor_bindings::allow_value(code, value) {
                            (value, flags, frame.generation)
                        } else {
                            (0.0, 0, frame.generation)
                        }
                    })
                })
                .ok()
                .flatten();
                if let Some((value, flags, generation)) = answer {
                    if write_flags(edge_flags, flags) {
                        lock(&bridge.native).state.observe(code, value, generation);
                        return value;
                    }
                    return 0.0;
                }
            }
        }
        unsafe { original(device, code, edge_flags) }
    }

    fn observe_update(bridge: &Bridge, device: usize) {
        let head = read_copy::<usize>(device + 8);
        let Some(head) = head else { return };
        let ms = bridge.start.elapsed().as_millis() as u64;
        let (log, summary) = {
            let mut trace = lock(&bridge.trace);
            trace.updates = trace.updates.saturating_add(1);
            let log = trace.listener_head != Some(head);
            trace.listener_head = Some(head);
            let summary = if ms >= trace.next_summary_ms && ms <= 600_000 {
                trace.next_summary_ms = ms.saturating_add(5000);
                Some((trace.updates, trace.counts))
            } else {
                None
            };
            (log, summary)
        };
        if let Some((updates, counts)) = summary {
            tracing::info!(updates, counts = ?counts,
                "native PC input query totals:1000..100b then2000..2003");
        }
        if log {
            let mut callbacks = Vec::new();
            let mut node = head;
            for _ in 0..8 {
                let Some(fields) = read_copy::<[usize; 3]>(node) else {
                    break;
                };
                let callback = fields[1];
                let rva = callback
                    .checked_sub(bridge.base)
                    .filter(|v| *v < bridge.size);
                callbacks.push((fields[0], rva));
                if fields[2] == 0 || fields[2] == node {
                    break;
                }
                node = fields[2];
            }
            tracing::info!(
                thread = unsafe { GetCurrentThreadId() },
                head = format_args!("{head:#x}"), callbacks = ?callbacks,
                "native PC input listener probe"
            );
        }
    }

    fn observe_query(bridge: &Bridge, code: u32) {
        let family_index = match code {
            0x1000..=0x100b => (code - 0x1000) as usize,
            0x2000..=0x2003 => 12 + (code - 0x2000) as usize,
            _ => return,
        };
        let ms = bridge.start.elapsed().as_millis() as u64;
        {
            let mut trace = lock(&bridge.trace);
            trace.counts[family_index] = trace.counts[family_index].saturating_add(1);
            if trace.queries.len() >= 64
                || trace.captures >= 512
                || ms < trace.next_query[family_index]
            {
                return;
            }
            trace.next_query[family_index] = ms.saturating_add(500);
            trace.captures += 1;
        }
        let mut stack = [std::ptr::null_mut(); 16];
        let count = unsafe {
            RtlCaptureStackBackTrace(
                0,
                stack.len() as u32,
                stack.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        } as usize;
        let mut callers = [0; 4];
        let mut used = 0;
        for address in stack.into_iter().take(count) {
            if let Some(rva) = (address as usize)
                .checked_sub(bridge.base)
                .filter(|v| *v < bridge.size)
            {
                callers[used] = rva;
                used += 1;
                if used == callers.len() {
                    break;
                }
            }
        }
        let log = {
            let mut trace = lock(&bridge.trace);
            trace.queries.len() < 64 && trace.queries.insert((code, callers))
        };
        if log {
            tracing::info!(
                code = format_args!("{code:#x}"),
                thread = unsafe { GetCurrentThreadId() },
                callers = ?callers,
                "native PC mouse/cursor query probe"
            );
        }
    }

    /// A complete, still-current accepted pointer frame for the native UI thread.
    /// All Rust guards are dropped before return; callers may then invoke guest
    /// focus/event methods. An expired fixture or changed host surface is absent.
    pub fn frontend_pointer_snapshot() -> Option<FrontendPointer> {
        let bridge = BRIDGE.get()?;
        if !bridge.on
            || !bridge.active.load(Ordering::Acquire)
            || bridge.updating.load(Ordering::Acquire)
            || pc::text_entry_active()
            || super::super::cursor_locked()
        {
            return None;
        }
        let focus = pc::focus_epoch();
        let capture = pc::capture_epoch();
        let host = pc::pointer_snapshot();
        let frame = *lock(&bridge.published);
        if frame.values[2] == 0.0
            || frame.focus_epoch != focus
            || frame.capture_epoch != capture
            || !frame.values[0].is_finite()
            || !frame.values[1].is_finite()
            || !(0.0..1.0).contains(&frame.values[0])
            || !(0.0..1.0).contains(&frame.values[1])
        {
            return None;
        }
        // A mutex wait must not extend either a fixture lease or input freshness.
        // Preserve the absolute deadline and check it after every other read.
        let (deadline, source_active, applied) = {
            let session = lock(&bridge.native);
            let now = Instant::now();
            let fresh_until = session.updated?.checked_add(Duration::from_secs(1))?;
            let deadline = if frame.synthetic {
                fresh_until.min(
                    session
                        .test_input
                        .as_ref()?
                        .activity_deadline(focus, capture, now)?,
                )
            } else {
                fresh_until
            };
            let source = frame.synthetic
                || session
                    .state
                    .applied
                    .zip(host)
                    .is_some_and(|(applied, current)| {
                        same_surface(applied, current) && applied.window == frame.window
                    });
            (deadline, source, session.state.applied)
        };
        if !source_active
            || bridge.updating.load(Ordering::Acquire)
            || pc::focus_epoch() != focus
            || pc::capture_epoch() != capture
            || *lock(&bridge.published) != frame
            || pc::text_entry_active()
            || super::super::cursor_locked()
            || (!frame.synthetic && (
                frame.window == 0
                || unsafe { GetForegroundWindow() } as usize != frame.window
                || !applied.zip(pc::pointer_snapshot()).is_some_and(|(old, now)|
                    same_surface(old, now) && now.window == frame.window)
            ))
            // Both reads above may wait on a mutex. Recheck epochs only after
            // those waits so a stale surface cannot cross the final boundary.
            || bridge.updating.load(Ordering::Acquire)
            || pc::focus_epoch() != focus
            || pc::capture_epoch() != capture
            || Instant::now() >= deadline
        {
            return None;
        }
        Some(FrontendPointer {
            window: frame.window,
            focus_epoch: focus,
            capture_epoch: capture,
            generation: frame.generation,
            x: frame.values[0],
            y: frame.values[1],
            left_down: frame.values[3] != 0.0,
            left_pressed: frame.edges[3] & 4 != 0,
        })
    }

    fn write_flags(output: *mut u32, value: u32) -> bool {
        if output.is_null() {
            return false;
        }
        let mut written = 0;
        unsafe {
            WriteProcessMemory(
                GetCurrentProcess(),
                output.cast(),
                (&value as *const u32).cast(),
                size_of::<u32>(),
                &mut written,
            ) != 0
                && written == size_of::<u32>()
        }
    }

    fn inside(size: usize, rva: usize, length: usize) -> bool {
        rva.checked_add(length).is_some_and(|end| end <= size)
    }

    fn read_bytes(address: usize, length: usize) -> Option<Vec<u8>> {
        if address < 0x10000 || address.checked_add(length).is_none() {
            return None;
        }
        let mut bytes = vec![0; length];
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
        (ok != 0 && count == length).then_some(bytes)
    }

    fn read_copy<T: Copy>(address: usize) -> Option<T> {
        if address < 0x10000 || address.checked_add(size_of::<T>()).is_none() {
            return None;
        }
        let mut value = MaybeUninit::<T>::uninit();
        let mut count = 0;
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                address as *const c_void,
                value.as_mut_ptr().cast(),
                size_of::<T>(),
                &mut count,
            )
        };
        (ok != 0 && count == size_of::<T>()).then(|| unsafe { value.assume_init() })
    }
}

#[cfg(windows)]
pub(super) use platform::frontend_pointer_snapshot;
#[cfg(windows)]
pub use platform::install;

#[cfg(test)]
mod tests {
    use super::*;

    fn pointer(sequence: u64, buttons: u32) -> PointerSnapshot {
        PointerSnapshot {
            sequence,
            epoch: 1,
            window: 42,
            x: 0.25,
            y: 0.5,
            width: 1920,
            height: 1080,
            buttons,
            wheel_x: 0,
            wheel_y: 0,
        }
    }
    fn base() -> NativeState {
        let mut state = NativeState::default();
        state.plan(Some(pointer(1, 0)), &[], 1, 0, false, 0);
        state
    }
    fn seen(state: &mut NativeState, code: u32) {
        let value = state.frame.control(code).unwrap().0;
        state.observe(code, value, state.frame.generation);
    }

    #[test]
    fn normalized_cursor_does_not_depend_on_guest_resolution() {
        let state = base();
        assert_eq!(state.frame.control(CURSOR_X), Some((0.25, 0)));
        assert_eq!(state.frame.control(CURSOR_Y), Some((0.5, 0)));
        assert_eq!(state.frame.control(CURSOR_VALID), Some((1.0, 0)));
    }

    #[test]
    fn quick_click_waits_for_observed_press_and_release() {
        let mut state = base();
        let down = pointer(2, 1);
        let up = pointer(3, 0);
        state.plan(Some(up), &[down, up], 1, 0, false, 10);
        assert_eq!(state.frame.control(MOUSE_LEFT), Some((1.0, 4)));
        assert_eq!(state.frame.control(CURSOR_ACCEPT), Some((1.0, 4)));
        let wait = state.plan(Some(up), &[], 1, 0, false, 20);
        assert!(wait.steps.is_empty());
        assert_eq!(state.frame.control(MOUSE_LEFT), Some((1.0, 4)));
        seen(&mut state, CURSOR_ACCEPT);
        state.plan(Some(up), &[], 1, 0, false, 30);
        assert_eq!(state.frame.control(MOUSE_LEFT), Some((0.0, 8)));
        seen(&mut state, MOUSE_LEFT);
        state.plan(Some(up), &[], 1, 0, false, 40);
        assert_eq!(state.frame.control(MOUSE_LEFT), Some((0.0, 0)));
    }

    #[test]
    fn a_second_press_cannot_skip_an_unobserved_release() {
        let mut state = base();
        let events = [pointer(2, 1), pointer(3, 0), pointer(4, 1)];
        state.plan(Some(events[2]), &events, 1, 0, false, 10);
        seen(&mut state, MOUSE_LEFT);
        state.plan(Some(events[2]), &[], 1, 0, false, 20);
        state.plan(Some(events[2]), &[], 1, 0, false, 30);
        assert_eq!(state.frame.control(MOUSE_LEFT), Some((0.0, 8)));
        seen(&mut state, CURSOR_ACCEPT);
        state.plan(Some(events[2]), &[], 1, 0, false, 40);
        assert_eq!(state.frame.control(MOUSE_LEFT), Some((1.0, 4)));
    }

    #[test]
    fn stale_query_generation_cannot_acknowledge_a_new_click() {
        let mut state = base();
        let events = [pointer(2, 1), pointer(3, 0), pointer(4, 1), pointer(5, 0)];
        state.plan(Some(events[3]), &events, 1, 0, false, 10);
        let old = state.frame.generation;
        seen(&mut state, MOUSE_LEFT);
        state.plan(Some(events[3]), &[], 1, 0, false, 20);
        seen(&mut state, MOUSE_LEFT);
        state.plan(Some(events[3]), &[], 1, 0, false, 30);
        state.observe(MOUSE_LEFT, 1.0, old);
        state.plan(Some(events[3]), &[], 1, 0, false, 40);
        assert_eq!(state.frame.control(MOUSE_LEFT), Some((1.0, 4)));
    }

    #[test]
    fn held_button_is_disarmed_on_first_frame_and_refocus() {
        let mut state = NativeState::default();
        state.plan(Some(pointer(1, 1)), &[], 1, 0, false, 0);
        assert_eq!(state.frame.control(MOUSE_LEFT), Some((0.0, 0)));
        state.plan(Some(pointer(2, 0)), &[pointer(2, 0)], 1, 0, false, 10);
        state.plan(Some(pointer(3, 1)), &[pointer(3, 1)], 1, 0, false, 20);
        assert_eq!(state.frame.control(MOUSE_LEFT), Some((1.0, 4)));
        state.plan(None, &[], 2, 0, false, 30);
        let mut p = pointer(4, 1);
        p.epoch = 2;
        state.plan(Some(p), &[p], 2, 0, false, 40);
        assert_eq!(state.frame.control(MOUSE_LEFT), Some((0.0, 0)));
    }

    #[test]
    fn loss_of_focus_releases_buttons_and_cursor_valid() {
        let mut state = base();
        state.plan(Some(pointer(2, 3)), &[pointer(2, 3)], 1, 0, false, 10);
        state.plan(None, &[], 2, 0, false, 20);
        assert_eq!(state.frame.control(MOUSE_LEFT), Some((0.0, 8)));
        assert_eq!(state.frame.control(CURSOR_VALID), Some((0.0, 0)));
        assert_eq!(state.frame.control(CURSOR_X), Some((0.25, 0)));
    }

    #[test]
    fn capture_change_and_long_stall_rebase_held_buttons() {
        for (capture, stale) in [(1, false), (0, true)] {
            let mut state = base();
            let plan = state.plan(Some(pointer(2, 1)), &[pointer(2, 1)], 1, capture, stale, 10);
            assert!(plan.rebased);
            assert_eq!(state.frame.control(MOUSE_LEFT), Some((0.0, 0)));
        }
    }

    #[test]
    fn history_gap_is_detected_before_any_partial_click_is_emitted() {
        let mut state = base();
        let events = [pointer(2, 1), pointer(4, 0)];
        let plan = state.plan(Some(events[1]), &events, 1, 0, false, 10);
        assert!(plan.overflow);
        assert!(
            plan.steps
                .iter()
                .flat_map(|s| &s.changes)
                .all(|c| CODES[c.index] != MOUSE_LEFT || c.value == 0.0)
        );
    }

    #[test]
    fn hundreds_of_motion_samples_do_not_drop_a_quick_click() {
        let mut state = base();
        let mut events = Vec::new();
        for sequence in 2..=200 {
            let mut p = pointer(sequence, 0);
            p.x = sequence as f32 / 1000.0;
            events.push(p);
        }
        let mut down = pointer(201, 1);
        down.x = 0.75;
        let mut up = pointer(202, 0);
        up.x = 0.76;
        events.extend([down, up]);
        let plan = state.plan(Some(up), &events, 1, 0, false, 10);
        assert!(!plan.overflow);
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(state.frame.control(CURSOR_X), Some((0.75, 0)));
        assert_eq!(state.frame.control(MOUSE_LEFT), Some((1.0, 4)));
    }

    #[test]
    fn unread_press_expires_and_discards_queued_actions() {
        let mut state = base();
        let events = [pointer(2, 1), pointer(3, 0), pointer(4, 1)];
        state.plan(Some(events[2]), &events, 1, 0, false, 10);
        let plan = state.plan(Some(events[2]), &[], 1, 0, false, 1011);
        assert!(plan.timed_out);
        assert_eq!(state.frame.control(MOUSE_LEFT).unwrap().0, 0.0);
        assert!(state.pending.is_empty());
        assert!(!state.armed);
    }

    #[test]
    fn invalid_coordinates_never_reach_native_consumers() {
        let mut state = base();
        let mut p = pointer(2, 1);
        p.x = f32::NAN;
        state.plan(Some(p), &[p], 1, 0, false, 10);
        assert_eq!(state.frame.control(CURSOR_VALID), Some((0.0, 0)));
        assert_eq!(state.frame.control(MOUSE_LEFT), Some((0.0, 0)));
    }

    #[test]
    fn keyboard_and_unverified_raw_mouse_controls_are_forwarded() {
        let state = base();
        for code in [0x41, 0x1003, 0x1004, 0x1008, 0x1009, 0x100a, 0x100b, 0x3006] {
            assert_eq!(state.frame.control(code), None);
        }
    }
    const TEST_IMAGE: usize = 0x2000_0000;
    const TEST_TABLE: usize = 0x1fff_0000;
    const TEST_RVA: usize = 0x1000;

    fn tls_fixture() -> (Vec<u8>, Vec<u8>) {
        let mut original = vec![0x90; 32];
        original[4..13].copy_from_slice(&tls_load(2));
        original[20..29].copy_from_slice(&tls_load(1));
        (original, loader_tls_table(96))
    }

    fn rewrite_tls(bytes: &mut [u8], offset: usize, register: u8, table: usize) {
        let target = table + usize::from(register) * 32;
        let at = TEST_IMAGE + TEST_RVA + offset + 5;
        let relative = i32::try_from(target as i64 - at as i64).unwrap();
        bytes[offset] = 0xe8;
        bytes[offset + 1..offset + 5].copy_from_slice(&relative.to_le_bytes());
        bytes[offset + 5..offset + 9].copy_from_slice(&[0x0f, 0x1f, 0x40, 0]);
    }

    fn tls_hash(bytes: &[u8], table: &[u8]) -> Option<u64> {
        guarded_code_hash(
            TEST_IMAGE,
            0x10000,
            TEST_RVA,
            bytes,
            &[(4, 2), (20, 1)],
            &mut None,
            |address, length| {
                (address == TEST_TABLE && length == table.len()).then(|| table.to_vec())
            },
        )
    }

    #[test]
    fn code_guard_accepts_original_and_exact_loader_tls_rewrites() {
        let (original, table) = tls_fixture();
        assert_eq!(tls_hash(&original, &[]), Some(fnv(&original)));
        let mut patched = original.clone();
        rewrite_tls(&mut patched, 4, 2, TEST_TABLE);
        rewrite_tls(&mut patched, 20, 1, TEST_TABLE);
        assert_eq!(tls_hash(&patched, &table), Some(fnv(&original)));
    }

    #[test]
    fn code_guard_rejects_changed_call_opcode_nop_and_destination() {
        let (original, table) = tls_fixture();
        let mut patched = original.clone();
        rewrite_tls(&mut patched, 4, 2, TEST_TABLE);
        rewrite_tls(&mut patched, 20, 1, TEST_TABLE);
        for index in [4, 5, 9] {
            let mut bad = patched.clone();
            bad[index] ^= 1;
            assert_eq!(tls_hash(&bad, &table), None, "changed byte {index}");
        }
        let mut bad = patched.clone();
        rewrite_tls(&mut bad, 4, 1, TEST_TABLE);
        assert_eq!(tls_hash(&bad, &table), None, "wrong register destination");
        let mut unreadable = patched;
        rewrite_tls(&mut unreadable, 4, 2, TEST_TABLE - 0x10000);
        assert_eq!(tls_hash(&unreadable, &table), None);
    }

    #[test]
    fn code_guard_rejects_invalid_thunk_program_and_slot_displacement() {
        let (mut patched, table) = tls_fixture();
        rewrite_tls(&mut patched, 4, 2, TEST_TABLE);
        rewrite_tls(&mut patched, 20, 1, TEST_TABLE);
        for offset in [0, 9, 16, 31, 2 * 32 + 3] {
            let mut bad = table.clone();
            bad[offset] ^= 1;
            assert_eq!(
                tls_hash(&patched, &bad),
                None,
                "changed thunk byte {offset}"
            );
        }
        for displacement in [0, 95, 0x8000_0000] {
            assert_eq!(
                tls_hash(&patched, &loader_tls_table(displacement)),
                None,
                "invalid slot displacement {displacement}"
            );
        }
        let mut inconsistent = table;
        inconsistent[32 + 12..32 + 16].copy_from_slice(&104u32.to_le_bytes());
        assert_eq!(tls_hash(&patched, &inconsistent), None);
    }

    #[test]
    fn code_guard_still_detects_changes_outside_known_tls_sites() {
        let (original, table) = tls_fixture();
        let mut patched = original.clone();
        rewrite_tls(&mut patched, 4, 2, TEST_TABLE);
        patched[0] ^= 1;
        assert_ne!(tls_hash(&patched, &table), Some(fnv(&original)));
        // An otherwise valid call at an unapproved site is not normalized.
        assert_ne!(
            guarded_code_hash(
                TEST_IMAGE,
                0x10000,
                TEST_RVA,
                &patched,
                &[],
                &mut None,
                |_, _| Some(table.clone())
            ),
            Some(fnv(&original))
        );
    }

    #[test]
    fn code_guard_requires_one_loader_table_and_index_across_functions() {
        let (mut patched, table) = tls_fixture();
        rewrite_tls(&mut patched, 4, 2, TEST_TABLE);
        rewrite_tls(&mut patched, 20, 1, TEST_TABLE);
        let mut identity = Some(LoaderTlsIdentity {
            table: TEST_TABLE,
            displacement: 104,
        });
        assert_eq!(
            guarded_code_hash(
                TEST_IMAGE,
                0x10000,
                TEST_RVA,
                &patched,
                &[(4, 2), (20, 1)],
                &mut identity,
                |_, _| Some(table.clone()),
            ),
            None
        );
    }
}
