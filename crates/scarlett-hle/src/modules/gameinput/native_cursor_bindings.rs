//! Opt-in logical cursor bindings for this exact Xbox v1.0.2.1 image.
//!
//! The console map retains INPUT_CURSOR_* actions but gives them no physical
//! bindings. This diagnostic uses the title's own simple binding factory and
//! ownership path. It never replaces an existing binding or selected device.
//! Enable only with SCARLETT_PC_NATIVE_BINDINGS=on (or cursor-test), together
//! with the native bridge and cursor-only subscription.
//!
//! Attachment runs on the genuine native input worker under the title's input
//! mutex. Borrowed factory/expression metadata has process lifetime; the title
//! owns every attached binding and frees it normally on configuration rebuild.
//! Current action vectors and handle generations are reread each time: no
//! cached native binding pointer is dereferenced after a rebuild.

const COUNT: usize = 4;
const ACTION_SIZE: usize = 0x160;
const BUTTON_CODES: [u32; 4] = [0x1000, 0x1001, 0x1002, 0x2002];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
struct Handle {
    index: u16,
    generation: u8,
    reserved: u8,
}

#[derive(Clone, Copy, Debug)]
struct Spec {
    name: &'static str,
    hash: u32,
    cached_index: usize,
    code: u32,
}

// Coordinates are attached before buttons. Hashes are the title's lowercase
// Jenkins action hashes, verified against both its static table and live data.
const SPECS: [Spec; COUNT] = [
    Spec {
        name: "INPUT_CURSOR_X",
        hash: 0xd6c4_ecdc,
        cached_index: 4,
        code: 0x2000,
    },
    Spec {
        name: "INPUT_CURSOR_Y",
        hash: 0xe413_0778,
        cached_index: 5,
        code: 0x2001,
    },
    Spec {
        name: "INPUT_CURSOR_ACCEPT",
        hash: 0x9d2a_ea88,
        cached_index: 0,
        code: 0x2002,
    },
    Spec {
        name: "INPUT_CURSOR_CANCEL",
        hash: 0x2756_8539,
        cached_index: 1,
        code: 0x1001,
    },
];

#[repr(C)]
struct Definition {
    vtable: usize,
    disabled: u8,
    reserved: [u8; 7],
    mode: u32,
    reserved2: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct PhysicalExpression {
    code: u32,
    secondary: u32,
    flags: u8,
    reserved: [u8; 3],
}

#[repr(C)]
struct Expression {
    capacity: u32,
    count: u32,
    entries: usize,
    inline: PhysicalExpression,
}

fn expression(code: u32) -> Box<Expression> {
    let mut result = Box::new(Expression {
        capacity: 1,
        count: 1,
        entries: 0,
        inline: PhysicalExpression {
            code,
            secondary: 0xf000,
            flags: 0,
            reserved: [0; 3],
        },
    });
    result.entries = std::ptr::addr_of!(result.inline) as usize;
    result
}

fn u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(offset..offset.checked_add(4)?)?.try_into().ok()?,
    ))
}
fn usize_at(bytes: &[u8], offset: usize) -> Option<usize> {
    Some(usize::from_le_bytes(
        bytes.get(offset..offset.checked_add(8)?)?.try_into().ok()?,
    ))
}
fn f32_at(bytes: &[u8], offset: usize) -> Option<f32> {
    Some(f32::from_bits(u32_at(bytes, offset)?))
}
fn handle_at(bytes: &[u8], offset: usize) -> Option<Handle> {
    let bytes = bytes.get(offset..offset.checked_add(4)?)?;
    Some(Handle {
        index: u16::from_le_bytes([bytes[0], bytes[1]]),
        generation: bytes[2],
        reserved: bytes[3],
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    Empty,
    Ours,
    Foreign,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decision {
    Keep,
    Wait,
    Install(u8),
    Stop,
}
fn decide(slots: [Slot; COUNT], neutral: bool) -> Decision {
    if slots.contains(&Slot::Foreign) {
        return Decision::Stop;
    }
    let mask = slots.iter().enumerate().fold(0, |mask, (index, slot)| {
        mask | if *slot == Slot::Empty { 1 << index } else { 0 }
    });
    if mask == 0 {
        Decision::Keep
    } else if !neutral {
        Decision::Wait
    } else {
        Decision::Install(mask)
    }
}

fn absolute_axis_needs_reset(code: u32, state: u32) -> bool {
    matches!(code, 0x2000 | 0x2001) && state == 3
}

fn positive_button(code: u32, value: f32) -> bool {
    value != 0.0 && BUTTON_CODES.contains(&code)
}

#[derive(Clone, Copy, Debug, Default)]
struct Replay {
    queued: [Option<u8>; 2],
}
impl Replay {
    fn accepted(&mut self, code: u32, frame: u8) {
        if let Some(index) = [0x2000, 0x2001].iter().position(|v| *v == code) {
            self.queued[index].get_or_insert(frame);
        }
    }
    fn completed(&self, frame: u8) -> bool {
        self.queued
            .iter()
            .all(|queued| queued.is_some_and(|old| old != frame))
    }
    fn needs(&self, code: u32) -> bool {
        [0x2000, 0x2001]
            .iter()
            .position(|v| *v == code)
            .is_some_and(|index| self.queued[index].is_none())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Identity {
    table: usize,
    handles: [Handle; COUNT],
    bindings: [usize; COUNT],
}

#[derive(Default)]
struct State {
    // Native configurations may rebuild repeatedly; old bindings are title-owned.
    // This is a saturating diagnostic count, never a lifetime disable limit.
    batches: u32,
    identity: Option<Identity>,
    replay: Replay,
    // Kept as bits to make NaNs impossible to hide a diagnostic change.
    last_values: Option<[[u32; 2]; COUNT]>,
    logs: u8,
}

#[derive(Clone, Copy, Debug)]
struct Action {
    address: usize,
    handle: Handle,
    binding: usize,
    slot: Slot,
    value: f32,
}

/// The exact known inline layouts avoid both binding-vector and state-vector
/// growth in attach(). Existing foreign mappings are always preserved.
fn inspect_action(address: usize, bytes: &[u8], handle: Handle, spec: Spec) -> Option<Action> {
    if bytes.len() != ACTION_SIZE
        || handle.generation == 0
        || handle.reserved != 0
        || handle_at(bytes, 0x12c)? != handle
        || u32_at(bytes, 0x128)? != spec.hash
        // 1a181f5 initializes only the low five bits (AND byte,0xe0).
        // 1d66b0/1d6681 set active/initialized bits2|8. Bit0 records a
        // current-frame value (41c5f40); bit0x10 records prior activity
        // (4db84b0). Neither is configuration. Upper bits and adjacent
        // padding retain allocator contents. Keep the other three bits.
        || bytes[0x158] & 0x0e != 0x0a
        // 127a770 and 15b9820 update the native context bitsets at
        // +0x130/+0x138/+0x140 (each two u32 words). Pause changes +0x134
        // from0 to16. Preserve those values; they do not define ownership.
        || u32_at(bytes, 0x14c)? != 0
        || u32_at(bytes, 0xd0)? != 1
        || u32_at(bytes, 0xd4)? != 1
        || usize_at(bytes, 0xd8)? != address.checked_add(0xe0)?
    {
        return None;
    }
    let value = f32_at(bytes, 0xe4)?;
    if !value.is_finite() {
        return None;
    }
    let count = u32_at(bytes, 4)?;
    if count > 1 {
        return Some(Action {
            address,
            handle,
            binding: 0,
            slot: Slot::Foreign,
            value,
        });
    }
    if u32_at(bytes, 0)? != 1
        || usize_at(bytes, 8)? != address.checked_add(0x10)?
        || u32_at(bytes, 0x18)? != 1
        || u32_at(bytes, 0x1c)? != count
        || usize_at(bytes, 0x20)? != address.checked_add(0x28)?
        || (count == 1 && u32_at(bytes, 0x28)? != spec.code)
    {
        return None;
    }
    Some(Action {
        address,
        handle,
        binding: if count == 0 {
            0
        } else {
            usize_at(bytes, 0x10)?
        },
        slot: if count == 0 {
            Slot::Empty
        } else {
            Slot::Foreign
        },
        value,
    })
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::ffi::c_void;
    use std::mem::{MaybeUninit, size_of};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const FACTORY: usize = 0x0140_5630;
    const ATTACH: usize = 0x0140_5790;
    const REGISTER: usize = 0x001d_67c0;
    const DESTROY: usize = 0x0140_53d0;
    const RESET: usize = 0x001d_69c0;
    const FACTORY_VT: usize = 0x065b_4f50;
    const BINDING_VT: usize = 0x065b_4c80;
    const ACTIONS: usize = 0x0ab7_7bd0;
    const HANDLES: usize = 0x0ab7_abf4;
    const PHYSICAL: usize = 0x0ab7_7e80;
    const QUEUE: usize = 0x0ab7_a240;
    const INPUT_FRAME: usize = 0x0ab7_a314;

    type Factory = unsafe extern "win64" fn(usize, usize, *const Handle) -> usize;
    type Attach = unsafe extern "win64" fn(usize, usize);
    type Register = unsafe extern "win64" fn(usize);
    type Destroy = unsafe extern "win64" fn(usize, u32) -> usize;

    struct Bridge {
        base: usize,
        definition: usize,
        expressions: [usize; COUNT],
        ready: AtomicBool,
        stopped: AtomicBool,
        metadata_reported: AtomicBool,
        state: Mutex<State>,
    }
    static BRIDGE: OnceLock<Bridge> = OnceLock::new();

    fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(|error| error.into_inner())
    }

    pub(in super::super) fn configure(
        base: usize,
        size: usize,
        identity: &mut Option<super::super::LoaderTlsIdentity>,
    ) -> Result<(), ()> {
        match std::env::var("SCARLETT_PC_NATIVE_BINDINGS")
            .unwrap_or_default()
            .as_str()
        {
            "" | "off" | "0" => return Ok(()),
            "on" | "cursor-test" => {}
            _ => {
                tracing::warn!("native cursor bindings skipped: unknown mode");
                return Err(());
            }
        }
        if !matches!(
            std::env::var("SCARLETT_PC_NATIVE_SUBSCRIBE").as_deref(),
            Ok("on" | "cursor-test")
        ) {
            tracing::warn!("native cursor bindings require the cursor-only subscription");
            return Err(());
        }
        let signatures: [(usize, usize, u64, &[(usize, u8)]); 10] = [
            (FACTORY, 0xec, 0x4908_56ba_faa6_408e, &[]),
            (ATTACH, 0x196, 0x20cb_5918_d6e1_6c4b, &[]),
            (REGISTER, 0x1ce, 0x580b_f61a_410e_703d, &[]),
            (DESTROY, 0x9e, 0x14ff_a56c_601d_3596, &[]),
            (RESET, 0xc, 0x2cd1_7288_d86e_542b, &[]),
            (0x00ee_8de0, 0x45, 0x0f24_5bce_c65d_f585, &[]),
            (0x00ee_9870, 0x841, 0x77f6_a985_2b87_e64c, &[]),
            (
                0x00ee_8c00,
                0x197,
                0xa9b0_314d_6746_724b,
                &[(0x46, 1), (0x94, 1), (0x148, 1)],
            ),
            (0x0140_5720, 0x70, 0xe0f2_cf14_f6ae_49b6, &[]),
            (
                0x001d_6ab0,
                0x135,
                0x33b7_ca24_d465_c02a,
                &[(0x33, 1), (0x97, 2)],
            ),
        ];
        if base < 0x10000 || base.checked_add(size).is_none() || HANDLES + 24 > size {
            return Err(());
        }
        for (rva, length, expected, sites) in signatures {
            let actual = rva
                .checked_add(length)
                .filter(|end| *end <= size)
                .and_then(|_| read_bytes(base.checked_add(rva)?, length))
                .and_then(|bytes| {
                    super::super::guarded_code_hash(
                        base, size, rva, &bytes, sites, identity, read_bytes,
                    )
                });
            if actual != Some(expected) {
                tracing::warn!(rva, "native cursor bindings skipped: code mismatch");
                return Err(());
            }
        }
        for (slot, expected) in [
            (FACTORY_VT + 0x20, FACTORY),
            (FACTORY_VT + 0x28, 0x4810),
            (BINDING_VT + 0x18, DESTROY),
            (BINDING_VT + 0x20, 0x00ee_8c00),
            (BINDING_VT + 0x28, 0x00ee_9870),
        ] {
            if slot.checked_add(8).is_none_or(|end| end > size)
                || read_copy::<usize>(base + slot) != Some(base + expected)
            {
                tracing::warn!(slot, "native cursor bindings skipped: vtable mismatch");
                return Err(());
            }
        }
        let definition = Box::leak(Box::new(Definition {
            vtable: base + FACTORY_VT,
            disabled: 0,
            reserved: [0; 7],
            mode: 6,
            reserved2: 0,
        })) as *mut Definition as usize;
        let expressions =
            SPECS.map(|spec| Box::leak(expression(spec.code)) as *mut Expression as usize);
        BRIDGE
            .set(Bridge {
                base,
                definition,
                expressions,
                ready: AtomicBool::new(false),
                stopped: AtomicBool::new(false),
                metadata_reported: AtomicBool::new(false),
                state: Mutex::new(State::default()),
            })
            .map_err(|_| ())?;
        tracing::warn!("native cursor logical binding diagnostic configured");
        Ok(())
    }

    pub(in super::super) fn buttons_ready() -> bool {
        BRIDGE
            .get()
            .is_none_or(|bridge| bridge.ready.load(Ordering::Acquire))
    }

    pub(in super::super) fn allow_value(code: u32, value: f32) -> bool {
        !positive_button(code, value)
            || BRIDGE
                .get()
                .is_none_or(|bridge| bridge.ready.load(Ordering::Acquire))
    }

    pub(in super::super) fn stop() {
        if let Some(bridge) = BRIDGE.get() {
            bridge.ready.store(false, Ordering::Release);
            bridge.stopped.store(true, Ordering::Release);
        }
    }

    pub(in super::super) fn replay_needed(code: u32) -> bool {
        let Some(bridge) = BRIDGE.get() else {
            return false;
        };
        if bridge.ready.load(Ordering::Acquire) || bridge.stopped.load(Ordering::Acquire) {
            return false;
        }
        let state = lock(&bridge.state);
        state.identity.is_some() && state.replay.needs(code)
    }

    pub(in super::super) fn coordinate_accepted(code: u32, frame: u8) {
        let Some(bridge) = BRIDGE.get() else { return };
        if bridge.ready.load(Ordering::Acquire) || bridge.stopped.load(Ordering::Acquire) {
            return;
        }
        let mut state = lock(&bridge.state);
        if state.identity.is_some() {
            state.replay.accepted(code, frame);
        }
    }

    fn binding_matches(bridge: &Bridge, index: usize, action: Action) -> bool {
        let Some(bytes) = read_bytes(action.binding, 0x60) else {
            return false;
        };
        usize_at(&bytes, 0) == Some(bridge.base + BINDING_VT)
            && usize_at(&bytes, 8) == Some(bridge.definition)
            && usize_at(&bytes, 0x10) == Some(bridge.expressions[index])
            && handle_at(&bytes, 0x18) == Some(action.handle)
            && u32_at(&bytes, 0x28) == Some(1)
            && u32_at(&bytes, 0x2c) == Some(1)
            && usize_at(&bytes, 0x30) == action.binding.checked_add(0x38)
            && u32_at(&bytes, 0x48) == Some(1)
            && u32_at(&bytes, 0x4c) == Some(1)
            && usize_at(&bytes, 0x50) == action.binding.checked_add(0x58)
            && u32_at(&bytes, 0x58) == Some(6)
    }

    fn actions(bridge: &Bridge) -> Option<(usize, [Action; COUNT])> {
        let header = read_copy::<[usize; 2]>(bridge.base + ACTIONS)?;
        let capacity = header[0] as u32;
        let count = (header[0] >> 32) as u32;
        if count == 0 || count > 4096 || capacity < count || capacity > 8192 {
            return None;
        }
        let data = header[1];
        data.checked_add(count as usize * ACTION_SIZE)?;
        let cached = read_copy::<[Handle; 6]>(bridge.base + HANDLES)?;
        let mut result = Vec::with_capacity(COUNT);
        for (index, spec) in SPECS.iter().enumerate() {
            let handle = cached[spec.cached_index];
            if u32::from(handle.index) >= count || handle.generation != cached[0].generation {
                return None;
            }
            let address = data.checked_add(usize::from(handle.index) * ACTION_SIZE)?;
            let bytes = read_bytes(address, ACTION_SIZE)?;
            let Some(mut action) = inspect_action(address, &bytes, handle, *spec) else {
                if !bridge.metadata_reported.swap(true, Ordering::AcqRel) {
                    let reason = if bytes[0x158] & 0x0e != 0x0a {
                        "action is not active and initialized"
                    } else if handle_at(&bytes, 0x12c) != Some(handle)
                        || u32_at(&bytes, 0x128) != Some(spec.hash)
                    {
                        "action identity changed"
                    } else if u32_at(&bytes, 0x14c) != Some(0) {
                        "action has native callbacks"
                    } else {
                        "action vector layout differs"
                    };
                    tracing::warn!(
                        action = spec.name,
                        reason,
                        ?handle,
                        raw_flags = u32_at(&bytes, 0x158),
                        binding_count = u32_at(&bytes, 4),
                        state_count = u32_at(&bytes, 0xd4),
                        "native cursor action metadata preflight rejected"
                    );
                }
                return None;
            };
            if action.binding != 0 && binding_matches(bridge, index, action) {
                action.slot = Slot::Ours;
            }
            result.push(action);
        }
        Some((data, result.try_into().ok()?))
    }

    // Run only before a new batch, under the consumer mutex. Parent release
    // bookkeeping covers our accepted events; these reads also reject retained
    // native button values or queued events from any other source.
    fn native_buttons_neutral(bridge: &Bridge) -> Option<bool> {
        let header = read_copy::<[usize; 2]>(bridge.base + PHYSICAL)?;
        let groups = header[0] as u32;
        let count = (header[0] >> 32) as u32;
        if groups > 256 || (groups != 0 && !groups.is_power_of_two()) || count > groups * 16 {
            return None;
        }
        if groups != 0 {
            let bytes = read_bytes(header[1], groups as usize * 0x790)?;
            for group in 0..groups as usize {
                let base = group * 0x790;
                for slot in 0..16 {
                    if bytes[base + slot] >= 0x80 {
                        continue;
                    }
                    let entry = base + 0x10 + slot * 0x78;
                    let code = u32_at(&bytes, entry)?;
                    if BUTTON_CODES.contains(&code) {
                        let record = entry + 8;
                        let value = f32_at(&bytes, record + 0x34)?;
                        if !value.is_finite()
                            || value != 0.0
                            || u32_at(&bytes, record + 0x4c)? != 0
                            || bytes[record + 0x6c] & 2 != 0
                        {
                            return Some(false);
                        }
                    }
                }
            }
        }
        let queue = read_copy::<[usize; 2]>(bridge.base + QUEUE)?;
        let count = (queue[1] & 0xffff) as usize;
        let capacity = ((queue[1] >> 16) & 0xffff) as usize;
        if count > 4096 || count > capacity {
            return None;
        }
        if count != 0 {
            let bytes = read_bytes(queue[0], count * 16)?;
            for event in bytes.chunks_exact(16) {
                if BUTTON_CODES.contains(&(u32_at(event, 0)? >> 8)) {
                    return Some(false);
                }
            }
        }
        Some(true)
    }

    fn fail(bridge: &Bridge, reason: &'static str) {
        bridge.ready.store(false, Ordering::Release);
        if !bridge.stopped.swap(true, Ordering::AcqRel) {
            tracing::warn!(reason, "native cursor logical binding diagnostic stopped");
        }
    }

    /// Caller holds the native consumer mutex, on its existing update worker.
    /// No Rust guard survives any factory/attach/register/destructor call.
    pub(in super::super) fn update_under_lock(base: usize, buttons_neutral: bool) {
        let Some(bridge) = BRIDGE.get() else { return };
        if base != bridge.base || bridge.stopped.load(Ordering::Acquire) {
            return;
        }
        let Some((table, before)) = actions(bridge) else {
            bridge.ready.store(false, Ordering::Release);
            // Normal configuration construction can temporarily have no table
            // or handles; never retain old native pointers through that gap.
            let mut state = lock(&bridge.state);
            state.identity = None;
            state.replay = Replay::default();
            return;
        };
        let decision = decide(before.map(|action| action.slot), buttons_neutral);
        match decision {
            Decision::Stop => {
                fail(bridge, "foreign mapping");
                return;
            }
            Decision::Wait => {
                bridge.ready.store(false, Ordering::Release);
                return;
            }
            Decision::Install(mask) => {
                bridge.ready.store(false, Ordering::Release);
                let host_neutral = super::super::super::pc::pointer_snapshot()
                    .is_none_or(|pointer| pointer.buttons & 0x1f == 0);
                if !host_neutral || native_buttons_neutral(bridge) != Some(true) {
                    return;
                }
                let factory: Factory = unsafe { std::mem::transmute(base + FACTORY) };
                let attach: Attach = unsafe { std::mem::transmute(base + ATTACH) };
                let register: Register = unsafe { std::mem::transmute(base + REGISTER) };
                let destroy: Destroy = unsafe { std::mem::transmute(base + DESTROY) };
                let mut created = [0usize; COUNT];
                // Allocate and validate the entire batch before publishing any.
                for index in 0..COUNT {
                    if mask & (1 << index) == 0 {
                        continue;
                    }
                    let binding = unsafe {
                        factory(
                            bridge.definition,
                            bridge.expressions[index],
                            &before[index].handle,
                        )
                    };
                    if binding == 0 {
                        for old in created.into_iter().filter(|v| *v != 0) {
                            unsafe { destroy(old, 1) };
                        }
                        fail(bridge, "native binding allocation failed before attachment");
                        return;
                    }
                    let candidate = Action {
                        binding,
                        ..before[index]
                    };
                    if !binding_matches(bridge, index, candidate)
                        || read_copy::<u32>(binding + 0x1c) != Some(8)
                    {
                        // Only previously validated native objects may be freed.
                        for old in created.into_iter().filter(|v| *v != 0) {
                            unsafe { destroy(old, 1) };
                        }
                        fail(
                            bridge,
                            "native factory result did not match validated layout",
                        );
                        return;
                    }
                    created[index] = binding;
                }
                // No callbacks are installed on the validated actions, and the
                // same native mutex guards this whole transaction.
                let Some((now_table, now)) = actions(bridge) else {
                    for old in created.into_iter().filter(|v| *v != 0) {
                        unsafe { destroy(old, 1) };
                    }
                    fail(bridge, "action metadata changed during allocation");
                    return;
                };
                if table != now_table
                    || before.iter().zip(now).any(|(old, now)| {
                        old.address != now.address
                            || old.handle != now.handle
                            || old.binding != now.binding
                            || old.slot != now.slot
                    })
                {
                    for old in created.into_iter().filter(|v| *v != 0) {
                        unsafe { destroy(old, 1) };
                    }
                    fail(bridge, "action generation changed during allocation");
                    return;
                }
                for index in 0..COUNT {
                    if created[index] == 0 {
                        continue;
                    }
                    unsafe { attach(before[index].address, created[index]) };
                    // Once passed to attach, the title owns this pointer.
                    let attached = created[index];
                    created[index] = 0;
                    let confirmed = read_copy::<u32>(before[index].address + 4) == Some(1)
                        && read_copy::<usize>(before[index].address + 0x10) == Some(attached);
                    if !confirmed {
                        for old in created.into_iter().filter(|v| *v != 0) {
                            unsafe { destroy(old, 1) };
                        }
                        fail(
                            bridge,
                            "native attachment not confirmed; buttons remain blocked",
                        );
                        return;
                    }
                    unsafe { register(before[index].address) };
                    // Registering against a nonzero physical cache intentionally
                    // suppresses held buttons (state3). Absolute coordinates
                    // have no neutral gesture: release that suppression only
                    // for our two axes using the title's own reset method.
                    let binding_state = read_copy::<u32>(attached + 0x1c);
                    if binding_state
                        .is_some_and(|state| absolute_axis_needs_reset(SPECS[index].code, state))
                    {
                        let reset: Register = unsafe { std::mem::transmute(base + RESET) };
                        unsafe { reset(attached) };
                        if read_copy::<u32>(attached + 0x1c) != Some(4) {
                            for old in created.into_iter().filter(|v| *v != 0) {
                                unsafe { destroy(old, 1) };
                            }
                            fail(bridge, "absolute cursor binding reset was not confirmed");
                            return;
                        }
                    }
                }
                let mut state = lock(&bridge.state);
                state.batches = state.batches.saturating_add(1);
                state.identity = None;
                state.replay = Replay::default();
                tracing::info!(
                    mask,
                    batch = state.batches,
                    "native cursor bindings attached; waiting for coordinate replay"
                );
            }
            Decision::Keep => {}
        }
        let Some((table, current)) = actions(bridge) else {
            bridge.ready.store(false, Ordering::Release);
            return;
        };
        if current.iter().any(|action| action.slot != Slot::Ours) {
            fail(
                bridge,
                "full binding set did not survive native registration",
            );
            return;
        }
        let Some(frame) = read_copy::<u8>(base + INPUT_FRAME) else {
            bridge.ready.store(false, Ordering::Release);
            return;
        };
        let identity = Identity {
            table,
            handles: current.map(|action| action.handle),
            bindings: current.map(|action| action.binding),
        };
        let values = current.map(|action| {
            [
                action.value.to_bits(),
                read_copy::<f32>(action.binding + 0x3c)
                    .unwrap_or(f32::NAN)
                    .to_bits(),
            ]
        });
        let (ready, changed, batches) = {
            let mut state = lock(&bridge.state);
            if state.identity != Some(identity) {
                state.identity = Some(identity);
                state.replay = Replay::default();
                bridge.ready.store(false, Ordering::Release);
            }
            // Consumption is monotonic for this identity. The native counter
            // wraps every 256 frames; it must not revoke an earlier receipt.
            let ready = bridge.ready.load(Ordering::Acquire) || state.replay.completed(frame);
            let changed = state.last_values != Some(values) && state.logs < 48;
            state.last_values = Some(values);
            if changed {
                state.logs += 1;
            }
            (ready, changed, state.batches)
        };
        let previous = bridge.ready.swap(ready, Ordering::AcqRel);
        if changed || ready != previous {
            let action_values = values.map(|value| f32::from_bits(value[0]));
            let binding_values = values.map(|value| f32::from_bits(value[1]));
            tracing::info!(input_frame = frame, ready, batches,
                action_values = ?action_values, binding_values = ?binding_values,
                "native cursor logical values: X,Y,accept,cancel");
        }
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
pub(super) use platform::{
    allow_value, buttons_ready, configure, coordinate_accepted, replay_needed, stop,
    update_under_lock,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn put32(bytes: &mut [u8], at: usize, value: u32) {
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn put64(bytes: &mut [u8], at: usize, value: usize) {
        bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    fn action() -> (usize, Handle, [u8; ACTION_SIZE]) {
        let at = 0x10_0000;
        let handle = Handle {
            index: 480,
            generation: 2,
            reserved: 0,
        };
        let mut bytes = [0; ACTION_SIZE];
        put32(&mut bytes, 0, 1);
        put64(&mut bytes, 8, at + 0x10);
        put32(&mut bytes, 0x18, 1);
        put64(&mut bytes, 0x20, at + 0x28);
        put32(&mut bytes, 0xd0, 1);
        put32(&mut bytes, 0xd4, 1);
        put64(&mut bytes, 0xd8, at + 0xe0);
        put32(&mut bytes, 0x128, SPECS[0].hash);
        bytes[0x12c..0x130].copy_from_slice(&[0xe0, 1, 2, 0]);
        put32(&mut bytes, 0x130, 1);
        put32(&mut bytes, 0x158, 0x0a);
        (at, handle, bytes)
    }

    #[test]
    fn native_borrowed_metadata_layouts_and_expression_pointer() {
        assert_eq!(std::mem::size_of::<Definition>(), 24);
        assert_eq!(std::mem::offset_of!(Definition, mode), 16);
        assert_eq!(std::mem::size_of::<Handle>(), 4);
        assert_eq!(std::mem::size_of::<PhysicalExpression>(), 12);
        assert_eq!(std::mem::offset_of!(Expression, inline), 16);
        let expr = expression(0x2000);
        assert_eq!(expr.entries, std::ptr::addr_of!(expr.inline) as usize);
        assert_eq!(expr.inline.secondary, 0xf000);
        assert_eq!(expr.inline.flags, 0);
    }

    #[test]
    fn all_four_slots_preflight_before_install_and_foreign_is_preserved() {
        assert_eq!(decide([Slot::Empty; 4], true), Decision::Install(15));
        assert_eq!(
            decide([Slot::Ours, Slot::Empty, Slot::Ours, Slot::Empty], true),
            Decision::Install(10)
        );
        assert_eq!(
            decide([Slot::Empty, Slot::Foreign, Slot::Empty, Slot::Empty], true),
            Decision::Stop
        );
        assert_eq!(decide([Slot::Ours; 4], true), Decision::Keep);
    }

    #[test]
    fn held_press_defers_attachment_and_rebuilds_do_not_disable_owned_bindings() {
        assert_eq!(decide([Slot::Empty; 4], false), Decision::Wait);
        assert_eq!(decide([Slot::Ours; 4], false), Decision::Keep);
        // Native ownership frees each old batch during a configuration reload.
        // A long-running session must still attach after more than eight reloads.
        let mut state = State::default();
        for _ in 0..32 {
            assert_eq!(decide([Slot::Empty; 4], true), Decision::Install(15));
            state.batches = state.batches.saturating_add(1);
            assert_eq!(decide([Slot::Ours; 4], true), Decision::Keep);
        }
        assert_eq!(state.batches, 32);
        state.batches = u32::MAX;
        state.batches = state.batches.saturating_add(1);
        assert_eq!(state.batches, u32::MAX);
        assert_eq!(decide([Slot::Empty; 4], true), Decision::Install(15));
        assert_eq!(decide([Slot::Foreign; 4], true), Decision::Stop);
    }

    #[test]
    fn action_hash_handle_and_inline_capacity_guards() {
        let (at, handle, bytes) = action();
        assert_eq!(
            inspect_action(at, &bytes, handle, SPECS[0]).unwrap().slot,
            Slot::Empty
        );
        for offset in [
            0, 8, 0x18, 0x20, 0xd0, 0xd4, 0xd8, 0x128, 0x12c, 0x14c, 0x158,
        ] {
            let mut bad = bytes;
            bad[offset] ^= if offset == 0x158 { 2 } else { 1 };
            assert!(
                inspect_action(at, &bad, handle, SPECS[0]).is_none(),
                "offset{offset:x}"
            );
        }
    }

    #[test]
    fn native_context_changes_preserve_binding_identity_and_all_input_bytes() {
        let (at, handle, original) = action();
        let offsets = [0x130, 0x134, 0x138, 0x13c, 0x140, 0x144];
        for masks in [
            [1, 0, 0, 0, 0, 0],
            [1, 16, 0, 0, 0, 0], // Captured LIVE09 pause context.
            [0x8000_0001, 0x8000_0000, 0x20, 0x100, 0x40, 0x200],
            [0, 0, u32::MAX, u32::MAX, u32::MAX, u32::MAX],
        ] {
            for attached in [false, true] {
                let mut bytes = original;
                for (offset, mask) in offsets.into_iter().zip(masks) {
                    put32(&mut bytes, offset, mask);
                }
                if attached {
                    put32(&mut bytes, 4, 1);
                    put64(&mut bytes, 0x10, 0x20_0000);
                    put32(&mut bytes, 0x1c, 1);
                    put32(&mut bytes, 0x28, SPECS[0].code);
                }
                let before = bytes;
                let inspected = inspect_action(at, &bytes, handle, SPECS[0]).unwrap();
                assert_eq!(inspected.handle, handle);
                assert_eq!(inspected.binding, if attached { 0x20_0000 } else { 0 });
                assert_eq!(bytes, before);
                // Native context filtering may disable an action. The active
                // configuration guard still blocks it; we never override that.
                bytes[0x158] &= !2;
                assert!(inspect_action(at, &bytes, handle, SPECS[0]).is_none());
            }
        }
    }

    #[test]
    fn native_flags_ignore_only_constructor_preserved_bits_and_padding() {
        let (at, handle, original) = action();
        // Captured LIVE07 values plus maximal nonzero allocator padding.
        for raw in [
            0x0012_6fea,
            0x0003_162a,
            0x0011_a8ea,
            0x0002_9a0a,
            0xffff_ffea,
        ] {
            let mut bytes = original;
            put32(&mut bytes, 0x158, raw);
            assert_eq!(
                inspect_action(at, &bytes, handle, SPECS[0]).unwrap().slot,
                Slot::Empty
            );
        }
        // Only the three configuration bits participate in the preflight.
        for bit in [1, 2, 3] {
            let mut bytes = original;
            put32(&mut bytes, 0x158, 0xffff_ffea ^ (1 << bit));
            assert!(inspect_action(at, &bytes, handle, SPECS[0]).is_none());
        }
    }

    #[test]
    fn current_and_previous_activity_cycle_preserves_owned_button_identity() {
        let (at, handle, mut bytes) = action();
        // An attached button follows the same activity cycle as the axes:
        // neutral, current press, current+previous held, previous release,
        // then neutral. Value/frame flags must not revoke ownership.
        let spec = SPECS[2];
        put32(&mut bytes, 0x128, spec.hash);
        put32(&mut bytes, 4, 1);
        put64(&mut bytes, 0x10, 0x20_0000);
        put32(&mut bytes, 0x1c, 1);
        put32(&mut bytes, 0x28, spec.code);
        for (flags, value) in [
            (0x0a, 0.0_f32),
            (0x0b, 1.0),
            (0x1b, 1.0),
            (0x1a, 0.0),
            (0x0a, 0.0),
        ] {
            put32(&mut bytes, 0x158, 0xffff_ffe0 | flags);
            put32(&mut bytes, 0xe4, value.to_bits());
            let inspected = inspect_action(at, &bytes, handle, spec).unwrap();
            assert_eq!(inspected.binding, 0x20_0000);
            assert_eq!(inspected.handle, handle);
            assert_eq!(inspected.value, value);
            assert_eq!(inspected.slot, Slot::Foreign);
        }
    }

    #[test]
    fn coordinate_replay_waits_for_both_complete_native_frames() {
        let mut replay = Replay::default();
        assert!(!replay.completed(5));
        replay.accepted(0x2000, 5);
        assert!(!replay.completed(6));
        replay.accepted(0x2001, 6);
        assert!(!replay.completed(6));
        assert!(replay.completed(7));
        assert!(!replay.needs(0x2000));
        // A duplicate replay cannot move the original consumption baseline.
        replay.accepted(0x2000, 7);
        assert!(replay.completed(7));
    }

    #[test]
    fn coordinate_replay_wrap_and_rebuild_do_not_reuse_old_acknowledgments() {
        let mut replay = Replay::default();
        replay.accepted(0x2000, 255);
        replay.accepted(0x2001, 255);
        assert!(!replay.completed(255));
        assert!(replay.completed(0));
        replay = Replay::default();
        assert!(!replay.completed(0));
        assert!(replay.needs(0x2000));
    }

    #[test]
    fn absolute_axis_reload_reset_never_rearms_a_button() {
        assert!(absolute_axis_needs_reset(0x2000, 3));
        assert!(absolute_axis_needs_reset(0x2001, 3));
        for code in BUTTON_CODES {
            assert!(!absolute_axis_needs_reset(code, 3));
        }
        for state in [0, 1, 2, 4, 5, 6, 7, 8] {
            assert!(!absolute_axis_needs_reset(0x2000, state));
        }
    }

    #[test]
    fn partial_coordinate_setup_blocks_only_positive_mouse_buttons() {
        for code in BUTTON_CODES {
            assert!(positive_button(code, 1.0));
            assert!(!positive_button(code, 0.0));
        }
        for code in [0x2000, 0x2001, 0x2003, 0x1008, 0x3006, 0x41] {
            assert!(!positive_button(code, 1.0));
        }
    }
}
