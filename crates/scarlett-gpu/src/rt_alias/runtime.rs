//! Opt-in observation of actual D3D12 submission and readback lifetimes.
//! This is not an allocation ownership proof: unobserved descriptor paths,
//! auxiliary work and future recording must still deny physical reuse.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12Device, ID3D12Fence};
use windows::core::Interface;

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
static TOKEN_OBSERVATIONS: AtomicU64 = AtomicU64::new(0);
static DESCRIPTOR_OBSERVATIONS: AtomicU64 = AtomicU64::new(0);
static UNKNOWN_DESCRIPTOR_GENERATIONS: AtomicU64 = AtomicU64::new(0);
static GUEST_UNKNOWN: AtomicU64 = AtomicU64::new(0);
static GUEST_RESERVED: AtomicU64 = AtomicU64::new(0);
pub(super) fn guest_fallback(reason: super::policy::Reason) {
    match reason {
        super::policy::Reason::Reserved => {
            GUEST_RESERVED.fetch_add(1, Relaxed);
        }
        _ => {
            GUEST_UNKNOWN.fetch_add(1, Relaxed);
        }
    }
}

pub(crate) fn native_token(guest: usize, generation: u64, serial: u64) {
    if !enabled() {
        return;
    }
    TOKEN_OBSERVATIONS.fetch_add(1, Relaxed);
    tracing::trace!(
        guest,
        generation,
        serial,
        "rt alias native token observation"
    );
}
pub(crate) fn descriptor(
    guest: usize,
    generation: Option<u64>,
    serial: u64,
    slot: usize,
    kind: &'static str,
) {
    if !enabled() {
        return;
    }
    DESCRIPTOR_OBSERVATIONS.fetch_add(1, Relaxed);
    if generation.is_none() {
        UNKNOWN_DESCRIPTOR_GENERATIONS.fetch_add(1, Relaxed);
    }
    tracing::trace!(
        guest,
        ?generation,
        serial,
        slot,
        kind,
        "rt alias descriptor materialization observation"
    );
}

type Key = (usize, usize, usize);
struct Timeline {
    // Retain identities so a recycled COM address cannot impersonate a fence.
    _device: ID3D12Device,
    _queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    last_signal: u64,
    completed: u64,
    invalid: bool,
}
#[derive(Default)]
struct State {
    timelines: BTreeMap<Key, Timeline>,
    uses: BTreeMap<u64, BTreeMap<Key, u64>>,
    readbacks: BTreeMap<u64, u64>,
    removed_devices: BTreeSet<usize>,
    slots: BTreeMap<(u64, u32), usize>,
    observations: u64,
    drops_with_pending: u64,
}
fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(Default::default)
}
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_RT_ALIAS_AUDIT").is_some_and(|v| v == "1"))
}
fn key(device: &ID3D12Device, queue: &ID3D12CommandQueue, fence: &ID3D12Fence) -> Key {
    (
        device.as_raw() as usize,
        queue.as_raw() as usize,
        fence.as_raw() as usize,
    )
}
// Called only after a successful queue Signal. Never infer completion here.
pub(crate) fn submitted(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    fence: &ID3D12Fence,
    value: u64,
    serials: impl IntoIterator<Item = u64>,
) {
    if !enabled() {
        return;
    }
    let Ok(mut s) = state().lock() else {
        return;
    };
    let k = key(device, queue, fence);
    let t = s.timelines.entry(k).or_insert_with(|| Timeline {
        _device: device.clone(),
        _queue: queue.clone(),
        fence: fence.clone(),
        last_signal: 0,
        completed: 0,
        invalid: false,
    });
    if value == 0 || value == u64::MAX || value < t.last_signal {
        t.invalid = true;
    }
    t.last_signal = t.last_signal.max(value);
    for serial in serials {
        s.uses
            .entry(serial)
            .or_default()
            .entry(k)
            .and_modify(|v| *v = (*v).max(value))
            .or_insert(value);
    }
    s.observations = s.observations.saturating_add(1);
}
// Current slot ownership only; retirement and recorded-list coverage are separate.
pub(crate) fn descriptor_slot(
    heap: u64,
    index: u32,
    resource: Option<&windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
) {
    if !enabled() {
        return;
    }
    let raw = resource
        .filter(|r| super::writable(unsafe { r.GetDesc() }.Flags.0 as u32))
        .map(|r| r.as_raw() as usize);
    if let Ok(mut s) = state().lock() {
        match raw {
            Some(raw) => {
                s.slots.insert((heap, index), raw);
            }
            None => {
                s.slots.remove(&(heap, index));
            }
        }
    }
}
pub(crate) fn descriptor_heap_dropped(heap: u64) {
    if !enabled() {
        return;
    }
    if let Ok(mut s) = state().lock() {
        s.slots.retain(|(id, _), _| *id != heap);
    }
}
fn refresh(s: &mut State) {
    // Only audit reporting/drop; no waits or queue submissions.
    for (k, t) in &mut s.timelines {
        // SAFETY: retained, live COM fence/device.
        let done = unsafe { t.fence.GetCompletedValue() };
        if done == u64::MAX || unsafe { t._device.GetDeviceRemovedReason() }.is_err() {
            t.invalid = true;
            s.removed_devices.insert(k.0);
        } else if done < t.completed {
            t.invalid = true;
        } else {
            t.completed = done;
        }
    }
}
fn pending(s: &State, dependencies: &BTreeMap<Key, u64>) -> bool {
    dependencies.iter().any(|(k, v)| {
        s.removed_devices.contains(&k.0)
            || s.timelines
                .get(k)
                .is_none_or(|t| t.invalid || t.completed < *v)
    })
}
pub(crate) fn dropped(serial: u64) {
    if !enabled() {
        return;
    }
    let Ok(mut s) = state().lock() else {
        return;
    };
    if let Some(deps) = s.uses.remove(&serial) {
        refresh(&mut s);
        if pending(&s, &deps) {
            s.drops_with_pending = s.drops_with_pending.saturating_add(1);
        }
    }
}
pub(crate) struct ReadbackLease {
    serial: u64,
}
impl ReadbackLease {
    pub(crate) fn new(serial: u64) -> Option<Self> {
        if !enabled() {
            return None;
        }
        let mut s = state().lock().ok()?;
        let n = s.readbacks.entry(serial).or_default();
        *n = n.checked_add(1)?;
        Some(Self { serial })
    }
}
impl Drop for ReadbackLease {
    fn drop(&mut self) {
        let Ok(mut s) = state().lock() else {
            return;
        };
        if let Some(n) = s.readbacks.get_mut(&self.serial) {
            *n -= 1;
            if *n == 0 {
                s.readbacks.remove(&self.serial);
            }
        }
    }
}
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    if !enabled() {
        return;
    }
    super::generations::report();
    super::scheduler::report();
    super::arena::report();
    super::backing::report();
    super::snapshot_flight::report();
    let Ok(mut s) = state().lock() else {
        return;
    };
    refresh(&mut s);
    let pending_resources = s.uses.values().filter(|d| pending(&s, d)).count();
    tracing::info!(
        timelines = s.timelines.len(),
        observed_submissions = s.observations,
        observed_backings = s.uses.len(),
        pending_resources,
        outstanding_readback_tickets = s.readbacks.values().sum::<u64>(),
        drops_with_pending = s.drops_with_pending,
        removed_devices = s.removed_devices.len(),
        native_tokens = TOKEN_OBSERVATIONS.load(Relaxed),
        descriptor_materializations = DESCRIPTOR_OBSERVATIONS.load(Relaxed),
        unknown_descriptor_generations = UNKNOWN_DESCRIPTOR_GENERATIONS.load(Relaxed),
        current_writable_descriptor_slots = s.slots.len(),
        guest_committed_fallbacks = GUEST_UNKNOWN.load(Relaxed),
        guest_reserved_exclusions = GUEST_RESERVED.load(Relaxed),
        private_heap_bytes = super::allocator::live_heap_bytes(),
        physical_aliasing_enabled = false,
        "rt alias runtime observations (not complete ownership evidence)"
    );
}
