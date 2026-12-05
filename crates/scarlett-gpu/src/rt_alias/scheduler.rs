//! Exclusive activation timeline. Signals are serialized with Execute.
#![allow(dead_code)]
use super::{allocator::Error, registry::Error as RegistryError};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}},
};
use windows::{Win32::Graphics::Direct3D12::*, core::Interface};
type Result<T> = std::result::Result<T, Error>;
pub(super) static SHARED: Mutex<Option<Scheduler>> = Mutex::new(None);
pub(super) static QUEUES: AtomicU64 = AtomicU64::new(0);
pub(super) static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
pub(super) static RECOVERIES: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
pub(super) static INJECT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
// Closed lists and their allocators are pooled as one unit. Only a
// completed activation may return a pair. Reset occurs at checkout.
pub(super) struct Pair {
    pub allocator: ID3D12CommandAllocator,
    pub list: ID3D12GraphicsCommandList,
}
static POOL: Mutex<Vec<Pair>> = Mutex::new(Vec::new());
pub(super) static PAIRS_CREATED: AtomicU64 = AtomicU64::new(0);
pub(super) static PAIRS_REUSED: AtomicU64 = AtomicU64::new(0);
const POOL_CAP: usize = 32;
#[cfg(feature = "diagnostics")]
pub(super) fn report() {
    let idle = POOL.try_lock().ok().map(|p| p.len());
    tracing::info!(
        queues = QUEUES.load(Relaxed),
        submissions = SUBMISSIONS.load(Relaxed),
        recovery_signals = RECOVERIES.load(Relaxed),
        pairs_created = PAIRS_CREATED.load(Relaxed),
        pairs_reused = PAIRS_REUSED.load(Relaxed),
        ?idle,
        pool_cap = POOL_CAP,
        "private activation scheduler"
    );
}
pub(super) fn take_pair(device: &ID3D12Device) -> Result<Pair> {
    let pair = POOL.lock().map_err(|_| RegistryError::Poisoned)?.pop();
    if let Some(pair) = pair {
        // SAFETY: returned only after completion on the shared queue.
        unsafe {
            pair.allocator.Reset()?;
            pair.list.Reset(&pair.allocator, None)?;
        }
        PAIRS_REUSED.fetch_add(1, Relaxed);
        return Ok(pair);
    }
    let allocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }?;
    let list =
        unsafe { device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None) }?;
    PAIRS_CREATED.fetch_add(1, Relaxed);
    Ok(Pair { allocator, list })
}
/// SAFETY: the pair's exact fence has completed and the device is live.
pub(super) unsafe fn return_pair(pair: Pair) {
    if let Ok(mut pool) = POOL.try_lock() {
        if pool.len() < POOL_CAP {
            pool.push(pair);
        }
    }
}
/// Shared only by tickets of this private queue/fence generation. The
/// scheduler publishes coverage after successful queue Signal, never on a
/// failed Signal, a CPU event wake, or a guessed completion value.
#[derive(Default)]
pub(super) struct SignalCoverage(AtomicU64);
impl SignalCoverage {
    fn publish(&self, value: u64) {
        debug_assert!(value != 0 && value != u64::MAX);
        self.0.fetch_max(value, Release);
    }

    pub(super) fn covers(&self, value: u64) -> bool {
        value != 0 && value != u64::MAX && self.0.load(Acquire) >= value
    }
}

pub(super) struct Scheduler {
    device: ID3D12Device,
    pub queue: ID3D12CommandQueue,
    pub fence: ID3D12Fence,
    next: u64,
    recovery: bool,
    coverage: Arc<SignalCoverage>,
}
impl Scheduler {
    pub fn new(device: &ID3D12Device) -> Result<Self> {
        let queue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }?;
        let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }?;
        QUEUES.fetch_add(1, Relaxed);
        Ok(Self {
            device: device.clone(),
            queue,
            fence,
            next: 1,
            recovery: false,
            coverage: Arc::new(SignalCoverage::default()),
        })
    }
    pub fn matches(&self, device: &ID3D12Device) -> bool {
        self.device.as_raw() == device.as_raw()
    }
    pub(super) fn coverage(&self) -> Arc<SignalCoverage> {
        self.coverage.clone()
    }
    pub fn value(&mut self) -> Result<u64> {
        let v = self.next;
        self.next = v
            .checked_add(1)
            .filter(|n| *n != u64::MAX)
            .ok_or(RegistryError::Overflow)?;
        Ok(v)
    }
    // SAFETY: caller holds SHARED lock and retains all native operands.
    pub unsafe fn execute(&mut self, list: ID3D12CommandList, value: u64) -> Result<()> {
        self.recovery = true;
        unsafe { self.queue.ExecuteCommandLists(&[Some(list)]) };
        SUBMISSIONS.fetch_add(1, Relaxed);
        #[cfg(test)]
        if INJECT.swap(false, Relaxed) {
            return Err(RegistryError::UnknownFence.into());
        }
        unsafe { self.queue.Signal(&self.fence, value) }?;
        self.coverage.publish(value);
        self.recovery = false;
        Ok(())
    }
    // The fence is exclusive: a later successful Signal covers previous
    // Execute even when its original Signal was missing. No CPU wait.
    pub fn recover(&mut self) {
        if !self.recovery || unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            return;
        }
        let Ok(value) = self.value() else {
            return;
        };
        if unsafe { self.queue.Signal(&self.fence, value) }.is_ok() {
            self.coverage.publish(value);
            self.recovery = false;
            RECOVERIES.fetch_add(1, Relaxed);
        }
    }
}

#[cfg(test)]
mod coverage_tests {
    use super::*;
    #[test]
    fn coverage_requires_successful_signal_on_same_generation() {
        let first = Arc::new(SignalCoverage::default());
        let ticket = first.clone();
        let other = SignalCoverage::default();
        assert!(!ticket.covers(1));
        assert!(!ticket.covers(0));
        first.publish(3);
        assert!(ticket.covers(1));
        assert!(ticket.covers(3));
        assert!(!ticket.covers(4));
        assert!(!ticket.covers(u64::MAX));
        assert!(!other.covers(1));
    }
}
