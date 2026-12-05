//! Retirement of physical shader-directory pages.
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Weak};

pub(crate) struct PageEpoch {
    pub(crate) generation: u64,
}

pub(super) struct PageEpochs {
    current: Arc<PageEpoch>,
    previous: BTreeMap<u64, Weak<PageEpoch>>,
    retired: VecDeque<(u64, usize, usize)>,
}

impl Default for PageEpochs {
    fn default() -> Self {
        Self {
            current: Arc::new(PageEpoch { generation: 1 }),
            previous: BTreeMap::new(),
            retired: VecDeque::new(),
        }
    }
}
impl PageEpochs {
    pub(super) fn pin(&self) -> Arc<PageEpoch> {
        self.current.clone()
    }

    pub(super) fn retire(&mut self, copy: usize, at: usize) {
        let generation = self.current.generation;
        let next = generation
            .checked_add(1)
            .expect("shader memory epoch exhausted");
        // New recording pins cannot be attached to a retired epoch.
        if Arc::strong_count(&self.current) > 1 {
            self.previous
                .insert(generation, Arc::downgrade(&self.current));
        }
        self.current = Arc::new(PageEpoch { generation: next });
        self.retired.push_back((generation, copy, at));
    }

    pub(super) fn collect(&mut self, free: &mut Vec<(usize, usize)>) {
        // A weak epoch which has no owners can never become live again.
        // Retirements are ordered. Do not scan a large blocked quarantine
        // on every draw while an old recording remains alive.
        while self
            .previous
            .first_key_value()
            .is_some_and(|(_, p)| p.strong_count() == 0)
        {
            self.previous.pop_first();
        }
        let oldest = self
            .previous
            .first_key_value()
            .map_or(self.current.generation, |(&n, _)| n);
        while self
            .retired
            .front()
            .is_some_and(|&(generation, _, _)| generation < oldest)
        {
            let (_, copy, at) = self.retired.pop_front().unwrap();
            free.push((copy, at));
        }
    }

    pub(super) fn pending(&self) -> usize {
        self.retired.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retirement_waits_for_recorded_and_submitted_owners() {
        let mut epochs = PageEpochs::default();
        let mut free = Vec::new();
        let recording = epochs.pin();
        let gpu1 = recording.clone();
        let gpu2 = recording.clone();
        epochs.retire(3, 65536);
        let new_recording = epochs.pin();
        assert_ne!(recording.generation, new_recording.generation);
        epochs.collect(&mut free);
        assert!(free.is_empty());
        drop(recording);
        drop(gpu1);
        epochs.collect(&mut free);
        assert!(free.is_empty());
        drop(gpu2);
        epochs.collect(&mut free);
        assert_eq!(free, [(3, 65536)]);
        epochs.collect(&mut free);
        assert_eq!(free.len(), 1);
        assert_eq!(epochs.pending(), 0);
    }
    #[test]
    fn an_old_recording_may_access_pages_published_in_later_epochs() {
        let mut epochs = PageEpochs::default();
        let mut free = Vec::new();
        let old = epochs.pin();
        epochs.retire(0, 0);
        let new = epochs.pin();
        epochs.retire(0, 65536);
        drop(new);
        epochs.collect(&mut free);
        assert!(free.is_empty());
        drop(old);
        epochs.collect(&mut free);
        assert_eq!(free, [(0, 0), (0, 65536)]);
    }
    #[test]
    fn no_owner_and_discarded_recording_release_exactly_once() {
        let mut epochs = PageEpochs::default();
        let mut free = Vec::new();
        epochs.retire(1, 32);
        epochs.collect(&mut free);
        assert_eq!(free, [(1, 32)]);
        let discarded = epochs.pin();
        epochs.retire(1, 64);
        epochs.collect(&mut free);
        assert_eq!(free.len(), 1);
        drop(discarded);
        epochs.collect(&mut free);
        assert_eq!(free, [(1, 32), (1, 64)]);
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn pc_page_fence_probe() -> Result<(), String> {
    use windows::Win32::Graphics::Direct3D12::*;
    let host = crate::host::made_host().ok_or("native device")?;
    let device = &host.device;
    let mut epochs = PageEpochs::default();
    let mut free = Vec::new();
    let recording = epochs.pin();
    let mut pending = Vec::new();
    // Two distinct queue/fence identities, each held behind its own gate.
    // The test uses production Audit retention and quarantine, not a
    // simulated completed fence or a frame counter.
    for _ in 0..2 {
        let q: ID3D12CommandQueue = unsafe {
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }
        .map_err(|e| e.to_string())?;
        let fence: ID3D12Fence =
            unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(|e| e.to_string())?;
        let gate: ID3D12Fence =
            unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(|e| e.to_string())?;
        pending.push((q, fence, gate));
    }
    let mut submitted = Vec::new();
    for (q, fence, gate) in pending {
        let mut audit = crate::fence_ownership::Audit::begin(
            &fence,
            1,
            0,
            std::iter::empty::<&ID3D12Resource>(),
        );
        audit.retain_memory_epochs(&fence, vec![recording.clone()]);
        unsafe {
            if q.Wait(&gate, 1).is_err() || q.Signal(&fence, 1).is_err() {
                std::process::abort();
            }
        }
        audit.mark_signalled();
        submitted.push((q, fence, gate, audit));
    }
    epochs.retire(7, 65536);
    drop(recording);
    // Transfer the exact pin ownership to the normal unresolved-flight path.
    let pending: Vec<_> = submitted
        .into_iter()
        .map(|(q, f, g, audit)| {
            drop(audit);
            (q, f, g)
        })
        .collect();
    crate::fence_ownership::pump_quarantine();
    epochs.collect(&mut free);
    let mut valid = free.is_empty();
    for (i, (_, fence, gate)) in pending.iter().enumerate() {
        if unsafe { gate.Signal(1) }.is_err() {
            std::process::abort();
        }
        let start = std::time::Instant::now();
        loop {
            let v = unsafe { fence.GetCompletedValue() };
            if v == u64::MAX || start.elapsed() > std::time::Duration::from_secs(10) {
                std::process::abort();
            }
            if v >= 1 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        if unsafe { device.GetDeviceRemovedReason() }.is_err() {
            std::process::abort();
        }
        // Pump may recover a different bounded batch before this one.
        for _ in 0..4 {
            crate::fence_ownership::pump_quarantine();
        }
        epochs.collect(&mut free);
        valid &= if i == 0 {
            free.is_empty()
        } else {
            free == [(7, 65536)]
        };
    }
    if !valid {
        return Err("page reuse before all exact GPU fences".into());
    }
    println!(
        "PC_PAGE_FENCE_PROBE PASS: physical page retained through two independent signalled GPU fences, reused once after both"
    );
    Ok(())
}
