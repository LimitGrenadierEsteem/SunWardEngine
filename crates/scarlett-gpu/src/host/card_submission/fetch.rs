//! Exact readback copy runs and one verified fence-completion path.
use super::*;

#[derive(Clone, Copy)]
pub(super) enum WaitKind {
    Direct,
    RelayCopy,
    RelayDirect,
}
impl WaitKind {
    fn name(self) -> &'static str {
        match self {
            Self::Direct => "card fetch",
            Self::RelayCopy => "relay copy fetch",
            Self::RelayDirect => "relay direct fetch",
        }
    }
    fn direct(self) -> bool {
        matches!(self, Self::Direct)
    }
}

#[cfg(test)]
static EVENT_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Host {
    /// The caller has already signalled this fence (or inserted the full
    /// GPU handoff) and retains all command/resource owners. An event wake
    /// is not proof of completion; removal must never look like success.
    pub(super) unsafe fn wait_fetch(
        &self,
        fence: &ID3D12Fence,
        target: u64,
        event: HANDLE,
        kind: WaitKind,
    ) -> windows::core::Result<u64> {
        use crate::fence_completion::{Observation, classify};
        let mut completed = unsafe { fence.GetCompletedValue() };
        if classify(completed, target) == Observation::Pending {
            unsafe {
                fence.SetEventOnCompletion(target, event)?;
            }
            #[cfg(test)]
            EVENT_WAITS.fetch_add(1, Ordering::Relaxed);
            let was_working = kind.direct().then(|| working(false));
            #[cfg(feature = "diagnostics")]
            let _card = (!kind.direct()).then(|| crate::timeline::card_wait(None));
            let waited = unsafe { WaitForSingleObject(event, INFINITE) };
            if waited != windows::Win32::Foundation::WAIT_OBJECT_0 {
                let error = (waited == windows::Win32::Foundation::WAIT_FAILED)
                    .then(|| unsafe { windows::Win32::Foundation::GetLastError().0 });
                fail(format_args!(
                    "{} fence {} wait failed (result {:#010x}, Win32 error {error:?})",
                    kind.name(),
                    target,
                    waited.0
                ));
            }
            completed = unsafe { fence.GetCompletedValue() };
            if let Some(was) = was_working {
                working(was);
            }
        }
        #[cfg(feature = "diagnostics")]
        if kind.direct() {
            panel::fence(completed);
        }
        if completed == u64::MAX || unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed before readback ({}, fence {}){}",
                kind.name(),
                target,
                self.removal_data(&[])
            ));
        }
        if !crate::fence_completion::reached(completed, target) {
            fail(format_args!(
                "{} fence {} woke before completion (completed {completed})",
                kind.name(),
                target
            ));
        }
        Ok(completed)
    }
}

/// Keep each piece's merge metadata while recording fewer commands. Only
/// join consecutive copies with the same identity and touching source AND
/// packed destination offsets. Never widen a read or bridge a gap.
pub(super) fn record_runs<T>(
    pieces: &[T],
    region: impl Fn(&T) -> (usize, usize, usize, u64),
    mut emit: impl FnMut(&T, usize),
) {
    let Some((first, rest)) = pieces.split_first() else {
        return;
    };
    let mut first = first;
    let (mut id, mut lo, mut hi, mut dst) = region(first);
    for item in rest {
        let (key, a, b, at) = region(item);
        if key == id && a == hi && dst.checked_add((hi - lo) as u64) == Some(at) {
            hi = b;
        } else {
            emit(first, hi);
            first = item;
            (id, lo, hi, dst) = (key, a, b, at);
        }
    }
    emit(first, hi);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_runs_keep_gaps_resource_identity_and_readback_offsets() {
        let input = [
            (0, 0, 4, 0),
            (0, 4, 8, 4),
            (0, 8, 12, 16),
            (0, 16, 20, 20),
            (1, 20, 24, 24),
            (1, 24, 28, 28),
        ];
        let mut got = Vec::new();
        record_runs(
            &input,
            |r| *r,
            |&(id, lo, _, at), hi| got.push((id, lo, hi, at)),
        );
        assert_eq!(
            got,
            [
                (0, 0, 8, 0),
                (0, 8, 12, 16),
                (0, 16, 20, 20),
                (1, 20, 28, 24)
            ]
        );
        record_runs::<(usize, usize, usize, u64)>(&[], |r| *r, |_, _| panic!("empty"));
    }
    #[test]
    fn randomized_copy_runs_match_previous_pairwise_grouping() {
        let mut seed = 17u64;
        for n in [0, 1, 16, 256, 8000] {
            let mut input = Vec::new();
            let (mut id, mut lo, mut at) = (0usize, 0usize, 0u64);
            for _ in 0..n {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let len = 1 + (seed >> 32) as usize % 65536;
                input.push((id, lo, lo + len, at));
                lo += len;
                at += len as u64;
                match seed % 5 {
                    1 => lo += 3,
                    2 => at += 7,
                    3 => id += 1,
                    _ => {}
                }
            }
            let expected: Vec<_> = input
                .chunk_by(|a, b| a.0 == b.0 && a.2 == b.1 && a.3 + (a.2 - a.1) as u64 == b.3)
                .map(|r| (r[0].0, r[0].1, r.last().unwrap().2, r[0].3))
                .collect();
            let mut got = Vec::new();
            record_runs(
                &input,
                |r| *r,
                |&(id, lo, _, at), hi| got.push((id, lo, hi, at)),
            );
            assert_eq!(got, expected);
        }
    }
}

#[cfg(all(test, feature = "diagnostics"))]
#[test]
#[ignore = "fresh native D3D12 process: completed and pending fence paths"]
fn native_fetch_wait_only_arms_pending_fences() {
    use windows::Win32::Foundation::CloseHandle;
    let host = host().expect("native D3D12 device");
    let fence: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let event = unsafe { CreateEventW(None, false, false, None) }.unwrap();
    unsafe { fence.Signal(1) }.unwrap();
    let before = EVENT_WAITS.load(Ordering::Relaxed);
    for kind in [WaitKind::Direct, WaitKind::RelayDirect, WaitKind::RelayCopy] {
        assert_eq!(
            unsafe { host.wait_fetch(&fence, 1, event, kind) }.unwrap(),
            1
        );
    }
    assert_eq!(EVENT_WAITS.load(Ordering::Relaxed), before);
    std::thread::scope(|s| {
        let fence = &fence;
        s.spawn(move || {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while EVENT_WAITS.load(Ordering::Relaxed) == before
                && std::time::Instant::now() < deadline
            {
                std::thread::yield_now();
            }
            unsafe { fence.Signal(2) }.unwrap();
        });
        assert_eq!(
            unsafe { host.wait_fetch(fence, 2, event, WaitKind::RelayCopy) }.unwrap(),
            2
        );
    });
    assert_eq!(EVENT_WAITS.load(Ordering::Relaxed), before + 1);
    unsafe { CloseHandle(event) }.unwrap();
    println!("FETCH_WAIT_PASS completed_skips=3 pending_arms=1 verified=true");
}
