//! Completion-aware heap preparation gate.
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

const DIRTY: u64 = u64::MAX;
const PREPARING: u64 = DIRTY - 1;

fn ready(state: &AtomicU64, frame: u64) -> bool {
    frame < PREPARING && state.load(Ordering::Acquire) == frame
}

pub(super) struct Preparation<'a> {
    state: &'a AtomicU64,
    frame: u64,
    gate: Option<MutexGuard<'a, ()>>,
}
pub(super) fn begin<'a>(
    state: &'a AtomicU64,
    gate: &'a Mutex<()>,
    frame: u64,
    virtualized: bool,
) -> Option<Preparation<'a>> {
    if !virtualized {
        // Nonvirtual heaps retain their existing asynchronous admission
        // policy. There is no immutable mapping waiting for completion.
        if state.swap(frame, Ordering::AcqRel) == frame {
            return None;
        }
        return Some(Preparation {
            state,
            frame,
            gate: None,
        });
    }
    if ready(state, frame) {
        return None;
    }
    let held = gate.lock().unwrap_or_else(|e| e.into_inner());
    if ready(state, frame) {
        return None;
    }
    // A concurrent title write invalidates this sentinel to DIRTY. Do not
    // overwrite that invalidation at completion; the next recorder retries.
    state.store(PREPARING, Ordering::Release);
    Some(Preparation {
        state,
        frame,
        gate: Some(held),
    })
}
impl Preparation<'_> {
    pub(super) fn complete(self) {
        if self.gate.is_some() && self.frame < PREPARING {
            let _ = self.state.compare_exchange(
                PREPARING,
                self.frame,
                Ordering::Release,
                Ordering::Relaxed,
            );
        }
    }
}
// Dropping an incomplete pass never publishes a completed frame. The next
// owner sees PREPARING or DIRTY and repeats preparation under the gate.

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn completed_virtual_pass_is_lock_free_and_writes_force_a_retry() {
        let state = AtomicU64::new(DIRTY);
        let gate = Mutex::new(());
        begin(&state, &gate, 3, true).unwrap().complete();
        let held = gate.lock().unwrap();
        assert!(begin(&state, &gate, 3, true).is_none());
        drop(held);
        state.store(DIRTY, Ordering::Release);
        let pass = begin(&state, &gate, 3, true).unwrap();
        state.store(DIRTY, Ordering::Release);
        pass.complete();
        assert_eq!(state.load(Ordering::Acquire), DIRTY);
        begin(&state, &gate, 3, true).unwrap().complete();
        assert!(begin(&state, &gate, 3, true).is_none());
    }
    #[test]
    fn in_progress_pass_blocks_other_recorders_and_dropped_pass_is_retried() {
        let state = AtomicU64::new(DIRTY);
        let gate = Mutex::new(());
        let pass = begin(&state, &gate, 9, true).unwrap();
        std::thread::scope(|s| {
            let (started, rx) = std::sync::mpsc::channel();
            let (done, finish) = std::sync::mpsc::channel();
            let state = &state;
            let gate = &gate;
            s.spawn(move || {
                started.send(()).unwrap();
                let next = begin(state, gate, 9, true);
                done.send(next.is_none()).unwrap();
            });
            rx.recv().unwrap();
            assert!(
                finish
                    .recv_timeout(std::time::Duration::from_millis(20))
                    .is_err()
            );
            pass.complete();
            assert!(
                finish
                    .recv_timeout(std::time::Duration::from_secs(2))
                    .unwrap()
            );
        });
        let pass = begin(&state, &gate, 10, true).unwrap();
        drop(pass);
        begin(&state, &gate, 10, true).unwrap().complete();
        assert!(begin(&state, &gate, 10, true).is_none());
        for frame in [PREPARING, DIRTY] {
            begin(&state, &gate, frame, true).unwrap().complete();
            assert!(begin(&state, &gate, frame, true).is_some());
        }
    }
    #[test]
    fn nonvirtual_admission_retains_existing_one_pass_rule() {
        let state = AtomicU64::new(DIRTY);
        let gate = Mutex::new(());
        let held = gate.lock().unwrap();
        let pass = begin(&state, &gate, 7, false).unwrap();
        assert!(begin(&state, &gate, 7, false).is_none());
        pass.complete();
        assert!(begin(&state, &gate, 8, false).is_some());
        drop(held);
    }
}
