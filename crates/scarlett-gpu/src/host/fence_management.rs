//! fence management.
use super::*;

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push_back(Late::Signal(fence, value));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind that
/// flight, which is the order the wait asks for. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again.
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> bool {
    if let Some(met) = late_met_known(wait) {
        return met;
    }
    settle_now(WHY_VALUE);
    wait.met()
}

/// Decide only from the last overlapping deferred write. Earlier matching
/// values may already have been superseded when the dependent PC list runs.
/// Shader/texture readbacks have no known value and cannot be predicted.
fn pending_value(
    address: usize,
    bytes: usize,
    unknown_gpu_write: bool,
    writes: impl IntoIterator<Item = (usize, crate::queue::Written, usize)>,
    holds: impl Fn(u64) -> bool,
) -> Option<bool> {
    if unknown_gpu_write {
        return None;
    }
    let end = address.saturating_add(bytes);
    let mut result = Some(false);
    for (at, what, n) in writes {
        if at >= end || address >= at.saturating_add(n) || n == 0 {
            continue;
        }
        result = match what {
            crate::queue::Written::Value(v) if at == address && n >= bytes => Some(holds(v)),
            // A timestamp or a partial overwrite must be observed in memory.
            _ => None,
        };
    }
    result
}

/// [`late_met`] without a wait for the card; `None`: it has to be waited for.
pub(crate) fn late_met_known(wait: &crate::list::ValueWait) -> Option<bool> {
    let (address, bytes) = wait.place();
    let line = line();
    // In the non-relay path the settle worker temporarily owns the writes.
    // An empty public line during that interval does not establish a value.
    if line.settling && !relay() {
        return None;
    }
    let writes = line
        .in_hand
        .iter()
        .copied()
        .chain(line.line.iter().filter_map(|item| match item {
            Late::Write(at, what, n) => Some((*at, *what, *n)),
            _ => None,
        }));
    let result = pending_value(
        address,
        bytes,
        touches(&line.written, address, address.saturating_add(bytes)),
        writes,
        |v| wait.holds_for(v),
    );
    if result == Some(true) {
        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
    }
    result
}

#[cfg(test)]
mod pending_value_tests {
    use super::*;
    use crate::queue::Written::{GpuTimestamp, Value};
    const AT: usize = 0x1000;

    #[test]
    fn overwritten_signal_is_not_ready() {
        assert_eq!(pending_value(AT, 4, false, [(AT, Value(7), 4), (AT, Value(0), 4)], |v| v == 7), Some(false));
        assert_eq!(pending_value(AT, 4, false, [(AT, Value(0), 4), (AT, Value(7), 4)], |v| v == 7), Some(true));
    }

    #[test]
    fn unknown_gpu_and_partial_writes_are_not_predicted() {
        assert_eq!(pending_value(AT, 8, true, [(AT, Value(7), 8)], |v| v == 7), None);
        assert_eq!(pending_value(AT, 8, false, [(AT, Value(7), 8), (AT + 4, Value(1), 4)], |v| v == 7), None);
        assert_eq!(pending_value(AT, 8, false, [(AT, Value(7), 8), (AT, GpuTimestamp, 8)], |v| v == 7), None);
        assert_eq!(pending_value(AT, 8, false, [(AT, GpuTimestamp, 8), (AT, Value(7), 8)], |v| v == 7), Some(true));
    }

    #[test]
    fn disjoint_writes_do_not_replace_signal() {
        assert_eq!(pending_value(AT, 4, false, [(AT, Value(7), 4), (AT + 4, Value(0), 4), (AT - 4, Value(0), 4)], |v| v == 7), Some(true));
        assert_eq!(pending_value(AT, 4, false, [], |v| v == 7), Some(false));
        assert_eq!(pending_value(AT, 8, false, [(AT, Value(7), 4)], |v| v == 7), None);
    }
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle(&mut submitted, why);
}

/// [`settle_now`] at a present, and for a fence the title blocks on.
pub(crate) fn settle_for_present() {
    crate::rt_alias::lease::retirement_pump();
    crate::rt_alias::snapshot_flight::pump();
    crate::rt_alias::generations::pump();
    settle_now(WHY_SYNC);
}
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// Allocation recovery only: recheck actual availability after another
/// retirement might have returned slots. Never use for guest fences.
pub(crate) fn recover_descriptor_slots(
    heap: &crate::descriptor::host::HostHeap,
    n: u32,
) -> Option<u32> {
    if !late() {
        return heap.dynamic(n);
    }
    let Some(gpu) = host() else {
        return heap.dynamic(n);
    };
    if let Some(first) = heap.dynamic(n) {
        return Some(first);
    }
    let mut submitted = {
        let _phase = crate::slow_profile::scope(
            "descriptor_recovery",
            "submission_mutex",
            u64::from(n),
            "slots",
        );
        gpu.submitted.lock().unwrap_or_else(|e| e.into_inner())
    };
    // dynamic() releases its allocator lock before invoking recovery.
    if let Some(first) = heap.dynamic(n) {
        return Some(first);
    }
    {
        let _phase =
            crate::slow_profile::scope("descriptor_recovery", "settle", u64::from(n), "slots");
        gpu.settle(&mut submitted, WHY_FENCE);
    }
    drop(submitted);
    heap.dynamic(n)
}

/// Resets the host lists of settled flights and keeps them for reuse, as
/// a queue does for the lists it ran (`crate::list::recycle`).
pub(super) fn land() {
    let landed: Vec<_> = {
        let mut line = line();
        let n = line.landed.len().saturating_sub(bury_lag() as usize);
        if n == 0 {
            return;
        }
        line.landed.drain(..n).collect()
    };
    for (lists, order) in landed {
        crate::list::recycle(lists, &order);
    }
}

/// The thread that settles the flights once the card has run them all
/// ([`late`]): without it a bottom-of-pipe write would reach the title only
/// at the next call that settles, and a title thread that polls such a
/// value while the submitting thread waits for that thread would never
/// see it.
pub(super) fn late_helper() {
    crate::cores::keep_on_fast_cores("scarlett-late-wait");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("no event for the thread that settles submissions sent ahead");
        return;
    };
    loop {
        let target = {
            let mut line = line();
            loop {
                if line.poke {
                    line.poke = false;
                    break None;
                }
                // (With the relay the flights are another thread's.)
                if !relay() && !line.line.is_empty() && !line.settling {
                    break Some(line.target);
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(target) = target else {
            let mut helping = crate::timeline::span("helper: landed lists reset and given back");
            land();
            helping.next("helper: looking at what queues hold");
            crate::queue::release_held(false);
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        // SAFETY: our fence and event.
        unsafe {
            if crate::fence_completion::classify(host.fence.GetCompletedValue(), target)
                == crate::fence_completion::Observation::Pending
                && host.fence.SetEventOnCompletion(target, event).is_ok()
            {
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(target));
                WaitForSingleObject(event, INFINITE);
            }
        }
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
        crate::queue::release_held(false);
    }
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
pub(super) fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("scarlett-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "no thread to settle submissions sent ahead: they are settled by the calls that follow");
        }
        tracing::info!(
            most = late_most(),
            writes = late_writes(),
            "submissions are sent to the card without a wait for each (SCARLETT_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            if let Err(e) = std::thread::Builder::new().name("scarlett-relay".into()).spawn(relay_worker) {
                fail(format_args!("no thread to land submissions sent ahead (SCARLETT_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (SCARLETT_RELAY=1)"
            );
        }
    });
}

/// With [`relay`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
pub(super) fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    let _frametl = crate::frametl::scope(crate::frametl::WAIT + why);
    let was_working = working(false);
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span(match why {
        WHY_SYNC => "waiting for landings: everything (a present, the sweep)",
        WHY_VALUE => "waiting for landings: a memory value",
        WHY_STALE => "waiting for landings: title memory changed under shader writes",
        WHY_READ => "waiting for landings: title memory read",
        WHY_MOST => "waiting for landings: lists in the air",
        WHY_FENCE => "waiting for landings: a blocking fence wait",
        _ => "waiting for landings: another reason",
    });
    let mut next_report = waiting + std::time::Duration::from_secs(2);
    while !done(&line) {
        // A timeout is diagnostic only: never advance the fence or bypass
        // a real dependency. Report even if the relay stops notifying.
        let (next, _) = LINE_LANDED.wait_timeout(
            line, std::time::Duration::from_secs(2)
        ).unwrap_or_else(|e| e.into_inner());
        line = next;
        let now = std::time::Instant::now();
        if !done(&line) && now >= next_report {
            tracing::warn!(why, elapsed_ms = waiting.elapsed().as_millis() as u64,
                target = line.target, outstanding_lists = line.lists,
                pending_entries = line.line.len(), landing = line.settling,
                pending_writes = line.in_hand.len(),
                "GPU flight settlement remains blocked");
            next_report = now + std::time::Duration::from_secs(2);
        }
    }
    drop(line);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    blamed(why, us);
}
