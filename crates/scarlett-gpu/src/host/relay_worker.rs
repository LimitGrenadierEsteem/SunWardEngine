//! relay worker.
use super::*;
mod back;
pub(super) use back::relay_hand_back;

/// What the thread that lands flights fetches card copies' pieces with
/// ([`relay`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
pub(super) struct RelayFetch {
    pub(super) list: Prelude,
    /// With [`relay_copy`]: the card's copy queue, which `list` is for.
    pub(super) queue: Option<ID3D12CommandQueue>,
    pub(super) handoff: Option<pc_queue_order::Handoff>,
    pub(super) direct_fallback: Option<(Prelude, ID3D12Fence)>,
    pub(super) fence: ID3D12Fence,
    pub(super) event: HANDLE,
    /// The last value signalled on `fence`.
    pub(super) sent: u64,
    /// One READBACK owner; GPU and CPU access are sequenced by leases.
    pub(super) buffer: Option<ReadbackBuffer>,
    /// Pieces caught while a later flight was writing them.
    pub(super) suspects: torn::Suspects,
    /// What earlier fetches brought of flights not landed yet.
    pub(super) had: crate::land::Had,
}

/// The thread that lands flights ([`relay`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists and looking at what queues hold are left to [`late_helper`].
pub(super) fn relay_worker() {
    crate::cores::keep_on_fast_cores("scarlett-relay");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!(
            "no event for the thread that lands submissions sent ahead (SCARLETT_RELAY=1)"
        ));
    };
    let mut fetch: Option<RelayFetch> = None;
    let mut items = Vec::<Late>::new();
    let mut retired = RetiredBatch::default();
    let mut writers = Vec::new();
    loop {
        let next = {
            let mut line = line();
            loop {
                line.observe_gpu_pressure();
                if line.line.is_empty() {
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                // SAFETY: a plain query.
                let completed = unsafe { host.fence.GetCompletedValue() };
                #[cfg(feature = "diagnostics")]
                panel::fence(completed);
                // A removed device wakes fences with UINT64_MAX; no flight is proven complete.
                if completed == u64::MAX {
                    // Capture pending flight identity before the queue is
                    // dropped. No retirement or title fence publication.
                    let pending = line
                        .line
                        .iter()
                        .filter_map(|item| match item {
                            Late::Run(flight) => {
                                Some((flight.number, flight.fence, flight.lists.len()))
                            }
                            _ => None,
                        })
                        .take(16)
                        .collect::<Vec<_>>();
                    let target = line.target;
                    let outstanding_lists = line.lists;
                    let [queue_level, queue_lists, queue_age_ms] =
                        crate::residency::gpu_flight_queue_stats();
                    drop(line);
                    fail(format_args!(
                        "host GPU device removed before relay landing; target fence {target}; outstanding lists {outstanding_lists}; pending flights (submission, fence, lists) {pending:?}; GPU queue pressure level={queue_level}, observed lists={queue_lists}, oldest age={queue_age_ms} ms"
                    ));
                }
                // Inspect only the completed prefix. Materializing every
                // flight fence here used to allocate and scan the whole
                // queue while holding LINE, even when its head was blocked.
                let n = landable(
                    line.line.iter().map(|item| match item {
                        Late::Run(flight) => Some(flight.fence),
                        Late::Write(..) | Late::Signal(..) => None,
                    }),
                    completed,
                );
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    let Some(Late::Run(flight)) = line.line.front() else {
                        unreachable!(
                            "a non-empty line with no landable prefix starts with a flight"
                        );
                    };
                    break Err(flight.fence);
                }
                line.settling = true;
                line.settling_since = line
                    .line
                    .iter()
                    .find_map(|item| match item {
                        Late::Run(flight) => Some(flight.submitted_at),
                        Late::Write(..) | Late::Signal(..) => None,
                    })
                    .or_else(|| Some(std::time::Instant::now()));
                // FIFO removal does not relocate the unready tail. The
                // previous landing drained this vector, retaining capacity.
                debug_assert!(items.is_empty());
                items.extend(line.line.drain(..n));
                line.in_hand.clear();
                line.in_hand.extend(items.iter().filter_map(|l| match l {
                    Late::Write(at, what, bytes) => Some((*at, *what, *bytes)),
                    _ => None,
                }));
                if card_steps::stage() > 0 {
                    debug_assert!(line.landing.is_empty() && writers.is_empty());
                    std::mem::swap(&mut writers, &mut line.landing);
                    card_steps::extend_writers(&mut line.landing, &items);
                }
                break Ok(());
            }
        };
        match next {
            Ok(()) => host.relay_land(&mut items, &mut fetch, &mut retired, &mut writers),
            Err(target) => {
                // The GPU may complete after the prefix scan but
                // before we arm an event. Re-enter LINE without an OS
                // wait in that case, also handling removal there.
                if crate::fence_completion::classify(
                    unsafe { host.fence.GetCompletedValue() },
                    target,
                ) != crate::fence_completion::Observation::Pending
                {
                    continue;
                }
                let waiting = std::time::Instant::now();
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(target));
                // SAFETY: the host's fence and this thread's event.
                let waited = unsafe {
                    host.fence
                        .SetEventOnCompletion(target, event)
                        .map(|()| WaitForSingleObject(event, INFINITE))
                };
                match waited {
                    Ok(result) if result == windows::Win32::Foundation::WAIT_OBJECT_0 => {}
                    Ok(result) => fail(format_args!(
                        "relay fence {target} wait failed (result {:#010x})",
                        result.0
                    )),
                    Err(e) => fail(format_args!(
                        "relay fence {target} SetEventOnCompletion failed ({e}; HRESULT {:#010x})",
                        e.code().0 as u32
                    )),
                }
                // Recheck at the top of the loop under LINE, including the
                // removal sentinel. An event wake alone is not completion.
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}
