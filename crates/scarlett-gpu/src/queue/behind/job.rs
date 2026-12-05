//! Concrete GPU jobs, folded recordings and submission joining.
use super::*;

type RecordingList = std::sync::Arc<[std::sync::Arc<crate::list::thin::Recording>]>;

#[derive(Clone)]
pub(super) struct Recordings {
    lists: RecordingList,
    #[cfg(feature = "diagnostics")]
    profile: Option<std::sync::Arc<folded_profile::Probe>>,
}

impl Recordings {
    pub(super) fn new(queue: usize, lists: RecordingList) -> Self {
        #[cfg(feature = "diagnostics")]
        let profile =
            folded_profile::Probe::new(std::ptr::from_ref(&LANE) as usize, queue, lists.len());
        let _ = queue;
        Self {
            lists,
            #[cfg(feature = "diagnostics")]
            profile,
        }
    }

    fn iter(&self) -> std::slice::Iter<'_, std::sync::Arc<crate::list::thin::Recording>> {
        self.lists.iter()
    }

    fn ready(&self, observer: &'static str) -> bool {
        #[cfg(feature = "diagnostics")]
        if let Some(profile) = &self.profile {
            // Same ordered Acquire checks and first-false short circuit as all().
            let prefix = self.lists.iter().take_while(|r| r.done()).count();
            profile.observe(prefix, observer, || {
                folded_profile::duplicate_identity(
                    self.lists
                        .iter()
                        .map(|r| std::sync::Arc::as_ptr(r) as usize),
                )
            });
            return prefix == self.lists.len();
        }
        let _ = observer;
        self.lists.iter().all(|r| r.done())
    }

    fn wait(&self) {
        #[cfg(feature = "diagnostics")]
        if self.profile.is_some() {
            let _ = self.ready("settle_before");
        }
        self.lists.iter().for_each(|r| r.wait());
        #[cfg(feature = "diagnostics")]
        if self.profile.is_some() {
            let _ = self.ready("settle_after");
        }
    }
}

/// What the title's queues put in the line.
pub(super) enum Job {
    /// The queue waits for the fence (its address) to reach the value.
    Wait(usize, u64),
    /// A part of a submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission, or a part of one: the lists' host sides and the order
    /// they run in.
    Run(usize, Vec<crate::list::Detached>, Vec<usize>),
    /// A submission whose lists are being translated ([`crate::list::thin`]):
    /// the parts of it are known when they are.
    Lists(usize, Recordings),
    /// Parts taken along with a submission ([`crate::host::joins`]): where they
    /// begin in the order, and the signals given behind them.
    Joined(
        usize,
        Vec<crate::list::Detached>,
        Vec<usize>,
        Vec<usize>,
        Vec<(usize, u64)>,
    ),
    /// A signal of the queue's.
    Signal(usize, u64),
    /// A frame is shown: the base texture (and optional overlay plane) and the states their lists leave them in.
    Present(
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        super::super::Shown,
    ),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever put it
// in the line and then, once it is taken out, by our thread alone (the flights
// it becomes are handed to other threads the same way).
unsafe impl Send for Job {}

pub(super) enum Ask {
    Wait(usize, u64),
    Value(crate::list::ValueWait),
    Lists(Recordings),
}

/// Native submissions may still combine adjacent independent runs, but
/// never move an explicit signal past later GPU work or absorb a wait.
/// A joined signal is published only after execute_parts; delaying it
/// until a later consumer can strand a different queue waiting for it.
fn native_sync_boundary(native: bool, next: &Job) -> bool {
    native && matches!(next, Job::Wait(..) | Job::Value(..) | Job::Signal(..))
}

#[cfg(test)]
#[test]
fn native_fence_commands_remain_submission_boundaries() {
    for native in [true, false] {
        assert_eq!(native_sync_boundary(native, &Job::Signal(1, 7)), native);
        assert_eq!(native_sync_boundary(native, &Job::Wait(1, 7)), native);
        assert!(!native_sync_boundary(native, &Job::Run(1, vec![], vec![])));
    }
}

impl Work for Job {
    type Ask = Ask;

    fn ask(&self) -> Option<Ask> {
        match self {
            &Job::Wait(fence, value) => Some(Ask::Wait(fence, value)),
            Job::Value(wait) => Some(Ask::Value(*wait)),
            Job::Lists(_, lists) => Some(Ask::Lists(lists.clone())),
            _ => None,
        }
    }

    fn folded(&self) -> bool {
        matches!(self, Job::Lists(..))
    }

    fn unfold(self) -> Vec<Self> {
        let Job::Lists(queue, recordings) = self else {
            return vec![self];
        };
        let lists: Vec<This> = recordings.iter().map(|r| r.back()).collect();
        let jobs = jobs_of(queue as This, &lists);
        // It stood for one submission not begun.
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        QUEUED.fetch_add(runs, Relaxed);
        QUEUED.fetch_sub(1, Relaxed);
        STATS[RUNS].fetch_add(runs, Relaxed);
        jobs
    }

    fn settle(ask: &Ask) {
        if let Ask::Lists(recordings) = ask {
            recordings.wait();
        }
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            &Ask::Wait(fence, value) => crate::fence::completed(fence as This) >= value,
            Ask::Value(wait) => super::super::value_met(wait),
            Ask::Lists(recordings) => recordings.ready("met"),
        }
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..))
    }

    fn runs(&self) -> bool {
        matches!(self, Job::Run(..) | Job::Joined(..) | Job::Lists(..))
    }

    fn take_along(&mut self, next: Job) -> Result<bool, Job> {
        let (most, most_lists) = crate::host::joins();
        if most < 2 || native_sync_boundary(crate::resource::pc_native_profile::enabled(), &next) {
            return Err(next);
        }
        // Nothing but waits and signals that a submission may follow.
        let (count, lists, signals) = match self {
            Job::Run(_, lists, order) => (1, (&*lists, &*order), &[][..]),
            Job::Joined(_, lists, order, parts, signals) => {
                (1 + parts.len(), (&*lists, &*order), &signals[..])
            }
            _ => return Err(next),
        };
        let hosts = || lists.1.iter().map(|&i| lists.0[i].host());
        match &next {
            Job::Value(wait) => {
                let met = wait.met()
                    || crate::host::late_met_known(wait) == Some(true)
                    || hosts().any(|list| crate::host::will_meet(list, wait));
                if !met {
                    return Err(next);
                }
            }
            &Job::Wait(fence, value) => {
                if crate::fence::completed(fence as This) < value
                    && !signals.iter().any(|&(f, v)| f == fence && v >= value)
                {
                    return Err(next);
                }
            }
            Job::Signal(..) => {}
            Job::Run(_, more, order) => {
                if count >= most || lists.1.len().saturating_add(order.len()) > most_lists {
                    return Err(next);
                }
                let runs: Vec<&crate::host::HostList> =
                    order.iter().map(|&i| more[i].host()).collect();
                if !crate::host::joinable(hosts(), &runs) {
                    return Err(next);
                }
            }
            Job::Joined(..) | Job::Present(..) | Job::Lists(..) => return Err(next),
        }
        let taken = std::mem::replace(self, Job::Wait(0, 0));
        let (queue, mut lists, mut order, mut parts, mut signals) = match taken {
            Job::Run(queue, lists, order) => (queue, lists, order, Vec::new(), Vec::new()),
            Job::Joined(queue, lists, order, parts, signals) => {
                (queue, lists, order, parts, signals)
            }
            other => {
                *self = other;
                return Err(next);
            }
        };
        let run = matches!(next, Job::Run(..));
        match next {
            Job::Run(_, more, then) => {
                parts.push(order.len());
                order.extend(then.into_iter().map(|i| i + lists.len()));
                lists.extend(more);
                STATS[JOINED].fetch_add(1, Relaxed);
            }
            Job::Signal(fence, value) => signals.push((fence, value)),
            _ => {}
        }
        *self = Job::Joined(queue, lists, order, parts, signals);
        Ok(run)
    }

    fn go(self, forced: bool) {
        let _profile = crate::slow_profile::scope(
            "queue_worker",
            match &self {
                Job::Run(..) => "Job::Run",
                Job::Joined(..) => "Job::Joined",
                Job::Present(..) => "Job::Present",
                Job::Signal(..) => "Job::Signal",
                _ => "Job::WaitOrFolded",
            },
            u64::from(forced),
            "forced",
        );
        let began = Instant::now();
        let _doing = crate::timeline::span(match self {
            Job::Run(..) => "the line: a submission",
            Job::Joined(..) => "the line: submissions joined",
            Job::Present(..) => "the line: a present",
            Job::Signal(..) => "the line: a signal",
            _ => "the line: a wait that is met",
        });
        if forced {
            STATS[FORCED].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!("a queue still stood at a wait at a present: it was not met")
            });
        }
        match self {
            // (A folded one is unfolded, never done.)
            Job::Wait(..) | Job::Value(..) | Job::Lists(..) => {}
            Job::Run(queue, lists, order) => {
                let _ = queue;
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || {
                    format!("RUN submission of {} lists (its thread's)", order.len())
                });
                #[cfg(feature = "diagnostics")]
                for &i in &order{lists[i].host().trace_value_writes("worker_issue",queue);}
                match crate::host::host() {
                    Some(host) => host.execute_late(lists, order),
                    None => drop(lists),
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
            Job::Joined(queue, lists, order, parts, signals) => {
                let _ = queue;
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || {
                    format!(
                        "RUN {} parts of submissions in one, {} lists (its thread's)",
                        1 + parts.len(),
                        order.len()
                    )
                });
                #[cfg(feature = "diagnostics")]
                for &i in &order{lists[i].host().trace_value_writes("worker_issue",queue);}
                match crate::host::host() {
                    Some(host) => host.execute_parts(lists, order, &parts),
                    None => drop(lists),
                }
                // (A part that had no list is one all the same.)
                QUEUED.fetch_sub(1 + parts.len() as u64, Relaxed);
                for (fence, value) in signals {
                    complete_signal(fence, value);
                }
            }
            Job::Signal(fence, value) => {
                complete_signal(fence, value);
            }
            Job::Present(texture, overlay, shown) => {
                if let Some((texture, state)) = texture {
                    // (Where its lists were not translated when the title
                    // presented: the state they left it in.)
                    let state = if state == u32::MAX {
                        texture.state.load(Relaxed)
                    } else {
                        state
                    };
                    let over = overlay.as_ref().map(|(ov, ov_state)| {
                        let st = if *ov_state == u32::MAX {
                            ov.state.load(Relaxed)
                        } else {
                            *ov_state
                        };
                        (&ov.texture, st)
                    });
                    super::super::show_planes(&texture.texture, state, over, shown);
                }
                // Its line of `frames.csv`, now that it is shown (its saved
                // picture and probe were set by this thread just now).
                #[cfg(feature = "diagnostics")]
                crate::capture::log_frame(shown.frame, shown.drawn);
                QUEUED.fetch_sub(1, Relaxed);
            }
        }
        STATS[BUSY].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}
