//! Pipeline admission, priority queues and shader dependency scheduling.
use super::wait::screens_first;
use super::workers::adaptive_priority;
#[cfg(test)]
use super::workers::classify_slow;
use super::{Pending, Shader};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Avoid an exclusive atomic write for dependencies already owned by a worker.
/// The CAS retains single-owner semantics if another caller claims concurrently.
fn claim_shader(queued: &AtomicBool) -> bool {
    !queued.load(Ordering::Acquire)
        && queued
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
}

pub(super) const NOT_QUEUED: u8 = 0;
pub(super) const EARLY: u8 = 1;
pub(super) const REQUESTED: u8 = 2;
pub(super) const MAKING: u8 = 3;

pub(super) struct Queue {
    /// Requested passes over the screen: before all others, and the only ones
    /// [`SCREEN_WORKERS`] take.
    screen: VecDeque<Arc<Pending>>,
    early: VecDeque<Arc<Pending>>,
    /// Those of the early ones known to take long, and how many of them are
    /// being made ([`slow_limit`]).
    slow: VecDeque<Arc<Pending>>,
    pub(super) slow_now: usize,
    requested: VecDeque<Arc<Pending>>,
    requested_compute: VecDeque<Arc<Pending>>,
    prefer_compute: bool,
    blocked: HashMap<usize, Vec<Blocked>>,
    pub(super) early_active: usize,
}

impl Queue {
    pub(super) fn new() -> Self {
        Self {
            screen: VecDeque::new(),
            early: VecDeque::new(),
            slow: VecDeque::new(),
            slow_now: 0,
            requested: VecDeque::new(),
            requested_compute: VecDeque::new(),
            prefer_compute: false,
            blocked: HashMap::new(),
            early_active: 0,
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    #[cfg(test)]
    pub(super) fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        self.push_as(p, priority, classify_slow(p, priority))
    }

    pub(super) fn push_as(&mut self, p: &Arc<Pending>, priority: u8, slow: bool) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queued_at.get_or_init(Instant::now);
        if priority == REQUESTED {
            p.requested_at.get_or_init(Instant::now);
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        self.requeue(p.clone(), priority, slow);
        Some(prev == NOT_QUEUED)
    }

    /// Prefer a shader-ready job within a bounded lookahead. An aged head
    /// always wins; cold jobs retain the on-demand translation fallback.
    fn pop_requested(list: &mut VecDeque<Arc<Pending>>) -> Option<Arc<Pending>> {
        let head = list.front()?;
        if (super::super::shader_workers::enabled() || adaptive_priority())
            && head
                .requested_at
                .get()
                .is_some_and(|t| t.elapsed() < Duration::from_millis(25))
            && !head.shaders.iter().all(|s| s.translated.get().is_some())
        {
            if let Some(i) = list
                .iter()
                .take(16)
                .position(|p| p.shaders.iter().all(|s| s.translated.get().is_some()))
            {
                return list.remove(i);
            }
        }
        list.pop_front()
    }

    #[cfg(test)]
    pub(super) fn pop(&mut self, screens_only: bool, slow_limit: usize) -> Option<Arc<Pending>> {
        self.pop_candidate(screens_only, slow_limit, true)
            .map(|(p, _)| p)
    }

    fn pop_candidate(
        &mut self,
        screens_only: bool,
        slow_limit: usize,
        allow_early: bool,
    ) -> Option<(Arc<Pending>, u8)> {
        // An early entry can have been promoted and claimed already.
        let unclaimed = |list: &mut VecDeque<Arc<Pending>>| {
            std::iter::from_fn(|| list.pop_front())
                .find(|p| p.queue_state.load(Ordering::Relaxed) == EARLY)
        };
        let mut p = self.screen.pop_front();
        if p.is_none() && !screens_only {
            let requested = if self.prefer_compute {
                Self::pop_requested(&mut self.requested_compute)
                    .or_else(|| Self::pop_requested(&mut self.requested))
            } else {
                Self::pop_requested(&mut self.requested)
                    .or_else(|| Self::pop_requested(&mut self.requested_compute))
            };
            if let Some(p) = &requested {
                self.prefer_compute = !p.compute;
            }
            p = requested.or_else(|| {
                if allow_early {
                    unclaimed(&mut self.early)
                } else {
                    None
                }
            });
            if p.is_none() && allow_early && self.slow_now < slow_limit {
                p = unclaimed(&mut self.slow);
                if let Some(p) = &p {
                    p.was_slow.store(true, Ordering::Relaxed);
                    self.slow_now += 1;
                }
            }
        }
        let p = p?;
        let priority = p.queue_state.swap(MAKING, Ordering::Relaxed);
        Some((p, priority))
    }

    #[cfg(test)]
    pub(super) fn task(
        &mut self,
        screens_only: bool,
        slow_limit: usize,
        graph: bool,
        pressure: bool,
    ) -> Option<Task> {
        self.task_with_budget(
            screens_only,
            slow_limit,
            graph,
            if pressure { 1 } else { usize::MAX },
            false,
        )
    }

    pub(super) fn task_with_budget(
        &mut self,
        screens_only: bool,
        slow_limit: usize,
        graph: bool,
        early_limit: usize,
        fanout: bool,
    ) -> Option<Task> {
        loop {
            let allow_early = self.early_active < early_limit;
            let (p, priority) = self.pop_candidate(screens_only, slow_limit, allow_early)?;
            let early = priority == EARLY;
            if graph {
                let mut waiting = None;
                let mut claimed = None;
                for shader in &p.shaders {
                    if shader.translated.get().is_some() {
                        continue;
                    }
                    if waiting.is_none() {
                        waiting = Some(shader);
                    }
                    if claim_shader(&shader.prewarm_queued) {
                        claimed = Some(shader);
                        break;
                    }
                }
                if let Some(dep) = claimed.or(waiting) {
                    let dep_key = Arc::as_ptr(dep) as usize;
                    let claimed = claimed.cloned();
                    let slow = p.was_slow.swap(false, Ordering::Relaxed);
                    if slow {
                        self.slow_now -= 1;
                    }
                    p.queue_state.store(priority, Ordering::Relaxed);
                    // While one shader is owned by a worker, expose another
                    // independent unclaimed stage to the same worker pool.
                    // Once all missing stages are owned, park on a dependency
                    // instead of spinning or joining a translator.
                    if fanout
                        && claimed.is_some()
                        && p.shaders.iter().any(|s| {
                            s.translated.get().is_none()
                                && !s.prewarm_queued.load(Ordering::Acquire)
                        })
                    {
                        self.requeue(p, priority, slow);
                        if early {
                            self.early_active += 1;
                        }
                        return claimed.map(|shader| Task::Shader { shader, early });
                    }
                    self.blocked.entry(dep_key).or_default().push(Blocked {
                        pipeline: p,
                        priority,
                        slow,
                        parked_at: Instant::now(),
                    });
                    super::super::shader_workers::parked(claimed.is_some());
                    if let Some(shader) = claimed {
                        if early {
                            self.early_active += 1;
                        }
                        return Some(Task::Shader { shader, early });
                    }
                    continue;
                }
            }
            if early {
                self.early_active += 1;
            }
            return Some(Task::Pipeline { pipeline: p, early });
        }
    }

    pub(super) fn shader_done(&mut self, shader: &Arc<Shader>) {
        shader.prewarm_queued.store(false, Ordering::Release);
        for b in self
            .blocked
            .remove(&(Arc::as_ptr(shader) as usize))
            .into_iter()
            .flatten()
        {
            if b.pipeline.queue_state.load(Ordering::Relaxed) != b.priority {
                continue;
            }
            super::super::shader_workers::unparked(b.parked_at.elapsed());
            self.requeue(b.pipeline, b.priority, b.slow);
        }
    }

    pub(super) fn progress_counts(&self) -> (usize,usize,usize,usize,usize) {
        let count = |q: &VecDeque<Arc<Pending>>, state| q.iter()
            .filter(|p|p.queue_state.load(Ordering::Relaxed)==state).count();
        let blocked=self.blocked.values().flatten().filter(|b|
            b.pipeline.queue_state.load(Ordering::Relaxed)==b.priority).count();
        (count(&self.screen,REQUESTED),
            count(&self.requested,REQUESTED)+count(&self.requested_compute,REQUESTED),
            count(&self.early,EARLY),count(&self.slow,EARLY),blocked)
    }

    #[cfg(test)]
    pub(super) fn blocked_count(&self) -> usize {
        self.blocked.values().map(Vec::len).sum()
    }

    fn requeue(&mut self, p: Arc<Pending>, priority: u8, slow: bool) {
        if priority == REQUESTED && p.screen && screens_first() {
            self.screen.push_back(p);
        } else if priority == REQUESTED && p.compute {
            self.requested_compute.push_back(p);
        } else if priority == REQUESTED {
            self.requested.push_back(p);
        } else if slow {
            self.slow.push_back(p);
        } else {
            self.early.push_back(p);
        }
    }
}

struct Blocked {
    pipeline: Arc<Pending>,
    priority: u8,
    slow: bool,
    parked_at: Instant,
}
pub(super) enum Task {
    Shader { shader: Arc<Shader>, early: bool },
    Pipeline { pipeline: Arc<Pending>, early: bool },
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shader_claim_has_exactly_one_owner_per_generation() {
        let queued = AtomicBool::new(false);
        for _ in 0..32 {
            let owners = std::thread::scope(|s| {
                let jobs: Vec<_> = (0..8).map(|_| s.spawn(|| claim_shader(&queued))).collect();
                jobs.into_iter()
                    .map(|j| usize::from(j.join().unwrap()))
                    .sum::<usize>()
            });
            assert_eq!(owners, 1);
            assert!(!claim_shader(&queued));
            queued.store(false, Ordering::Release);
        }
    }
}
