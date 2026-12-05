//! Plan and execute refreshes before submission steps.
use super::*;

impl Batch {
    /// Before the steps of `runs` ([`refresh_front`]), a new part of the
    /// submission beginning at each of `parts`.
    pub(in crate::host) fn refresh_front(&mut self, runs: &[&HostList], parts: &[usize]) {
        scarlett_core::profile_scope!("refresh_front", 0);
        let _prep = crate::prep_profile::span(crate::prep_profile::Scope::SubmitRefresh);
        let mut planning = crate::timeline::span("refreshes in front: the steps gathered");
        let mut due = Vec::new();
        // Renderer port #6: each list's part made on the threads beside, and
        // joined here in order (`list_front`, `join_fronts`): one submission
        // a frame has most of the frame's steps, 3-6 ms of this alone (run
        // guard-4).
        // No preliminary lock/scan on the serial planning path. Count only
        // until the parallel-planning threshold is reached.
        let parallel = crate::watch::port_guard_plan() && runs.len() >= 2 && {
            let _profile = crate::slow_profile::scope(
                "refresh",
                "front_plan_threshold",
                runs.len() as u64,
                "lists",
            );
            let mut steps = 0usize;
            runs.iter().any(|list| {
                steps = steps.saturating_add(list.deferred().copies.len());
                steps >= WIDE_PLAN_STEPS
            })
        };
        if parallel {
            #[derive(Clone, Copy)]
            struct Lists(*const *const HostList, usize);
            // SAFETY: the lists outlive the call, which waits for every job.
            unsafe impl Send for Lists {}
            unsafe impl Sync for Lists {}
            let lists: Vec<*const HostList> =
                runs.iter().map(|&list| std::ptr::from_ref(list)).collect();
            let at = Lists(lists.as_ptr(), lists.len());
            let textures = wide_textures();
            let mut fronts = crate::shadow::wide_map(runs.len(), move |n| {
                let at = at;
                debug_assert!(n < at.1);
                // SAFETY: as above; every indexed worker has joined before
                // wide_map returns, and the deferred steps are locked.
                let list = unsafe { &**at.0.add(n) };
                list_front(&list.deferred().copies, textures)
            });
            drop(lists);
            planning.next("refreshes in front: the spans");
            for front in &mut fronts {
                for staging in front.textures.drain(..) {
                    if self.texture_due(&staging) {
                        due.push(staging);
                    }
                }
            }
            let spans = join_fronts(fronts, parts);
            self.refresh_spans(spans, due, planning);
            return;
        }
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut plan = FrontPlan::new();
        let textures = wide_textures();
        for (n, list) in runs.iter().enumerate() {
            if parts.contains(&n) {
                plan.push(Touch::Part);
            }
            let mut last = 0;
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        if key != last {
                            copies.entry(key).or_insert_with(|| shadow.clone());
                            last = key;
                        }
                        plan.push(Touch::Refresh(key, *at, *at + *len));
                    }
                    Step::GpuWrite(shadow, ..) => {
                        plan.push(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize))
                    }
                    Step::Texture(staging, ..) if textures => {
                        if self.texture_due(staging) {
                            due.push(staging.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        planning.next("refreshes in front: the spans");
        let spans: Vec<_> = plan
            .finish()
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.remove(&key)?, from, to)))
            .collect();
        self.refresh_spans(spans, due, planning);
    }

    /// Before the steps of `runs` ([`ahead_of_writes`]); copies and fills
    /// that `taken` names are not done on the CPU.
    pub(in crate::host) fn refresh_ahead(
        &mut self,
        runs: &[&HostList],
        taken: impl Fn(&HostList, usize) -> bool,
    ) {
        scarlett_core::profile_scope!("refresh_ahead", 0);
        let _prep = crate::prep_profile::span(crate::prep_profile::Scope::SubmitRefresh);
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut plan = WrittenPlan::default();
        'steps: for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                plan.push(match step {
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        copies.entry(key).or_insert_with(|| shadow.clone());
                        Touch::Refresh(key, *at, *at + *len)
                    }
                    Step::GpuWrite(shadow, ..) => {
                        Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)
                    }
                    Step::Copy(..) if taken(list, i) => Touch::Nothing,
                    Step::Copy(..) | Step::Run(_) | Step::Placed(_) => break 'steps,
                    _ => Touch::Nothing,
                });
            }
        }
        let due: Vec<_> = plan
            .finish()
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.remove(&key)?, from, to)))
            .collect();
        for (shadow, from, to) in &due {
            self.ahead
                .insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        #[cfg(feature = "diagnostics")]
        let began = std::time::Instant::now();
        let started = std::time::Instant::now();
        let before = PREPARING[0].load(Ordering::Relaxed);
        crate::shadow::wide_each(due.len(), move |i| {
            let (shadow, from, to) = &due[i];
            if !shadow.nothing_new(*from, *to - *from) {
                Self::update(shadow, *from, *to);
            }
        });
        // The time counted is the time it took, not the threads' sum.
        let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[0].fetch_sub(
            summed.saturating_sub(started.elapsed().as_micros() as u64),
            Ordering::Relaxed,
        );
        #[cfg(feature = "diagnostics")]
        {
            let ns = began.elapsed().as_nanos() as u64;
            SPLIT[6].fetch_add(ns, Ordering::Relaxed);
            SPLIT[9].fetch_add(ns, Ordering::Relaxed);
        }
    }
}
