//! restore for Player.
use super::*;

impl Player {
    /// Puts back what a run changed.
    pub(super) fn restore(&mut self, contents: bool) -> Result<()> {
        if self.fresh {
            return Ok(());
        }
        let restored: HashMap<u32, &ID3D12Resource> = if contents {
            self.masters.iter().map(|(id, m)| (*id, m)).collect()
        } else {
            HashMap::new()
        };
        let (mut idle, mut into, mut back, mut plain) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (id, start) in &self.start {
            let Some(o) = self.objects.get(id) else {
                continue;
            };
            let end = self.end.get(id).unwrap_or(start);
            if restored.contains_key(id) {
                gpu::moves(&o.res, end, &[COPY_DEST], &mut into);
                gpu::moves(&o.res, &[COPY_DEST], start, &mut back);
            } else if self.frame.resources[o.index].idle {
                gpu::moves(&o.res, end, start, &mut idle);
            } else {
                gpu::moves(&o.res, end, start, &mut plain);
            }
        }
        let objects = &self.objects;
        self.worker.run(|list| {
            // SAFETY: an open list; live resources, each copied from one of
            // its own description.
            unsafe {
                barriers(list, &idle);
                barriers(list, &[alias()]);
                barriers(list, &plain);
                barriers(list, &into);
                for (id, m) in &restored {
                    list.CopyResource(&objects[id].res, *m);
                }
                if let Some(merger) = &self.merger {
                    for (id, base) in &merger.bases {
                        if let Some((_, m)) = self.masters.iter().find(|m| m.0 == *id) {
                            list.CopyResource(base, m);
                        }
                    }
                }
                barriers(list, &back);
            }
        })?;
        self.fresh = true;
        Ok(())
    }

    pub(super) fn pipelines_named(&self, name: &str) -> HashSet<u32> {
        self.frame
            .pipelines
            .iter()
            .filter(|p| p.name == name)
            .map(|p| p.id)
            .collect()
    }

    /// The frame's lists, edited: for each submission, its lists' commands.
    pub(super) fn edited(
        &mut self,
        o: &Options,
        report: &mut Report,
        clamps: &[Vec<Clamp>],
    ) -> Vec<Vec<Vec<Cmd>>> {
        let skip: HashSet<u32> = self
            .frame
            .pipelines
            .iter()
            .filter(|p| {
                let hashes = self.hashes(p);
                o.skip_shaders.iter().any(|s| {
                    !s.is_empty()
                        && (p.name.contains(s.as_str())
                            || hashes.iter().any(|h| h.contains(s.as_str())))
                })
            })
            .map(|p| p.id)
            .collect();
        if !o.skip_shaders.is_empty() {
            report
                .notes
                .push(format!("{} pipelines match --skip-shader", skip.len()));
        }
        let hash = self.pipelines_named(COMPARE);
        let clamp = self.pipelines_named(CLAMP);
        let compute: HashSet<u32> = self
            .frame
            .pipelines
            .iter()
            .filter(|p| p.parts.iter().any(|part| matches!(part, wire::Part::Code { kind, .. } if *kind == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS.0)))
            .map(|p| p.id)
            .collect();
        let mut batched = edit::Batched::default();
        let mut jobs = Vec::new();
        let mut scratches = Vec::new();
        let (mut skipped, mut hashed, mut uavs, mut merged) = (0, 0, 0, 0);
        let mut place = 0;
        let mut out = Vec::new();
        for s in &self.frame.submits {
            let mut lists = Vec::new();
            for &l in s.lists.iter().filter(|&&l| l != MISSING) {
                let mut cmds = self.commands[l as usize].clone();
                let here = place;
                place += 1;
                if o.only.is_some_and(|(from, to)| here < from || here > to) {
                    lists.push(edit::barriers_only(cmds));
                    continue;
                }
                if let Some((list, command)) = o.until
                    && here >= list
                {
                    let from = if here > list {
                        0
                    } else {
                        (command + 1).min(cmds.len())
                    };
                    let rest = cmds.split_off(from);
                    cmds.extend(edit::barriers_only(rest));
                }
                if o.skip_clamps
                    && let Some(c) = clamps.get(here as usize)
                {
                    cmds = edit::skip_clamps(cmds, c);
                }
                if o.batch_clamps > 0 {
                    let scratch = edit::BATCH_SCRATCH - here;
                    let done;
                    (cmds, done) = edit::batch_clamps(
                        cmds,
                        &clamp,
                        &compute,
                        scratch,
                        o.batch_clamps > 1,
                        &mut jobs,
                    );
                    batched.clamps += done.clamps;
                    batched.batches += done.batches;
                    batched.jobs += done.jobs;
                    if done.scratch > 0 {
                        scratches.push((scratch, done.scratch));
                    }
                }
                let mut n;
                if !skip.is_empty() {
                    (cmds, n) = edit::skip_pipelines(cmds, &skip);
                    skipped += n;
                }
                if o.skip_hash_passes {
                    (cmds, n) = edit::skip_pipelines(cmds, &hash);
                    hashed += n;
                }
                if o.no_barriers {
                    (cmds, n) = edit::no_uav_barriers(cmds);
                    uavs += n;
                }
                if o.merge_barriers {
                    (cmds, n) = edit::merge_barriers(cmds);
                    merged += n;
                }
                lists.push(cmds);
            }
            out.push(lists);
        }
        if o.batch_clamps > 0 {
            report.notes.push(format!(
                "--batch-clamps: {} clamp passes became {}, of {} records",
                batched.clamps, batched.batches, batched.jobs
            ));
            if let Err(e) = self.make_batches(&jobs, &scratches) {
                report.notes.push(format!("--batch-clamps failed: {e:#}"));
            }
        }
        if !skip.is_empty() {
            report
                .notes
                .push(format!("--skip-shader left out {skipped} commands"));
        }
        if o.skip_hash_passes {
            report
                .notes
                .push(format!("--skip-hash-passes left out {hashed} dispatches"));
        }
        if o.no_barriers {
            report.notes.push(format!(
                "--no-barriers left out {uavs} unordered-access barriers"
            ));
        }
        if o.merge_barriers {
            report.notes.push(format!(
                "--merge-barriers joined {merged} barrier calls to ones before them"
            ));
        }
        out
    }
}
