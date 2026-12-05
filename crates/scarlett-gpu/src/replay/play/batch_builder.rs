//! batch builder for Player.
use super::*;

impl Player {
    /// What lists edited by [`edit::batch_clamps`] name: the pass, its
    /// tables and scratch buffers.
    pub(super) fn make_batches(&mut self, jobs: &[u8], scratches: &[(u32, u64)]) -> Result<()> {
        let (root, pso) = crate::indirect::batch_for(&self.device)?;
        self.roots.insert(edit::BATCH_ROOT, root);
        self.pipelines.insert(edit::BATCH, pso);
        let (table, data) = gpu::buffer(
            &self.device,
            D3D12_HEAP_TYPE_UPLOAD,
            jobs.len().max(4) as u64,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        // SAFETY: a mapping of as many bytes.
        unsafe { std::ptr::copy_nonoverlapping(jobs.as_ptr(), data.cast(), jobs.len()) };
        let mut all = vec![(edit::BATCH_JOBS, table)];
        for &(id, bytes) in scratches {
            let (scratch, _) = gpu::buffer(
                &self.device,
                D3D12_HEAP_TYPE_DEFAULT,
                bytes.next_multiple_of(64 << 10),
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )?;
            all.push((id, scratch));
        }
        for (id, res) in all {
            // SAFETY: a live buffer.
            let va = unsafe { res.GetGPUVirtualAddress() };
            let object = Object {
                res,
                va,
                index: 0,
                subs: 1,
            };
            self.objects.insert(id, object);
        }
        Ok(())
    }

    /// The clamp passes of each list of the frame, in order, and their
    /// results in [`RESULTS`] (by a run that keeps them).
    pub(super) fn clamp_results(&mut self, report: &mut Report) -> Result<Vec<Vec<Clamp>>> {
        let psos = self.pipelines_named(CLAMP);
        let mut next = 0;
        let mut clamps = Vec::new();
        let mut submits = Vec::new();
        for s in &self.frame.submits {
            let mut lists = Vec::new();
            for &l in s.lists.iter().filter(|&&l| l != MISSING) {
                let cmds = self.commands[l as usize].clone();
                let found = edit::find_clamps(&cmds, &psos, &mut next);
                lists.push(edit::keep_clamped(cmds, &found));
                clamps.push(found);
            }
            submits.push(lists);
        }
        let n: usize = clamps.iter().map(Vec::len).sum();
        report.notes.push(format!(
            "--skip-clamps: {n} clamp passes, {} KB of arguments kept from a first run",
            next >> 10
        ));
        if n == 0 {
            return Ok(clamps);
        }
        self.results = Some(
            gpu::buffer(
                &self.device,
                D3D12_HEAP_TYPE_DEFAULT,
                next,
                D3D12_RESOURCE_FLAG_NONE,
            )?
            .0,
        );
        let built = self.build(&submits, &Options::default())?;
        self.restore(true)?;
        self.send(&built, &Options::default())?;
        self.fresh = false;
        Ok(clamps)
    }

    /// Makes the lists of all submissions, and before each one's the copies
    /// of what the CPU wrote.
    pub(super) fn build(&self, submits: &[Vec<Vec<Cmd>>], o: &Options) -> Result<Sends> {
        // Room for the timestamps of every command that has one.
        let count: usize = submits
            .iter()
            .flatten()
            .map(|c| {
                2 + if o.detailed {
                    c.iter()
                        .filter(|c| c.works() || matches!(c, Cmd::Barriers { .. }))
                        .count()
                } else {
                    0
                }
            })
            .sum::<usize>()
            + 2 * submits.len();
        let mut heap: Option<ID3D12QueryHeap> = None;
        let desc = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            Count: count.max(1) as u32,
            NodeMask: 0,
        };
        // SAFETY: plain creation.
        unsafe { self.device.CreateQueryHeap(&desc, &mut heap)? };
        let heap = heap.context("no timestamps")?;
        let (back, data) = gpu::buffer(
            &self.device,
            D3D12_HEAP_TYPE_READBACK,
            count.max(1) as u64 * 8,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        let mut next = 0u32;
        let mut steps = Vec::new();
        for (i, lists) in submits.iter().enumerate() {
            let parts = self.delta_parts.get(i).filter(|p| !p.is_empty());
            let delta = match (parts, &self.deltas) {
                (Some(parts), Some(from)) => {
                    let open = self.open(&heap, &mut next)?;
                    // SAFETY: an open list; live buffers.
                    unsafe {
                        let mut seen = HashSet::new();
                        let mut after = Vec::new();
                        let mut merges = Vec::new();
                        for (d, at) in parts {
                            let Some(ob) = self.objects.get(&d.res) else {
                                continue;
                            };
                            if self.merging && self.card_writes.contains(&d.res) {
                                merges.push((d.res, d.at, *at, d.len));
                                continue;
                            }
                            open.1.CopyBufferRegion(&ob.res, d.at, from, *at, d.len);
                            if seen.insert(d.res) {
                                // Back to the common state by itself, for
                                // lists in the same submission.
                                after.push(gpu::transition(&ob.res, ALL, COPY_DEST, COMMON));
                            }
                        }
                        barriers(&open.1, &after);
                        if !merges.is_empty() {
                            self.wait_for_all(&open.1);
                            self.merge_all(&open.1, from.GetGPUVirtualAddress(), &merges);
                            self.wait_for_all(&open.1);
                        }
                    }
                    Some(self.close(open, &heap, &mut next, Vec::new())?)
                }
                _ => None,
            };
            let mut built = Vec::new();
            for cmds in lists {
                let open = self.open(&heap, &mut next)?;
                let stamps = self.translate(
                    &open.1,
                    cmds,
                    i,
                    o.detailed.then_some((&heap, &mut next)),
                    o.wait_all,
                );
                built.push(self.close(open, &heap, &mut next, stamps)?);
            }
            steps.push((delta, built));
        }
        // Between submissions that are sent as one: everything waits. A list
        // each: one cannot stand twice in a submission.
        let mut joints = Vec::new();
        if o.one_submit {
            for _ in 0..2 * submits.len() {
                let open = self.plain_list()?;
                // SAFETY: an open list.
                unsafe {
                    self.wait_for_all(&open.1);
                    open.1.Close()?;
                }
                joints.push(open);
            }
        }
        let resolve = {
            let open = self.plain_list()?;
            // SAFETY: an open list; `next` queries were written.
            unsafe {
                open.1.ResolveQueryData(
                    &heap,
                    D3D12_QUERY_TYPE_TIMESTAMP,
                    0,
                    next.max(1),
                    &back,
                    0,
                );
                open.1.Close()?;
            }
            open
        };
        Ok(Sends {
            steps,
            joints,
            resolve,
            _heap: heap,
            _back: back,
            data: data as usize,
            count: next,
        })
    }
}
