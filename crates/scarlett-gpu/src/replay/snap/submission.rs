//! submission.
use super::*;
impl Capture {
    pub(super) fn submit(
        &mut self,
        r: &Recorder,
        _queue: &ID3D12CommandQueue,
        lists: &[Option<Arc<Vec<u8>>>],
    ) -> Result<(), Fault> {
        let first = !self.started;
        if first {
            self.start(r)?;
        } else {
            self.timed("waiting for the card", |c| Ok(c.worker.idle()?))?;
        }
        // Descriptors first: what they name is looked at below.
        let mut written = std::mem::take(&mut *lock(&r.writes));
        let mut views = Vec::new();
        if first {
            let heaps: Vec<Arc<Heap>> = read(&r.descriptors).visible().cloned().collect();
            for h in heaps {
                let runs = runs_of(r, &h.all());
                self.viewed
                    .extend(runs.iter().flat_map(|(_, _, s)| [s.res, s.counter]));
                self.heaps.push((h, runs));
            }
        } else {
            written.sort_unstable();
            let mut seen = HashSet::new();
            for (heap, at, n) in written {
                let h = match self.heaps.iter().find(|(h, _)| h.id == heap) {
                    Some((h, _)) => h.clone(),
                    None => {
                        let found = read(&r.descriptors)
                            .visible()
                            .find(|h| h.id == heap)
                            .cloned();
                        let Some(h) = found else { continue };
                        self.heaps.push((h.clone(), Vec::new()));
                        h
                    }
                };
                for i in at..at + n {
                    if seen.insert((heap, i)) {
                        let s = resolved(r, h.get(i));
                        self.viewed.extend([s.res, s.counter]);
                        views.push((heap, i, s));
                    }
                }
            }
        }
        let mut reads = Reads::default();
        for l in lists.iter().flatten() {
            reads.note(&Cmd::all(l)?);
        }
        let deltas = self.timed("what the CPU changed", |c| c.changed(r, &reads))?;
        let mut numbers = Vec::new();
        for l in lists {
            numbers.push(match l {
                None => {
                    r.problem(
                        "a list was submitted that was not recorded whole: its work is missing",
                    );
                    MISSING
                }
                Some(commands) => match self
                    .lists
                    .iter()
                    .position(|have| Arc::ptr_eq(have, commands))
                {
                    Some(i) => i as u32,
                    None => {
                        self.lists.push(commands.clone());
                        self.lists.len() as u32 - 1
                    }
                },
            });
        }
        self.submits.push(wire::Submit {
            frame: self.frame,
            lists: numbers,
            deltas,
            views,
        });
        Ok(())
    }

    pub(super) fn present(
        &mut self,
        r: &Recorder,
        texture: &ID3D12Resource,
        state: u32,
    ) -> Result<(), Fault> {
        self.worker.idle()?;
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        let (f, total) = gpu::footprints(&self.worker.device, &desc, 0, 1);
        let (back, data) = gpu::buffer(
            &self.worker.device,
            D3D12_HEAP_TYPE_READBACK,
            total,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        self.worker
            .run(|list| read_sub(list, texture, 0, state, &back, f[0]))?;
        // SAFETY: the buffer's mapping; the copy into it has run.
        let bytes = unsafe { std::slice::from_raw_parts(data, total as usize) };
        write_at(&self.present_file, bytes, self.present_at)?;
        let id = r.resource(texture.as_raw());
        let (width, height, pitch) = (desc.Width as u32, desc.Height, f[0].Footprint.RowPitch);
        self.presents.push(wire::Present {
            submits: self.submits.len() as u32,
            res: id,
            width,
            height,
            format: desc.Format.0,
            pitch,
            file: self.present_at,
        });
        self.present_at += total;
        match gpu::rgb(width, height, pitch, desc.Format.0, bytes) {
            Some(rgb) => std::fs::write(
                r.folder.join(format!("frame-{}.png", self.frame)),
                crate::capture::png(width, height, &rgb),
            )?,
            None => r.problem("the presented format is not shown in a PNG"),
        }
        self.frame += 1;
        Ok(())
    }
}
