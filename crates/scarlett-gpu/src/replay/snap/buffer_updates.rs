//! buffer_updates.
use super::*;
impl Capture {
    /// Buffers the CPU sees that were not known yet.
    pub(super) fn new_buffers(&mut self, r: &Recorder) -> Result<(), Fault> {
        let fresh: Vec<Arc<Res>> = read(&r.resources)
            .values()
            .filter(|res| {
                matches!(res.seen, Seen::Cached | Seen::Combined) && !self.known.contains(&res.id)
            })
            .cloned()
            .collect();
        for res in fresh {
            self.known.insert(res.id);
            if !res.is_buffer() {
                r.problem("contents of textures in memory the CPU sees are not in the capture");
                continue;
            }
            // Those alive at the start are held, those made since too; what
            // is not is dying.
            if !lock(&r.held).contains_key(&res.id) {
                continue;
            }
            let object = res.object();
            let size = res.desc.width as usize;
            let mut mapping = None;
            let (live, through) = if res.seen == Seen::Cached {
                let data = match crate::memory::read_mapping::persistent_address(&object) {
                    Some(address) => address,
                    None => {
                        // SAFETY: the recorder retains the live CPU-visible
                        // resource; this is the same read as the prior capture.
                        let read = unsafe { crate::memory::read_mapping::ReadMapping::new(&object, None) }
                            .ok_or("capture CPU mapping unavailable")?;
                        let address = read.ptr();
                        mapping = Some(read);
                        address
                    }
                };
                (data, None)
            } else {
                let room = self.blocks.iter().position(|b| b.3 + size as u64 <= b.2);
                let i = match room {
                    Some(i) => i,
                    None => {
                        let len = STAGING.max(size as u64);
                        let (b, data) = gpu::buffer(
                            &self.worker.device,
                            D3D12_HEAP_TYPE_READBACK,
                            len,
                            D3D12_RESOURCE_FLAG_NONE,
                        )?;
                        self.blocks.push((b, data as usize, len, 0));
                        self.blocks.len() - 1
                    }
                };
                let b = &mut self.blocks[i];
                let at = b.3;
                b.3 = (at + size as u64).next_multiple_of(256);
                ((b.1 + at as usize) as *const u8, Some((i, at)))
            };
            self.buffers.push(CpuBuffer {
                id: res.id,
                res: object,
                live,
                _mapping: mapping,
                through,
                size,
                kept: vec![0; size],
            });
        }
        Ok(())
    }

    /// What changed in the buffers the CPU sees, of what a submission reads
    /// of them, since they were last looked at (the first time: what is not
    /// zero).
    pub(super) fn changed(&mut self, r: &Recorder, reads: &Reads) -> Result<Vec<Delta>, Fault> {
        self.new_buffers(r)?;
        {
            let held = lock(&r.held);
            self.buffers.retain(|b| held.contains_key(&b.id));
        }
        let parts: Vec<(usize, usize, usize)> = self
            .buffers
            .iter()
            .enumerate()
            .flat_map(|(i, b)| {
                reads
                    .pages(b.id, b.size, self.viewed.contains(&b.id))
                    .into_iter()
                    .map(move |(from, to)| (i, from, to))
            })
            .collect();
        if parts.iter().any(|p| self.buffers[p.0].through.is_some()) {
            let (buffers, blocks) = (&self.buffers, &self.blocks);
            self.worker.run(|list| {
                for &(i, from, to) in &parts {
                    let b = &buffers[i];
                    if let Some((block, at)) = b.through {
                        // SAFETY: an open list and live buffers.
                        unsafe {
                            list.CopyBufferRegion(
                                &blocks[block].0,
                                at + from as u64,
                                &*b.res,
                                from as u64,
                                (to - from) as u64,
                            )
                        };
                    }
                }
            })?;
        }
        let chunks: Vec<(usize, usize, usize)> = parts
            .iter()
            .flat_map(|&(i, from, to)| {
                (from..to)
                    .step_by(CHUNK)
                    .map(move |at| (i, at, CHUNK.min(to - at)))
            })
            .collect();
        // Each chunk is one thread's; threads share what is kept by parts.
        struct Kept(*mut u8);
        // SAFETY: parts of it are used by one thread each.
        unsafe impl Sync for Kept {}
        let kept: Vec<Kept> = self
            .buffers
            .iter_mut()
            .map(|b| Kept(b.kept.as_mut_ptr()))
            .collect();
        let next = AtomicUsize::new(0);
        let out: std::sync::Mutex<Vec<Delta>> = std::sync::Mutex::default();
        let failed: std::sync::Mutex<Option<std::io::Error>> = std::sync::Mutex::default();
        let threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get() / 2)
            .clamp(1, 16)
            .min(chunks.len().max(1));
        let (buffers, file, end) = (&self.buffers, &self.deltas, &self.delta_at);
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(b, at, len)) = chunks.get(i) else {
                            break;
                        };
                        // SAFETY: a chunk of the buffer's memory (it may
                        // change meanwhile: what is kept is what was read)
                        // and of what is kept, which no other thread has.
                        let runs = unsafe {
                            changed_runs(buffers[b].live.add(at), kept[b].0.add(at), len)
                        };
                        for (from, to) in runs {
                            // SAFETY: as above.
                            let bytes = unsafe {
                                std::slice::from_raw_parts(kept[b].0.add(at + from), to - from)
                            };
                            let file_at = end.fetch_add(bytes.len() as u64, Ordering::Relaxed);
                            if let Err(e) = write_at(file, bytes, file_at) {
                                lock(&failed).get_or_insert(e);
                            }
                            mine.push(Delta {
                                res: buffers[b].id,
                                at: (at + from) as u64,
                                len: bytes.len() as u64,
                                file: file_at,
                            });
                        }
                    }
                    lock(&out).extend(mine);
                });
            }
        });
        if let Some(e) = lock(&failed).take() {
            return Err(e.into());
        }
        let mut out = out.into_inner().unwrap_or_else(|e| e.into_inner());
        out.sort_by_key(|d| (d.res, d.at));
        Ok(out)
    }
}
