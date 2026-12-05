//! output for Player.
use super::*;

impl Player {
    /// The presented picture as it is now: dB against the recorded one,
    /// whether its bytes are the same, its hash, and its pixels.
    pub(super) fn picture_now(&mut self) -> Result<Option<(f64, bool, String, Vec<u8>)>> {
        let Some(p) = self.frame.presents.last().cloned() else {
            return Ok(None);
        };
        let Some(bytes) = self.contents(p.res)? else {
            return Ok(None);
        };
        let Some(rgb) = gpu::rgb(p.width, p.height, p.pitch, p.format, &bytes) else {
            return Ok(None);
        };
        let mut recorded = vec![0; bytes.len()];
        read_at(
            &File::open(self.folder.join("present.bin"))?,
            &mut recorded,
            p.file,
        )?;
        let was = gpu::rgb(p.width, p.height, p.pitch, p.format, &recorded).unwrap_or_default();
        let hash = blake3::hash(&rgb).to_hex().to_string();
        Ok(Some((
            gpu::psnr(&rgb, &was),
            rows_equal(&p, &bytes, &recorded),
            hash,
            rgb,
        )))
    }

    /// Saves the presented picture and compares it with the recorded one.
    pub(super) fn picture(&mut self, o: &Options, report: &mut Report) -> Result<()> {
        let Some(p) = self.frame.presents.last().cloned() else {
            report.notes.push("no picture was presented".into());
            return Ok(());
        };
        let Some(bytes) = self.contents(p.res)? else {
            report
                .notes
                .push("the presented texture is not there".into());
            return Ok(());
        };
        let Some(rgb) = gpu::rgb(p.width, p.height, p.pitch, p.format, &bytes) else {
            report
                .notes
                .push("the presented format is not shown".into());
            return Ok(());
        };
        let path = o
            .image
            .clone()
            .unwrap_or_else(|| self.folder.join("replay.png"));
        std::fs::write(&path, crate::capture::png(p.width, p.height, &rgb))?;
        let mut recorded = vec![0; bytes.len()];
        read_at(
            &File::open(self.folder.join("present.bin"))?,
            &mut recorded,
            p.file,
        )?;
        let was = gpu::rgb(p.width, p.height, p.pitch, p.format, &recorded).unwrap_or_default();
        report.picture = Some((gpu::psnr(&rgb, &was), rows_equal(&p, &bytes, &recorded)));
        report.notes.push(format!(
            "picture {} (blake3 {}; recorded {})",
            path.display(),
            &blake3::hash(&rgb).to_hex()[..16],
            &blake3::hash(&was).to_hex()[..16]
        ));
        Ok(())
    }

    /// What a resource holds now (after a run): a buffer's bytes, or a
    /// texture's first subresource in its copyable layout.
    pub fn contents(&mut self, id: u32) -> Result<Option<Vec<u8>>> {
        self.contents_of(id, 0)
    }

    /// As [`Player::contents`], of a texture's subresource `sub`.
    pub fn contents_of(&mut self, id: u32, sub: u32) -> Result<Option<Vec<u8>>> {
        let Some(o) = self.objects.get(&id) else {
            return Ok(None);
        };
        let (res, r, subs) = (o.res.clone(), &self.frame.resources[o.index], o.subs);
        let desc = gpu::to_desc(&r.desc);
        let is_buffer = r.desc.dimension == D3D12_RESOURCE_DIMENSION_BUFFER.0;
        let states = if self.fresh { &self.start } else { &self.end };
        let state = states.get(&id).cloned().unwrap_or(vec![COMMON]);
        let (f, total) = if is_buffer {
            (Vec::new(), r.desc.width)
        } else {
            gpu::footprints(&self.device, &desc, sub, 1)
        };
        let (back, data) = gpu::buffer(
            &self.device,
            D3D12_HEAP_TYPE_READBACK,
            total,
            D3D12_RESOURCE_FLAG_NONE,
        )?;
        self.worker.run(|list| {
            if is_buffer {
                // SAFETY: an open list; live buffers.
                unsafe { list.CopyBufferRegion(&back, 0, &res, 0, total) };
            } else if state.len() == 1 || subs == 1 {
                read_sub(list, &res, sub, state[0], &back, f[0]);
            } else {
                let (mut before, mut after) = (Vec::new(), Vec::new());
                gpu::moves(&res, &state, &[COPY_SOURCE], &mut before);
                gpu::moves(&res, &[COPY_SOURCE], &state, &mut after);
                // SAFETY: an open list; live resources.
                unsafe { barriers(list, &before) };
                read_sub(list, &res, sub, COPY_SOURCE, &back, f[0]);
                // SAFETY: as above.
                unsafe { barriers(list, &after) };
            }
        })?;
        // SAFETY: the buffer's mapping; the copy into it has run.
        Ok(Some(
            unsafe { std::slice::from_raw_parts(data, total as usize) }.to_vec(),
        ))
    }

    /// The id of the resource of a name (tests).
    pub fn named(&self, name: &str) -> Option<u32> {
        self.frame
            .resources
            .iter()
            .find(|r| r.name == name)
            .map(|r| r.id)
    }
}
