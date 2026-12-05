//! Partial staging refreshes for linear rows and tiled layouts.
use super::super::*;

/// Copy the payload of each dirty row; preserve padding in either layout.
/// The caller has validated the full source and destination row envelopes.
fn copy_linear_rows(
    src: &[u8],
    dst: &mut [u8],
    rows: usize,
    row_bytes: usize,
    src_pitch: usize,
    dst_pitch: usize,
) {
    if rows == 0 || row_bytes == 0 {
        return;
    }
    if src_pitch == row_bytes && dst_pitch == row_bytes {
        let bytes = rows * row_bytes;
        dst[..bytes].copy_from_slice(&src[..bytes]);
        return;
    }
    let mut from = src;
    let mut to = dst;
    for _ in 1..rows {
        to[..row_bytes].copy_from_slice(&from[..row_bytes]);
        from = &from[src_pitch..];
        to = &mut to[dst_pitch..];
    }
    to[..row_bytes].copy_from_slice(&from[..row_bytes]);
}

impl Staging {
    /// Copy only the conservative row envelope of a changed journal range.
    /// Linear, single-subresource textures only: tiled layouts and mip tails
    /// require a different mapping from dirty bytes to output texels.
    pub(in crate::texture) fn refresh_dirty_rows(&self, start: usize, end: usize) -> Option<usize> {
        let layout = &self.layout;
        let desc = &layout.desc;
        if !self.dirty_row_eligible() {
            return None;
        }
        let m = layout.mips.first()?;
        if m.depth != 1 || m.tail.is_some() {
            return None;
        }
        let n = desc.element_bytes as usize;
        let pitch = (m.pitch as usize).checked_mul(n)?;
        let row_bytes = (m.width as usize).checked_mul(n)?;
        let rows = m.height as usize;
        let offset = usize::try_from(m.offset).ok()?;
        let fp = &self.footprints[0];
        let dst_offset = usize::try_from(fp.Offset).ok()?;
        let dst_pitch = fp.Footprint.RowPitch as usize;
        if row_bytes == 0 || rows == 0 || pitch < row_bytes || dst_pitch < row_bytes {
            return None;
        }
        let source_end = offset
            .checked_add((rows - 1).checked_mul(pitch)?)?
            .checked_add(row_bytes)?;
        let dst_end = dst_offset
            .checked_add((rows - 1).checked_mul(dst_pitch)?)?
            .checked_add(row_bytes)?;
        if source_end > self.read || dst_end as u64 > self.bytes {
            return None;
        }
        let (lo, hi) = dirty_rows(offset, pitch, rows, start, end)?;
        if lo == hi {
            return Some(0);
        }
        // If the envelope spans every row, use the established full path.
        if lo == 0 && hi == rows {
            return None;
        }
        let at = offset + lo * pitch;
        let len = (hi - lo - 1) * pitch + row_bytes;
        let _span = tex_span(29, len as u64);
        // Same safe kernel/sparse reader as full watched refresh. It fills
        // holes with zeros. The staging buffer is locked by the caller.
        with_read(len, |read| {
            profiled_copy(read.as_mut_ptr(), self.memory.wrapping_add(at), len, false);
            let rows = hi - lo;
            let to = dst_offset + lo * dst_pitch;
            let bytes = (rows - 1) * dst_pitch + row_bytes;
            // SAFETY: the whole row envelope was bounded above, and the
            // caller holds Last's lock. Only row payload bytes are written.
            let dst = unsafe { std::slice::from_raw_parts_mut(self.data.add(to), bytes) };
            copy_linear_rows(read, dst, rows, row_bytes, pitch, dst_pitch);
        });
        self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        texture_sample(
            30,
            self.read.saturating_sub(len) as u64,
            std::time::Duration::ZERO,
        );
        Some(len)
    }

    pub(in crate::texture) fn dirty_tile_eligible(&self) -> bool {
        !self.on_demand
            && self.layout.dirty_tiles_supported()
            && self.read != 0
            && self.read.is_multiple_of(self.layout.alignment as usize)
    }

    pub(in crate::texture) fn refresh_dirty_tiles(
        &self,
        start: usize,
        end: usize,
    ) -> Option<usize> {
        let (lo, hi) = self.layout.dirty_tile_span(start, end, self.read)?;
        if lo == 0 && hi == self.read {
            return None;
        }
        let len = hi - lo;
        let _span = tex_span(31, len as u64);
        let copied = with_read(len, |read| {
            profiled_copy(read.as_mut_ptr(), self.memory.wrapping_add(lo), len, false);
            let mut copied = 0;
            for (i, (fp, &rows)) in self.footprints.iter().zip(&self.rows).enumerate() {
                let (mip, slice) = self.part(i);
                let pitch = fp.Footprint.RowPitch as usize;
                let bytes = (pitch * rows as usize * fp.Footprint.Depth as usize)
                    .min(self.bytes.saturating_sub(fp.Offset) as usize);
                // SAFETY: same staging footprint and Last lock as full detile.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(self.data.add(fp.Offset as usize), bytes)
                };
                copied += self
                    .layout
                    .detile_dirty_tiles(lo, read, mip, slice, dst, pitch)
                    .ok()?;
            }
            Some(copied)
        })?;
        if copied != 0 {
            self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        texture_sample(
            32,
            self.read.saturating_sub(len) as u64,
            std::time::Duration::ZERO,
        );
        texture_sample(33, copied as u64, std::time::Duration::ZERO);
        Some(len)
    }

    pub(in crate::texture) fn dirty_row_eligible(&self) -> bool {
        use scarlett_formats::texture::{Dimension, Swizzle};
        let layout = &self.layout;
        let desc = &layout.desc;
        !self.on_demand
            && desc.dimension == Dimension::Tex2d
            && desc.swizzle == Swizzle::LINEAR
            && desc.samples == 1
            && layout.slices == 1
            && !layout.thick
            && self.first == 0
            && self.mips == 1
            && self.footprints.len() == 1
            && layout
                .mips
                .first()
                .is_some_and(|m| m.depth == 1 && m.tail.is_none())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reference(
        src: &[u8],
        dst: &mut [u8],
        rows: usize,
        row_bytes: usize,
        src_pitch: usize,
        dst_pitch: usize,
    ) {
        for i in 0..rows {
            let from = i * src_pitch;
            let to = i * dst_pitch;
            dst[to..to + row_bytes].copy_from_slice(&src[from..from + row_bytes]);
        }
    }
    #[test]
    fn dirty_linear_rows_preserve_padding_and_envelope() {
        for rows in [1usize, 2, 7, 128] {
            for width in [1, 31, 256, 512, 1024] {
                for src_pitch in [width, width + 13, width + 256] {
                    for dst_pitch in [width, width + 29, width + 512] {
                        let src_len = (rows - 1) * src_pitch + width;
                        let dst_len = (rows - 1) * dst_pitch + width;
                        let src: Vec<u8> = (0..src_len)
                            .map(|i| (i.wrapping_mul(31) % 251) as u8)
                            .collect();
                        let mut expected = vec![0xa7; dst_len + 34];
                        let mut actual = expected.clone();
                        reference(
                            &src,
                            &mut expected[17..17 + dst_len],
                            rows,
                            width,
                            src_pitch,
                            dst_pitch,
                        );
                        copy_linear_rows(
                            &src,
                            &mut actual[17..17 + dst_len],
                            rows,
                            width,
                            src_pitch,
                            dst_pitch,
                        );
                        assert_eq!(actual, expected);
                    }
                }
            }
        }
        let mut dst = [7; 8];
        copy_linear_rows(&[], &mut dst, 0, 8, 8, 8);
        copy_linear_rows(&[], &mut dst, 8, 0, 0, 0);
        assert_eq!(dst, [7; 8]);
    }
}
