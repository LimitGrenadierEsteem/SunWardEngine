//! Linear and tiled texture transfers, including dirty tile updates.
//! Copyright (C) 2007-2026 Advanced Micro Devices, Inc. All rights reserved.
//! SPDX-License-Identifier: MIT
//!
//! Permission is hereby granted, free of charge, to any person obtaining a
//! copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including
//! without limitation the rights to use, copy, modify, merge, publish,
//! distribute, sublicense, and/or sell copies of the Software, and to permit
//! persons to whom the Software is furnished to do so, subject to the
//! following conditions: the above copyright notice and this permission
//! notice shall be included in all copies or substantial portions of the
//! Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! EXPRESS OR IMPLIED.

use super::*;

impl Layout {
    /// Copies one subresource out of tiled memory (the whole texture,
    /// [`Layout::size`] bytes, or the [`Layout::bytes_from`] of the mip)
    /// into linear rows: mip `mip` of array slice
    /// `slice` (3D: every depth slice of the mip, `slice` 0). Rows are
    /// `row_pitch` bytes apart, depth slices `depth_pitch`.
    pub fn detile(
        &self,
        tiled: &[u8],
        mip: u32,
        slice: u32,
        linear: &mut [u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<true>(tiled, linear, mip, slice, row_pitch, depth_pitch)
    }

    /// Only formats with a known, thin, single-sample tiled address map.
    pub fn dirty_tiles_supported(&self) -> bool {
        self.desc.dimension == Dimension::Tex2d
            && self.desc.samples == 1
            && !self.thick
            && self.desc.swizzle != Swizzle::LINEAR
            && self.addressable()
            && self.alignment.is_power_of_two()
    }

    /// Expand a byte interval to complete hardware tiles. The input and
    /// output offsets are relative to the texture, not the guest VA.
    pub fn dirty_tile_span(
        &self,
        start: usize,
        end: usize,
        available: usize,
    ) -> Option<(usize, usize)> {
        let tile = usize::try_from(self.alignment).ok()?;
        if !self.dirty_tiles_supported()
            || start >= end
            || end > available
            || available as u64 > self.size
        {
            return None;
        }
        Some((
            start / tile * tile,
            end.div_ceil(tile).checked_mul(tile)?.min(available),
        ))
    }

    /// Update linear staging for the hardware tiles contained in the
    /// supplied window. Other output bytes, including padding, stay intact.
    /// Tail mips may share a tile: all intersecting tail subresources update.
    pub fn detile_dirty_tiles(
        &self,
        source_start: usize,
        source: &[u8],
        mip: u32,
        slice: u32,
        dst: &mut [u8],
        row_pitch: usize,
    ) -> Result<usize, Error> {
        if !self.dirty_tiles_supported() {
            return Err(Error::Unsupported);
        }
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let tile = self.alignment as usize;
        let source_end = source_start
            .checked_add(source.len())
            .ok_or(Error::TooSmall)?;
        let n = self.desc.element_bytes as usize;
        let row_bytes = m.width as usize * n;
        let need = (m.height as usize - 1)
            .checked_mul(row_pitch)
            .and_then(|v| v.checked_add(row_bytes))
            .ok_or(Error::TooSmall)?;
        if m.depth != 1
            || slice >= self.slices
            || row_pitch < row_bytes
            || dst.len() < need
            || !source_start.is_multiple_of(tile)
            || !source_end.is_multiple_of(tile)
            || source_end as u64 > self.size
        {
            return Err(Error::Invalid);
        }
        let base = (u64::from(slice) * self.slice_size + m.offset) as usize;
        if !base.is_multiple_of(tile) {
            return Err(Error::Unsupported);
        }
        let [bw, bh, _] = self.block;
        let columns = if m.tail.is_some() { 1 } else { m.pitch / bw };
        if columns == 0 {
            return Err(Error::Invalid);
        }
        let blocks = if m.tail.is_some() {
            1
        } else {
            columns as usize * (m.rows / bh) as usize
        };
        let end = base
            .checked_add(blocks.checked_mul(tile).ok_or(Error::TooSmall)?)
            .ok_or(Error::TooSmall)?;
        if source_end <= base || source_start >= end {
            return Ok(0);
        }
        let first = (source_start.max(base) - base) / tile;
        let last = (source_end.min(end) - base) / tile;
        let run = self.contiguous_columns();
        let tail_x = m.tail.map_or(0, |tail| tail.x);
        let mut copied = 0;
        for block in first..last {
            let (x0, y0, x1, y1) = if m.tail.is_some() {
                (0, 0, m.width, m.height)
            } else {
                let x = (block % columns as usize) as u32 * bw;
                let y = (block / columns as usize) as u32 * bh;
                (x, y, (x + bw).min(m.width), (y + bh).min(m.height))
            };
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            for y in y0..y1 {
                let row = base + self.row(m, y, 0) as usize;
                let mut x = x0;
                while x < x1 {
                    let at = row + self.column(m, x) as usize;
                    let remaining = run - ((tail_x + x) & (run - 1));
                    let count = remaining.min(x1 - x);
                    let len = count as usize * n;
                    let from = at.checked_sub(source_start).ok_or(Error::Invalid)?;
                    let to = y as usize * row_pitch + x as usize * n;
                    dst.get_mut(to..to + len)
                        .ok_or(Error::TooSmall)?
                        .copy_from_slice(source.get(from..from + len).ok_or(Error::TooSmall)?);
                    copied += len;
                    x += count;
                }
            }
        }
        Ok(copied)
    }

    /// The reverse of [`Layout::detile`]: linear rows into tiled memory.
    pub fn tile(
        &self,
        tiled: &mut [u8],
        mip: u32,
        slice: u32,
        linear: &[u8],
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        self.walk::<false>(linear, tiled, mip, slice, row_pitch, depth_pitch)
    }

    /// Copies contiguous runs in one direction between the two layouts.
    #[allow(clippy::too_many_arguments)]
    fn walk<const DETILE: bool>(
        &self,
        src: &[u8],
        dst: &mut [u8],
        mip: u32,
        slice: u32,
        row_pitch: usize,
        depth_pitch: usize,
    ) -> Result<(), Error> {
        let m = self.mips.get(mip as usize).ok_or(Error::Invalid)?;
        let depth = m.depth;
        let first = if self.desc.dimension == Dimension::Tex3d {
            if slice != 0 {
                return Err(Error::Invalid);
            }
            0
        } else {
            slice
        };
        if first >= self.slices {
            return Err(Error::Invalid);
        }
        if !self.addressable() {
            return Err(Error::Unsupported);
        }
        let n = self.desc.element_bytes as usize;
        let bytes = m.width as usize * n;
        let slice_bytes = (m.height as usize - 1)
            .checked_mul(row_pitch)
            .and_then(|offset| offset.checked_add(bytes))
            .ok_or(Error::TooSmall)?;

        // Multiple depth slices must not overwrite each other.
        if depth > 1 && depth_pitch < slice_bytes {
            return Err(Error::TooSmall);
        }

        let need = (depth as usize - 1)
            .checked_mul(depth_pitch)
            .and_then(|offset| offset.checked_add(slice_bytes))
            .ok_or(Error::TooSmall)?;
        let (tiled_len, linear_len) = if DETILE {
            (src.len(), dst.len())
        } else {
            (dst.len(), src.len())
        };
        let tiled_need = if DETILE {
            self.bytes_from(mip)
        } else {
            self.size
        };
        if tiled_len < tiled_need as usize || linear_len < need || row_pitch < bytes {
            return Err(Error::TooSmall);
        }
        // Linear surfaces need no row-run scratch or swizzle dispatch. If
        // both sides are tightly packed, copy the whole mip depth slice once.
        if self.desc.swizzle == Swizzle::LINEAR {
            let tiled_pitch = m.pitch as usize * n;
            for z in 0..depth {
                let base = (u64::from(first + z) * self.slice_size + m.offset) as usize;
                let linear_base = z as usize * depth_pitch;
                if tiled_pitch == bytes && row_pitch == bytes {
                    copy_run::<DETILE>(src, dst, base, linear_base, slice_bytes);
                } else {
                    for y in 0..m.height as usize {
                        copy_run::<DETILE>(
                            src,
                            dst,
                            base + y * tiled_pitch,
                            linear_base + y * row_pitch,
                            bytes,
                        );
                    }
                }
            }
            return Ok(());
        }
        // The row and depth contribute one common base to every column, so
        // the same contiguous runs repeat on every row, including mip tails.
        // Layout::walk has no callbacks or recursive calls. Reuse the
        // row-run scratch per worker rather than allocate it for each mip.
        thread_local! {
            static RUNS: std::cell::RefCell<Vec<(usize, usize, usize)>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        RUNS.with(|scratch| {
            let mut runs = scratch.borrow_mut();
            runs.clear();
            let mut first_linear = 0;
            let mut first_tiled = self.column(m, 0) as usize;
            let run = self.contiguous_columns();
            let tail_x = m.tail.map_or(0, |tail| tail.x);
            let mut x = run - (tail_x & (run - 1));
            while x < m.width {
                let offset = self.column(m, x) as usize;
                let at = x as usize * n;
                if offset != first_tiled + (at - first_linear) {
                    runs.push((first_tiled, first_linear, at - first_linear));
                    first_tiled = offset;
                    first_linear = at;
                }
                x = x.saturating_add(run);
            }
            runs.push((first_tiled, first_linear, bytes - first_linear));
            // A mip can end partway through the last run. Check the other runs
            // once so each row can copy them as fixed-size chunks.
            let (body, last) = runs.split_at(runs.len().saturating_sub(1));
            let chunk_size = body.first().map(|run| run.2).filter(|&size| {
                body.iter()
                    .all(|&(offset, _, len)| len == size && offset.is_multiple_of(size))
            });
            for z in 0..depth {
                let (s, inner) = self.split(first + z);
                let base = u64::from(s) * self.slice_size + m.offset;
                for y in 0..m.height {
                    let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                    let tiled_row = (base + self.row(m, y, inner)) as usize;
                    match chunk_size {
                        Some(8) if tiled_row.is_multiple_of(8) => {
                            copy_runs::<8, DETILE>(src, dst, body, tiled_row, linear_row)
                        }
                        Some(16) if tiled_row.is_multiple_of(16) => {
                            copy_runs::<16, DETILE>(src, dst, body, tiled_row, linear_row)
                        }
                        Some(32) if tiled_row.is_multiple_of(32) => {
                            copy_runs::<32, DETILE>(src, dst, body, tiled_row, linear_row)
                        }
                        _ => copy_runs::<0, DETILE>(src, dst, body, tiled_row, linear_row),
                    }
                    copy_runs::<0, DETILE>(src, dst, last, tiled_row, linear_row);
                }
            }
            Ok(())
        })
    }
}

fn copy_run<const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    tiled: usize,
    linear: usize,
    len: usize,
) {
    let (from, to) = if DETILE {
        (tiled, linear)
    } else {
        (linear, tiled)
    };
    dst[to..][..len].copy_from_slice(&src[from..][..len]);
}

/// A row of equal runs is contiguous in linear memory. Treat it as a
/// slice of arrays so only the tiled chunk needs a bounds check per copy.
/// Use the byte ranges for irregular runs and the last run of each row.
fn copy_runs<const N: usize, const DETILE: bool>(
    src: &[u8],
    dst: &mut [u8],
    runs: &[(usize, usize, usize)],
    tiled_row: usize,
    linear_row: usize,
) {
    if N == 0 {
        for &(tiled, linear, len) in runs {
            copy_run::<DETILE>(src, dst, tiled_row + tiled, linear_row + linear, len);
        }
    } else if DETILE {
        let tiled = src.as_chunks::<N>().0;
        let linear = dst[linear_row..][..runs.len() * N].as_chunks_mut::<N>().0;
        for (out, &(offset, ..)) in linear.iter_mut().zip(runs) {
            *out = tiled[(tiled_row + offset) / N];
        }
    } else {
        let tiled = dst.as_chunks_mut::<N>().0;
        let linear = src[linear_row..][..runs.len() * N].as_chunks::<N>().0;
        for (input, &(offset, ..)) in linear.iter().zip(runs) {
            tiled[(tiled_row + offset) / N] = *input;
        }
    }
}
