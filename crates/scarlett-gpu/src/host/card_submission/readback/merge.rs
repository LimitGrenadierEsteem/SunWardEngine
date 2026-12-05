//! Completed direct readback merging and per-declaration accounting.
use super::*;
type Shadow = crate::shadow::Shadow;
pub(super) type Piece = (usize, usize, usize, u64);

fn one(shadow: &Shadow, lo: usize, hi: usize, at: u64, data: usize, title: &mut Vec<u8>) -> usize {
    // SAFETY: the owner of the readback has waited for its verified fence
    // and retains the mapping through this synchronous merge.
    let gpu = unsafe { std::slice::from_raw_parts((data + at as usize) as *const u8, hi - lo) };
    let written = shadow.card_merge(lo, gpu, title);
    shadow.walls_merged(gpu.len(), written);
    written
}

pub(super) fn merge(plan: &CardPlan, pieces: Vec<Piece>, data: usize) -> Vec<usize> {
    let mut written = vec![0usize; plan.ranges.len()];
    if wide_merge() && pieces.len() >= 8 {
        // The original parallel path requires disjoint pieces. Keep its
        // eight-way partition, but retain each shadow once per declaration
        // and publish a single local result per group of adjacent indices.
        let shadows: Vec<_> = plan.ranges.iter().map(|r| r.shadow.clone()).collect();
        let each = pieces.len().div_ceil(8);
        let jobs = pieces.len().div_ceil(each);
        let results = crate::shadow::wide_map(jobs, move |j| {
            let mut title = Vec::new();
            let from = j * each;
            let to = (from + each).min(pieces.len());
            let mut result = Vec::new();
            for run in pieces[from..to].chunk_by(|a, b| a.0 == b.0) {
                let i = run[0].0;
                let mut count = 0usize;
                for &(_, lo, hi, at) in run {
                    count += one(&shadows[i], lo, hi, at, data, &mut title);
                }
                result.push((i, count));
            }
            result
        });
        for (i, n) in results.into_iter().flatten() {
            written[i] += n;
        }
    } else {
        let mut title = Vec::new();
        for (i, lo, hi, at) in pieces {
            written[i] += one(&plan.ranges[i].shadow, lo, hi, at, data, &mut title);
        }
    }
    written
}

/// Even an empty fetch accounts for every declaration in diagnostics.
pub(super) fn report(plan: &CardPlan, written: &[usize]) {
    COPY_BACK[1].fetch_add(written.iter().map(|&n| n as u64).sum(), Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    for (i, r) in plan.ranges.iter().enumerate() {
        let (from, to) = r.declared;
        crate::copystat::compared(from, to - from, written.get(i).copied().unwrap_or(0));
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = plan;
}
