//! Parallel comparison with stable results and one flat job plan.
use super::batch::Packed;
use super::*;
type Scan = (usize, usize, usize, usize, usize);
type Part = (usize, usize, usize, usize, usize, usize);
type Found = Vec<(usize, usize, usize)>;

pub(super) fn plan(scans: Vec<Scan>) -> Packed<Part> {
    let mut plan = Packed::default();
    let mut bytes = 0;
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let mut at = from;
        while at < to {
            // Match the old cut on absolute 64 KiB piece boundaries.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            plan.push((data, before, start, at, next, which));
            bytes += next - at;
            at = next;
            if bytes >= WIDE_JOB {
                plan.finish();
                bytes = 0;
            }
        }
    }
    plan.finish();
    plan
}

fn find(parts: &[Part]) -> Found {
    let mut found = Vec::new();
    for &(data, before, start, from, to, which) in parts {
        // SAFETY: the same retained mapping and snapshot contract as
        // find_all. Each comparison stays within a declared range.
        unsafe {
            let snapshot = std::slice::from_raw_parts((before + from) as *const u8, to - from);
            crate::shadow::readback::scan::visit_pieces(
                data,
                start,
                from,
                to,
                snapshot,
                from,
                |(at, n)| {
                    found.push((which, at, n));
                },
            );
        }
    }
    found
}

pub(super) fn execute(plan: Packed<Part>, ordered: bool) -> Vec<Found> {
    let n = plan.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![find(plan.job(0))];
    }
    if ordered {
        // One exclusive output per job, in producer order.
        return wide_map(n, move |i| find(plan.job(i)));
    }
    // Preserve the alternative unordered worker-publication policy.
    // Clean jobs allocate/publish no results. Sort nonempty JOBS rather
    // than every scan part; their internal order is already exact.
    let found: Arc<Mutex<Vec<(usize, Found)>>> = Arc::default();
    let published = found.clone();
    wide_each(n, move |i| {
        let mine = find(plan.job(i));
        if !mine.is_empty() {
            published
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((i, mine));
        }
    });
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|r| r.0);
    found.into_iter().map(|(_, pieces)| pieces).collect()
}
