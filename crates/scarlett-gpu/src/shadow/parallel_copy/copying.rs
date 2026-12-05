//! Exact copy regions, packed into bounded worker jobs.
use super::batch::Packed;
use super::{WIDE_JOB, wide_each};
type Move = (usize, usize, usize);

pub(in crate::shadow) fn copy_plan(copies: Vec<Move>) -> Packed<Move> {
    let mut plan = Packed::<Move>::default();
    let mut bytes = 0;
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            // Bare addresses do not establish allocation identity:
            // adjacent ranges may belong to separate mapped resources.
            // Keep each caller-supplied move separate.
            plan.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                plan.finish();
                bytes = 0;
            }
        }
    }
    plan.finish();
    plan
}

pub(in crate::shadow) fn run_copies(copies: Vec<Move>) {
    run_copy_plan(copy_plan(copies));
}

pub(in crate::shadow) fn run_copy_plan(plan: Packed<Move>) {
    // Each index is executed exactly once, using the existing wide
    // worker pool. All callbacks finish before the owned plan is freed.
    wide_each(plan.len(), move |i| {
        for &(src, dst, len) in plan.job(i) {
            // SAFETY: the original callers provide live, disjoint
            // copy regions, and the jobs preserve exactly their bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len);
            }
        }
    });
}

#[cfg(test)]
#[test]
fn packed_copy_regions_keep_original_moves_and_job_boundaries() {
    let copies = vec![
        (100, 100000000, 7),
        (107, 100000007, 11),
        (120, 100000018, 9),
        (129, 100000040, 3),
        (10000, 200000000, WIDE_JOB * 3 + 9),
        (0, 0, 0),
    ];
    let plan = copy_plan(copies.clone());
    let mut actual = Vec::new();
    for i in 0..plan.len() {
        let job = plan.job(i);
        assert!(job.iter().map(|r| r.2).sum::<usize>() <= WIDE_JOB);
        actual.extend_from_slice(job);
    }
    assert_eq!(&actual[..4], &copies[..4]);
    // Coalesce the output back into original contiguous groups.
    fn normalize(input: Vec<Move>) -> Vec<Move> {
        let mut out = Vec::<Move>::new();
        for r in input.into_iter().filter(|r| r.2 != 0) {
            match out.last_mut() {
                Some(last) if last.0 + last.2 == r.0 && last.1 + last.2 == r.1 => last.2 += r.2,
                _ => out.push(r),
            }
        }
        out
    }
    assert_eq!(normalize(actual), normalize(copies));
}
