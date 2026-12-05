//! Landing the completed fetch, reusing per-job address scratch.
use super::*;
use crate::land;

pub(super) fn land(
    pieces: &[torn::Landed],
    check: Option<&torn::Check>,
    data: usize,
    after: u64,
) -> u64 {
    let merging = std::time::Instant::now();
    let _merging = crate::timeline::span("landing: merging fetched pieces");
    let mut written = 0;
    if land::on() {
        let titles: Vec<(usize, usize)> = pieces
            .iter()
            .map(|(shadow, lo, hi, _)| (shadow.span().0 as usize + lo, hi - lo))
            .collect();
        let jobs = land::jobs(&titles);
        let put = std::sync::atomic::AtomicU64::new(0);
        let one = |j: usize| {
            let working = std::time::Instant::now();
            if let Some(check) = check {
                for i in jobs[j].clone() {
                    // SAFETY: as below.
                    unsafe { check.look(i, data) };
                }
            }
            let mut notes = land::Notes::default();
            let mut addressed = Vec::new();
            let mut written = 0u64;
            for run in pieces[jobs[j].clone()].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                addressed.clear();
                addressed.extend(
                    run.iter()
                        .map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize)),
                );
                // SAFETY: the mapping of the fetched bytes, `total` of
                // them; the copy into it has run, and the next waits
                // for this call.
                written += unsafe { run[0].0.land_card(&addressed, after, &mut notes) };
            }
            notes.flush();
            put.fetch_add(written, Ordering::Relaxed);
            land::spent(land::stat::CARD_ALL, working);
        };
        match jobs.len() {
            0 => {}
            1 => one(0),
            n => land::each(n, &one),
        }
        land::count(land::stat::JOBS, jobs.len() as u64);
        written = put.into_inner();
    } else {
        let mut title = Vec::new();
        for (i, (shadow, lo, hi, at)) in pieces.iter().enumerate() {
            if let Some(check) = check {
                // SAFETY: as below.
                unsafe { check.look(i, data) };
            }
            // SAFETY: the mapping of the fetched bytes, `total` of them;
            // the copy into it has run.
            let gpu =
                unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
            let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
            shadow.walls_merged(gpu.len(), merged);
            written += merged as u64;
        }
    }
    land::spent(land::stat::CARD, merging);
    written
}
