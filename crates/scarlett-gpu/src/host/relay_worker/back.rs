//! CPU-visible readback planning and landing.
use super::*;
mod joined;
use joined::JoinedBack;
/// [`relay`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards). In two steps:
/// what is to be looked through and what of it differs ([`RelayBack::look`],
/// which needs nothing that the fetch from the card's memory brings), and
/// the merge.
pub(in crate::host) struct RelayBack {
    pub(super) work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    pub(super) found: Option<Vec<Vec<(usize, usize)>>>,
}

pub(in crate::host) fn relay_hand_back<'a>(back: impl Iterator<Item = &'a Declared>) -> RelayBack {
    let mut joined = JoinedBack::new();
    for (shadow, declared) in back {
        if !shadow.carded() {
            joined.add(shadow, declared);
        }
    }
    let mut work = Vec::new();
    for (shadow, spans) in joined.finish() {
        for (from, to) in spans {
            shadow.relay_compared(from, to - from);
            work.push((shadow.clone(), from, to));
        }
    }
    RelayBack { work, found: None }
}

impl RelayBack {
    /// Looks the ranges through, once; its time counts as `stat`.
    pub(in crate::host) fn look(&mut self, stat: usize) {
        if self.work.is_empty() || self.found.is_some() {
            return;
        }
        let scanning = std::time::Instant::now();
        // Looked through without a lock: a piece that changes meanwhile (a
        // later flight writing, the title's bytes going in) is found now or
        // by that flight's landing, and the merge looks again under the
        // lock.
        let phase = crate::shadow::back_phase(1, self.work.iter().map(|(_, a, b)| b - a).sum());
        self.found = Some(crate::shadow::find_all(&self.work));
        drop(phase);
        crate::land::spent(stat, scanning);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::BackScanUs,
            scanning.elapsed().as_micros() as u64,
        );
    }

    /// What differs goes into title memory.
    pub(in crate::host) fn merge(mut self) {
        use crate::land;
        self.look(land::stat::SCAN);
        let Some(found) = self.found else {
            return;
        };
        let merging = std::time::Instant::now();
        let mut written: Vec<u64> = Vec::new();
        if land::on() {
            // Pieces in the same block of title memory in one job, in order.
            let mut pieces: Vec<(usize, usize, usize, usize)> = found
                .iter()
                .enumerate()
                .flat_map(|(i, found)| {
                    let start = self.work[i].0.span().0 as usize;
                    found
                        .iter()
                        .map(move |&(at, n)| ((start + at) / land::BLOCK, i, at, n))
                })
                .collect();
            pieces.sort_by_key(|p| p.0);
            let jobs = land::jobs_by(&pieces, |p| (p.0, p.3));
            let put: Vec<std::sync::atomic::AtomicU64> =
                self.work.iter().map(|_| Default::default()).collect();
            let one = |j: usize| {
                let working = std::time::Instant::now();
                let mut notes = land::Notes::default();
                for run in pieces[jobs[j].clone()].chunk_by(|a, b| a.1 == b.1) {
                    let i = run[0].1;
                    let mut written = 0u64;
                    for &(_, _, at, n) in run {
                        written += self.work[i].0.land_back(at, n, &mut notes);
                    }
                    put[i].fetch_add(written, Ordering::Relaxed);
                }
                notes.flush();
                land::spent(land::stat::BACK_ALL, working);
            };
            match jobs.len() {
                0 => {}
                1 => one(0),
                n => land::each(n, &one),
            }
            land::count(land::stat::JOBS, jobs.len() as u64);
            written.extend(put.iter().map(|p| p.load(Ordering::Relaxed)));
        } else {
            let (mut now, mut title, mut was) = (Vec::new(), Vec::new(), Vec::new());
            for ((shadow, ..), found) in self.work.iter().zip(found) {
                let merge =
                    |(at, n)| shadow.relay_merge(at, n, &mut now, &mut title, &mut was) as u64;
                written.push(found.into_iter().map(merge).sum());
            }
        }
        land::spent(land::stat::BACK, merging);
        for ((_, from, to), written) in self.work.iter().zip(written) {
            COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written as usize);
            let _ = (from, to);
        }
    }
}
