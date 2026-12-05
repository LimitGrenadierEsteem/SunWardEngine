//! deferred execution for HostList.
use super::*;

impl HostList {
    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges). Copies and fills that
    /// `taken` names (by their place) are left out: they are done on the
    /// card ([`card_steps`]).
    pub(super) fn run_deferred(
        &self,
        batch: &mut Batch,
        air: &[(usize, usize)],
        taken: impl Fn(usize) -> bool,
        uploads: &mut texture_prelude::ListUploads<'_>,
    ) {
        use crate::prep_profile::{Counter as PC, Scope as PS};
        let prep = crate::prep_profile::counters();
        let _prep_run = prep.span(PS::SubmitRunDeferred);
        let prep_on = crate::prep_profile::enabled();
        let mut prep_counts = [0u64; 8];
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        // The time and the bytes of the copies and fills, some 13,000 a
        // frame between 20,000 refreshes: summed here and added once.
        let (mut us, mut bytes) = (std::time::Duration::ZERO, 0u64);
        #[cfg(feature = "diagnostics")]
        let (mut copies, mut refreshes, mut refreshed) = (0u64, 0u64, 0u64);
        let profiled = crate::frametl::on();
        let mut last: Option<(usize, std::time::Instant)> = None;
        for (i, step) in self.deferred().copies.iter().enumerate() {
            if matches!(step, Step::Copy(..) | Step::Fill(..)) && taken(i) {
                continue;
            }
            if prep_on {
                let count = match step {
                    Step::Copy(_, _, len) => Some((0, *len)),
                    Step::Fill(_, _, len, _) => Some((2, *len)),
                    Step::Placed(p) => Some((4, p.len)),
                    Step::Refresh(_, _, len) => Some((6, *len)),
                    _ => None,
                };
                if let Some((index, len)) = count {
                    prep_counts[index] += 1;
                    prep_counts[index + 1] += len as u64;
                }
            }
            if profiled {
                let now = std::time::Instant::now();
                if let Some((kind, since)) = last {
                    crate::frametl::step(kind, (now - since).as_nanos() as u64);
                }
                let kind = match step {
                    Step::Copy(..) | Step::Placed(..) => 0,
                    Step::Fill(..) | Step::Plane(..) => 1,
                    Step::Refresh(..) => 2,
                    Step::Run(..) => 3,
                    Step::Host(..) => 4,
                    Step::GpuWrite(..) => 5,
                    Step::Texture(..) => 6,
                };
                last = Some((kind, now));
            }
            let (started, copied) = match step {
                &Step::Copy(dst, src, len) => {
                    let _prep = prep.span(PS::SubmitCopy);
                    let started = std::time::Instant::now();
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    batch.fill();
                    uploads.flush(batch);
                    batch.title_written();
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    // What the card holds there may be another value although
                    // ours did not change.
                    if send::own() {
                        crate::shadow::send_copied(dst, len);
                    }
                    (started, len)
                }
                &Step::Fill(dst, src, len, _) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    if wide_fills() {
                        batch.fills.push((dst, src, len));
                        bytes += len as u64;
                        continue;
                    }
                    let _prep = prep.span(PS::SubmitFill);
                    let started = std::time::Instant::now();
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    (started, len)
                }
                Step::Placed(p) => {
                    let started = std::time::Instant::now();
                    let free =
                        !touches(air, p.src, p.src + p.len) && !touches(air, p.dst, p.dst + p.len);
                    batch.fill();
                    if free {
                        uploads.flush(batch);
                        batch.title_written();
                    }
                    if let Some(bytes) = p.prepare(free) {
                        batch.placed.push((p.shadow.clone(), p.dst, bytes));
                    }
                    (started, p.len)
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        refreshes += 1;
                        refreshed += *len as u64;
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Run(work) | Step::Host(work, _) => {
                    batch.fill();
                    #[cfg(feature = "diagnostics")]
                    let started = std::time::Instant::now();
                    if matches!(step, Step::Run(_)) {
                        uploads.flush(batch);
                        batch.title_written();
                    }
                    let _step = crate::timeline::span("a step of ours");
                    work();
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if matches!(step, Step::Run(_)) {
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    batch.flush_one(shadow);
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    shadow.writing(*address, *len);
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::Texture(staging, copy) => {
                    if let Some(copy) = copy {
                        uploads.add(staging, copy);
                    }
                    if batch.texture_due(staging) {
                        batch.due.push(staging.clone());
                        if !wide_textures() {
                            batch.refresh_textures();
                        }
                    }
                    continue;
                }
                Step::Plane((_, len), fill) => {
                    let started = std::time::Instant::now();
                    fill();
                    PREPARING[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                    PREPARING[3].fetch_add(*len as u64, Ordering::Relaxed);
                    continue;
                }
            };
            us += started.elapsed();
            bytes += copied as u64;
        }
        if let Some((kind, since)) = last {
            crate::frametl::step(kind, since.elapsed().as_nanos() as u64);
        }
        if prep_on {
            for (counter, value) in [
                PC::SubmitCopySteps,
                PC::SubmitCopyBytes,
                PC::SubmitFillSteps,
                PC::SubmitFillBytes,
                PC::SubmitPlacedSteps,
                PC::SubmitPlacedBytes,
                PC::SubmitRefreshSteps,
                PC::SubmitRefreshBytes,
            ]
            .into_iter()
            .zip(prep_counts)
            {
                prep.add(counter, value);
            }
        }
        PREPARING[0].fetch_add(us.as_micros() as u64, Ordering::Relaxed);
        PREPARING[1].fetch_add(bytes, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, copies);
            add(C::CopyBytes, bytes);
            add(C::Refreshes, refreshes);
            add(C::RefreshBytes, refreshed);
            SPLIT[7].fetch_add(us.as_nanos() as u64, Ordering::Relaxed);
        }
    }
}
