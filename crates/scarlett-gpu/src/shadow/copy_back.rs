//! Byte-exact three-way CPU/GPU snapshot merge and phase telemetry.
use super::{first_difference, last_difference};
use std::sync::atomic::{AtomicU64, Ordering};

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream ScarlettPort #2009).
/// `mask` is scratch.
// Counters are opt-in, independent of the existing frame averages.
static BACK_PHASES: [[AtomicU64; 4]; 9] = [const { [const { AtomicU64::new(0) }; 4] }; 9];
const BACK_PHASE_NAMES: [&str; 9] = [
    "snapshot_lock",
    "scan",
    "title_read",
    "merge",
    "publish",
    "card_fetch",
    "card_merge",
    "relay_land_card",
    "relay_land_back",
];
fn back_profile() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| scarlett_core::logging::profile_enabled("SCARLETT_COPYBACK_PROFILE", false))
}
pub(crate) struct BackPhase(usize, u64, Option<std::time::Instant>);
pub(crate) fn back_phase(stage: usize, bytes: usize) -> BackPhase {
    BackPhase(
        stage,
        bytes as u64,
        back_profile().then(std::time::Instant::now),
    )
}
impl Drop for BackPhase {
    fn drop(&mut self) {
        if let Some(at) = self.2 {
            let elapsed = at.elapsed();
            crate::slow_profile::record(
                "copy_back",
                BACK_PHASE_NAMES[self.0],
                elapsed,
                self.1,
                "bytes",
            );
            let ns = elapsed.as_nanos().min(u64::MAX as u128) as u64;
            let c = &BACK_PHASES[self.0];
            c[0].fetch_add(1, Ordering::Relaxed);
            c[1].fetch_add(self.1, Ordering::Relaxed);
            c[2].fetch_add(ns, Ordering::Relaxed);
            c[3].fetch_max(ns, Ordering::Relaxed);
        }
    }
}
pub(super) fn back_scratch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("SCARLETT_COPYBACK_SCRATCH").is_some_and(|v| v == "1"))
}

// Preserve the exact three-way merge of back_piece, but save the original
// title bytes directly. No XOR reconstruction or redundant run enumeration.
pub(super) fn back_piece_scratch(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    was: &mut Vec<u8>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    let _merge = back_phase(3, n);
    was.clear();
    was.extend_from_slice(title);
    let mut differs = 0u8;
    for ((t, h), o) in title.iter_mut().zip(host.iter_mut()).zip(old) {
        let merged = super::coherency::cpu_priority_byte(*h, *o, *t);
        differs |= merged ^ *t;
        *t = merged;
        *h = merged;
    }
    (differs != 0).then_some((first, n))
}

#[cfg(test)]
#[test]
fn scratch_merge_matches_original() {
    let mut seed = 51u64;
    let mut rand = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as u8
    };
    let (mut title, mut was, mut legacy, mut mask, mut runs) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for n in [1usize, 3, 31, 32, 65, 4096, 65536] {
        for round in 0..40 {
            let old: Vec<u8> = (0..n).map(|_| rand()).collect();
            let mut h = old.clone();
            let mut t = old.clone();
            for i in 0..n {
                if rand() % 7 == 0 {
                    h[i] = rand();
                }
                if rand() % 5 == 0 {
                    t[i] = rand();
                }
            }
            let mut h2 = h.clone();
            let ok = round % 11 != 0;
            let read = |at: usize, out: &mut [u8]| {
                out.copy_from_slice(&t[at..at + out.len()]);
                ok
            };
            let a = back_piece(&mut h, &old, &mut legacy, &mut mask, &mut runs, read);
            let b = back_piece_scratch(&mut h2, &old, &mut title, &mut was, read);
            assert_eq!(a, b);
            assert_eq!(h, h2);
            if let Some((first, n)) = a {
                assert_eq!(title, legacy);
                assert_eq!(was, &t[first..first + n]);
                assert!(!runs.is_empty());
            }
        }
    }
}

#[cfg(test)]
#[test]
#[ignore = "CPU merge microbenchmark"]
fn copyback_scratch_throughput() {
    use std::time::Instant;
    let n = 65536usize;
    let old: Vec<u8> = (0..n).map(|i| (i * 31) as u8).collect();
    let mut gpu = old.clone();
    let mut cpu = old.clone();
    for i in (0..n).step_by(13) {
        gpu[i] ^= 0x81;
    }
    for i in (0..n).step_by(29) {
        cpu[i] ^= 0x27;
    }
    let mut host = gpu.clone();
    let (mut title, mut mask, mut runs, mut was) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut times = [Vec::new(), Vec::new()];
    for i in 0..300 {
        for mode in [i % 2, 1 - i % 2] {
            host.copy_from_slice(&gpu);
            let read = |at: usize, out: &mut [u8]| {
                out.copy_from_slice(&cpu[at..at + out.len()]);
                true
            };
            let began = Instant::now();
            if mode == 0 {
                let (_, n) =
                    back_piece(&mut host, &old, &mut title, &mut mask, &mut runs, read).unwrap();
                let original: Vec<u8> = title.iter().zip(&mask).map(|(a, b)| a ^ b).collect();
                std::hint::black_box(&original[..n]);
            } else {
                let (_, n) =
                    back_piece_scratch(&mut host, &old, &mut title, &mut was, read).unwrap();
                std::hint::black_box(&was[..n]);
            }
            std::hint::black_box(&host);
            times[mode].push(began.elapsed().as_nanos());
        }
    }
    for (mode, t) in times.iter_mut().enumerate() {
        t.sort_unstable();
        println!(
            "copyback_mode={mode} p50_ns={} p95_ns={}",
            (t[149] + t[150]) / 2,
            t[284]
        );
    }
}

fn back_piece_mask(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, ScarlettPort f39c6c2).
    let _merge = back_phase(3, n);
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title
        .iter_mut()
        .zip(host.iter_mut())
        .zip(old)
        .zip(mask.iter_mut())
    {
        let merged = super::coherency::cpu_priority_byte(*h, *o, *t);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    Some((first, n))
}

/// Production legacy mode: keep the exact mask merge but do not enumerate
/// runs that the publisher never consumes. Reuse the original-byte buffer.
pub(super) fn back_piece_reuse(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    was: &mut Vec<u8>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    let result = back_piece_mask(host, old, title, mask, read)?;
    was.clear();
    was.extend(
        title
            .iter()
            .zip(mask.iter())
            .map(|(now, changed)| now ^ changed),
    );
    Some(result)
}

#[cfg(test)]
pub(super) fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    let (first, n) = back_piece_mask(host, old, title, mask, read)?;
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

pub(super) fn report_phases() {
    if back_profile() {
        for (stage, c) in BACK_PHASE_NAMES.iter().zip(&BACK_PHASES) {
            let [calls, bytes, ns, max_ns] = c.each_ref().map(|v| v.swap(0, Ordering::Relaxed));
            if calls != 0 {
                tracing::info!(stage, calls, bytes, total_ns = ns, max_ns, "copyback_phase");
            }
        }
    }
}

#[cfg(test)]
#[test]
fn legacy_publish_reuses_original_storage_and_matches_runs() {
    let old = vec![3u8; 65536];
    let mut gpu = old.clone();
    let mut cpu = old.clone();
    for i in (0..old.len()).step_by(13) {
        gpu[i] = 9;
    }
    for i in (0..old.len()).step_by(29) {
        cpu[i] = 7;
    }
    let mut legacy_host = gpu.clone();
    let mut optimized_host = gpu.clone();
    let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
    let (mut title2, mut mask2, mut was) = (Vec::new(), Vec::new(), Vec::with_capacity(old.len()));
    let ptr = was.as_ptr();
    for _ in 0..4 {
        legacy_host.copy_from_slice(&gpu);
        optimized_host.copy_from_slice(&gpu);
        let read = |at: usize, out: &mut [u8]| {
            out.copy_from_slice(&cpu[at..at + out.len()]);
            true
        };
        let a = back_piece(
            &mut legacy_host,
            &old,
            &mut title,
            &mut mask,
            &mut runs,
            read,
        );
        let b = back_piece_reuse(
            &mut optimized_host,
            &old,
            &mut title2,
            &mut mask2,
            &mut was,
            read,
        );
        assert_eq!(a, b);
        let (first, n) = a.unwrap();
        assert_eq!(was, cpu[first..first + n]);
        assert_eq!(title, title2);
        assert_eq!(mask, mask2);
        assert_eq!(legacy_host, optimized_host);
        assert_eq!(was.as_ptr(), ptr);
    }
}
