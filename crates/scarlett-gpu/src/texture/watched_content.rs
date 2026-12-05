//! Content identity for complete write-watched snapshots only.
//! No reuse across staging instances, partial reads or mapping epochs.
use super::*;

#[derive(Default)]
pub(super) struct WatchedContent {
    baseline: Option<((u64, u64), Digest)>,
    admission: Admission,
}
impl WatchedContent {
    pub(super) fn clear(&mut self) {
        *self = Self::default();
    }
    pub(super) fn matches(&self, generation: (u64, u64), hash: Digest, exact: bool) -> bool {
        !exact && generation.0.is_multiple_of(2) && self.baseline == Some((generation, hash))
    }
    pub(super) fn publish(
        &mut self,
        generation: (u64, u64),
        after: (u64, u64),
        hash: Digest,
        ok: bool,
    ) {
        self.baseline = (ok && generation == after && generation.0.is_multiple_of(2))
            .then_some((generation, hash));
    }
}
#[derive(Default)]
struct Admission {
    generation: Option<(u64, u64)>,
    misses: u8,
    remaining: u8,
}
impl Admission {
    fn hash(&mut self, generation: (u64, u64), exact: bool) -> bool {
        if self.generation != Some(generation) || exact {
            *self = Self {
                generation: Some(generation),
                ..Self::default()
            };
        }
        if self.remaining == 0 {
            true
        } else {
            self.remaining -= 1;
            false
        }
    }
    fn observe(&mut self, matched: bool, comparable: bool) {
        if matched {
            self.misses = 0;
        } else if comparable {
            self.misses += 1;
            if self.misses >= 4 {
                self.misses = 0;
                self.remaining = 16;
            }
        }
    }
}
pub(super) fn adaptive_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_TEXTURE_ADAPTIVE_CONTENT").is_some_and(|v| v == "1")
    })
}
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        adaptive_enabled()
            || std::env::var_os("SCARLETT_TEXTURE_WATCHED_CONTENT").is_some_and(|v| v == "1")
    })
}

impl Staging {
    /// Last lock is held by the caller. A failed checked read falls back to
    /// the existing sparse reader; it cannot establish a content identity.
    pub(super) fn refresh_watched(
        &self,
        last: &mut Last,
        now: u64,
        generation: (u64, u64),
        exact: bool,
        dedup: bool,
    ) -> usize {
        self.refresh_watched_policy(
            last,
            now,
            generation,
            exact,
            dedup,
            dedup && adaptive_enabled(),
        )
    }
    fn refresh_watched_policy(
        &self,
        last: &mut Last,
        now: u64,
        generation: (u64, u64),
        exact: bool,
        dedup: bool,
        adaptive: bool,
    ) -> usize {
        let size = self.read;
        let mut complete = false;
        let ok = with_read(size, |read| {
            if dedup {
                let read_ok = {
                    let _span = tex_span(38, size as u64);
                    crate::host::read_into(self.memory, read)
                };
                if read_ok {
                    let before_hash = crate::watch::mapping_generation();
                    complete = generation == before_hash && generation.0.is_multiple_of(2);
                    if adaptive && !last.watched_content.admission.hash(generation, exact) {
                        last.watched_content.baseline = None;
                        texture_sample(40, size as u64, std::time::Duration::ZERO);
                        return prepared::consume(self, read) || self.detile(read);
                    }
                    let hash = digest(read);
                    let after = crate::watch::mapping_generation();
                    let matched = complete
                        && generation == after
                        && last.watched_content.matches(generation, hash, exact);
                    if adaptive && complete && generation == after && !exact {
                        let comparable = last
                            .watched_content
                            .baseline
                            .is_some_and(|(g, _)| g == generation);
                        last.watched_content.admission.observe(matched, comparable);
                    }
                    if matched {
                        texture_sample(39, size as u64, std::time::Duration::ZERO);
                        return true;
                    }
                    let ok = prepared::consume(self, read) || self.detile(read);
                    last.watched_content.publish(
                        generation,
                        crate::watch::mapping_generation(),
                        hash,
                        ok && complete && generation == after,
                    );
                    return ok;
                }
            }
            last.watched_content.clear();
            profiled_copy(read.as_mut_ptr(), self.memory, size, false);
            self.detile(read)
        });
        // The hash used by other refresh paths must not describe a previous
        // image after watched memory replaced the staging contents.
        last.hash = None;
        let stable = dedup && ok && complete && generation == crate::watch::mapping_generation();
        if dedup && !stable {
            last.watched_content.clear();
        }
        last.asked = if ok && (!dedup || stable) { now } else { 0 };
        last.watched_generation = stable.then_some(generation);
        size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "native texture staging; controlled complete snapshots"]
    fn native_watched_repeats() {
        use std::{sync::atomic::Ordering::Relaxed, time::Instant};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        let _host = crate::host::host().expect("native D3D12 device");
        let desc = [
            3u32, 0, 0, 0, 1024, 0, 1024, 0x9_0001, 98, 1, 0, 0x105, 0, 0,
        ];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                whole,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!at.is_null());
        unsafe {
            std::ptr::write_bytes(at, 0x5a, whole);
        }
        let resource = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(resource, 0);
        let copy = crate::resource::host_copy(resource).unwrap();
        let s = staging(resource, &copy, 0).expect("native staging");
        assert!(!s.on_demand);
        let mut last = Last::default();
        let generation = crate::watch::mapping_generation();
        s.refresh_watched(&mut last, 1, generation, false, true);
        assert!(s.dirty.swap(false, Relaxed));
        assert!(last.watched_content.baseline.is_some());
        s.refresh_watched(&mut last, 2, generation, false, true);
        assert!(!s.dirty.load(Relaxed));
        s.refresh_watched(&mut last, 3, generation, true, true);
        assert!(s.dirty.swap(false, Relaxed));
        unsafe {
            std::ptr::write_bytes(at, 0xa5, whole);
        }
        s.refresh_watched(&mut last, 4, generation, false, true);
        assert!(s.dirty.swap(false, Relaxed));
        assert_eq!(
            unsafe { *s.data.add(s.footprints[0].Offset as usize) },
            0xa5
        );
        for mode in [false, true] {
            let mut last = Last::default();
            s.refresh_watched(&mut last, 1, generation, false, mode);
            let start = Instant::now();
            let mut detiles = 0;
            for i in 0..64 {
                s.dirty.store(false, Relaxed);
                s.refresh_watched(&mut last, i + 2, generation, false, mode);
                detiles += s.dirty.load(Relaxed) as usize;
            }
            assert_eq!(detiles, if mode { 0 } else { 64 });
            println!(
                "watched_repeat mode={mode} requests=64 detiles={detiles} bytes={} ms={:.3}",
                s.read,
                start.elapsed().as_secs_f64() * 1000.
            );
        }
        // All changes are real writes to the same mapped source. A warm
        // baseline is established outside the timed interval in each sample.
        for changing in [false, true] {
            let mut samples = [[0.; 5]; 3];
            for round in 0..5 {
                for j in 0..3 {
                    let mode = (round + j) % 3;
                    let mut last = Last::default();
                    unsafe {
                        *at = 0xff;
                    }
                    s.refresh_watched_policy(&mut last, 1, generation, false, mode != 0, mode == 2);
                    let mut hashes = 0;
                    let mut detiles = 0;
                    let start = Instant::now();
                    for i in 0..64 {
                        if changing {
                            unsafe {
                                *at = i as u8;
                            }
                        }
                        s.dirty.store(false, Relaxed);
                        s.refresh_watched_policy(
                            &mut last,
                            i + 2,
                            generation,
                            false,
                            mode != 0,
                            mode == 2,
                        );
                        hashes += last.watched_content.baseline.is_some() as usize;
                        detiles += s.dirty.load(Relaxed) as usize;
                    }
                    samples[mode][round] = start.elapsed().as_secs_f64() * 1000.;
                    assert_eq!(detiles, if changing || mode == 0 { 64 } else { 0 });
                    assert_eq!(
                        hashes,
                        match mode {
                            0 => 0,
                            1 => 64,
                            _ if changing => 16,
                            _ => 64,
                        }
                    );
                    println!(
                        "adaptive_content changing={changing} mode={mode} hashes={hashes} detiles={detiles} ms={:.3}",
                        samples[mode][round]
                    );
                }
            }
            for (mode, values) in samples.iter_mut().enumerate() {
                values.sort_by(f64::total_cmp);
                println!(
                    "adaptive_content_median changing={changing} mode={mode} ms={:.3}",
                    values[2]
                );
            }
        }
    }

    #[test]
    fn adaptive_admission_reprobes_and_resets() {
        let mut a = Admission::default();
        let g = (2, 1);
        assert!(a.hash(g, false));
        a.observe(false, false);
        for _ in 0..4 {
            assert!(a.hash(g, false));
            a.observe(false, true);
        }
        for _ in 0..16 {
            assert!(!a.hash(g, false));
        }
        assert!(a.hash(g, false));
        a.observe(false, false);
        assert!(a.hash(g, false));
        a.observe(true, true);
        for _ in 0..32 {
            assert!(a.hash(g, false));
            a.observe(true, true);
        }
        for _ in 0..4 {
            a.observe(false, true);
        }
        assert!(!a.hash(g, false));
        assert!(a.hash((4, 1), false));
        for _ in 0..4 {
            a.observe(false, true);
        }
        assert!(a.hash((4, 1), true));
        let mut c = WatchedContent::default();
        c.admission.remaining = 16;
        c.clear();
        assert_eq!(c.admission.remaining, 0);
    }

    #[test]
    fn only_successful_complete_stable_snapshots_can_match() {
        let mut c = WatchedContent::default();
        let a = digest(b"texture A");
        let b = digest(b"texture B");
        assert!(!c.matches((2, 1), a, false));
        c.publish((2, 1), (2, 1), a, true);
        assert!(c.matches((2, 1), a, false));
        assert!(!c.matches((2, 1), a, true));
        assert!(!c.matches((2, 1), b, false));
        assert!(!c.matches((2, 2), a, false));
        c.publish((2, 1), (4, 1), b, true);
        assert!(!c.matches((4, 1), b, false));
        c.publish((3, 1), (3, 1), b, true);
        assert!(!c.matches((3, 1), b, false));
        c.publish((4, 1), (4, 1), b, false);
        assert!(!c.matches((4, 1), b, false));
        c.publish((4, 1), (4, 1), b, true);
        c.clear();
        assert!(!c.matches((4, 1), b, false));
    }
}
