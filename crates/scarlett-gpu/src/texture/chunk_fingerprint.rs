//! Bounded per-staging fingerprint of checked, complete source snapshots.
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const CHUNK: usize = 64 << 10;
const MAX_CHUNKS: usize = 256;
const MAX_ENTRIES: usize = (8 << 20) / std::mem::size_of::<Digest>();
static ENTRIES: AtomicUsize = AtomicUsize::new(0);

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_TEXTURE_CHUNK_FINGERPRINT").is_some_and(|v| v == "1")
            && std::env::var_os("SCARLETT_WATCH_MAPPING_EPOCH").is_some_and(|v| v == "1")
    })
}

pub(super) struct Fingerprint {
    generation: (u64, u64),
    size: usize,
    hashes: Box<[Digest]>,
}
impl Drop for Fingerprint {
    fn drop(&mut self) {
        ENTRIES.fetch_sub(self.hashes.len(), Relaxed);
    }
}
impl Fingerprint {
    pub(super) fn eligible(size: usize) -> bool {
        size > CHUNK && size.div_ceil(CHUNK) <= MAX_CHUNKS
    }
    fn new(generation: (u64, u64), source: &[u8]) -> Option<Self> {
        if !Self::eligible(source.len()) || generation.0 % 2 != 0 {
            return None;
        }
        let count = source.len().div_ceil(CHUNK);
        ENTRIES
            .fetch_update(Relaxed, Relaxed, |n| {
                n.checked_add(count).filter(|&v| v <= MAX_ENTRIES)
            })
            .ok()?;
        let hashes = source
            .chunks(CHUNK)
            .map(digest)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Some(Self {
            generation,
            size: source.len(),
            hashes,
        })
    }
    fn envelope(&self, lo: usize, hi: usize) -> Option<(usize, usize)> {
        if lo >= hi || hi > self.size {
            return None;
        }
        Some((
            lo / CHUNK * CHUNK,
            (hi.div_ceil(CHUNK) * CHUNK).min(self.size),
        ))
    }
    fn matches(&self, lo: usize, read: &[u8]) -> bool {
        let Some(hi) = lo.checked_add(read.len()) else {
            return false;
        };
        if self.envelope(lo, hi) != Some((lo, hi)) {
            return false;
        }
        self.hashes
            .get(lo / CHUNK..hi.div_ceil(CHUNK))
            .is_some_and(|known| {
                read.chunks(CHUNK)
                    .zip(known)
                    .all(|(bytes, &hash)| digest(bytes) == hash)
            })
    }
}
impl Staging {
    /// Returns None only when the journal cannot vouch for the range.
    /// The caller holds Last and uses the ordinary watched fallback then.
    pub(super) fn refresh_chunk_watched(&self, last: &mut Last, exact: bool) -> Option<usize> {
        if last.chunk_fingerprint.is_none()
            && ENTRIES
                .load(Relaxed)
                .saturating_add(self.read.div_ceil(CHUNK))
                > MAX_ENTRIES
        {
            return None;
        }
        let generation = crate::watch::mapping_generation();
        let start = self.memory as usize;
        let size = self.read;
        let valid = !exact
            && generation.0 % 2 == 0
            && last.watched_generation == Some(generation)
            && last.asked != 0
            && last
                .chunk_fingerprint
                .as_ref()
                .is_some_and(|f| f.generation == generation && f.size == size);
        let (now, bounds) = waited(1, || {
            crate::watch::dirty_bounds(
                start,
                start.checked_add(size)?,
                if valid { last.asked } else { 0 },
            )
        })?;
        let stable = || generation == crate::watch::mapping_generation();
        let mut probed = 0;
        if valid && now >= last.asked && stable() {
            if bounds.is_none() {
                return Some(0);
            }
            if let Some((lo, hi)) = bounds.and_then(|(lo, hi)| {
                last.chunk_fingerprint
                    .as_ref()?
                    .envelope(lo.checked_sub(start)?, hi.checked_sub(start)?)
            }) {
                if hi - lo <= size / 2 {
                    probed = hi - lo;
                    let matched = with_read(hi - lo, |read| {
                        let _span = tex_span(41, (hi - lo) as u64);
                        crate::host::read_into(self.memory.wrapping_add(lo), read)
                            && last
                                .chunk_fingerprint
                                .as_ref()
                                .is_some_and(|f| f.matches(lo, read))
                    });
                    if matched && stable() {
                        last.asked = now;
                        texture_sample(42, (size - (hi - lo)) as u64, std::time::Duration::ZERO);
                        return Some(hi - lo);
                    }
                }
            }
        }
        // A changed segment or uncertain provenance requires a fresh complete
        // image. Rebuild all hashes from that exact image, not from stale pages.
        let previous = last.chunk_fingerprint.take();
        last.watched_content.clear();
        last.hash = None;
        let mut complete = false;
        let ok = with_read(size, |read| {
            complete = crate::host::read_into(self.memory, read);
            if !complete {
                profiled_copy(read.as_mut_ptr(), self.memory, size, false);
            }
            if complete
                && valid
                && now >= last.asked
                && probed == 0
                && stable()
                && previous.as_ref().is_some_and(|f| f.matches(0, read))
                && stable()
            {
                last.chunk_fingerprint = previous;
                texture_sample(39, size as u64, std::time::Duration::ZERO);
                return true;
            }
            drop(previous);
            let ok = self.detile(read);
            if complete && ok && stable() {
                last.chunk_fingerprint = Fingerprint::new(generation, read);
            }
            ok
        });
        if !ok || !complete || !stable() {
            last.chunk_fingerprint = None;
        }
        let published = last.chunk_fingerprint.is_some();
        last.asked = if published { now } else { 0 };
        last.watched_generation = published.then_some(generation);
        Some(size.saturating_add(probed))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "D3D12 staging and actual Windows MEM_WRITE_WATCH"]
    fn native_chunk_refresh() {
        use std::{sync::atomic::Ordering::Relaxed, time::Instant};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let _host = crate::host::host().expect("native D3D12 device");
        let desc = [
            3u32, 0, 0, 0, 1024, 0, 1024, 0x9_0001, 98, 1, 0, 0x105, 0, 0,
        ];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                whole.next_multiple_of(CHUNK),
                MEM_COMMIT | MEM_RESERVE | MEM_WRITE_WATCH,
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
        let s = staging(resource, &copy, 0).unwrap();
        assert!(!s.on_demand && Fingerprint::eligible(s.read));
        let mut last = Last::default();
        assert_eq!(s.refresh_chunk_watched(&mut last, false), Some(s.read));
        assert!(last.chunk_fingerprint.is_some());
        assert!(s.dirty.swap(false, Relaxed));
        unsafe {
            *at = 0x5a;
        }
        assert_eq!(s.refresh_chunk_watched(&mut last, false), Some(CHUNK));
        assert!(!s.dirty.load(Relaxed));
        // A tiled source offset need not correspond to the same linear
        // destination offset. Compare the entire staging result to full detile.
        unsafe {
            std::ptr::write_bytes(at, 0xa5, CHUNK);
        }
        assert_eq!(
            s.refresh_chunk_watched(&mut last, false),
            Some(s.read + CHUNK)
        );
        assert!(s.dirty.swap(false, Relaxed));
        let changed = unsafe { std::slice::from_raw_parts(s.data, s.bytes as usize) }.to_vec();
        let mut reference = Last::default();
        s.refresh_watched(
            &mut reference,
            1,
            crate::watch::mapping_generation(),
            true,
            false,
        );
        assert!(changed == unsafe { std::slice::from_raw_parts(s.data, s.bytes as usize) });
        s.dirty.store(false, Relaxed);
        assert_eq!(s.refresh_chunk_watched(&mut last, true), Some(s.read));
        assert!(s.dirty.swap(false, Relaxed));
        let mut samples = [[0.; 5]; 2];
        for round in 0..5 {
            for j in 0..2 {
                let mode = (round + j) % 2;
                let mut last = Last::default();
                let generation = crate::watch::mapping_generation();
                let (now, _) =
                    crate::watch::writes_since(at as usize, at as usize + s.read, false, 0)
                        .unwrap();
                if mode == 0 {
                    s.refresh_watched(&mut last, now, generation, true, true);
                } else {
                    s.refresh_chunk_watched(&mut last, true).unwrap();
                }
                let mut bytes = 0;
                let start = Instant::now();
                for _ in 0..64 {
                    unsafe {
                        std::ptr::write_volatile(at, 0xa5);
                    }
                    s.dirty.store(false, Relaxed);
                    bytes += if mode == 0 {
                        let (now, unwritten) = crate::watch::writes_since(
                            at as usize,
                            at as usize + s.read,
                            false,
                            last.asked,
                        )
                        .unwrap();
                        assert!(!unwritten);
                        s.refresh_watched(&mut last, now, generation, false, true)
                    } else {
                        s.refresh_chunk_watched(&mut last, false).unwrap()
                    };
                    assert!(!s.dirty.load(Relaxed));
                }
                samples[mode][round] = start.elapsed().as_secs_f64() * 1000.;
                assert_eq!(bytes, 64 * if mode == 0 { s.read } else { CHUNK });
                println!(
                    "chunk_native mode={mode} bytes={bytes} source={} ms={:.3}",
                    s.read, samples[mode][round]
                );
            }
        }
        for (mode, values) in samples.iter_mut().enumerate() {
            values.sort_by(f64::total_cmp);
            println!("chunk_native_median mode={mode} ms={:.3}", values[2]);
        }
    }

    #[test]
    fn segments_validate_alignment_tail_and_mutation() {
        let mut data = vec![17; 3 * CHUNK + 37];
        let f = Fingerprint::new((2, 3), &data).unwrap();
        assert_eq!(f.envelope(CHUNK - 1, CHUNK + 1), Some((0, 2 * CHUNK)));
        assert_eq!(
            f.envelope(3 * CHUNK, 3 * CHUNK + 37),
            Some((3 * CHUNK, 3 * CHUNK + 37))
        );
        assert!(f.matches(CHUNK, &data[CHUNK..2 * CHUNK]));
        assert!(!f.matches(CHUNK + 1, &data[CHUNK + 1..2 * CHUNK]));
        data[CHUNK + 17] ^= 1;
        assert!(!f.matches(CHUNK, &data[CHUNK..2 * CHUNK]));
        assert!(f.matches(2 * CHUNK, &data[2 * CHUNK..]));
        assert!(Fingerprint::new((3, 3), &data).is_none());
        assert!(!Fingerprint::eligible((MAX_CHUNKS + 1) * CHUNK));
    }
}
