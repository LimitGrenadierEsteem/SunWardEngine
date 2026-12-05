//! Watched and guarded title-memory reads, including partial mapping recovery.
use super::super::*;

impl Staging {
    pub(in crate::texture) fn refresh_timed(&self) -> usize {
        let size = self.read;
        let start = self.memory as usize;
        let mut last = waited(0, || self.last.lock().unwrap_or_else(|e| e.into_inner()));
        let last = &mut *last;
        let exact = self.exact.swap(false, std::sync::atomic::Ordering::Relaxed);
        let alone = self.once.load(std::sync::atomic::Ordering::Relaxed);
        if alone && !exact && last.hash.is_some() {
            return 0;
        }
        static INCREMENTAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static TILES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let tiled = !alone
            && *TILES.get_or_init(|| {
                std::env::var_os("SCARLETT_TEXTURE_DIRTY_TILES").is_some_and(|v| v == "1")
            })
            && self.dirty_tile_eligible();
        let incremental = tiled
            || !alone
                && *INCREMENTAL.get_or_init(|| {
                    std::env::var_os("SCARLETT_TEXTURE_DIRTY_ROWS").is_some_and(|v| v == "1")
                })
                && self.dirty_row_eligible();
        if incremental {
            let generation = crate::watch::mapping_generation();
            let valid = generation.0.is_multiple_of(2)
                && last.watched_generation == Some(generation)
                && !exact;
            if let Some((now, bounds)) = waited(1, || {
                crate::watch::dirty_bounds(start, start + size, if valid { last.asked } else { 0 })
            }) {
                let stable = generation == crate::watch::mapping_generation();
                if valid && stable {
                    if bounds.is_none() {
                        return 0;
                    }
                    if let Some((lo, hi)) = bounds
                        && let Some(bytes) = if tiled {
                            self.refresh_dirty_tiles(lo - start, hi - start)
                        } else {
                            self.refresh_dirty_rows(lo - start, hi - start)
                        }
                    {
                        // A mapping change during the partial copy forces a full
                        // refresh instead of publishing a mixed baseline.
                        if generation == crate::watch::mapping_generation() {
                            last.asked = now;
                            last.hash = None;
                            last.watched_generation = Some(generation);
                            return bytes;
                        }
                    }
                }
                // A changed mapping or unsupported layout must be rebuilt.
                if tiled {
                    texture_sample(34, size as u64, std::time::Duration::ZERO);
                }
                let ok = with_read(size, |read| {
                    profiled_copy(read.as_mut_ptr(), self.memory, size, false);
                    self.detile(read)
                });
                last.asked = if ok { now } else { 0 };
                last.hash = None;
                last.watched_generation = (ok
                    && stable
                    && generation.0.is_multiple_of(2)
                    && generation == crate::watch::mapping_generation())
                .then_some(generation);
                return size;
            }
            // Do not use the old watched timestamp after transitioning to
            // a guarded/untracked path: the provenance of the data changed.
            if tiled {
                texture_sample(35, size as u64, std::time::Duration::ZERO);
            }
            if last.watched_generation.take().is_some() {
                last.asked = 0;
            }
        }
        if !incremental
            && !alone
            && !self.on_demand
            && chunk_fingerprint::enabled()
            && chunk_fingerprint::Fingerprint::eligible(size)
        {
            if let Some(bytes) = self.refresh_chunk_watched(last, exact) {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexWatched, bytes as u64);
                return bytes;
            }
        }
        if last.chunk_fingerprint.take().is_some() {
            last.watched_generation = None;
            last.asked = 0;
        }
        if !incremental && !alone {
            let dedup = watched_content::enabled() && !self.on_demand && size != 0;
            let generation = if dedup {
                crate::watch::mapping_generation()
            } else {
                (0, 0)
            };
            let valid = !dedup
                || (generation.0.is_multiple_of(2) && last.watched_generation == Some(generation));
            if let Some((now, unwritten)) = waited(1, || {
                crate::watch::writes_since(
                    start,
                    start + size,
                    false,
                    if valid { last.asked } else { 0 },
                )
            }) {
                if !exact
                    && unwritten
                    && valid
                    && (!dedup || generation == crate::watch::mapping_generation())
                {
                    return 0;
                }
                let bytes = self.refresh_watched(last, now, generation, exact, dedup);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexWatched, bytes as u64);
                return bytes;
            }
        }
        last.watched_content.clear();
        if last.watched_generation.take().is_some() {
            last.asked = 0;
        }
        // View memory has no write-watch, and a texture there was hashed
        // whole at every check: 229 MB and 51 ms a frame in a gameplay view
        // where two textures change (run 58). It is guarded now, as buffers
        // in view memory are: a write of the title's to it faults once and
        // is noted, a mapping is announced by the runtime. While neither
        // happened the texture is as it was. What the guard cannot see (a
        // write to the same pages through another view) is still found by
        // the hash, which is taken every eighth frame only, by the
        // texture's address, so the textures take turns.
        // `SCARLETT_TEXTURE_GUARD=0` hashes at every check, as before.
        static GUARD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // The guard saw no write: a change the hash finds came another way.
        let mut blind = false;
        if !alone
            && *GUARD
                .get_or_init(|| std::env::var_os("SCARLETT_TEXTURE_GUARD").is_none_or(|v| v != "0"))
            && let Some((now, unwritten)) = waited(1, || {
                crate::watch::writes_since(start, start + size, true, last.asked)
            })
        {
            const HASH_EVERY: u64 = 8;
            last.asked = now;
            let frame = crate::frame::current();
            let turn = frame
                .wrapping_add((start >> 16) as u64)
                .is_multiple_of(HASH_EVERY);
            // A texture starts hot: one written that way from its first
            // frames on changes before the hash has ever caught it.
            if last.hot_until == 0 {
                last.hot_until = frame + HOT_FRAMES;
            }
            let hot = hot_textures() && frame < last.hot_until;
            if !exact && unwritten && !turn && !hot {
                return 0;
            }
            blind = unwritten;
        }
        // A change the guard did not see: hashed at every check for a while.
        let found_blind = |last: &mut Last| {
            if blind && hot_textures() {
                last.hot_until = crate::frame::current() + HOT_FRAMES;
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHot, 1);
            }
        };
        // From here on the texture's memory may be read in place. Held until
        // that read is done: the runtime changes what title memory shows
        // only with this taken alone, so what `committed` finds mapped
        // stays mapped (see `crate::watch::title_memory_reading`; without
        // it a page went between the asking and the read in runs 71 and
        // 74).
        let _mapped = if no_wait() && !exact {
            // Not waited for: while the runtime remaps title memory the
            // texture is read through the kernel instead, whole or not at
            // all (`no_wait`).
            let Some(mapped) = crate::watch::title_memory_reading_now() else {
                return self.refresh_unlocked(last, size);
            };
            mapped
        } else {
            waited(2, || crate::watch::title_memory_reading())
        };
        // The runtime's section registry proves the alias maps one continuous
        // range. The existing mapping read guard is held here. No cached
        // virtual address survives this scope. On-demand mip judgement and
        // explicit kernel-copy configurations keep their established path.
        if alias_refresh_on() && !self.on_demand && !through_copy() && size != 0 {
            let alias = {
                let _span = tex_span(25, size as u64);
                crate::inplace::beside(start, size)
            };
            if let Some(at) = alias {
                let _span = tex_span(26, size as u64);
                // SAFETY: beside's contract guarantees a committed continuous
                // section range while the mapping read guard is held. This
                // is the same data as the title view, without its guards.
                let tiled = unsafe { std::slice::from_raw_parts(at as *const u8, size) };
                let hash = digest(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.hash != Some(hash) {
                    last.hash = Some(hash);
                    found_blind(last);
                    self.detile(tiled);
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                }
                return size;
            }
            texture_sample(28, size as u64, std::time::Duration::ZERO);
        }
        // A successful checked read supplies the actual bytes and evidence
        // of readability. A failed read cannot publish a new snapshot.
        // On-demand mip selection keeps its established per-mip checks.
        if probe_policy::direct_probe() && !self.on_demand && size != 0 {
            let read = with_read(size, |tiled| {
                let _span = tex_span(38, size as u64);
                if !crate::host::read_into(self.memory, tiled) {
                    return false;
                }
                let hash = digest(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.hash != Some(hash) {
                    last.hash = Some(hash);
                    found_blind(last);
                    if !prepared::consume(self, tiled) {
                        self.detile(tiled);
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                }
                true
            });
            if read {
                return size;
            }
        }
        if !committed(self.memory, size) {
            // Partly mapped: a streamed texture with only some mips' pages
            // there, the usual state while it streams in. Read through the
            // copy, which stands unmapped pages (zeros), and upload what
            // is there; nothing at all mapped changes nothing.
            // shortcut: read again at most every 30 frames (reading around
            // unmapped pages is slow, and nothing tells us when pages
            // arrive): a mip that streams in shows up to 30 frames late.
            let frame = crate::frame::current();
            if !exact && last.partial.is_some_and(|at| frame < at + 30) {
                return 0;
            }
            last.partial = Some(frame);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
            let changed = with_read(size, |read| {
                profiled_copy(read.as_mut_ptr(), self.memory, size, false);
                let hash = digest(read);
                if last.hash == Some(hash) {
                    return false;
                }
                last.hash = Some(hash);
                if read.iter().all(|&b| b == 0) {
                    return false;
                }
                self.detile(read);
                true
            });
            #[cfg(feature = "diagnostics")]
            if changed {
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
            }
            if changed {
                found_blind(last);
            }
            return size;
        }
        if through_copy() {
            return with_title(self.memory, size, |tiled| {
                let hash = digest(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
                if last.hash == Some(hash) {
                    return size;
                }
                last.hash = Some(hash);
                found_blind(last);
                self.detile(tiled);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
                size
            });
        }
        // SAFETY: committed memory of the texture's layout size, and it
        // stays committed while `_mapped` is held.
        let tiled = unsafe { std::slice::from_raw_parts(self.memory, size) };
        let hash = digest(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
        if last.hash == Some(hash) {
            return size;
        }
        last.hash = Some(hash);
        found_blind(last);
        self.detile(tiled);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
        size
    }

    /// A refresh while the runtime is remapping title memory ([`no_wait`]):
    /// the texture is read through the kernel, which fails if a page of it
    /// is not there at this moment. Then a staging buffer that was filled
    /// before keeps what it holds and the texture is looked at again at its
    /// next refresh (what was learnt about writes to it is forgotten, so
    /// that it is not passed over as unwritten); one never filled takes the
    /// pages that are there ([`Staging::fill`]). Returns the bytes read.
    pub(in crate::texture) fn refresh_unlocked(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let read = with_read(size, |read| {
            let ok = {
                let _span = tex_span(12, size as u64);
                crate::host::read_into(self.memory, read)
            };
            if !ok {
                return false;
            }
            let hash = digest(read);
            if last.hash != Some(hash) {
                last.hash = Some(hash);
                self.detile(read);
            }
            true
        });
        if read {
            UNLOCKED[0].fetch_add(1, Relaxed);
            size
        } else if last.hash.is_none() && fill_unlocked() {
            self.fill(last, size)
        } else {
            UNLOCKED[1].fetch_add(1, Relaxed);
            last.asked = 0;
            0
        }
    }

    /// The first filling of the staging buffer while the runtime is
    /// remapping title memory, of a texture not all of which can be read:
    /// with the pages that are there, zeros for the others, as a partly
    /// mapped texture is filled under the lock. Pages that are away only
    /// for the moment of a change (the runtime unmaps the rest of a view to
    /// change one page of it) are read when that change is over. If less
    /// was read than was mapped when the upload was recorded, or is mapped
    /// now, the texture's slots are looked at again.
    pub(in crate::texture) fn fill(&self, last: &mut Last, size: usize) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let start = self.memory as u64;
        let mut there = 0;
        let got = with_read(size, |read| {
            let mut got = 0;
            for _ in 0..4 {
                got = {
                    let _span = tex_span(13, size as u64);
                    crate::host::read_there(self.memory, read) as u64
                };
                there = mapped_bytes(self.memory, size);
                if got >= there.max(self.expected.load(Relaxed)) {
                    break;
                }
                let _span = tex_span(11, 0);
                crate::watch::change_over();
            }
            if got != 0 {
                last.hash = Some(digest(read));
                self.detile(read);
            }
            got
        });
        last.partial = Some(crate::frame::current());
        UNLOCKED[2].fetch_add(1, Relaxed);
        if got < there.max(self.expected.load(Relaxed)) {
            UNLOCKED[3].fetch_add(1, Relaxed);
            last.asked = 0;
            crate::descriptor::host::read_short(start);
        } else {
            crate::descriptor::host::read_all(start);
        }
        size
    }
}
