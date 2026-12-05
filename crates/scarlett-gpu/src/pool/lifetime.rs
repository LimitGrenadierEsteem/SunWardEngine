//! Staging placement affinity and observed owner lifetime, not a fence policy.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Class {
    Required,
    Speculative,
    Mixed,
}
impl Class {
    pub(super) fn from_speculative(v: bool) -> Self {
        if v { Self::Speculative } else { Self::Required }
    }
    fn index(self) -> usize {
        match self {
            Self::Required => 0,
            Self::Speculative => 1,
            Self::Mixed => 2,
        }
    }
}

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("SCARLETT_STAGING_LIFETIME_AFFINITY").is_some_and(|v| v == "1")
    })
}

pub(super) fn profiling() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        enabled() || std::env::var_os("SCARLETT_STAGING_LIFETIME_PROFILE").is_some_and(|v| v == "1")
    })
}

// Same-class occupied blocks first, empty blocks next, other occupied blocks
// last. Never grow solely to enforce segregation.
fn rank<B>(block: &Block<B>, class: Class) -> u8 {
    if block.free.whole(block.capacity) {
        1
    } else if block.affinity == Some(class) {
        0
    } else {
        2
    }
}

impl<B: Clone> Pool<B> {
    pub(super) fn take_affinity(
        &mut self,
        len: u64,
        align: u64,
        class: Class,
        best_fit: bool,
    ) -> Option<(usize, u64)> {
        let mut best: Option<((u8, u64, usize), u64, u64, u64)> = None;
        for (i, slot) in self.blocks.iter_mut().enumerate() {
            let Some(b) = slot else { continue };
            let priority = rank(b, class);
            if best
                .as_ref()
                .is_some_and(|(key, _, _, _)| priority > key.0 || (!best_fit && priority == key.0))
            {
                continue;
            }
            let fit = if best_fit {
                b.free.best_fit(len, align)
            } else {
                b.free.fit(len, align)
            };
            let Some((start, size, at)) = fit else {
                continue;
            };
            let key = (priority, if best_fit { size } else { 0 }, i);
            if best.as_ref().is_none_or(|(old, _, _, _)| key < *old) {
                best = Some((key, start, size, at));
                if priority == 0 && (!best_fit || size == len) {
                    break;
                }
            }
        }
        let ((_, _, i), start, size, at) = best?;
        Some((i, self.blocks[i].as_mut()?.free.cut(start, size, at, len)))
    }

    pub(super) fn mark_affinity(&mut self, block: usize, len: u64) {
        let Some(class) = self.affinity else {
            return;
        };
        let b = self.blocks[block].as_mut().expect("allocated block");
        if b.free.bytes() == b.capacity - len {
            b.affinity = Some(class);
        } else if b.affinity != Some(class) {
            b.affinity = Some(Class::Mixed);
        }
    }

    pub(super) fn affinity_capacity(&self) -> [u64; 4] {
        let mut sizes = [0; 4];
        for b in self.blocks.iter().flatten() {
            let index = if b.free.whole(b.capacity) {
                3
            } else {
                b.affinity.map_or(2, Class::index)
            };
            sizes[index] += b.capacity;
        }
        sizes
    }
}

// Owner age is distinct from fence eligibility and quarantine duration.
// Fixed bins keep instrumentation bounded, even on a large world.
const BINS: usize = 6;
static COUNTS: [[AtomicU64; BINS]; 2] = [const { [const { AtomicU64::new(0) }; BINS] }; 2];
static BYTES: [[AtomicU64; BINS]; 2] = [const { [const { AtomicU64::new(0) }; BINS] }; 2];

pub(super) struct Sample {
    created: u64,
    class: Class,
}
impl Sample {
    pub(super) fn new(speculative: bool) -> Option<Self> {
        profiling().then(|| Self {
            created: now(),
            class: Class::from_speculative(speculative),
        })
    }
    pub(super) fn returned(&self, now: u64, len: u64) {
        let age = now.saturating_sub(self.created);
        let bin = match age {
            0..=15 => 0,
            16..=63 => 1,
            64..=255 => 2,
            256..=999 => 3,
            1000..=1999 => 4,
            _ => 5,
        };
        let i = self.class.index();
        COUNTS[i][bin].fetch_add(1, Ordering::Relaxed);
        BYTES[i][bin].fetch_add(len, Ordering::Relaxed);
    }
}
pub(crate) fn log_lifetimes() {
    if !profiling() {
        return;
    }
    let capacity = lock(&STAGING).affinity_capacity();
    for (i, class) in ["required", "speculative"].into_iter().enumerate() {
        let counts = COUNTS[i].each_ref().map(|n| n.load(Ordering::Relaxed));
        let bytes = BYTES[i].each_ref().map(|n| n.load(Ordering::Relaxed));
        tracing::info!(
            class,
            ?counts,
            ?bytes,
            "staging owner age bins <=15,63,255,999,1999,inf ms"
        );
    }
    tracing::info!(
        required = capacity[0],
        speculative = capacity[1],
        mixed_or_unclassified = capacity[2],
        empty = capacity[3],
        "staging affinity capacity"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    const M: u64 = 1 << 20;
    fn allocate(p: &mut Pool<u32>, class: Class, len: u64, affinity: bool) -> Piece {
        p.affinity = affinity.then_some(class);
        let found = if affinity {
            p.take_affinity(len, 512, class, false)
        } else {
            p.blocks
                .iter_mut()
                .enumerate()
                .find_map(|(i, b)| Some((i, b.as_mut()?.free.take(len, 512)?)))
        };
        let (i, at) = found.unwrap_or_else(|| {
            let i = p.add_sized(1, 0, 8 * M);
            (
                i,
                p.blocks[i].as_mut().unwrap().free.take(len, 512).unwrap(),
            )
        });
        let (piece, _, _) = p.finish_piece(i, at, len).unwrap();
        p.affinity = None;
        piece
    }
    #[test]
    fn affinity_falls_back_without_growth_and_retags_empty_blocks() {
        let mut p = Pool::new(8);
        let a = allocate(&mut p, Class::Required, M, true);
        let b = allocate(&mut p, Class::Speculative, M, true);
        assert_eq!(a.block, b.block);
        assert_eq!(p.affinity_capacity(), [0, 0, 8 * M, 0]);
        p.give_fenced(a, 1);
        p.give_fenced(b, 2);
        p.reclaim_fenced(1);
        assert_eq!(p.affinity_capacity(), [0, 0, 8 * M, 0]);
        p.reclaim_fenced(2);
        assert_eq!(p.affinity_capacity(), [0, 0, 0, 8 * M]);
        let c = allocate(&mut p, Class::Required, M, true);
        assert_eq!(p.affinity_capacity(), [8 * M, 0, 0, 0]);
        assert_eq!(c.generation, a.generation);
    }
    #[test]
    fn affinity_preserves_separation_when_candidates_exist() {
        let run = |affinity| {
            let mut p = Pool::new(8);
            for _ in 0..2 {
                p.add_sized(1, 0, 8 * M);
            }
            let mut held = Vec::new();
            for _ in 0..2 {
                held.push(allocate(&mut p, Class::Required, M, affinity));
                held.push(allocate(&mut p, Class::Speculative, 3 * M, affinity));
            }
            // Fallback means a newly empty block is preferred, not forced
            // growth. All speculative owners remain live here.
            assert_eq!(p.capacity(), 16 * M);
            for a in held.iter().step_by(2) {
                p.give_fenced(*a, 1);
            }
            p.reclaim_fenced(1);
            p.trim_above_capacity(0);
            p.capacity()
        };
        assert_eq!(run(false), 8 * M);
        assert_eq!(run(true), 8 * M);
    }
    #[test]
    #[ignore = "native upload block retention; requires D3D12"]
    fn native_affinity_retention() {
        let host = crate::host::host().expect("native D3D12 device");
        for affinity in [false, true] {
            let mut p = Pool::new(8);
            p.idle_override = Some(8);
            for _ in 0..2 {
                p.add_sized(host.upload_buffer(8 * M).unwrap(), 0, 8 * M);
            }
            let mut pieces = Vec::new();
            for i in 0..8 {
                let class = if i % 2 == 0 {
                    Class::Required
                } else {
                    Class::Speculative
                };
                p.affinity = affinity.then_some(class);
                let (piece, (_, data), _) = p
                    .take_staging_sized(2 * M, 512, i, true, 8 * M, || {
                        panic!("existing blocks must fit")
                    })
                    .unwrap();
                p.affinity = None;
                // SAFETY: the live exclusive range is mapped and not submitted.
                unsafe {
                    std::ptr::write_unaligned(
                        data.add(piece.start as usize).cast::<u32>(),
                        i as u32 + 1,
                    );
                }
                pieces.push((piece, data));
            }
            assert_eq!(p.capacity(), 16 * M);
            for &(piece, _) in pieces.iter().step_by(2) {
                p.give_fenced(piece, 42);
            }
            assert!(!p.reclaim_fenced(41));
            assert_eq!(p.trim_above_capacity(0), 0);
            p.reclaim_fenced(42);
            let freed = p.trim_above_capacity(0);
            assert_eq!(freed, if affinity { 8 * M } else { 0 });
            for (i, &(piece, data)) in pieces.iter().enumerate().filter(|(i, _)| i % 2 == 1) {
                // SAFETY: speculative ranges are live and their blocks are not trimmed.
                unsafe {
                    assert_eq!(
                        std::ptr::read_unaligned(data.add(piece.start as usize).cast::<u32>()),
                        i as u32 + 1
                    );
                }
                p.give_fenced(piece, 43);
            }
            println!(
                "native_lifetime affinity={affinity} peak_mib=16 retained_mib={} released_mib={}",
                p.capacity() / M,
                freed / M
            );
            p.reclaim_fenced(43);
            p.trim_above_capacity(0);
            assert_eq!(p.capacity(), 0);
        }
        assert!(unsafe { host.device().GetDeviceRemovedReason() }.is_ok());
    }
    #[test]
    fn class_affinity_releases_block_in_constructed_trace() {
        let run = |affinity| {
            let mut p = Pool::new(8);
            p.add_sized(1, 0, 8 * M);
            p.add_sized(2, 0, 8 * M);
            let mut short = Vec::new();
            for _ in 0..4 {
                short.push(allocate(&mut p, Class::Required, 2 * M, affinity));
                allocate(&mut p, Class::Speculative, 2 * M, affinity);
            }
            assert_eq!(p.capacity(), 16 * M);
            for a in short {
                p.give_fenced(a, 1);
            }
            p.reclaim_fenced(1);
            p.trim_above_capacity(0);
            p.capacity()
        };
        assert_eq!(run(false), 16 * M);
        assert_eq!(run(true), 8 * M);
    }
}
