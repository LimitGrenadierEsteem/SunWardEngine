//! Explicit conflict policies for CPU/GPU coherency.
//! Waited host copies preserve a concurrent CPU write. Card/relay merges
//! have different publication semantics and must not silently use that rule.

#[inline]
pub(super) fn cpu_priority_byte(gpu: u8, snapshot: u8, cpu: u8) -> u8 {
    let mask = if (gpu != snapshot) & (cpu == snapshot) {
        0xffu8
    } else {
        0
    };
    (cpu & !mask) | (gpu & mask)
}

#[inline]
pub(super) fn gpu_changed_mask(gpu: u8, snapshot: u8) -> u8 {
    if gpu != snapshot { 0xffu8 } else { 0 }
}

/// Merge a completed (waited-for) GPU submission into its existing CPU
/// reference. The title slice stays immutable, so the caller can publish
/// changed bytes without allocating a second copy of the title.
/// Unlike relay merge, the reference takes the merged CPU bytes too.
pub(super) fn merge_waited(gpu: &[u8], held: &mut [u8], title: &[u8]) -> bool {
    assert_eq!(gpu.len(), held.len());
    assert_eq!(gpu.len(), title.len());
    let mut differs = 0u8;
    for ((g, h), t) in gpu.iter().zip(held.iter_mut()).zip(title) {
        let wrote = gpu_changed_mask(*g, *h);
        let merged = (*t & !wrote) | (*g & wrote);
        differs |= merged ^ *t;
        *h = merged;
    }
    differs != 0
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
pub(super) fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = gpu_changed_mask(*n, *h);
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// Relay a completed fetch in bounded chunks, without duplicating the CPU
/// input. The caller passes only the complement of newer CPU writes.
/// The existing preimage is updated, and the callback publishes changes
/// from the original CPU bytes to the merged bytes. Nothing is published
/// for unchanged chunks or a CPU range that is no longer mapped.
pub(super) fn relay_chunks(
    gpu: &[u8], held: &mut [u8], title: Option<&[u8]>,
    mut publish: impl FnMut(usize, &[u8], &[u8]) -> usize,
) -> usize {
    assert_eq!(gpu.len(), held.len());
    let Some(title) = title else {
        held.copy_from_slice(gpu);
        return 0;
    };
    assert_eq!(gpu.len(), title.len());
    let mut scratch = [0u8; 4096];
    let mut written = 0;
    for at in (0..gpu.len()).step_by(scratch.len()) {
        let n = scratch.len().min(gpu.len() - at);
        let end = at + n;
        let cpu = &title[at..end];
        let merged = &mut scratch[..n];
        merged.copy_from_slice(cpu);
        if merge_piece(&gpu[at..end], &mut held[at..end], merged) {
            written += publish(at, cpu, merged);
        }
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_relay_matches_original_merge_across_blocks() {
        let mut seed = 113u64;
        let mut byte = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as u8
        };
        for len in [0, 1, 4095, 4096, 4097, 8195, 65536] {
            let gpu: Vec<u8> = (0..len).map(|_| byte()).collect();
            let title: Vec<u8> = (0..len).map(|_| byte()).collect();
            let mut held: Vec<u8> = (0..len).map(|_| byte()).collect();
            let mut expected = held.clone();
            let mut expected_title = title.clone();
            merge_piece(&gpu, &mut expected, &mut expected_title);
            let mut result = title.clone();
            relay_chunks(&gpu, &mut held, Some(&title), |at, old, merged| {
                assert!(old.len() <= 4096);
                assert_eq!(old, &title[at..at + old.len()]);
                result[at..at + merged.len()].copy_from_slice(merged);
                merged.len()
            });
            assert_eq!(held, expected);
            assert_eq!(result, expected_title);
        }
    }

    #[test]
    fn relay_publishes_only_eligible_changed_chunks() {
        let title = [7, 8, 9, 10, 11, 12];
        let gpu = [1, 2, 3, 4, 5, 6];
        let mut held = [0, 2, 0, 0, 5, 0];
        let mut result = title;
        let mut writes = 0;
        // A later CPU write owns bytes 2..4; never publish them.
        for (a, b) in [(0, 2), (4, 6)] {
            writes += relay_chunks(&gpu[a..b], &mut held[a..b], Some(&title[a..b]),
                |at, _, merged| {
                    result[a + at..a + at + merged.len()].copy_from_slice(merged);
                    merged.len()
                });
        }
        assert_eq!(result, [1, 8, 9, 10, 11, 6]);
        assert_eq!(held, [1, 2, 0, 0, 5, 6]);
        assert_eq!(writes, 4);
        assert_eq!(relay_chunks(&gpu, &mut held, None, |_, _, _| panic!("unmapped publication")), 0);
        assert_eq!(held, gpu);
        assert_eq!(relay_chunks(&gpu, &mut held, Some(&title), |_, _, _| panic!("unchanged publication")), 0);
    }
    #[test]
    fn waited_merge_reuses_reference_without_mutating_cpu_input() {
        for snapshot in [0u8, 1, 127, 255] {
            for gpu in [0u8, 1, 127, 255] {
                for cpu in [0u8, 1, 127, 255] {
                    let title = [cpu];
                    let mut held = [snapshot];
                    let expected = if gpu != snapshot { gpu } else { cpu };
                    assert_eq!(merge_waited(&[gpu], &mut held, &title), expected != cpu);
                    assert_eq!(held, [expected]);
                    assert_eq!(title, [cpu]);
                }
            }
        }
        let title = [1, 9, 3, 5];
        let mut held = [1, 2, 3, 4];
        assert!(merge_waited(&[8, 2, 3, 6], &mut held, &title));
        assert_eq!(held, [8, 9, 3, 6]);
        assert_eq!(title, [1, 9, 3, 5]);
    }

    #[test]
    fn conflict_policies_are_distinct_and_byte_exact() {
        for snapshot in [0u8, 1, 127, 255] {
            for gpu in [0u8, 1, 127, 255] {
                for cpu in [0u8, 1, 127, 255] {
                    let expected = if gpu != snapshot && cpu == snapshot {
                        gpu
                    } else {
                        cpu
                    };
                    assert_eq!(cpu_priority_byte(gpu, snapshot, cpu), expected);
                    let mut held = [snapshot];
                    let mut title = [cpu];
                    let expected = if gpu != snapshot { gpu } else { cpu };
                    assert_eq!(merge_piece(&[gpu], &mut held, &mut title), expected != cpu);
                    assert_eq!(title, [expected]);
                    assert_eq!(held, [gpu]);
                }
            }
        }
    }
}
