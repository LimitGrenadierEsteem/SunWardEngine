//! Shared exact byte and dword comparison; reusable output storage.
/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
pub(in crate::shadow) fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    changed_runs_into(now, was, &mut runs);
    runs
}

pub(in crate::shadow) fn changed_runs_into(now: &[u8], was: &[u8], runs: &mut Vec<(usize, usize)>) {
    runs.clear();
    visit_changed(now, was, |from, n| runs.push((from, n)));
}

fn visit_changed(now: &[u8], was: &[u8], mut visit: impl FnMut(usize, usize)) {
    let n = now.len().min(was.len());
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        visit(first, i - first);
    }
}

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
pub(in crate::shadow) fn dword_runs(
    at: usize,
    title: &[u8],
    merged: &[u8],
    gap: usize,
) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    dword_runs_into(at, title, merged, gap, &mut runs);
    runs
}

fn dword_runs_into(
    at: usize,
    title: &[u8],
    merged: &[u8],
    gap: usize,
    runs: &mut Vec<(usize, usize)>,
) {
    runs.clear();
    visit_changed(merged, title, |from, n| {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    });
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
pub(in crate::shadow) fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    word_runs_into(at, title, held, &mut runs);
    runs
}

pub(in crate::shadow) fn word_runs_into(
    at: usize,
    title: &[u8],
    held: &[u8],
    runs: &mut Vec<(usize, usize)>,
) {
    runs.clear();
    #[cfg(target_arch = "x86_64")]
    if at % 4 == 0
        && title.len() % 4 == 0
        && title.len() == held.len()
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_avx2(title, held, runs) };
    }
    dword_runs_into(at, title, held, 0, runs);
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2(title: &[u8], held: &[u8], runs: &mut Vec<(usize, usize)>) {
    use std::arch::x86_64::*;
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            // SAFETY: inside both slices (`i + 256 <= n`).
            let same = unsafe {
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(title.as_ptr().add(i + 32 * k).cast()),
                    _mm256_loadu_si256(held.as_ptr().add(i + 32 * k).cast()),
                )
            };
            differ |= u64::from(!_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8) << (8 * k);
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn legacy(at: usize, title: &[u8], held: &[u8], gap: usize) -> Vec<(usize, usize)> {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let mut i = 0;
        while i < title.len().min(held.len()) {
            if title[i] == held[i] {
                i += 1;
                continue;
            }
            let first = i;
            while i < title.len().min(held.len()) && title[i] != held[i] {
                i += 1;
            }
            let lo = ((at + first) & !3).max(at) - at;
            let hi = ((at + i + 3) & !3).min(at + title.len()) - at;
            match runs.last_mut() {
                Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
                _ => runs.push((lo, hi - lo)),
            }
        }
        runs
    }
    #[test]
    fn reusable_word_comparison_matches_reference_for_dense_sparse_and_unaligned() {
        let mut seed = 17u64;
        let mut output = Vec::with_capacity(16384);
        let ptr = output.as_ptr();
        for n in [0, 1, 3, 4, 17, 255, 256, 259, 4096, 65536] {
            let title = vec![7u8; n];
            for stride in [1, 2, 7, 32, 257, 65537] {
                let mut held = title.clone();
                for b in held.iter_mut().step_by(stride) {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *b = (seed >> 32) as u8;
                }
                for at in 0..4 {
                    let expected = legacy(at, &title, &held, 0);
                    word_runs_into(at, &title, &held, &mut output);
                    assert_eq!(output, expected);
                    assert_eq!(output.as_ptr(), ptr);
                    assert_eq!(
                        dword_runs(at, &title, &held, 32),
                        legacy(at, &title, &held, 32)
                    );
                }
            }
        }
        word_runs_into(0, &[1; 7], &[1; 7], &mut output);
        assert!(output.is_empty());
    }
}
