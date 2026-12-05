//! Copy ranges and card hash piece geometry.
use super::{PIECE, piece_at, pieces_of};

/// Sort and coalesce arbitrary ranges. Retain the adaptive stable sort
/// and append-only output: benchmarks of in-place compaction regressed.
pub(super) fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    // Dirty publication normally appends disjoint, increasing runs.
    // Return the original allocation if the exact union is already ready.
    // Keep the measured stable-sort/append policy for other inputs.
    if ranges
        .windows(2)
        .all(|p| p[0].0 <= p[1].0 && p[0].1 < p[1].0)
    {
        return ranges;
    }
    ranges.sort();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Inputs already sorted and internally coalesced. The common nonoverlap
/// case reuses the first allocation; interleaved runs require one linear merge.
pub(super) fn merge_joined(
    mut left: Vec<(usize, usize)>,
    mut right: Vec<(usize, usize)>,
) -> Vec<(usize, usize)> {
    if left.is_empty() {
        return right;
    }
    if right.is_empty() {
        return left;
    }
    if right.last().unwrap().1 < left[0].0 {
        std::mem::swap(&mut left, &mut right);
    }
    if left.last().unwrap().1 < right[0].0 {
        left.extend(right);
        return left;
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(left.len().saturating_add(right.len()));
    let mut a = left.into_iter().peekable();
    let mut b = right.into_iter().peekable();
    while a.peek().is_some() || b.peek().is_some() {
        let (from, to) = match (a.peek(), b.peek()) {
            (Some(x), Some(y)) if x <= y => a.next().unwrap(),
            (_, Some(_)) => b.next().unwrap(),
            (Some(_), None) => a.next().unwrap(),
            _ => unreachable!(),
        };
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Append a span in increasing first-piece order. Every original piece
/// is covered exactly once; gaps are never included. Upload ranges have
/// already been sorted and joined by card_dirty.
pub(crate) fn append_piece_run(out: &mut Vec<CardSpan>, run: CardSpan) {
    match out.last_mut() {
        Some(last) if run.first <= last.first + last.pieces => {
            last.pieces = last.pieces.max(run.first + run.pieces - last.first);
            last.to = last.to.max(run.to);
        }
        _ => out.push(run),
    }
}

#[cfg(test)]
fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out = Vec::new();
    for run in runs {
        append_piece_run(&mut out, run);
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
pub(super) fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
pub(super) fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
pub(super) fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

#[cfg(test)]
mod card_tests {
    use super::{
        CardSpan, PIECE, card_hashed_of, card_piece_of, card_span_of, joined, joined_piece_runs,
    };

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![
            run(40, 1),
            run(3, 2),
            run(4, 1),
            run(5, 3),
            run(40, 1),
            run(9, 1),
            run(41, 2),
            run(100, 1),
        ];
        let mut wanted: Vec<u32> = runs
            .iter()
            .flat_map(|r| r.first..r.first + r.pieces)
            .collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined
            .iter()
            .flat_map(|r| r.first..r.first + r.pieces)
            .collect();
        assert_eq!(got, wanted);
        assert_eq!(
            joined
                .iter()
                .map(|r| (r.first, r.pieces))
                .collect::<Vec<_>>(),
            [(3, 5), (9, 1), (40, 3), (100, 1)]
        );
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    #[test]
    fn disjoint_dirty_runs_keep_their_allocation() {
        let input: Vec<_> = (0..80000).map(|i| (i * 16, i * 16 + 4)).collect();
        let pointer = input.as_ptr();
        let output = joined(input);
        assert_eq!(output.as_ptr(), pointer);
        assert_eq!(output.len(), 80000);
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 9)]), [(0, 12)]);
    }

    #[test]
    fn streaming_piece_union_matches_sort_and_join_without_hashing_gaps() {
        let mut seed = 31u64;
        for skew in [0, 1, 4096, PIECE - 1] {
            let mut input = Vec::new();
            for _ in 0..8000 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let from = ((seed >> 32) as usize % 4096) * PIECE + seed as usize % PIECE;
                input.push((from, from + 1 + (seed >> 16) as usize % 131072));
            }
            let input = joined(input);
            let spans: Vec<_> = input
                .iter()
                .map(|&(a, b)| card_span_of(skew, a, b))
                .collect();
            let mut actual = Vec::new();
            for &span in &spans {
                super::append_piece_run(&mut actual, span);
            }
            let expected = joined_piece_runs(spans.clone());
            assert_eq!(
                actual
                    .iter()
                    .map(|r| (r.first, r.pieces, r.skew))
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|r| (r.first, r.pieces, r.skew))
                    .collect::<Vec<_>>()
            );
            let mut pieces: Vec<_> = spans
                .iter()
                .flat_map(|r| r.first..r.first + r.pieces)
                .collect();
            pieces.sort_unstable();
            pieces.dedup();
            assert!(
                actual
                    .iter()
                    .flat_map(|r| r.first..r.first + r.pieces)
                    .eq(pieces)
            );
        }
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [
            0usize,
            4096,
            PIECE - 16,
            PIECE,
            3 * PIECE + 0x1f00,
            0xd_b790_df00,
        ] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [
                (0, len),
                (0, 1),
                (16, PIECE),
                (PIECE - 4, PIECE + 4),
                (2 * PIECE, len),
                (12345, 4 * PIECE + 7),
            ] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(
                        shader_piece(&span, i),
                        (lo as u32, hi as u32),
                        "{start:#x} {from} {to} piece {i}"
                    );
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!(
                        (here.0 as u32, here.1 as u32),
                        shader,
                        "start {start:#x} size {size:#x} piece {piece}"
                    );
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(
            joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]),
            [(0, 6), (8, 20), (30, 31)]
        );
        assert!(joined(Vec::new()).is_empty());
    }
}

#[cfg(test)]
mod range_tests {
    use super::*;
    fn legacy(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        ranges.sort();
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
        for (from, to) in ranges {
            match out.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => out.push((from, to)),
            }
        }
        out
    }
    #[test]
    fn linear_union_matches_legacy() {
        let mut seed = 17u64;
        let mut rand = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize
        };
        for n in 0..1024 {
            let a: Vec<_> = (0..n % 53)
                .map(|_| {
                    let x = rand() % 4096;
                    (x, x + rand() % 64)
                })
                .collect();
            let b: Vec<_> = (0..n % 71)
                .map(|_| {
                    let x = rand() % 4096;
                    (x, x + rand() % 64)
                })
                .collect();
            assert_eq!(joined(a.clone()), legacy(a.clone()));
            let expect = legacy([a.clone(), b.clone()].concat());
            assert_eq!(merge_joined(joined(a), joined(b)), expect);
        }
        let mut v = Vec::with_capacity(64);
        v.extend([(8, 12), (0, 4), (4, 8)]);
        let v = joined(v);
        assert_eq!(v, [(0, 12)]);
    }
    #[test]
    fn disjoint_union_reuses_left_capacity() {
        let mut a = Vec::with_capacity(8);
        a.extend([(1, 2), (4, 5)]);
        let ptr = a.as_ptr();
        let got = merge_joined(a, vec![(8, 9), (10, 11)]);
        assert_eq!(got, [(1, 2), (4, 5), (8, 9), (10, 11)]);
        assert_eq!(got.as_ptr(), ptr);
        assert_eq!(merge_joined(vec![(8, 9)], vec![(1, 2)]), [(1, 2), (8, 9)]);
        assert_eq!(merge_joined(vec![(1, 2)], vec![(2, 3)]), [(1, 3)]);
    }
}
#[cfg(test)]
mod bench {
    use super::*;
    use std::{hint::black_box, time::Instant};
    fn old(mut r: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        r.sort();
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(r.len());
        for (a, b) in r {
            match out.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => out.push((a, b)),
            }
        }
        out
    }
    #[test]
    #[ignore]
    fn benchmark_range_coalescing() {
        let input: Vec<_> = (0..6)
            .flat_map(|b| {
                (0..4096).map(move |i| {
                    let x = i * 32 + b * 13;
                    (x, x + 24)
                })
            })
            .collect();
        let a = joined((0..12000).map(|i| (i * 64, i * 64 + 8)).collect());
        let b = joined((0..12000).map(|i| (i * 64 + 32, i * 64 + 40)).collect());
        assert_eq!(joined(input.clone()), old(input.clone()));
        assert_eq!(
            merge_joined(a.clone(), b.clone()),
            old([a.clone(), b.clone()].concat())
        );
        let mut results = [[0f64; 9]; 4];
        for n in 0..9 {
            for j in 0..4 {
                let k = if n % 2 == 0 { j } else { 3 - j };
                let mut elapsed = 0.;
                for _ in 0..128 {
                    let x = if k < 2 { input.clone() } else { a.clone() };
                    let y = if k >= 2 { b.clone() } else { Vec::new() };
                    let start = Instant::now();
                    let out = match k {
                        0 => old(black_box(x)),
                        1 => joined(black_box(x)),
                        2 => old([black_box(x), black_box(y)].concat()),
                        _ => merge_joined(black_box(x), black_box(y)),
                    };
                    elapsed += start.elapsed().as_secs_f64() * 1e6;
                    black_box(out);
                }
                results[k][n] = elapsed / 128.;
            }
        }
        for r in &mut results {
            r.sort_by(f64::total_cmp);
        }
        println!(
            "coalesce_us old={:.3} new={:.3} ratio={:.3}x; sent_union_us old={:.3} new={:.3} ratio={:.3}x",
            results[0][4],
            results[1][4],
            results[0][4] / results[1][4],
            results[2][4],
            results[3][4],
            results[2][4] / results[3][4]
        );
    }
}
