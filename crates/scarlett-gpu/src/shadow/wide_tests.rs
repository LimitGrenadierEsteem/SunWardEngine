use super::{Job, PIECE, WIDE_JOB, copy_plan, find_pieces, find_pieces_with, run_copy_plan, wide};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Every job runs once, however many there are, and `wide` returns
/// only when all have.
#[test]
fn all_jobs_run_before_wide_returns() {
    for n in [0usize, 1, 2, 7, 300] {
        let ran = Arc::new(AtomicUsize::new(0));
        let jobs: Vec<Job> = (0..n)
            .map(|i| {
                let ran = ran.clone();
                Box::new(move || {
                    ran.fetch_add(i + 1, Ordering::Relaxed);
                }) as Job
            })
            .collect();
        wide(jobs);
        assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
    }
}

/// Copies cut into jobs copy every byte once: long ones, short ones
/// and empty ones.
#[test]
fn copies_cut_into_jobs_copy_the_same_bytes() {
    let len = 3 * WIDE_JOB + 12345;
    let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
    let mut dst = vec![0u8; len];
    let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
    // Ranges of the buffer, each to the same offsets of the other.
    let cuts = [
        0,
        1,
        1,
        4096,
        70_000,
        WIDE_JOB + 3,
        2 * WIDE_JOB + 3,
        2 * WIDE_JOB + 9,
        len,
    ];
    let copies: Vec<(usize, usize, usize)> = cuts
        .windows(2)
        .map(|w| (s + w[0], d + w[0], w[1] - w[0]))
        .collect();
    let plan = copy_plan(copies);
    assert!(plan.len() >= 3);
    run_copy_plan(plan);
    assert!(src == dst);
}

/// The pieces found on several threads are the ones a walk piece by
/// piece finds, for copies that start anywhere in a 64 KiB piece of
/// title memory and ranges that start and end anywhere.
#[test]
fn pieces_found_wide_are_those_found_one_by_one() {
    let len = 5 * WIDE_JOB / 2 + 777;
    let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
    let mut now = old.clone();
    // Changes: single bytes at piece edges, a run across two pieces,
    // the last byte, and nothing in between.
    for at in [
        0usize,
        1,
        PIECE - 1,
        PIECE,
        3 * PIECE + 5,
        WIDE_JOB - 1,
        WIDE_JOB,
        WIDE_JOB + PIECE / 2,
        2 * WIDE_JOB + 9,
        len - 1,
    ] {
        now[at] ^= 0x5a;
    }
    for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
        *byte ^= 0x01;
    }
    let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
    let mut scans = Vec::new();
    let mut wanted = Vec::new();
    for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
        for (from, to) in [
            (0, len),
            (0, 1),
            (1, 2),
            (PIECE - 1, PIECE + 1),
            (3 * PIECE, 3 * PIECE),
            (12345, len - 1),
            (WIDE_JOB - 3, 2 * WIDE_JOB + 10),
        ] {
            scans.push((data, before, start, from, to));
            let mut pieces = Vec::new();
            let mut at = from;
            while at < to {
                let n = (PIECE - (start + at) % PIECE).min(to - at);
                if now[at..at + n] != old[at..at + n] {
                    pieces.push((at, n));
                }
                at += n;
            }
            wanted.push(pieces);
        }
    }
    // A scan of nothing (a range whose snapshot is gone).
    scans.push((0, 0, 0, 0, 0));
    wanted.push(Vec::new());
    assert_eq!(find_pieces_with(scans.clone(), false), wanted);
    for _ in 0..4 {
        assert_eq!(find_pieces_with(scans.clone(), true), wanted);
    }
    assert_eq!(find_pieces(scans), wanted);
}

#[test]
fn many_small_and_empty_scans_preserve_per_scan_order() {
    let old = vec![0u8; 2 * WIDE_JOB + 8192];
    let mut now = old.clone();
    for i in (0..now.len()).step_by(997) {
        now[i] = 1;
    }
    let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
    let mut scans = Vec::new();
    let mut expected = Vec::new();
    for i in 0..12000usize {
        let start = 0x1234 + i % PIECE;
        let from = i * 137 % old.len();
        let to = (from + if i % 17 == 0 { 0 } else { (i % 311) + 1 }).min(old.len());
        scans.push((data, before, start, from, to));
        let mut pieces = Vec::new();
        let mut at = from;
        while at < to {
            let n = (PIECE - (start + at) % PIECE).min(to - at);
            if now[at..at + n] != old[at..at + n] {
                pieces.push((at, n));
            }
            at += n;
        }
        expected.push(pieces);
    }
    assert_eq!(find_pieces_with(scans.clone(), false), expected);
    assert_eq!(find_pieces_with(scans, true), expected);
}
