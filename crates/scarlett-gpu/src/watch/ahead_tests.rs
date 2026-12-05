use super::Ahead;

/// What the journal asked before: one asked range that holds the range.
fn scanned(ranges: &[(usize, usize)], first: usize, last: usize) -> bool {
    ranges.iter().any(|&(a, b)| a <= first && last <= b)
}

/// A xorshift, so the ranges are the same every run.
fn numbers(mut x: u64) -> impl FnMut(usize) -> usize {
    move |below| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % below as u64) as usize
    }
}

/// Ranges overlapping, nested, touching, repeated and empty; asked whole
/// or pushed one by one (as [`super::ask_rest`] does): the answer is the
/// scan's for every range, those that span two touching ranges among
/// them (no single range holds those, and none is merged).
#[test]
fn holds_answers_as_the_scan_did() {
    let mut next = numbers(0x9e37_79b9_7f4a_7c15);
    for round in 0..200 {
        let count = next(40);
        let ranges: Vec<(usize, usize)> = (0..count)
            .map(|_| {
                let a = next(300);
                (a, a + next(60))
            })
            .collect();
        let whole = Ahead::from(ranges.clone());
        let mut pushed = Ahead::new();
        for (n, &range) in ranges.iter().enumerate() {
            pushed.push(range);
            for _ in 0..20 {
                let first = next(380);
                let last = first + next(80);
                assert_eq!(
                    pushed.holds(first, last),
                    scanned(&ranges[..=n], first, last),
                    "round {round}: [{first}, {last}) after {:?}",
                    &ranges[..=n]
                );
            }
        }
        for first in 0..380 {
            for last in first..first + 80 {
                assert_eq!(
                    whole.holds(first, last),
                    scanned(&ranges, first, last),
                    "round {round}: [{first}, {last}) in {ranges:?}"
                );
            }
        }
    }
    let touching = Ahead::from(vec![(10, 20), (20, 30)]);
    assert!(touching.holds(10, 20) && touching.holds(20, 30) && touching.holds(12, 12));
    assert!(!touching.holds(15, 25), "two ranges hold it, one does not");
    assert!(!Ahead::new().holds(0, 0));
    let mut cleared = Ahead::from(vec![(0, 100)]);
    cleared.clear();
    assert!(cleared.is_empty() && !cleared.holds(1, 2));
}

/// The looks of a submission, against the scan, in nanoseconds a look:
/// `ranges` asked, a look for each of 6,664 refreshes (run 14's frame).
#[test]
#[ignore = "a measurement, not a check"]
fn holds_costs() {
    const LOOKS: usize = 6_664;
    for count in [16, 64, 256, 1024] {
        let mut next = numbers(count as u64);
        // Runs of a submission: by start, gaps between them; looks
        // inside them (as refreshes are), and a few outside.
        let mut at = 0;
        let ranges: Vec<(usize, usize)> = (0..count)
            .map(|_| {
                at += 1 + next(4096);
                let range = (at, at + 1 + next(2048));
                at = range.1;
                range
            })
            .collect();
        let looks: Vec<(usize, usize)> = (0..LOOKS)
            .map(|_| {
                let (a, b) = ranges[next(count)];
                let first = a + next(b - a);
                (first, (first + 1 + next(64)).min(b + next(2)))
            })
            .collect();
        let ahead = Ahead::from(ranges.clone());
        let timed = |f: &dyn Fn(usize, usize) -> bool| {
            let began = std::time::Instant::now();
            let mut held = 0;
            for _ in 0..50 {
                for &(first, last) in &looks {
                    let (first, last) = std::hint::black_box((first, last));
                    held += usize::from(f(first, last));
                }
            }
            (
                began.elapsed().as_secs_f64() * 1e9 / (50 * LOOKS) as f64,
                held,
            )
        };
        let (scan, held_scan) = timed(&|first, last| scanned(&ranges, first, last));
        let (search, held_search) = timed(&|first, last| ahead.holds(first, last));
        assert_eq!(held_scan, held_search);
        // `ask_rest`: every range pushed one by one, in no order (as a
        // submission lists them), each looked for first.
        let mut shuffled = ranges.clone();
        for i in (1..shuffled.len()).rev() {
            shuffled.swap(i, next(i + 1));
        }
        const ROUNDS: u32 = 20;
        let began = std::time::Instant::now();
        for _ in 0..ROUNDS {
            let mut rest = Ahead::new();
            for &(first, last) in &shuffled {
                if !rest.holds(first, last) {
                    rest.push((first, last));
                }
            }
            std::hint::black_box(&rest);
        }
        let pushed = began.elapsed().as_secs_f64() * 1e6 / f64::from(ROUNDS);
        let began = std::time::Instant::now();
        for _ in 0..ROUNDS {
            let mut rest = Vec::new();
            for &(first, last) in &shuffled {
                if !scanned(&rest, first, last) {
                    rest.push((first, last));
                }
            }
            std::hint::black_box(&rest);
        }
        let scanned_rest = began.elapsed().as_secs_f64() * 1e6 / f64::from(ROUNDS);
        println!(
            "{count} ranges: scan {scan:.1} ns a look, search {search:.1} ns \
                 ({:.2} ms against {:.2} ms a frame of {LOOKS} looks); \
                 ask_rest pushing them {pushed:.1} us against {scanned_rest:.1} us",
            scan * LOOKS as f64 / 1e6,
            search * LOOKS as f64 / 1e6
        );
    }
}
