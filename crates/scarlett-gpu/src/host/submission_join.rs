//! submission join.
use super::*;

/// How many parts of submissions, and lists, the line's thread gives to the
/// host as one (`SCARLETT_JOIN_PARTS=<n>`; off by default, 1; `SCARLETT_JOIN_LISTS`,
/// 48).
///
/// The idea is fxceless/scarlett-fork's, commit 39731795 (GPL-3.0-or-later, as
/// this): the title's lists wait for memory values, which cuts a frame into
/// some 29 parts, each prepared on its own: the write watch asked, the heaps'
/// records, the title's bytes under the flights' writes, a list that sends
/// what changed and one that compares. (Run submit-1, the dorm, 12 of 28 parts
/// joined, eight at most: the thread works 51.4 ms a frame instead of 54.8, the
/// frame is 0.6 to 3 ms shorter.) What differs here: the parts are taken
/// off one queue's entries of the line (`crate::queue`), still go to the queue
/// in calls of their own, and everything they refresh is brought up to date in
/// front of the first ([`refresh_front`], without which a later part's title
/// bytes under an earlier part's declared writes would go missing).
pub(crate) fn joins() -> (usize, usize) {
    if ahead_of_writes() {
        joins_asked()
    } else {
        (1, 1)
    }
}

pub(super) fn joins_asked() -> (usize, usize) {
    static MOST: OnceLock<(usize, usize)> = OnceLock::new();
    let of = |name: &str| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    };
    let (parts, lists) = *MOST.get_or_init(|| {
        (
            of("SCARLETT_JOIN_PARTS").unwrap_or(1).max(1),
            of("SCARLETT_JOIN_LISTS").unwrap_or(48).max(1),
        )
    });
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("SCARLETT_JOIN_PARTS") {
        return (if on { 8 } else { 1 }, lists);
    }
    (parts, lists)
}

/// Whether the part `next` can be prepared together with `ahead`, which goes
/// before it and has not been sent: nothing done on the CPU for it reads what
/// those give their shaders, write back or write when they are done, and it
/// changes no title memory that they read ([`Step::Copy`], [`Step::Run`]).
pub(crate) fn joinable<'a>(ahead: impl Iterator<Item = &'a HostList>, next: &[&HostList]) -> bool {
    if next.iter().any(|l| {
        l.deferred()
            .copies
            .iter()
            .any(|s| matches!(s, Step::Copy(..) | Step::Run(_)))
    }) {
        return false;
    }
    let ahead: Vec<&HostList> = ahead.collect();
    if crate::resource::pc_native_profile::enabled()
        && ahead.iter().any(|l| l.has_deferred_value_write()) {
        return false;
    }
    let mut written: Vec<(usize, usize)> = declared_writes(&ahead)
        .into_iter()
        .flat_map(|(_, ranges)| ranges)
        .collect();
    for list in &ahead {
        let deferred = list.deferred();
        written.extend(
            deferred
                .writes
                .iter()
                .map(|&(at, _, bytes)| (at, at + bytes)),
        );
        written.extend(
            deferred.backs.iter().map(|&(_, at, [row, rows, pitch])| {
                (at, at + rows.saturating_sub(1) * pitch + row)
            }),
        );
    }
    let mut joined = Vec::new();
    join_ranges(&mut joined, written);
    blocked_by(&joined, next, false).is_none()
}

/// Whether a bottom-of-pipe write of `list` meets `wait`.
pub(crate) fn will_meet(list: &HostList, wait: &crate::list::ValueWait) -> bool {
    let (address, bytes) = wait.place();
    // The last write there says.
    let deferred = list.deferred();
    let last = deferred
        .writes
        .iter()
        .rev()
        .find(|(at, _, n)| *at < address + bytes && address < *at + *n);
    matches!(last, Some((at, crate::queue::Written::Value(v), n)) if *at == address && *n >= bytes && wait.holds_for(*v))
}

/// Lists and the order they run in.
pub(super) type Run<T> = (Vec<T>, Vec<usize>);

/// `order`'s first `cut` places and the rest, each with the lists they name;
/// as it was if a list is named on both sides.
pub(super) fn split<T>(
    lists: Vec<T>,
    order: Vec<usize>,
    cut: usize,
) -> Result<[Run<T>; 2], Run<T>> {
    let (first, second) = order.split_at(cut);
    if first.is_empty() || second.is_empty() {
        return Err((lists, order));
    }
    // Build membership and remapping in linear time; keep unused lists in the first half.
    let mut behind = vec![false; lists.len()];
    for &i in second {
        behind[i] = true;
    }
    if first.iter().any(|&i| behind[i]) {
        return Err((lists, order));
    }
    let mut counts = [0usize; 2];
    let remap: Vec<usize> = behind
        .iter()
        .map(|&b| {
            let n = &mut counts[usize::from(b)];
            let index = *n;
            *n += 1;
            index
        })
        .collect();
    let place = |i: usize| remap[i];
    let orders = [first, second].map(|half| half.iter().map(|&i| place(i)).collect::<Vec<_>>());
    let mut halves: [Vec<T>; 2] = [Vec::new(), Vec::new()];
    for (list, behind) in lists.into_iter().zip(&behind) {
        halves[usize::from(*behind)].push(list);
    }
    let [a, b] = halves;
    let [x, y] = orders;
    Ok([(a, x), (b, y)])
}

#[cfg(test)]
mod submission_join_tests {
    use super::split;

    #[test]
    fn split_remaps_order_and_unused_lists() {
        let [(a, x), (b, y)] = split(vec![0, 1, 2, 3, 4], vec![3, 0, 3, 2], 3).unwrap();
        assert_eq!((a, x), (vec![0, 1, 3, 4], vec![2, 0, 2]));
        assert_eq!((b, y), (vec![2], vec![0]));
    }

    #[test]
    fn split_rejects_cross_boundary_references_and_empty_halves() {
        for cut in 0..=3 {
            let lists = vec![0, 1, 2];
            let order = vec![1, 0, 1];
            assert_eq!(
                split(lists.clone(), order.clone(), cut),
                Err((lists, order))
            );
        }
    }

    #[test]
    fn split_preserves_execution_order_exhaustively() {
        for n in 2usize..=5 {
            for code in 0..3usize.pow(n as u32) {
                let mut k = code;
                let order: Vec<usize> = (0..n)
                    .map(|_| {
                        let i = k % 3;
                        k /= 3;
                        i
                    })
                    .collect();
                for cut in 1..n {
                    let crosses = order[..cut].iter().any(|i| order[cut..].contains(i));
                    match split(vec![0, 1, 2], order.clone(), cut) {
                        Ok([(a, x), (b, y)]) => {
                            assert!(!crosses);
                            let actual: Vec<_> = x
                                .iter()
                                .map(|&i| a[i])
                                .chain(y.iter().map(|&i| b[i]))
                                .collect();
                            assert_eq!(actual, order);
                        }
                        Err((a, x)) => {
                            assert!(crosses);
                            assert_eq!(a, vec![0, 1, 2]);
                            assert_eq!(x, order);
                        }
                    }
                }
            }
        }
    }
}
