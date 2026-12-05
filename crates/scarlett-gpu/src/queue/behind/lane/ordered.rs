//! Insert a folded job's parts into the ordered lane in one movement.
use std::collections::VecDeque;

pub(super) fn insert_many<T>(
    items: &mut VecDeque<T>,
    at: usize,
    parts: impl ExactSizeIterator<Item = T> + DoubleEndedIterator,
) {
    let n = parts.len();
    let tail = items.len() - at;
    if n <= 2 || (n == 3 && at != 0 && tail != 0) {
        for (i, part) in parts.enumerate() {
            items.insert(at + i, part);
        }
    } else if at <= tail {
        // A B -> B A -> P B A -> A P B.
        items.reserve(n);
        items.rotate_left(at);
        for part in parts.rev() {
            items.push_front(part);
        }
        items.rotate_right(at);
    } else {
        // A B -> B A -> B A P -> A P B.
        items.reserve(n);
        items.rotate_right(tail);
        items.extend(parts);
        items.rotate_left(tail);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bulk_insert_matches_repeated_insert_with_wrapped_deques() {
        for n in [0, 1, 2, 7, 32, 129, 257] {
            for at in 0..=n {
                for count in [0, 1, 2, 3, 7, 16, 65] {
                    let mut a = VecDeque::with_capacity(n + 3);
                    a.extend(0..n);
                    // Vary the physical ring head while keeping logical order.
                    for _ in 0..n / 2 {
                        let x = a.pop_front().unwrap();
                        a.push_back(x);
                    }
                    let mut b = a.clone();
                    for i in 0..count {
                        b.insert(at + i, n + i);
                    }
                    insert_many(&mut a, at, n..n + count);
                    assert_eq!(a, b, "n={n} at={at} count={count}");
                }
            }
        }
    }
}
