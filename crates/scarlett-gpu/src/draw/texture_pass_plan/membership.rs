//! Bounded reusable membership scratch for ordered texture-slot plans.
use crate::host::AddressHash;
use std::{cell::RefCell, collections::HashSet, hash::BuildHasherDefault};

const MAX_DENSE_BITS: usize = 1 << 20;
const MIN_SPARSE_SLOTS: usize = 256;
const MAX_SPARSE_SLOTS: usize = 8192;
type Slot = (u32, u64);
type SlotSet = HashSet<u32, BuildHasherDefault<AddressHash>>;

thread_local! {
    static BITS:RefCell<Vec<u64>>=const{RefCell::new(Vec::new())};
    static SPARSE:RefCell<SlotSet>=RefCell::new(SlotSet::default());
}

fn dense_span(due: &[Slot]) -> Option<(u32, usize)> {
    let n = due.len();
    let limit = n.saturating_mul(64).min(MAX_DENSE_BITS);
    let first = due[0].0;
    if [due[n / 2].0, due[n - 1].0]
        .into_iter()
        .any(|i| i.abs_diff(first) as usize >= limit)
    {
        return None;
    }
    let (min, max) = due.iter().fold((u32::MAX, 0), |(min, max), &(i, _)| {
        (min.min(i), max.max(i))
    });
    let range = u64::from(max) - u64::from(min) + 1;
    (range <= limit as u64).then_some((min, range as usize))
}

fn append_dense(
    due: &mut Vec<Slot>,
    ahead: Vec<Slot>,
    bits: &mut Vec<u64>,
    min: u32,
    range: usize,
) {
    bits.clear();
    bits.resize(range.div_ceil(64), 0);
    for &(i, _) in due.iter() {
        let bit = (i - min) as usize;
        bits[bit / 64] |= 1u64 << (bit % 64);
    }
    due.extend(ahead.into_iter().filter(|&(i, _)| {
        i.checked_sub(min).is_none_or(|bit| {
            let bit = bit as usize;
            bits.get(bit / 64)
                .is_none_or(|word| word & (1u64 << (bit % 64)) == 0)
        })
    }));
}

fn append_sparse_with(due: &mut Vec<Slot>, ahead: Vec<Slot>, known: &mut SlotSet) {
    known.clear();
    known.reserve(due.len());
    known.extend(due.iter().map(|&(i, _)| i));
    due.extend(ahead.into_iter().filter(|&(i, _)| !known.contains(&i)));
    known.clear();
}

fn append_sparse(due: &mut Vec<Slot>, ahead: Vec<Slot>) {
    // Slots are bounded engine indices. Keep only the usual queue-sized
    // scratch across passes; oversize or nested loans use a local fallback.
    let mut pending = Some(ahead);
    if (MIN_SPARSE_SLOTS..=MAX_SPARSE_SLOTS).contains(&due.len()) {
        let used = SPARSE
            .try_with(|cell| {
                let Ok(mut known) = cell.try_borrow_mut() else {
                    return false;
                };
                // Clearing a huge control array for a small pass costs
                // more than a fresh compact set. Keep the warm set for
                // the next similarly sized pass instead.
                if known.capacity() > due.len().saturating_mul(4) {
                    return false;
                }
                append_sparse_with(due, pending.take().expect("lookahead"), &mut known);
                true
            })
            .unwrap_or(false);
        if used {
            return;
        }
    }
    let ahead = pending.expect("lookahead fallback");
    let mut known = SlotSet::with_capacity_and_hasher(due.len(), Default::default());
    known.extend(due.iter().map(|&(i, _)| i));
    due.extend(ahead.into_iter().filter(|&(i, _)| !known.contains(&i)));
}

/// Keep the current entries, including their original write IDs, and
/// append remaining future candidates without reordering them.
pub(super) fn append_lookahead(due: &mut Vec<Slot>, ahead: Vec<Slot>) {
    if due.is_empty() {
        *due = ahead;
        return;
    }
    if ahead.is_empty() {
        return;
    }
    let n = due.len();
    if n <= 16 && ahead.len() <= 64 {
        for item in ahead {
            if !due[..n].iter().any(|&(i, _)| i == item.0) {
                due.push(item);
            }
        }
        return;
    }
    let Some((min, range)) = dense_span(due) else {
        append_sparse(due, ahead);
        return;
    };
    let mut pending = Some(ahead);
    let used = BITS
        .try_with(|bits| {
            let Ok(mut bits) = bits.try_borrow_mut() else {
                return false;
            };
            append_dense(
                due,
                pending.take().expect("lookahead"),
                &mut bits,
                min,
                range,
            );
            true
        })
        .unwrap_or(false);
    if !used {
        append_sparse(due, pending.expect("lookahead fallback"));
    }
}

#[cfg(test)]
fn reference(due: &mut Vec<Slot>, ahead: Vec<Slot>) {
    let known: HashSet<u32> = due.iter().map(|&(i, _)| i).collect();
    due.extend(ahead.into_iter().filter(|&(i, _)| !known.contains(&i)));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn membership_reuse_preserves_service_order_and_rewrites() {
        let mut seed = 17u64;
        for n in [0, 1, 16, 17, 128, 4096, 65536] {
            for spread in [1u32, 31, 65537, 1 << 20] {
                let base = if spread == 1 {
                    u32::MAX - (n as u32 * 4 + 32)
                } else {
                    0
                };
                let mut due = Vec::new();
                let mut ahead = Vec::new();
                for i in 0..n {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let k = ((seed >> 32) as u32 % (n as u32 + 1))
                        .wrapping_mul(spread)
                        .wrapping_add(base);
                    due.push((k, i as u64));
                    ahead.push((k, i as u64 + 1));
                    ahead.push((k.wrapping_add(spread), i as u64 + 2));
                }
                ahead.push((0, 2));
                ahead.push((u32::MAX, 3));
                let mut expected = due.clone();
                reference(&mut expected, ahead.clone());
                append_lookahead(&mut due, ahead);
                assert_eq!(due, expected);
            }
        }
    }
    #[test]
    fn sparse_scratch_is_bounded_reusable_and_reentrant() {
        let baseline: Vec<_> = (0..4096u32)
            .map(|i| (i.wrapping_mul(65537), u64::from(i)))
            .collect();
        let ahead: Vec<_> = (2048..6144u32)
            .map(|i| (i.wrapping_mul(65537), u64::from(i) + 1))
            .collect();
        let mut expected = baseline.clone();
        reference(&mut expected, ahead.clone());
        let mut capacity = 0;
        for _ in 0..3 {
            let mut due = baseline.clone();
            append_lookahead(&mut due, ahead.clone());
            assert_eq!(due, expected);
            SPARSE.with(|cell| {
                let known = cell.borrow();
                assert!(known.is_empty());
                if capacity == 0 {
                    capacity = known.capacity();
                }
                assert_eq!(known.capacity(), capacity);
                assert!(capacity >= baseline.len());
            });
        }
        for n in [128, 257, 16384, 65536] {
            let mut due: Vec<_> = (0..n as u32)
                .map(|i| (i.wrapping_mul(65537), u64::from(i)))
                .collect();
            let ahead: Vec<_> = (n as u32 / 2..n as u32 + 64)
                .map(|i| (i.wrapping_mul(65537), u64::from(i)))
                .collect();
            let mut expected = due.clone();
            reference(&mut expected, ahead.clone());
            append_lookahead(&mut due, ahead);
            assert_eq!(due, expected);
            SPARSE.with(|cell| assert_eq!(cell.borrow().capacity(), capacity));
        }
        SPARSE.with(|cell| {
            let _held = cell.borrow_mut();
            let mut due = baseline.clone();
            append_lookahead(&mut due, ahead);
            assert_eq!(due, expected);
        });
    }

    #[test]
    fn nested_scratch_loan_keeps_original_order() {
        BITS.with(|s| {
            let _guard = s.borrow_mut();
            let mut due: Vec<_> = (0..128).map(|i| (i, i as u64)).collect();
            let ahead: Vec<_> = (64..192).map(|i| (i, i as u64 + 1)).collect();
            let mut expected = due.clone();
            reference(&mut expected, ahead.clone());
            append_lookahead(&mut due, ahead);
            assert_eq!(due, expected);
        });
    }
}
