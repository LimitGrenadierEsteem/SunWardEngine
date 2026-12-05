//! Persistent compressed binary radix tree over 64-page leaf buckets.
use std::{collections::BTreeMap, sync::Arc};
const LEAF_SHIFT: usize = 6;
type Link<T> = Arc<Node<T>>;
enum Node<T> {
    Leaf {
        key: usize,
        records: BTreeMap<usize, T>,
    },
    Branch {
        prefix: usize,
        bit: usize,
        low: Link<T>,
        high: Link<T>,
    },
}
impl<T: Clone> Clone for Node<T> {
    fn clone(&self) -> Self {
        match self {
            Self::Leaf { key, records } => {
                super::cow_stat(1, records.len() as u64);
                Self::Leaf {
                    key: *key,
                    records: records.clone(),
                }
            }
            Self::Branch {
                prefix,
                bit,
                low,
                high,
            } => {
                super::cow_stat(2, 1);
                Self::Branch {
                    prefix: *prefix,
                    bit: *bit,
                    low: low.clone(),
                    high: high.clone(),
                }
            }
        }
    }
}
impl<T> Node<T> {
    fn representative(&self) -> usize {
        match self {
            Self::Leaf { key, .. } => *key,
            Self::Branch { prefix, .. } => *prefix,
        }
    }
    fn bit(&self) -> usize {
        match self {
            Self::Leaf { .. } => 0,
            Self::Branch { bit, .. } => *bit,
        }
    }
    fn prefix_mask(bit: usize) -> usize {
        !(bit | (bit - 1))
    }
    fn covers(&self, key: usize) -> bool {
        match self {
            Self::Leaf { key: k, .. } => *k == key,
            Self::Branch { prefix, bit, .. } => key & Self::prefix_mask(*bit) == *prefix,
        }
    }
    fn bounds(&self) -> (usize, usize) {
        match self {
            Self::Leaf { key, .. } => (*key, *key),
            Self::Branch { prefix, bit, .. } => (*prefix, *prefix | *bit | (*bit - 1)),
        }
    }
}
#[derive(Clone)]
pub(super) struct Radix<T> {
    root: Option<Link<T>>,
}
impl<T: Clone> Radix<T> {
    pub(super) fn new() -> Self {
        Self { root: None }
    }
    fn leaf(key: usize) -> Link<T> {
        Arc::new(Node::Leaf {
            key,
            records: BTreeMap::new(),
        })
    }
    fn bucket_mut(node: &mut Link<T>, key: usize) -> &mut BTreeMap<usize, T> {
        if !node.covers(key) {
            let diff = key ^ node.representative();
            let bit = 1usize << (usize::BITS - 1 - diff.leading_zeros());
            debug_assert!(bit > node.bit());
            let prefix = key & Node::<T>::prefix_mask(bit);
            let fresh = Self::leaf(key);
            let old = node.clone();
            let (low, high) = if key & bit == 0 {
                (fresh, old)
            } else {
                (old, fresh)
            };
            *node = Arc::new(Node::Branch {
                prefix,
                bit,
                low,
                high,
            });
        }
        match Arc::make_mut(node) {
            Node::Leaf { records, .. } => records,
            Node::Branch { bit, low, high, .. } => {
                Self::bucket_mut(if key & *bit == 0 { low } else { high }, key)
            }
        }
    }
    pub(super) fn get_or_insert_with(&mut self, page: usize, init: impl FnOnce() -> T) -> &mut T {
        let key = page >> LEAF_SHIFT;
        let root = self.root.get_or_insert_with(|| Self::leaf(key));
        Self::bucket_mut(root, key).entry(page).or_insert_with(init)
    }
    pub(super) fn get(&self, page: usize) -> Option<&T> {
        self.bucket(page)?.get(&page)
    }
    fn bucket(&self, page: usize) -> Option<&BTreeMap<usize, T>> {
        let key = page >> LEAF_SHIFT;
        let mut node = self.root.as_deref()?;
        loop {
            if !node.covers(key) {
                return None;
            }
            match node {
                Node::Leaf { records, .. } => return Some(records),
                Node::Branch { bit, low, high, .. } => {
                    node = if key & bit == 0 { low } else { high }
                }
            }
        }
    }
    // A group contains consecutive input records from one leaf, not
    // necessarily sorted or unique. Preserve input order for duplicates.
    pub(super) fn has_group<V>(items: &[(usize, V)]) -> bool {
        items.len() >= 2 && (items[0].0 >> LEAF_SHIFT) == (items[1].0 >> LEAF_SHIFT)
    }
    pub(super) fn group_len<V>(items: &[(usize, V)]) -> usize {
        let Some((first, _)) = items.first() else {
            return 0;
        };
        let key = first >> LEAF_SHIFT;
        items
            .iter()
            .take_while(|(p, _)| p >> LEAF_SHIFT == key)
            .count()
    }
    fn dense<V>(items: &[(usize, V)]) -> bool {
        items.len() >= 16
            && items
                .windows(2)
                .all(|p| p[0].0.checked_add(1) == Some(p[1].0))
    }
    pub(super) fn read_group<V>(&self, items: &[(usize, V)], mut f: impl FnMut(Option<&T>, &V)) {
        debug_assert_eq!(Self::group_len(items), items.len());
        let Some((first, _)) = items.first() else {
            return;
        };
        let Some(bucket) = self.bucket(*first) else {
            for (_, v) in items {
                f(None, v);
            }
            return;
        };
        if Self::dense(items) {
            let mut records = bucket.range(*first..=items.last().unwrap().0).peekable();
            for (p, v) in items {
                let record = if records.peek().is_some_and(|entry| *entry.0 == *p) {
                    records.next().map(|(_, r)| r)
                } else {
                    None
                };
                f(record, v);
            }
        } else {
            for (p, v) in items {
                f(bucket.get(p), v);
            }
        }
    }
    pub(super) fn update_group<V>(
        &mut self,
        items: &[(usize, V)],
        mut init: impl FnMut() -> T,
        mut f: impl FnMut(&mut T, &V),
    ) {
        debug_assert_eq!(Self::group_len(items), items.len());
        let Some((first, _)) = items.first() else {
            return;
        };
        let key = first >> LEAF_SHIFT;
        let root = self.root.get_or_insert_with(|| Self::leaf(key));
        let bucket = Self::bucket_mut(root, key);
        // A full existing contiguous span can be updated by one iterator.
        // Holes or duplicates use entry lookup without revisiting the tree.
        if Self::dense(items) {
            let last = items.last().unwrap().0;
            if bucket.len() == 1 << LEAF_SHIFT || bucket.range(*first..=last).count() == items.len()
            {
                for ((_, r), (_, v)) in bucket.range_mut(*first..=last).zip(items) {
                    f(r, v);
                }
                return;
            }
        }
        for (p, v) in items {
            f(bucket.entry(*p).or_insert_with(&mut init), v);
        }
    }
    pub(super) fn get_mut_unique(&mut self, page: usize) -> Option<&mut T> {
        let key = page >> LEAF_SHIFT;
        let mut node = self.root.as_mut()?;
        loop {
            if !node.covers(key) {
                return None;
            }
            match Arc::get_mut(node)? {
                Node::Leaf { records, .. } => return records.get_mut(&page),
                Node::Branch { bit, low, high, .. } => {
                    node = if key & *bit == 0 { low } else { high }
                }
            }
        }
    }
    pub(super) fn visit(
        &self,
        first: usize,
        last: usize,
        mut f: impl FnMut(usize, &T) -> bool,
    ) -> bool {
        if first >= last {
            return true;
        }
        fn walk<T>(
            n: &Node<T>,
            first: usize,
            last: usize,
            f: &mut impl FnMut(usize, &T) -> bool,
        ) -> bool {
            let (lo, hi) = n.bounds();
            if hi < (first >> LEAF_SHIFT) || lo > ((last - 1) >> LEAF_SHIFT) {
                return true;
            }
            match n {
                Node::Leaf { records, .. } => records.range(first..last).all(|(&p, r)| f(p, r)),
                Node::Branch { low, high, .. } => {
                    walk(low, first, last, f) && walk(high, first, last, f)
                }
            }
        }
        self.root
            .as_deref()
            .is_none_or(|n| walk(n, first, last, &mut f))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn path_copy_keeps_unmodified_branches_shared() {
        let mut t = Radix::new();
        for p in [0, 63, 64, 127, 128, usize::MAX - 1] {
            *t.get_or_insert_with(p, || 0) = p;
        }
        let old = t.clone();
        let old_high = match old.root.as_deref().unwrap() {
            Node::Branch { high, .. } => high.clone(),
            _ => panic!(),
        };
        *t.get_or_insert_with(0, || 0) = 123;
        let new_high = match t.root.as_deref().unwrap() {
            Node::Branch { high, .. } => high,
            _ => panic!(),
        };
        assert!(Arc::ptr_eq(&old_high, new_high));
        assert_eq!(old.get(0), Some(&0));
        assert_eq!(t.get(0), Some(&123));
        assert_eq!(t.get_mut_unique(0).map(|p| *p), Some(123));
        assert!(t.get_mut_unique(usize::MAX - 1).is_none());
    }
    #[test]
    fn one_write_copies_at_most_one_leaf_not_the_shard() {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        struct Counted(usize, Arc<AtomicUsize>);
        impl Clone for Counted {
            fn clone(&self) -> Self {
                self.1.fetch_add(1, Relaxed);
                Self(self.0, self.1.clone())
            }
        }
        let clones = Arc::new(AtomicUsize::new(0));
        let mut t = Radix::new();
        for p in 0..4096 {
            t.get_or_insert_with(p, || Counted(p, clones.clone()));
        }
        let old = t.clone();
        t.get_or_insert_with(5, || unreachable!()).0 = 100;
        assert_eq!(clones.load(Relaxed), 64);
        t.get_or_insert_with(6, || unreachable!()).0 = 101;
        assert_eq!(clones.load(Relaxed), 64);
        t.get_or_insert_with(65, || unreachable!()).0 = 102;
        assert_eq!(clones.load(Relaxed), 128);
        assert_eq!(old.get(5).unwrap().0, 5);
        assert_eq!(old.get(65).unwrap().0, 65);
        assert_eq!(t.get(65).unwrap().0, 102);
    }
    #[test]
    fn grouped_dense_sparse_and_missing_records_keep_input_order() {
        let mut tree = Radix::new();
        for p in (0..64).filter(|p| p % 5 != 0) {
            *tree.get_or_insert_with(p, || 0) = p as u64;
        }
        let old = tree.clone();
        let dense: Vec<_> = (0..64).map(|p| (p, p as u64 + 100)).collect();
        let mut actual = Vec::new();
        tree.read_group(&dense, |r, _| actual.push(r.copied()));
        assert_eq!(
            actual,
            (0..64)
                .map(|p| if p % 5 == 0 { None } else { Some(p as u64) })
                .collect::<Vec<_>>()
        );
        tree.update_group(&dense, || 0, |r, v| *r = *v);
        tree.update_group(&dense, || 0, |r, v| *r += *v);
        let sparse = [(7, 1), (3, 2), (7, 3), (0, 4), (63, 5)];
        tree.update_group(&sparse, || 0, |r, v| *r += v);
        let mut actual = Vec::new();
        tree.read_group(&sparse, |r, _| actual.push(r.copied()));
        assert_eq!(
            actual,
            [Some(218), Some(208), Some(218), Some(204), Some(331)]
        );
        assert_eq!(old.get(0), None);
        assert_eq!(old.get(7), Some(&7));
        let absent = [(128, 0), (129, 0)];
        tree.read_group(&absent, |r, _| assert!(r.is_none()));
    }
    #[test]
    fn ordered_ranges_and_early_exit_match_btree() {
        let mut tree = Radix::new();
        let mut reference = BTreeMap::new();
        let mut seed = 97u64;
        for i in 0..5000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let page = (seed >> 16) as usize;
            *tree.get_or_insert_with(page, || 0) = i;
            reference.insert(page, i);
        }
        for (a, b) in [
            (0, usize::MAX),
            (0, 1),
            (1, usize::MAX / 2),
            (usize::MAX / 2, usize::MAX),
        ] {
            let mut actual = Vec::new();
            assert!(tree.visit(a, b, |p, r| {
                actual.push((p, *r));
                true
            }));
            assert_eq!(
                actual,
                reference
                    .range(a..b)
                    .map(|(&p, &r)| (p, r))
                    .collect::<Vec<_>>()
            );
        }
        let mut count = 0;
        assert!(!tree.visit(0, usize::MAX, |_, _| {
            count += 1;
            count < 3
        }));
        assert_eq!(count, 3);
        for (&p, &r) in &reference {
            assert_eq!(tree.get(p), Some(&r));
        }
    }
}
