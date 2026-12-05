//! Stable first-appearance aggregation for relay CPU readback.
use crate::host::ByCopy;
use std::sync::Arc;
type Range = (usize, usize);

pub(super) struct JoinedBack<T> {
    items: Vec<(Arc<T>, Vec<Range>)>,
    index: Option<ByCopy<usize>>,
}
impl<T> JoinedBack<T> {
    pub(super) fn new() -> Self {
        Self {
            items: Vec::new(),
            index: None,
        }
    }
    pub(super) fn add(&mut self, copy: &Arc<T>, ranges: &[Range]) {
        if self.index.is_none() && self.items.len() >= 16 {
            self.index = Some(
                self.items
                    .iter()
                    .enumerate()
                    .map(|(i, (s, _))| (Arc::as_ptr(s) as usize, i))
                    .collect(),
            );
        }
        let at = match &mut self.index {
            Some(index) => *index
                .entry(Arc::as_ptr(copy) as usize)
                .or_insert(self.items.len()),
            None => self
                .items
                .iter()
                .position(|(s, _)| Arc::ptr_eq(s, copy))
                .unwrap_or(self.items.len()),
        };
        if at == self.items.len() {
            self.items.push((copy.clone(), Vec::new()));
        }
        self.items[at]
            .1
            .extend(ranges.iter().copied().filter(|&(a, b)| a < b));
    }
    pub(super) fn finish(mut self) -> Vec<(Arc<T>, Vec<Range>)> {
        for (_, ranges) in &mut self.items {
            crate::intervals::coalesce(ranges);
        }
        self.items
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn joins_exact_intervals_in_first_resource_order() {
        let copies: Vec<_> = (0..257).map(|i| Arc::new(i % 3)).collect();
        let mut seed = 17u64;
        for n in [0, 1, 7, 16, 17, 257] {
            let mut aggregate = JoinedBack::new();
            let mut reference: Vec<(Arc<usize>, Vec<Range>)> = Vec::new();
            for _ in 0..n * 23 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let copy = &copies[(seed >> 32) as usize % n];
                let a = seed as usize % 8192;
                let ranges = [
                    (a, a + 64),
                    (a + 64, a + 128),
                    (a, a),
                    (a + 8, a),
                    (a, a + 16),
                ];
                aggregate.add(copy, &ranges);
                if let Some((_, all)) = reference.iter_mut().find(|(s, _)| Arc::ptr_eq(s, copy)) {
                    all.extend(ranges.into_iter().filter(|&(a, b)| a < b));
                } else {
                    reference.push((
                        copy.clone(),
                        ranges.into_iter().filter(|&(a, b)| a < b).collect(),
                    ));
                }
            }
            for (_, ranges) in &mut reference {
                crate::intervals::coalesce(ranges);
            }
            let got = aggregate.finish();
            assert_eq!(got.len(), reference.len());
            for ((a, x), (b, y)) in got.iter().zip(reference) {
                assert!(Arc::ptr_eq(a, &b));
                assert_eq!(*x, y);
            }
        }
    }
}
