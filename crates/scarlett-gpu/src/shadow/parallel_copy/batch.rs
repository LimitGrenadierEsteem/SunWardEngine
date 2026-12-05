//! Flat owned batch metadata. All items of a job share one allocation
//! with the other jobs, instead of a separate Vec and box per job.
pub(in crate::shadow) struct Packed<T> {
    items: Vec<T>,
    ends: Vec<usize>,
}
impl<T> Default for Packed<T> {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            ends: Vec::new(),
        }
    }
}
impl<T> Packed<T> {
    pub(in crate::shadow) fn len(&self) -> usize {
        self.ends.len()
    }
    pub(super) fn push(&mut self, item: T) {
        self.items.push(item);
    }
    pub(super) fn finish(&mut self) {
        if self.ends.last().copied().unwrap_or(0) < self.items.len() {
            self.ends.push(self.items.len());
        }
    }
    pub(super) fn job(&self, i: usize) -> &[T] {
        let first = if i == 0 { 0 } else { self.ends[i - 1] };
        &self.items[first..self.ends[i]]
    }
}

#[cfg(test)]
#[test]
fn empty_jobs_are_not_published_and_boundaries_are_exact() {
    let mut plan = Packed::default();
    plan.finish();
    assert_eq!(plan.len(), 0);
    plan.push(1);
    plan.push(2);
    plan.finish();
    plan.finish();
    plan.push(4);
    plan.finish();
    assert_eq!(plan.len(), 2);
    assert_eq!(plan.job(0), [1, 2]);
    assert_eq!(plan.job(1), [4]);
}
